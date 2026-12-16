"""Safe handling of untrusted task submissions: tarballs and directories.

A contractor submits a task as a tar.gz (or the gate checks out their pull request). Before
any audit code reads it, the gate makes sure the submission cannot:

  * write outside the extraction directory: absolute names, `..` segments, entries written
    through a symlink, and symlinks or hard links whose targets leave the task;
  * smuggle in device files, FIFOs or sparse files;
  * exhaust memory, disk or time: a cap on compressed bytes, on decompressed bytes (counted
    on the decompressed *stream*, so a gzip bomb hidden in tar headers is caught too), on the
    number of entries, and on nesting depth;
  * make the audit read host files. The audit quotes matching source lines as evidence, so a
    symlink such as `instruction.md -> /proc/self/environ` would copy the worker's
    environment into a report. Every symlink must resolve inside the task.

The same `scan_tree` check runs on directories (local `gate check`, git checkouts), because
a symlink in a pull request is as dangerous as one in a tarball.

Rejections raise `InputError` with a `code` the policy maps to a decision:

    unsafe-input      FAIL        the submission tried something no honest task needs
    invalid-input     FAIL        not a readable tar archive, duplicate entries, ...
    input-too-large   QUARANTINE  over an operational limit; a human may raise it
    not-a-task        FAIL        no task.toml where a Harbor task keeps it

We implement extraction by hand instead of `tarfile.extractall(filter="data")` because that
filter only exists on recent Pythons (3.12, and late 3.9-3.11 patch releases) and because we
also need byte, entry and depth caps that no filter provides.
"""

import gzip
import hashlib
import io
import os
import posixpath
import re
import stat
import tarfile
import zlib

MB = 1024 * 1024

UNSAFE = "unsafe-input"
INVALID = "invalid-input"
TOO_LARGE = "input-too-large"
NOT_A_TASK = "not-a-task"

# Never hashed, archived or counted: VCS metadata and caches that differ between machines.
SKIP_NAMES = {".git", "__pycache__", ".DS_Store"}
# Junk a macOS archiver adds next to the real top-level directory.
ROOT_JUNK = {"__MACOSX", ".DS_Store"}
# Slack for tar headers and padding on top of the file-content cap.
HEADER_SLACK = 16 * MB
CHUNK = 256 * 1024


class InputError(Exception):
    """A submission the gate refuses to audit. `code` is one of the constants above."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


class Limits:
    """Size caps for one submission. All are inclusive upper bounds."""

    FIELDS = ("max_compressed_bytes", "max_uncompressed_bytes", "max_files", "max_depth")

    def __init__(self, max_compressed_bytes=50 * MB, max_uncompressed_bytes=200 * MB, max_files=5000,
                 max_depth=32):
        self.max_compressed_bytes = int(max_compressed_bytes)
        self.max_uncompressed_bytes = int(max_uncompressed_bytes)
        self.max_files = int(max_files)
        self.max_depth = int(max_depth)
        for name in self.FIELDS:
            if getattr(self, name) <= 0:
                raise ValueError("limit {} must be positive".format(name))

    @classmethod
    def from_dict(cls, data):
        data = dict(data or {})
        unknown = set(data) - set(cls.FIELDS)
        if unknown:
            raise ValueError("unknown limit(s): {}".format(", ".join(sorted(unknown))))
        return cls(**data)

    def to_dict(self):
        return {name: getattr(self, name) for name in self.FIELDS}


def _size(n):
    return "{:.1f} MB".format(n / MB) if n >= MB else "{} bytes".format(n)


class _CappedReader(io.RawIOBase):
    """Counts bytes coming out of the decompressor and stops at `cap`."""

    def __init__(self, raw, cap):
        self.raw, self.cap, self.n = raw, cap, 0

    def readable(self):
        return True

    def readinto(self, buf):
        data = self.raw.read(len(buf))
        n = len(data)
        self.n += n
        if self.n > self.cap:
            raise InputError(TOO_LARGE, "archive decompresses to more than {}".format(_size(self.cap)))
        buf[:n] = data
        return n


def _safe_name(raw, limits):
    """Normalise an archive member name to a relative POSIX path, or reject it.

    Returns None for entries that name the archive root itself ("./").
    """
    if "\x00" in raw:
        raise InputError(UNSAFE, "entry name contains a NUL byte")
    if "\\" in raw:
        raise InputError(UNSAFE, "entry name contains a backslash: {!r}".format(raw[:120]))
    if raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise InputError(UNSAFE, "absolute path in archive: {!r}".format(raw[:120]))
    if len(raw.encode("utf-8", "surrogateescape")) > 1024:
        raise InputError(INVALID, "entry name longer than 1024 bytes")
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if ".." in parts:
        raise InputError(UNSAFE, "path traversal ('..') in archive: {!r}".format(raw[:120]))
    if not parts:
        return None
    if len(parts) > limits.max_depth:
        raise InputError(TOO_LARGE, "entry nested deeper than {} levels".format(limits.max_depth))
    return "/".join(parts)


def _check_symlink_target(name, target):
    """Lexical check at extraction time; `scan_tree` re-checks the final tree with realpath."""
    if not target:
        raise InputError(INVALID, "symlink {} has an empty target".format(name))
    if "\x00" in target or target.startswith("/") or re.match(r"^[A-Za-z]:", target):
        raise InputError(UNSAFE, "symlink {} points to an absolute path".format(name))
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(name), target))
    if resolved == ".." or resolved.startswith("../"):
        raise InputError(UNSAFE, "symlink {} points outside the task".format(name))


class _Extractor:
    def __init__(self, dest, limits):
        self.dest = os.path.realpath(dest)
        self.limits = limits
        self.kinds = {}      # relative path -> "dir" | "file" | "link"
        self.entries = 0
        self.total = 0

    def _path(self, name):
        return os.path.join(self.dest, *name.split("/"))

    def _ensure_parents(self, name):
        parts = name.split("/")[:-1]
        for i in range(1, len(parts) + 1):
            prefix = "/".join(parts[:i])
            kind = self.kinds.get(prefix)
            if kind == "dir":
                continue
            if kind == "link":
                raise InputError(UNSAFE, "entry {} is written through the symlink {}".format(name, prefix))
            if kind == "file":
                raise InputError(INVALID, "entry {} is nested under the file {}".format(name, prefix))
            os.mkdir(self._path(prefix), 0o755)
            self.kinds[prefix] = "dir"

    def _claim(self, name, kind):
        prev = self.kinds.get(name)
        if prev is not None:
            if prev == "dir" and kind == "dir":
                return False
            raise InputError(INVALID, "duplicate archive entry: {}".format(name))
        self.kinds[name] = kind
        return True

    def _count_bytes(self, n, name):
        if self.total + n > self.limits.max_uncompressed_bytes:
            raise InputError(TOO_LARGE, "task contents exceed {} (at {})".format(
                _size(self.limits.max_uncompressed_bytes), name))
        self.total += n

    def _write(self, name, src, size, executable):
        path = self._path(name)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        fd = os.open(path, flags, 0o755 if executable else 0o644)
        written = 0
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = src.read(CHUNK)
                if not chunk:
                    break
                written += len(chunk)
                if written > size:
                    raise InputError(INVALID, "entry {} is longer than its header says".format(name))
                out.write(chunk)
        if written != size:
            raise InputError(INVALID, "entry {} is truncated".format(name))

    def add(self, tf, member):
        self.entries += 1
        if self.entries > self.limits.max_files:
            raise InputError(TOO_LARGE, "archive has more than {} entries".format(self.limits.max_files))
        name = _safe_name(member.name, self.limits)
        if name is None:
            return
        if member.isdir():
            self._ensure_parents(name)
            if self._claim(name, "dir"):
                os.mkdir(self._path(name), 0o755)
        elif member.issparse():
            raise InputError(UNSAFE, "sparse file in archive: {}".format(name))
        elif member.isreg():
            self._count_bytes(member.size, name)
            self._ensure_parents(name)
            self._claim(name, "file")
            src = tf.extractfile(member)
            if src is None:
                raise InputError(INVALID, "cannot read entry {}".format(name))
            self._write(name, src, member.size, bool(member.mode & 0o111))
        elif member.issym():
            _check_symlink_target(name, member.linkname)
            self._ensure_parents(name)
            self._claim(name, "link")
            os.symlink(member.linkname, self._path(name))
        elif member.islnk():
            # A hard link names an earlier member. Copy it (and count the bytes again) instead of
            # linking, so a thousand links to one large file cost what they look like.
            target = _safe_name(member.linkname, self.limits)
            if target is None or self.kinds.get(target) != "file":
                raise InputError(UNSAFE, "hard link {} does not point to an earlier file in the archive".format(name))
            src_path = self._path(target)
            size = os.lstat(src_path).st_size
            self._count_bytes(size, name)
            self._ensure_parents(name)
            self._claim(name, "file")
            with open(src_path, "rb") as src:
                self._write(name, src, size, bool(os.lstat(src_path).st_mode & 0o111))
        else:
            raise InputError(UNSAFE, "device, FIFO or other special entry in archive: {}".format(name))


def extract_tarball(path, dest, limits=None):
    """Extract the tar(.gz) at `path` into the empty directory `dest`.

    Returns {"files": entries, "bytes": content bytes}. Raises InputError.
    """
    limits = limits or Limits()
    size = os.path.getsize(path)
    if size > limits.max_compressed_bytes:
        raise InputError(TOO_LARGE, "upload is {}; the limit is {}".format(
            _size(size), _size(limits.max_compressed_bytes)))
    if size == 0:
        raise InputError(INVALID, "upload is empty")
    ex = _Extractor(dest, limits)
    with open(path, "rb") as raw:
        magic = raw.read(2)
        raw.seek(0)
        stream = gzip.GzipFile(fileobj=raw, mode="rb") if magic == b"\x1f\x8b" else raw
        capped = io.BufferedReader(_CappedReader(stream, limits.max_uncompressed_bytes + HEADER_SLACK), CHUNK)
        try:
            # Stream mode ("r|"): members are read strictly in order and never seeked, so the
            # capped reader sees every byte tarfile consumes, headers included.
            with tarfile.open(fileobj=capped, mode="r|") as tf:
                for member in tf:
                    ex.add(tf, member)
        except InputError:
            raise
        except (tarfile.TarError, EOFError, zlib.error, OSError, ValueError, UnicodeError) as e:
            raise InputError(INVALID, "not a readable tar archive ({})".format(type(e).__name__))
    scan_tree(dest, limits=None)
    return {"files": ex.entries, "bytes": ex.total}


def find_task_root(dest):
    """The task is the archive root, or its single top-level directory."""
    if os.path.isfile(os.path.join(dest, "task.toml")) and not os.path.islink(os.path.join(dest, "task.toml")):
        return dest
    entries = [e for e in os.listdir(dest) if e not in ROOT_JUNK]
    if len(entries) == 1:
        inner = os.path.join(dest, entries[0])
        if os.path.isdir(inner) and not os.path.islink(inner) and os.path.isfile(os.path.join(inner, "task.toml")):
            return inner
    raise InputError(NOT_A_TASK, "no task.toml at the archive root or in its single top-level directory")


def _inside(root, path):
    try:
        return os.path.commonpath([root, path]) == root
    except ValueError:  # different drives on Windows
        return False


def scan_tree(root, limits=None):
    """Reject special files and symlinks that resolve outside `root`; optionally enforce limits.

    Runs on the final tree, so it also catches symlink chains that each looked harmless when
    created. Returns {"files": entries, "bytes": regular-file bytes}.
    """
    real_root = os.path.realpath(root)
    entries = total = 0
    for dirpath, dirnames, filenames in os.walk(real_root, followlinks=False):
        for name in dirnames + filenames:
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, real_root).replace(os.sep, "/")
            st = os.lstat(full)
            entries += 1
            if stat.S_ISLNK(st.st_mode):
                if not _inside(real_root, os.path.realpath(full)):
                    raise InputError(UNSAFE, "symlink {} resolves outside the task".format(rel))
            elif stat.S_ISREG(st.st_mode):
                total += st.st_size
            elif not stat.S_ISDIR(st.st_mode):
                raise InputError(UNSAFE, "device, FIFO or socket in task: {}".format(rel))
            if limits is not None:
                if entries > limits.max_files:
                    raise InputError(TOO_LARGE, "task has more than {} files and directories".format(limits.max_files))
                if total > limits.max_uncompressed_bytes:
                    raise InputError(TOO_LARGE, "task contents exceed {}".format(_size(limits.max_uncompressed_bytes)))
                if rel.count("/") + 1 > limits.max_depth:
                    raise InputError(TOO_LARGE, "task nested deeper than {} levels".format(limits.max_depth))
    return {"files": entries, "bytes": total}


def _walk_sorted(root):
    """(relative posix path, absolute path) for every entry under root, sorted, minus SKIP_NAMES."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_NAMES)
        for name in dirnames + sorted(f for f in filenames if f not in SKIP_NAMES):
            full = os.path.join(dirpath, name)
            out.append((os.path.relpath(full, root).replace(os.sep, "/"), full))
    return sorted(out)


def tree_digest(root):
    """Deterministic content hash of a directory: 'sha256:<hex>'.

    Hashes, in sorted path order, one record per entry: kind (d/f/x/l), the relative path and,
    for files, the SHA-256 of their bytes (x = executable file), for symlinks, the link target.
    Ignores mtimes, owners and SKIP_NAMES, so a git checkout and a local copy of the same task
    hash the same.
    """
    h = hashlib.sha256(b"gauntlet-tree-v1\n")
    for rel, full in _walk_sorted(root):
        st = os.lstat(full)
        if stat.S_ISLNK(st.st_mode):
            rec = b"l\0" + rel.encode("utf-8", "surrogateescape") + b"\0" + os.readlink(full).encode(
                "utf-8", "surrogateescape")
        elif stat.S_ISDIR(st.st_mode):
            rec = b"d\0" + rel.encode("utf-8", "surrogateescape")
        elif stat.S_ISREG(st.st_mode):
            fh = hashlib.sha256()
            with open(full, "rb") as f:
                for chunk in iter(lambda: f.read(CHUNK), b""):
                    fh.update(chunk)
            kind = b"x" if st.st_mode & 0o111 else b"f"
            rec = kind + b"\0" + rel.encode("utf-8", "surrogateescape") + b"\0" + fh.hexdigest().encode()
        else:
            raise InputError(UNSAFE, "device, FIFO or socket in task: {}".format(rel))
        h.update(rec + b"\n")
    return "sha256:" + h.hexdigest()


def bytes_digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def make_tarball(root, limits=None):
    """Pack a task directory into a deterministic tar.gz (same tree -> same bytes -> same digest).

    Entries are stored relative to the task root, sorted, with mtime 0 and no owner names.
    Symlinks are stored as symlinks, never followed: the server decides whether they are safe.
    """
    limits = limits or Limits()
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise InputError(NOT_A_TASK, "not a directory: {}".format(root))
    buf = io.BytesIO()
    entries = total = 0
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=6) as gz:
        with tarfile.open(fileobj=gz, mode="w|", format=tarfile.PAX_FORMAT) as tf:
            for rel, full in _walk_sorted(root):
                st = os.lstat(full)
                # Fail fast on what the server would reject anyway, before reading the bytes.
                entries += 1
                total += st.st_size if stat.S_ISREG(st.st_mode) else 0
                if entries > limits.max_files:
                    raise InputError(TOO_LARGE, "task has more than {} files and directories".format(limits.max_files))
                if total > limits.max_uncompressed_bytes:
                    raise InputError(TOO_LARGE, "task contents exceed {}".format(_size(limits.max_uncompressed_bytes)))
                info = tarfile.TarInfo(rel)
                info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
                if stat.S_ISLNK(st.st_mode):
                    info.type, info.linkname, info.mode = tarfile.SYMTYPE, os.readlink(full), 0o777
                    tf.addfile(info)
                elif stat.S_ISDIR(st.st_mode):
                    info.type, info.mode = tarfile.DIRTYPE, 0o755
                    tf.addfile(info)
                elif stat.S_ISREG(st.st_mode):
                    info.size, info.mode = st.st_size, 0o755 if st.st_mode & 0o111 else 0o644
                    with open(full, "rb") as fh:
                        tf.addfile(info, fh)
                else:
                    raise InputError(UNSAFE, "device, FIFO or socket in task: {}".format(rel))
                if buf.tell() > limits.max_compressed_bytes:
                    raise InputError(TOO_LARGE, "compressed task exceeds {}".format(_size(limits.max_compressed_bytes)))
    data = buf.getvalue()
    if len(data) > limits.max_compressed_bytes:
        raise InputError(TOO_LARGE, "compressed task exceeds {}".format(_size(limits.max_compressed_bytes)))
    return data
