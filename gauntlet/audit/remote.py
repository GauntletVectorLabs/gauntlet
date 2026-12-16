"""Audit an environment straight from a git URL.

    gauntlet audit https://github.com/org/repo
    gauntlet audit https://github.com/org/repo/tree/main/environments/my_env

The repository is somebody else's, so cloning it must not run anything and must not reach further than one
download:

  - https only, host names only. No ssh, no git://, no file paths, no user:password@ in the URL.
  - git is called with an argument list, never through a shell, with `--` before the URL, so a URL or a
    branch name cannot turn into an option.
  - The user's git configuration is not read (no url rewriting, no credential helper, no filters), hooks and
    templates are off, submodules are not fetched, LFS files stay pointers, and git never prompts.
  - One commit, one branch, no tags, under a time limit and a size limit that is checked while git runs.
  - Symbolic links are written as plain files, so nothing in the checkout points outside it.

The checkout lives in a temporary directory that is removed when the audit ends. The audit is static unless
the user passes --trust-remote, because probing builds and runs the repository's own code.

With no user configuration, a proxy set only in ~/.gitconfig is not used; HTTPS_PROXY is.
"""

import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from urllib.parse import unquote, urlsplit

TIMEOUT_S = 180
MAX_MB = 500
_HOST = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?$")
_PART = re.compile(r"^[A-Za-z0-9_.~+-]+$")
_REF = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./+@-]*$")
_SHA = re.compile(r"^[0-9a-f]{40}$")


class RemoteError(RuntimeError):
    """The repository could not be fetched. The message is meant for the user."""


def is_url(text):
    return bool(re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", text) or re.match(r"^[\w.-]+@[\w.-]+:", text))


class Remote:
    """A parsed URL: the repository to clone, and the branch, tag or commit plus directory inside it."""

    def __init__(self, url, name, tail=""):
        self.url, self.name, self.tail = url, name, tail   # tail: "ref/sub/dir", not yet split

    def describe(self, ref, commit, subdir):
        return "{}{}{} at commit {}".format(self.url, " ({})".format(ref) if ref else "",
                                            " directory {}".format(subdir) if subdir else "", commit)


def parse_url(url):
    """Remote for an https URL, or RemoteError saying what is wrong with it."""
    if not url.startswith("https://"):
        raise RemoteError("only https:// repository URLs are accepted: {}".format(url))
    parts = urlsplit(url)
    if "@" in parts.netloc:
        raise RemoteError("the URL carries a user name or password; use the plain https:// address")
    try:
        port = parts.port
    except ValueError:
        port = -1
    if not parts.hostname or not _HOST.match(parts.hostname) or port not in (None, 443) or "." not in parts.hostname:
        raise RemoteError("not a repository host: {!r}".format(parts.netloc))
    path = unquote(parts.path)
    # GitHub /tree/ref/dir and /blob/ref/file, GitLab /-/tree/ref/dir, Hugging Face /tree/ref/dir.
    m = re.match(r"^/(.+?)(?:/-)?/(?:tree|blob)/(.+?)/?$", path)
    repo, tail = (m.group(1), m.group(2)) if m else (path.strip("/"), "")
    repo = repo[:-4] if repo.endswith(".git") else repo
    pieces = repo.split("/")
    if len(pieces) < 2 or any(not _PART.match(p) or p in (".", "..") or p.startswith("-") for p in pieces):
        raise RemoteError("not a repository URL, expected https://host/owner/repo: {}".format(url))
    if tail and (any(p in ("", ".", "..") for p in tail.split("/")) or re.search(r"[\x00-\x1f\\]", tail)):
        raise RemoteError("not a directory in a repository: {!r}".format(tail))
    return Remote("https://{}/{}".format(parts.hostname, repo), pieces[-1], tail)


# --------------------------------------------------------------------------------------------- git

def _git_env(home):
    """The environment git runs in: ours minus every GIT_* variable, with prompting and user config off."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_") and k not in ("SSH_ASKPASS",)}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_ASKPASS="true", SSH_ASKPASS="true", GCM_INTERACTIVE="never",
               GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_LFS_SKIP_SMUDGE="1",
               HOME=home, XDG_CONFIG_HOME=home, LC_ALL="C")
    return env


def _git(args, home, cwd=None, protocols=("https",), timeout=TIMEOUT_S, max_mb=MAX_MB, watch=None):
    """Run one git command. Returns stdout; raises RemoteError on failure, on time, or when `watch` outgrows
    max_mb."""
    cmd = ["git", "-c", "protocol.allow=never"]
    for p in protocols:
        cmd += ["-c", "protocol.{}.allow=always".format(p)]
    cmd += ["-c", "core.hooksPath=" + os.devnull, "-c", "core.symlinks=false", "-c", "core.fsmonitor=false",
            "-c", "credential.helper=", "-c", "submodule.recurse=false", "-c", "fetch.recurseSubmodules=false",
            "-c", "gc.auto=0", "-c", "maintenance.auto=false"] + args
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=err, cwd=cwd, env=_git_env(home),
                                    start_new_session=True)
        except FileNotFoundError:
            raise RemoteError("git is not installed, and it is needed to fetch a repository URL")
        start, problem = time.monotonic(), None
        try:
            while True:
                try:
                    proc.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() - start > timeout:
                        problem = "gave up after {:.0f} seconds".format(timeout)
                    elif watch and _size_mb(watch) > max_mb:
                        problem = "the repository is larger than {} MB".format(max_mb)
                    if problem:
                        break
        finally:
            if proc.poll() is None:
                _kill(proc)
        if not problem and watch and _size_mb(watch) > max_mb:
            problem = "the repository is larger than {} MB".format(max_mb)
        if problem:
            raise RemoteError(problem)
        out.seek(0)
        err.seek(0)
        stdout, stderr = (f.read().decode("utf-8", "replace") for f in (out, err))
    if proc.returncode != 0:
        raise RemoteError(explain(stderr))
    return stdout


def _kill(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)   # git starts helpers (git-remote-https); take them along
    except (OSError, AttributeError):
        proc.kill()
    proc.wait()


def _size_mb(path):
    total = 0
    for cur, _, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(cur, f)).st_size
            except OSError:
                pass
    return total / 1e6


def explain(stderr):
    """One line for the user from git's error text."""
    low = stderr.lower()
    if "could not resolve host" in low or "couldn't resolve" in low:
        return "no network, or the host name does not exist (git could not resolve it)"
    if re.search(r"failed to connect|connection refused|connection timed out|network is unreachable|timed out", low):
        return "could not connect to the host"
    if re.search(r"repository .*not found|could not read username|authentication failed|403|404", low):
        return "the repository does not exist or is private"
    if "remote branch" in low and "not found" in low or "couldn't find remote ref" in low:
        return "there is no such branch, tag or commit"
    if "certificate" in low or "ssl" in low:
        return "the host's TLS certificate was not accepted"
    last = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    return "git failed: " + (last[-1][:200] if last else "no output")


# -------------------------------------------------------------------------------------- the checkout

def split_tail(tail, refs):
    """("branch", "sub/dir") for "branch/sub/dir". A branch name may contain slashes, so the longest name that
    exists on the remote wins; without a match the first component is taken (a commit hash)."""
    pieces = tail.split("/")
    for n in range(len(pieces), 0, -1):
        if "/".join(pieces[:n]) in refs:
            return "/".join(pieces[:n]), "/".join(pieces[n:])
    return pieces[0], "/".join(pieces[1:])


class Checkout:
    """`with Checkout(url) as c:` clones into a temporary directory and removes it on the way out.

    c.path is the directory to audit, c.commit the full hash, c.origin what goes into the report."""

    def __init__(self, url, log=None, timeout=TIMEOUT_S, max_mb=MAX_MB, protocols=("https",), remote=None):
        self.remote = remote or parse_url(url)
        self.log, self.timeout, self.max_mb, self.protocols = log or (lambda *_: None), timeout, max_mb, protocols
        self.tmp = self.path = self.commit = self.ref = None
        self.subdir = ""

    def __enter__(self):
        self.tmp = tempfile.mkdtemp(prefix="gauntlet-clone-")
        try:
            self._clone()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.tmp:
            shutil.rmtree(self.tmp, ignore_errors=True)
            self.tmp = None

    def localise(self, text):
        """`text` with paths inside the checkout written the way the repository names them. The checkout is gone
        by the time anybody reads a message, so its temporary path must not appear in one."""
        root = os.path.join(self.tmp or os.sep, self.remote.name)
        for shown in {os.path.realpath(root), os.path.abspath(root)}:
            text = text.replace(shown + os.sep, "").replace(shown, "the repository")
        return text

    @property
    def origin(self):
        return {"url": self.remote.url, "commit": self.commit, "ref": self.ref, "directory": self.subdir or None}

    def _clone(self):
        home = os.path.join(self.tmp, "home")
        os.mkdir(home)
        r = self.remote
        opts = {"home": home, "protocols": self.protocols, "timeout": self.timeout, "max_mb": self.max_mb}
        if r.tail:
            listed = _git(["ls-remote", "--heads", "--tags", "--", r.url], **opts)
            refs = {ln.split("\t", 1)[1].split("/", 2)[2] for ln in listed.splitlines() if ln.count("/") >= 2}
            self.ref, self.subdir = split_tail(r.tail, refs)
            if not _REF.match(self.ref) or ".." in self.ref:
                raise RemoteError("not a branch, tag or commit: {!r}".format(self.ref))
            if self.ref not in refs and not _SHA.match(self.ref):
                raise RemoteError("there is no branch or tag {!r} in {} (a commit needs its full 40-character "
                                  "hash)".format(self.ref, r.url))
        dest = os.path.join(self.tmp, r.name)
        self.log("  fetching {}{}".format(r.url, " ({})".format(self.ref) if self.ref else ""))
        _git(["init", "--quiet", "--template=", "--", dest], **opts)
        _git(["fetch", "--quiet", "--depth", "1", "--no-tags", "--no-recurse-submodules", "--", r.url,
              self.ref or "HEAD"], cwd=dest, watch=dest, **opts)
        _git(["checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=dest, watch=dest, **opts)
        self.commit = _git(["rev-parse", "HEAD"], cwd=dest, **opts).strip()
        self.path = os.path.normpath(os.path.join(dest, self.subdir)) if self.subdir else dest
        inside = os.path.realpath(self.path)
        if not (inside + os.sep).startswith(os.path.realpath(dest) + os.sep) or not os.path.exists(self.path):
            raise RemoteError("{} has no {} at {}".format(r.url, self.subdir, self.ref))
        self.log("  auditing " + r.describe(self.ref, self.commit, self.subdir))
