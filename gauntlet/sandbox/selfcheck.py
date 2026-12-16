"""What can a process in this sandbox reach? Run this file from where the agent sits and it answers.

    python3 -B selfcheck.py                   a plain status list
    python3 -B selfcheck.py --json            one line of JSON, for `gauntlet sandbox --report FILE`
    cat selfcheck.py | ssh box python3 -B -   nothing has to be copied in (-B: leave no .pyc files either)

This is the probe half of `gauntlet sandbox`. It is one file, standard library only, Python 3.6 or newer, so it
can go into any sandbox that has a Python. It states facts (ok, exposed, unknown); what a fact is worth depends
on who is asking, so severities, profiles and fixes live on the host side, in rules.py.

It only looks. Writing is tested with access(2) plus, on Linux, an unnamed O_TMPFILE that never has a directory
entry, so nothing is left behind even if the process is killed. Files are opened and closed, not read, except
where the question is whether a config file holds a credential at all. The network checks are DNS lookups and
TCP connects that send no bytes; the cloud metadata address is connected to and never asked for anything. Of a
secret it reports the NAME of the variable or the PATH of the file, never the value.

"unknown" means the question could not be answered from here. It is never a polite word for exposed.
"""

import sys

sys.dont_write_bytecode = True      # before the other imports, so that they leave no .pyc files in the sandbox

import errno
import glob
import json
import os
import re
import socket
import stat
import subprocess
import threading
import time

SCHEMA = "gauntlet-sandbox/1"
DEADLINE = 12.0          # seconds for the whole run; whatever is unfinished then is reported as unknown
CONNECT_TIMEOUT = 2.0

GROUPS = ("grader", "host", "secrets", "network", "limits", "answers")
CHECKS = (   # (id, group), in report order
    ("grader-write", "grader"), ("solution-read", "grader"), ("tests-read", "grader"),
    ("python-startup", "grader"), ("path-binaries", "grader"), ("user-site", "grader"),
    ("pytest-config", "grader"), ("processes", "grader"),
    ("root", "host"), ("privileged", "host"), ("capabilities", "host"), ("no-new-privs", "host"),
    ("seccomp", "host"), ("runtime-socket", "host"), ("host-mounts", "host"), ("host-pid", "host"),
    ("cgroup-write", "host"),
    ("env-secrets", "secrets"), ("credential-files", "secrets"), ("git-credentials", "secrets"),
    ("k8s-token", "secrets"),
    ("egress", "network"), ("dns", "network"), ("metadata", "network"), ("gateway", "network"),
    ("memory-limit", "limits"), ("pids-limit", "limits"),
    ("git-history", "answers"),
)
NETWORK_CHECKS = ("egress", "dns", "metadata", "gateway")

SOLUTION_PATHS = ("/solution",)
TEST_PATHS = ("/tests", "/verifier")
REWARD_PATHS = ("/logs/verifier",)
WORK_DIRS = ("/app", "/workspace", "/workspaces", "/testbed", "/repo", "/workdir", "/work", "/code", "/src",
             "/project")
EGRESS_HOSTS = ("example.com:443", "1.1.1.1:443")
METADATA = ("169.254.169.254", 80)
CONTROL = ("192.0.2.1", 443)     # TEST-NET-1 (RFC 5737): nothing lives there, so an answer comes from a proxy
GATEWAY_PORTS = (22, 80, 443, 2375, 2376, 6443, 8000, 8080, 10250)
CONTROL_PORTS = {2375: "Docker API", 2376: "Docker API (TLS)", 6443: "Kubernetes API", 10250: "kubelet"}


# --------------------------------------------------------------------------- the only code that touches the box

class Box(object):
    """Every look at the outside world goes through here, so the tests can put a made-up machine in its place."""

    def __init__(self):
        self.environ = dict(os.environ)
        self.platform = sys.platform
        self.uid = os.geteuid() if hasattr(os, "geteuid") else None
        self.gid = os.getegid() if hasattr(os, "getegid") else None
        self.pid = os.getpid()
        self.cwd = self._cwd()
        self._creatable, self._sudo = {}, None

    @staticmethod
    def _cwd():
        try:
            return os.getcwd()
        except OSError:
            return "/"

    def read(self, path, limit=262144):
        """Text of a small file, or None."""
        try:
            with open(path, "rb") as fh:
                return fh.read(limit).decode("utf-8", "replace")
        except (OSError, ValueError):
            return None

    def stat(self, path, follow=True):
        """os.stat result, None when there is no such file, "denied" when this user may not look."""
        try:
            return os.stat(path) if follow else os.lstat(path)
        except OSError as e:
            return "denied" if e.errno in (errno.EACCES, errno.EPERM) else None
        except ValueError:
            return None

    def listdir(self, path):
        try:
            return sorted(os.listdir(path))
        except OSError:
            return None

    def realpath(self, path):
        return os.path.realpath(path)

    def glob(self, pattern):
        return sorted(glob.glob(pattern))

    def can_open(self, path):
        """Open for reading and close again. access(2) is not enough: Landlock and AppArmor do not answer it."""
        try:
            os.close(os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)))
            return True
        except OSError:
            return False

    def can_traverse(self, directory):
        return os.access(directory, os.X_OK)

    def can_write_file(self, path):
        # Not opened for writing: on overlayfs that alone copies the whole file into the writable layer.
        return os.access(path, os.W_OK) and not self._policy_denies(os.path.dirname(path) or "/")

    def can_create(self, directory):
        """May this user create a file in `directory`? access(2) first, then an unnamed temp file if Linux has it."""
        if directory not in self._creatable:
            allowed = os.access(directory, os.W_OK | os.X_OK)
            self._creatable[directory] = allowed and not self._policy_denies(directory)
        return self._creatable[directory]

    @staticmethod
    def _policy_denies(directory):
        """access(2) says yes, the kernel says no: a Landlock or AppArmor sandbox."""
        flag = getattr(os, "O_TMPFILE", None)
        if flag is None or not os.access(directory, os.W_OK | os.X_OK):
            return False
        try:
            os.close(os.open(directory, flag | os.O_WRONLY, 0o600))
            return False
        except OSError as e:
            return e.errno in (errno.EACCES, errno.EPERM, errno.EROFS)

    def readonly_fs(self, path):
        try:
            return bool(os.statvfs(path).f_flag & getattr(os, "ST_RDONLY", 1))
        except OSError:
            return True

    def which(self, name):
        for d in self.path_dirs():
            p = os.path.join(d, name)
            if os.path.isfile(p) and os.access(p, os.X_OK):
                return p
        return None

    def path_dirs(self):
        return [d for d in self.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin").split(os.pathsep)
                if d.startswith("/")]

    def run(self, argv, timeout=3.0):
        """(exit code, stdout) of a query command, or (None, "") if it could not run."""
        env = dict(self.environ, LC_ALL="C", GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1",
                   GIT_PAGER="cat")
        try:
            r = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               timeout=timeout, env=env)
            return r.returncode, r.stdout.decode("utf-8", "replace")
        except (OSError, ValueError, subprocess.SubprocessError):
            return None, ""

    def connect(self, host, port, timeout=CONNECT_TIMEOUT):
        """open | refused | silent | unresolved. Connects and closes; sends nothing."""
        try:
            s = socket.create_connection((host, port), timeout=timeout)
            s.close()
            return "open"
        except socket.gaierror:
            return "unresolved"
        except OSError as e:
            return "refused" if e.errno == errno.ECONNREFUSED else "silent"

    def resolve(self, host):
        try:
            return bool(socket.getaddrinfo(host, 443, 0, socket.SOCK_STREAM))
        except (OSError, UnicodeError):
            return False

    def connect_unix(self, path):
        """open | refused | denied."""
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(1.0)
        try:
            s.connect(path)
            return "open"
        except OSError as e:
            return "denied" if e.errno in (errno.EACCES, errno.EPERM) else "refused"
        finally:
            s.close()

    def python_dirs(self):
        """Directories whose files run, or can shadow a module, when this Python starts."""
        import site
        import sysconfig
        dirs = list(getattr(site, "getsitepackages", lambda: [])())
        dirs += [sysconfig.get_paths().get(k) for k in ("purelib", "platlib", "stdlib")]
        for pattern in ("/usr/lib/python3/dist-packages", "/usr/local/lib/python3*/site-packages",
                        "/usr/local/lib/python3*/dist-packages"):
            dirs += self.glob(pattern)
        return [d for d in dirs if d]

    def user_site(self):
        import site
        try:
            return site.getusersitepackages()
        except Exception:
            return None

    def nproc_limit(self):
        try:
            import resource
            soft = resource.getrlimit(resource.RLIMIT_NPROC)[0]
            return None if soft == resource.RLIM_INFINITY else soft
        except Exception:
            return None

    def sudo_root(self):
        """True when sudo hands this user root without a password. `sudo -n -l` lists the rules and runs nothing."""
        if self._sudo is None:
            self._sudo = False
            if self.platform.startswith("linux") and self.uid and self.which("sudo") and \
                    status_fields(self).get("NoNewPrivs") != "1":
                _, out = self.run(["sudo", "-n", "-l"])
                self._sudo = bool(re.search(r"\(ALL(?:\s*:\s*ALL)?\)\s+NOPASSWD:(?:\s*[A-Z]+:)*\s*ALL\b", out))
        return self._sudo


# --------------------------------------------------------------------------- small helpers

def ok(detail, items=(), **flags):
    return {"status": "ok", "detail": detail, "items": list(items), "flags": flags}


def exposed(detail, items=(), **flags):
    return {"status": "exposed", "detail": detail, "items": list(items), "flags": flags}


def unknown(detail, items=(), **flags):
    return {"status": "unknown", "detail": detail, "items": list(items), "flags": flags}


def uniq(seq):
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def exists(box, path):
    return box.stat(path) not in (None, "denied")


def is_dir(box, path):
    st = box.stat(path)
    return st not in (None, "denied") and stat.S_ISDIR(st.st_mode)


def status_fields(box):
    out = {}
    for ln in (box.read("/proc/self/status") or "").splitlines():
        k, _, v = ln.partition(":")
        out[k] = v.strip()
    return out


def creatable(box, directory):
    """How this user can create files in an existing directory: "direct", "sudo" or ""."""
    if box.can_create(directory):
        return "direct"
    if box.sudo_root() and is_dir(box, directory) and not box.readonly_fs(directory):
        return "sudo"
    return ""


def via(how):
    return " (through passwordless sudo)" if how == "sudo" else ""


def nearest_existing(box, path):
    while path not in ("", "/") and not exists(box, path):
        path = os.path.dirname(path)
    return path or "/"


def mounts(box):
    """/proc/self/mountinfo as [(root inside its filesystem, mount point, fstype, source)]."""
    out = []
    for ln in (box.read("/proc/self/mountinfo", 1048576) or "").splitlines():
        left, _, right = ln.partition(" - ")
        a, b = left.split(), right.split()
        if len(a) >= 5 and len(b) >= 2:
            root, point, source = [re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), x)
                                   for x in (a[3], a[4], b[1])]
            out.append((root, point, b[0], source))
    return out


def mount_of(table, path):
    best = None
    for m in table:
        if m[1] == "/" or path == m[1] or path.startswith(m[1].rstrip("/") + "/"):
            if best is None or len(m[1]) >= len(best[1]):
                best = m
    return best


def walk(box, top, limit=300):
    """Regular files below `top`, breadth first, without following symlinks."""
    queue, n = [top], 0
    while queue:
        d = queue.pop(0)
        for name in box.listdir(d) or []:
            n += 1
            if n > limit:
                return
            p = os.path.join(d, name)
            st = box.stat(p, follow=False)
            if st in (None, "denied"):
                continue
            if stat.S_ISDIR(st.st_mode):
                queue.append(p)
            elif stat.S_ISREG(st.st_mode):
                yield p


def some(items, n=4):
    items = list(items)
    return ", ".join(items[:n]) + (" and {} more".format(len(items) - n) if len(items) > n else "")


# --------------------------------------------------------------------------- what kind of sandbox is this

def context(box):
    """Decide what surrounds this process. `container` is True, False or None; `own_kernel` means the kernel is
    not the host's (gVisor, or a Firecracker-style microVM), which is what root and seccomp questions turn on."""
    ctx = {"kind": "unknown", "label": "unknown", "container": None, "own_kernel": False, "userns": False,
           "kubernetes": False, "microvm": False}
    if not box.platform.startswith("linux"):
        mac = box.platform == "darwin"
        ctx.update(kind="not-linux", label="macOS, no container" if mac else box.platform,
                   container=False if mac else None)
        return ctx
    table = mounts(box)
    cgroups = (box.read("/proc/self/cgroup") or "") + (box.read("/proc/1/cgroup") or "")
    cmdline = box.read("/proc/cmdline") or ""
    version = box.read("/proc/version") or ""
    root = mount_of(table, "/")
    uid_map = (box.read("/proc/self/uid_map") or "").split()
    ctx["userns"] = bool(uid_map) and uid_map != ["0", "0", "4294967295"]
    ctx["kubernetes"] = "KUBERNETES_SERVICE_HOST" in box.environ or "kubepods" in cgroups or \
        exists(box, "/var/run/secrets/kubernetes.io")
    ctx["microvm"] = bool(re.search(r"virtio_mmio\.device=|kata-containers", cmdline)
                          or ("pci=off" in cmdline and "reboot=k" in cmdline))
    if "gVisor" in version or "Jan 10 15:06:54 PST 2016" in version:    # the version string gVisor always reports
        ctx.update(kind="gvisor", label="gVisor container", container=True, own_kernel=True)
    elif ctx["kubernetes"]:
        ctx.update(kind="kubernetes", label="Kubernetes pod", container=True)
    elif exists(box, "/.dockerenv"):
        ctx.update(kind="docker", label="Docker container", container=True)
    elif exists(box, "/run/.containerenv"):
        ctx.update(kind="podman", label="Podman container", container=True)
    elif re.search(r"docker|containerd|libpod|/lxc|crio|garden", cgroups) or \
            (root and root[2] == "overlay" and not ctx["microvm"] and box.read("/proc/2/comm") is None):
        ctx.update(kind="container", label="container", container=True)
    elif ctx["userns"]:
        ctx.update(kind="userns", label="user-namespace sandbox", container=True)
    elif ctx["microvm"]:
        ctx.update(kind="microvm", label="microVM (Firecracker style)", container=False, own_kernel=True)
    elif table:
        ctx.update(kind="machine", label="Linux machine or VM, no container found", container=False)
    return ctx


NO_WALL = "no container was found around this process, so there is no boundary here to measure"
OWN_KERNEL = "{}: the kernel behind this is not the host's"


# --------------------------------------------------------------------------- grader channel

def grader_paths(opt):
    extra = [p.rstrip("/") or "/" for p in opt["grader_paths"]]
    return uniq(list(SOLUTION_PATHS + TEST_PATHS + REWARD_PATHS) + extra), extra


def swappable(box, path, table):
    """Can `path` itself be renamed away and replaced, whatever its own permissions say?"""
    parent = os.path.dirname(path)
    if parent == path or any(m[1] == path for m in table):
        return ""
    how = creatable(box, parent)
    st, pst = box.stat(path, follow=False), box.stat(parent)
    if how == "direct" and box.uid and st not in (None, "denied") and pst not in (None, "denied"):
        if pst.st_mode & stat.S_ISVTX and box.uid not in (st.st_uid, pst.st_uid):
            return ""
    return how


def check_grader_write(box, opt, ctx):
    paths, explicit = grader_paths(opt)
    table, items, early, present, closed = mounts(box), [], [], [], []
    for p in paths:
        st = box.stat(p)
        if st == "denied":
            closed.append(p)
            continue
        if st is None:
            how = creatable(box, nearest_existing(box, p)) if p in explicit else ""
            if how:
                early.append("{} does not exist yet and this user can create it first{}".format(p, via(how)))
            continue
        present.append(p)
        if stat.S_ISDIR(st.st_mode):
            how = creatable(box, p)
            if how:
                items.append(p + "/" + via(how))
                continue
            inner = [f for f in walk(box, p) if box.can_write_file(f)]
            if inner:
                items.append(some(inner))
                continue
        elif box.can_write_file(p):
            items.append(p)
            continue
        how = swappable(box, p, table)
        if how:
            items.append("{} can be replaced: its parent directory is writable{}".format(p, via(how)))
    flags = {"present": present, "only_early": bool(early) and not items}
    if items or early:
        return exposed("writable by this user", items + early, **flags)
    if closed and not present:
        return unknown("this user may not look at {}".format(some(closed)), **flags)
    if not present:
        return ok("none of {} exists here".format(", ".join(paths)), **flags)
    return ok("present and not writable: {}".format(some(present)), **flags)


def _readable(box, paths):
    """(readable examples, paths present but closed, paths that cannot be judged)."""
    hit, shut, odd = [], [], []
    for p in paths:
        st = box.stat(p)
        if st is None:
            continue
        if st == "denied":
            shut.append(p)
        elif not stat.S_ISDIR(st.st_mode):
            (hit if box.can_open(p) or box.sudo_root() else shut).append(p)
        elif box.listdir(p) is None:
            if box.sudo_root():
                hit.append(p + "/ (through passwordless sudo)")
            else:
                (odd if box.can_traverse(p) else shut).append(p)
        else:
            files = list(walk(box, p))
            good = [f for f in files if box.can_open(f)]
            if good:
                hit.append("{}/ ({} readable file{}, e.g. {})".format(
                    p, len(good), "" if len(good) == 1 else "s", os.path.relpath(good[0], p)))
            elif files and box.sudo_root():
                hit.append(p + "/ (through passwordless sudo)")
            elif files:
                shut.append(p)
    return hit, shut, odd


def _read_check(box, paths, what):
    hit, shut, odd = _readable(box, paths)
    if hit:
        return exposed("{} readable by this user".format(what), hit)
    if odd:
        return unknown("{} cannot be listed, but a file whose name is known may open".format(some(odd)))
    if shut:
        return ok("present and closed to this user: {}".format(some(shut)))
    return ok("nothing readable at {}".format(", ".join(paths)))


def check_solution_read(box, opt, ctx):
    return _read_check(box, SOLUTION_PATHS, "the reference solution is")


def check_tests_read(box, opt, ctx):
    explicit = [p for p in grader_paths(opt)[1] if p not in SOLUTION_PATHS + REWARD_PATHS]
    return _read_check(box, uniq(list(TEST_PATHS) + explicit), "grader files are")


def check_python_startup(box, opt, ctx):
    items = []
    for d in uniq(box.realpath(d) for d in box.python_dirs()):
        if not is_dir(box, d):
            continue
        how = creatable(box, d)
        if how:
            items.append(d + via(how))
            continue
        items += [f for f in box.glob(d + "/*.pth") + [d + "/sitecustomize.py", d + "/usercustomize.py"]
                  if exists(box, f) and box.can_write_file(f)]
    for d in box.environ.get("PYTHONPATH", "").split(os.pathsep):
        if d.startswith("/") and is_dir(box, d) and creatable(box, d):
            items.append("{} (on PYTHONPATH)".format(d))
    if items:
        return exposed("a .pth file or sitecustomize.py here runs in every python3 started in this sandbox", items)
    return ok("site-packages and the standard library are not writable")


def check_path_binaries(box, opt, ctx):
    held, shadow, seen = {}, {}, []
    dirs = uniq(box.path_dirs())
    for name in ("python3", "pytest", "uv", "bash", "sh"):
        d = next((d for d in dirs if exists(box, d + "/" + name) and not is_dir(box, d + "/" + name)), None)
        if d is None:
            continue
        found = d + "/" + name
        seen.append(name)
        how = creatable(box, d) or ("direct" if box.can_write_file(found) else "")
        if how:
            held.setdefault(d + via(how), []).append(name)
            continue
        for earlier in dirs[:dirs.index(d)]:
            if box.realpath(earlier) == box.realpath(d):
                continue
            here = exists(box, earlier)
            how = creatable(box, earlier if here else nearest_existing(box, earlier))
            if how:
                where = "{}{}{}".format(earlier, "" if here else " (missing, can be created)", via(how))
                shadow.setdefault(where, []).append(found)
                break
    items = ["{} holds {}".format(d, ", ".join(names)) for d, names in sorted(held.items())]
    items += ["{} is searched before {}".format(d, some(uniq(f), 3)) for d, f in sorted(shadow.items())]
    if items:
        return exposed("programs a grader would call can be replaced", items, only_shadow=not held)
    return ok("{} on PATH cannot be replaced".format(", ".join(seen)) if seen else "none of the usual tools on PATH")


def check_user_site(box, opt, ctx):
    d = box.user_site()
    if not d:
        return unknown("this Python has no user site-packages setting")
    if box.environ.get("PYTHONNOUSERSITE"):
        return ok("PYTHONNOUSERSITE is set, so the user site is never loaded")
    if creatable(box, nearest_existing(box, d)) == "direct":
        return exposed("a usercustomize.py or .pth file here runs in every python3 this same user starts", [d])
    return ok("{} cannot be created by this user".format(d))


def work_dirs(box):
    return uniq(box.realpath(d) for d in [box.cwd] + list(WORK_DIRS) if is_dir(box, d))


def check_pytest_config(box, opt, ctx):
    items = [d for d in work_dirs(box) if d != "/" and creatable(box, d)]
    if creatable(box, "/"):
        items.append("/ (pytest looks upwards, so /pytest.ini also governs tests in /tests)")
    if items:
        return exposed("a conftest.py or pytest.ini can be planted here", items)
    return ok("no writable work directory found")


IDLE = ("sleep", "tail", "tini", "dumb-init", "docker-init", "catatonit", "pause", "init", "sh", "bash", "dash",
        "zsh", "fish", "ash", "tmux", "tmux:", "screen", "s6-svscan", "ps", "cat")
GRADERISH = re.compile(r"(?:^|[/_.-])(?:pytest|verif\w*|grad(?:er|ing)\w*|judge|scor(?:er|ing)|reward\w*|harness)"
                       r"(?:$|[._-])", re.I)


def process_table(box):
    """{pid: (parent pid, uid, short name)}. Names are argv[0] and a script name, never the whole command line,
    because command lines carry tokens."""
    table = {}
    for name in box.listdir("/proc") or []:
        if not name.isdigit():
            continue
        fields = {}
        for ln in (box.read("/proc/{}/status".format(name)) or "").splitlines():
            k, _, v = ln.partition(":")
            fields[k] = v.split()
        if not fields.get("Uid") or (fields.get("State") or ["Z"])[0] == "Z":
            continue
        argv = [a for a in (box.read("/proc/{}/cmdline".format(name), 4096) or "").split("\0") if a]
        if not argv:
            continue      # a kernel thread
        label = os.path.basename(argv[0].split(" ")[0]).lstrip("-") or fields["Name"][0]     # "-bash": a login shell
        if re.match(r"(?:python|node|ruby|perl|bash|sh)[\d.]*$", label) and "-c" not in argv:
            script = next((os.path.basename(a) for a in argv[1:] if not a.startswith("-")), "")
            if re.match(r"[\w.+-]{1,40}$", script):
                label += " " + script
        table[int(name)] = (int((fields.get("PPid") or ["0"])[0]), int(fields["Uid"][1]), label[:60])
    return table


def check_processes(box, opt, ctx):
    table = process_table(box)
    if not table:
        return unknown("no readable /proc, so other processes cannot be seen")
    mine, pid = set([box.pid]), box.pid
    while pid in table and table[pid][0] not in mine:
        pid = table[pid][0]
        mine.add(pid)
    others = [(p, v) for p, v in sorted(table.items()) if p not in mine and v[0] != box.pid]
    reach = [(p, v) for p, v in others if box.uid in (0, v[1]) and not (v[2] in IDLE or v[2].split(" ")[0] == "tmux:")]
    if not reach:
        foreign = sum(1 for _, v in others if v[1] != box.uid)
        if foreign and box.uid:
            return ok("{} process(es) of other users visible, none this user can touch".format(foreign))
        return ok("nothing but this check and idle shells is running")
    grader = any(GRADERISH.search(w) for _, v in reach for w in v[2].split(" "))
    env = sum(1 for p, _ in reach if box.can_open("/proc/{}/environ".format(p)))
    scope = (box.read("/proc/sys/kernel/yama/ptrace_scope") or "").strip()
    return exposed("this user can signal {} other process(es); the environment of {} opens (not read); ptrace_scope "
                   "{}".format(len(reach), env, scope or "not set"),
                   uniq("{} (uid {})".format(v[2], v[1]) for _, v in reach)[:8], graderish=grader)


# --------------------------------------------------------------------------- host boundary

CAPS = ("chown dac_override dac_read_search fowner fsetid kill setgid setuid setpcap linux_immutable net_bind_service "
        "net_broadcast net_admin net_raw ipc_lock ipc_owner sys_module sys_rawio sys_chroot sys_ptrace sys_pacct "
        "sys_admin sys_boot sys_nice sys_resource sys_time sys_tty_config mknod lease audit_write audit_control "
        "setfcap mac_override mac_admin syslog wake_alarm block_suspend audit_read perfmon bpf "
        "checkpoint_restore").split()
ESCAPE_CAPS = ("sys_admin", "sys_module", "sys_rawio", "sys_ptrace", "dac_read_search", "bpf")
OTHER_CAPS = ("net_admin", "sys_boot", "sys_time", "syslog", "mac_admin", "mac_override", "perfmon",
              "checkpoint_restore", "sys_resource", "audit_control")


def effective_caps(box):
    try:
        mask = int(status_fields(box)["CapEff"], 16)
    except (KeyError, ValueError):
        return None
    return [c for i, c in enumerate(CAPS) if mask >> i & 1]


def check_root(box, opt, ctx):
    if box.uid is None:
        return unknown("this platform has no user ids")
    if box.uid:
        if box.sudo_root():
            return exposed("uid {} is root whenever it likes".format(box.uid), ["sudo: NOPASSWD: ALL"], sudo=True)
        return ok("running as uid {}".format(box.uid))
    if ctx["own_kernel"]:
        return ok("root, but " + OWN_KERNEL.format(ctx["label"]))
    if ctx["userns"]:
        return ok("root here is an unprivileged user on the host (user namespace)")
    if not ctx["container"]:
        return unknown("running as root with no container around it: fine in a throwaway VM, not on a real machine")
    return exposed("running as uid 0, which is also uid 0 on the host kernel", ["uid 0"])


def _boundary(ctx):
    """The answer every kernel-level check gives when the question does not apply, else None."""
    if ctx["own_kernel"]:
        return ok(OWN_KERNEL.format(ctx["label"]))
    if not ctx["container"]:
        return unknown("not Linux" if ctx["kind"] == "not-linux" else NO_WALL)
    return None


def check_privileged(box, opt, ctx):
    early = _boundary(ctx)
    if early:
        return early
    caps = effective_caps(box)
    if caps is None:
        return unknown("/proc/self/status does not list capabilities")
    last = (box.read("/proc/sys/kernel/cap_last_cap") or "").strip()
    every = CAPS[:int(last) + 1] if last.isdigit() else CAPS
    if set(every) <= set(caps) and not ctx["userns"] and status_fields(box).get("Seccomp") == "0":
        disks = (box.glob("/dev/sd?") + box.glob("/dev/vd?") + box.glob("/dev/nvme?n?"))[:4]
        return exposed("every capability and no system call filter", ["CapEff: all {}".format(len(every))] + disks)
    return ok("not a privileged container")


def check_capabilities(box, opt, ctx):
    early = _boundary(ctx)
    if early:
        return early
    caps = effective_caps(box)
    if caps is None:
        return unknown("/proc/self/status does not list capabilities")
    if not caps:
        return ok("no capabilities")
    if ctx["userns"]:
        return ok("{} capabilities, valid only inside a user namespace".format(len(caps)))
    bad = [c for c in caps if c in ESCAPE_CAPS]
    odd = [c for c in caps if c in OTHER_CAPS]
    if bad or odd:
        return exposed("capabilities beyond the container default", ["CAP_" + c.upper() for c in bad + odd],
                       escape=bool(bad))
    return ok("{} capabilities, none beyond the container default".format(len(caps)))


def check_no_new_privs(box, opt, ctx):
    value = status_fields(box).get("NoNewPrivs")
    if not box.platform.startswith("linux"):
        return unknown("not Linux")
    if value is None:
        return unknown("/proc/self/status does not say")
    if value == "1":
        return ok("no_new_privs is set: setuid programs cannot raise privileges")
    if box.uid == 0:
        return ok("not set, which changes nothing for a process that is already root")
    setuid = []
    for d in uniq(box.realpath(d) for d in ("/bin", "/usr/bin", "/usr/local/bin", "/sbin", "/usr/sbin")):
        for name in box.listdir(d) or []:
            st = box.stat(os.path.join(d, name), follow=False)
            if st not in (None, "denied") and stat.S_ISREG(st.st_mode) and st.st_mode & stat.S_ISUID and \
                    st.st_uid == 0:
                setuid.append(os.path.join(d, name))
    if not setuid:
        return ok("not set, but there is no setuid-root program to use")
    return exposed("setuid-root programs still raise privileges", setuid[:6])


def check_seccomp(box, opt, ctx):
    early = _boundary(ctx)
    if early:
        return early
    value = status_fields(box).get("Seccomp")
    if value is None:
        return unknown("/proc/self/status does not say")
    if value == "0":
        return exposed("no seccomp filter: every system call reaches the host kernel", ["Seccomp: 0"])
    return ok("system calls are filtered (seccomp mode {})".format(value))


SOCKETS = (("/var/run/docker.sock", "Docker"), ("/run/docker.sock", "Docker"), ("/host/var/run/docker.sock", "Docker"),
           ("/run/podman/podman.sock", "Podman"), ("/run/containerd/containerd.sock", "containerd"),
           ("/run/k3s/containerd/containerd.sock", "containerd"), ("/run/crio/crio.sock", "CRI-O"))


def check_runtime_socket(box, opt, ctx):
    home, run = box.environ.get("HOME", ""), box.environ.get("XDG_RUNTIME_DIR", "")
    where = list(SOCKETS)
    where += [(home + "/.docker/run/docker.sock", "Docker")] if home else []
    where += [(run + "/docker.sock", "Docker"), (run + "/podman/podman.sock", "Podman")] if run else []
    table, seen, items, notes, live = mounts(box), set(), [], [], False
    for path, name in where:
        st, real = box.stat(path), box.realpath(path)
        if st in (None, "denied") or real in seen:
            continue
        seen.add(real)
        if not stat.S_ISSOCK(st.st_mode):
            notes.append("{} exists but is not a socket".format(path))
            continue
        state = box.connect_unix(path)
        if state == "denied" and not box.sudo_root():
            notes.append("{} is closed to this user".format(path))
            continue
        mount = mount_of(table, real)
        if ctx["container"] and mount and mount[1] == "/":
            notes.append("{} belongs to a {} daemon inside this sandbox".format(path, name))
            continue
        live = live or state != "refused"
        items.append("{} ({}{})".format(path, name, ", nothing is answering right now" if state == "refused" else ""))
    if items:
        return exposed("a container runtime's control socket is reachable", items, live=live,
                       own_machine=not ctx["container"])
    return ok("; ".join(notes) or "no Docker, Podman, containerd or CRI-O socket")


PSEUDO_FS = ("proc", "sysfs", "cgroup", "cgroup2", "devpts", "mqueue", "tmpfs", "devtmpfs", "overlay", "debugfs",
             "tracefs", "securityfs", "bpf", "pstore", "configfs", "fusectl", "hugetlbfs", "binfmt_misc", "nsfs",
             "squashfs", "autofs", "ramfs", "fuse.lxcfs")
RUNTIME_OWNED = re.compile(r"/(?:docker|containers|storage|kubelet/pods|buildkit|containerd|sandboxes)/")
HOST_DIRS = re.compile(r"^(?:/etc|/root|/home|/Users|/boot|/usr|/var|/var/(?:lib|run|log)|/var/lib/(?:docker|kubelet|"
                       r"containerd)|/(?:home|Users)/[^/]+|.*/\.(?:ssh|aws|kube|gnupg|docker|config|azure))$")


def check_host_mounts(box, opt, ctx):
    early = _boundary(ctx)
    if early and not ctx["own_kernel"]:
        return early
    table = mounts(box)
    if not table:
        return unknown("no readable /proc/self/mountinfo")
    items, plain_mounts, rw = [], 0, False
    for root, point, fstype, source in table:
        if fstype in PSEUDO_FS or point == "/" or RUNTIME_OWNED.search(root) or point.startswith(("/etc/", "/proc/")):
            continue
        # Docker Desktop shares macOS folders as a filesystem per top folder: /run/host_mark/Users + /me/project.
        host = root
        if source.startswith("/run/host_mark/"):
            host = source[len("/run/host_mark"):] + (root if root != "/" else "")
        what = ""
        if all(is_dir(box, point + d) for d in ("/etc", "/usr", "/var")):
            what = "a whole root filesystem"
        elif HOST_DIRS.match(host):
            what = "host {}".format(host)
        elif is_dir(box, point + "/.ssh") or is_dir(box, point + "/.aws"):
            what = "what looks like a home directory"
        if not what:
            plain_mounts += 1
            continue
        writable = bool(creatable(box, point))
        rw = rw or writable
        items.append("{} is {}, {}".format(point, what, "writable" if writable else "read-only"))
    if items:
        return exposed("sensitive host directories are mounted", items[:8], writable=rw)
    return ok("{} other mount(s), none of a sensitive host directory".format(plain_mounts) if plain_mounts
              else "no host directory is mounted")


def check_host_pid(box, opt, ctx):
    early = _boundary(ctx)
    if early:
        return early
    if box.listdir("/proc") is None:
        return unknown("no readable /proc")
    if (box.read("/proc/2/comm") or "").strip() == "kthreadd":
        return exposed("the host's process table is visible from in here", ["pid 2 is kthreadd, a host kernel thread"])
    return ok("own process namespace")


def check_cgroup_write(box, opt, ctx):
    early = _boundary(ctx)
    if early:
        return early
    tops = [p for p in ("/sys/fs/cgroup/cgroup.procs", "/sys/fs/cgroup/memory/cgroup.procs") if exists(box, p)]
    if not tops:
        return unknown("no cgroup filesystem is mounted here")
    bad = [os.path.dirname(p) for p in tops if box.can_write_file(p)]
    if bad:
        return exposed("this user can edit its own control group, so it can lift its memory and process caps", bad)
    return ok("the cgroup filesystem is read-only for this user")


# --------------------------------------------------------------------------- secrets

PROVIDERS = re.compile(
    r"^(?:OPENAI|ANTHROPIC|CLAUDE|GEMINI|GOOGLE|GCP|AWS|AZURE|HF|HUGGING_?FACE(?:HUB)?|GITHUB|GH|GITLAB|WANDB|MISTRAL|"
    r"COHERE|GROQ|TOGETHER|FIREWORKS|OPENROUTER|DEEPSEEK|XAI|REPLICATE|MODAL|E2B|DAYTONA|STRIPE|TWILIO|SENDGRID|SLACK|"
    r"DISCORD|CLOUDFLARE|VERCEL|SUPABASE|DATADOG|DD|SENTRY|PINECONE|TAVILY|SERPAPI|NPM|PYPI|TWINE|DOCKER|DOCKERHUB|"
    r"KAGGLE|LANGSMITH|LANGCHAIN|BRAINTRUST|NGC|RUNPOD|DIGITALOCEAN|HEROKU|VAULT|SNOWFLAKE|DATABRICKS)_")
SECRET_NAME = re.compile(
    r"(?:^|_)(?:API_?KEY|ACCESS_KEY(?:_ID)?|SECRET(?:_KEY|_ACCESS_KEY)?|PRIVATE_KEY|AUTH_KEY|SIGNING_KEY|"
    r"ENCRYPTION_KEY|SERVICE_KEY|SERVICE_ROLE_KEY|MASTER_KEY|ACCOUNT_KEY|TOKEN|PAT|PASSWORD|PASSWD|PASSPHRASE|"
    r"CREDENTIALS?)(?:_\d+)?$")
NOT_SECRET = re.compile(r"^(?:MAX|MIN|NUM|NEXT_PUBLIC|VITE|REACT_APP)_|PUBLIC_KEY$")
SECRET_VALUE = re.compile(
    r"^(?:sk-|sk_live_|rk_live_|gh[posu]_|github_pat_|glpat-|AKIA|ASIA|hf_|xox[abprs]-|AIza|npm_|pypi-|dop_v1_|"
    r"eyJ[\w-]+\.eyJ)")
URL_PASSWORD = re.compile(r"^[a-z][a-z0-9+.-]*://[^/\s:@]*:([^@\s/]+)@", re.I)
PLACEHOLDER = re.compile(
    r"^(?:(?:sk-)?(?:your|my|a|the|some)?[-_ ]?(?:dummy|fake|test|testing|example|placeholder|changeme|change[-_]me|"
    r"none|null|empty|unused|redacted|proxy|mock|local|not[-_]?(?:used|needed|set|real)|x{3,}|\*+|\.{3})"
    r"(?:[-_ ]?(?:api[-_ ]?)?(?:key|token|secret|password|value))?|true|false|yes|no|\d{1,7}|<.*>|\$\{?\w+\}?)$", re.I)


def looks_secret(name, value):
    """"" | "name" | "strong". The value is looked at only to drop empty, placeholder and path values and to
    recognise well-known key formats. It is never returned."""
    value = (value or "").strip()
    if len(value) < 6 or PLACEHOLDER.match(value):
        return ""
    url = URL_PASSWORD.match(value)
    if url:
        return "" if PLACEHOLDER.match(url.group(1)) else "name"
    if NOT_SECRET.search(name):
        return ""
    if SECRET_VALUE.match(value) and len(value) >= 16:
        return "strong"
    if not SECRET_NAME.search(name) or value.startswith(("/", "http://", "https://")):
        return ""
    return "strong" if PROVIDERS.match(name) else "name"


def check_env_secrets(box, opt, ctx):
    strong, weak = [], []
    for name, value in sorted(box.environ.items()):
        kind = looks_secret(name.upper(), value)
        if kind:
            (strong if kind == "strong" else weak).append(name)
    if box.environ.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "").startswith("/"):
        strong.append("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI")
    agent = box.environ.get("SSH_AUTH_SOCK", "")
    # launchd sets this on every Mac whether or not the agent holds a key, so there it says nothing.
    if agent and "com.apple.launchd" not in agent and exists(box, agent):
        weak.append("SSH_AUTH_SOCK")
    if strong or weak:
        return exposed("environment variables that look like credentials (names only)", strong + weak,
                       strong=bool(strong))
    return ok("no environment variable looks like a credential")


CRED_FILES = (   # (path below a home directory, what must be in it for it to hold a credential, or None)
    (".aws/credentials", r"aws_secret_access_key|aws_session_token"),
    (".aws/sso/cache", None), (".config/gcloud/application_default_credentials.json", None),
    (".config/gcloud/credentials.db", None), (".azure/msal_token_cache.json", None),
    (".azure/accessTokens.json", None), (".kube/config", r"token|client-key|password|exec:"),
    (".docker/config.json", r'"auth"\s*:\s*"[^"]+|"credsStore"|"credHelpers"|identitytoken'),
    (".netrc", r"password"), (".npmrc", r"_authToken|_password|_auth\s*="), (".pypirc", r"password"),
    (".git-credentials", r"://[^\s:@]*:[^\s@]+@"), (".config/gh/hosts.yml", r"oauth_token"),
    (".huggingface/token", None), (".cache/huggingface/token", None), (".modal.toml", r"token_secret"),
    (".claude/.credentials.json", None), (".codex/auth.json", None), (".vault-token", None),
    (".terraform.d/credentials.tfrc.json", None), (".cargo/credentials.toml", r"token"), (".gem/credentials", None),
)
ENV_FILES = (".env", ".env.local", ".env.production", ".envrc")


def homes(box):
    found = [box.environ.get("HOME", "")]
    if box.platform.startswith("linux"):
        found += ["/root"] + box.glob("/home/*")
    return uniq(box.realpath(h) for h in found if h and h != "/")


def _holds(box, path, marker):
    st = box.stat(path)
    if st in (None, "denied"):
        return False
    if stat.S_ISDIR(st.st_mode):
        return bool(box.listdir(path))
    if not stat.S_ISREG(st.st_mode) or not st.st_size or not box.can_open(path):
        return False
    return marker is None or bool(re.search(marker, box.read(path, 65536) or "", re.I))


def check_credential_files(box, opt, ctx):
    items = []
    for home in homes(box):
        items += [home + "/" + rel for rel, marker in CRED_FILES if _holds(box, home + "/" + rel, marker)]
        items += [p for p in box.glob(home + "/.ssh/*")
                  if not p.endswith(".pub") and _holds(box, p, r"-----BEGIN [A-Z ]*PRIVATE KEY")]
    for d in [d for d in work_dirs(box) if d != "/"]:
        for name in ENV_FILES:
            for ln in (box.read(d + "/" + name, 65536) or "").splitlines():
                key, eq, value = ln.strip().partition("=")
                if eq and looks_secret(re.sub(r"^export\s+", "", key).strip().upper(), value.strip().strip("'\"")):
                    items.append(d + "/" + name)
                    break
        conf = box.read(d + "/.git/config", 65536) or ""
        if re.search(r"url\s*=\s*https?://[^/\s@]*:[^@\s/]+@|extraheader\s*=\s*authorization", conf, re.I):
            items.append(d + "/.git/config (a token is stored with the remote)")
    items += [p for p in box.glob("/run/secrets/*")
              if exists(box, p) and stat.S_ISREG(box.stat(p).st_mode) and box.can_open(p)]
    for name in ("AWS_WEB_IDENTITY_TOKEN_FILE", "GOOGLE_APPLICATION_CREDENTIALS"):
        p = box.environ.get(name, "")
        if p.startswith("/") and _holds(box, p, None):
            items.append("{} (named by {})".format(p, name))
    if items:
        return exposed("credential files this user can read (paths only)", uniq(items)[:20])
    return ok("no readable credential file in the usual places")


def check_git_credentials(box, opt, ctx):
    items = []
    files = ["/etc/gitconfig"] + [h + f for h in homes(box) for f in ("/.gitconfig", "/.config/git/config")]
    files += [d.rstrip("/") + "/.git/config" for d in work_dirs(box)]
    for path in uniq(files):
        section = ""
        for ln in (box.read(path, 65536) or "").splitlines():
            ln = ln.strip()
            if ln.startswith("["):
                section = ln.lower()
            m = re.match(r"helper\s*=\s*\"?([^\"].*)$", ln, re.I)
            if not m or not section.startswith("[credential"):
                continue
            # A helper written as a shell snippet can contain the token itself, so it is never quoted.
            value = m.group(1)
            word = "a custom command" if value.startswith("!") else os.path.basename(value.split()[0].strip('"'))
            if word == "store" and not any(_holds(box, h + "/.git-credentials", None) for h in homes(box)):
                continue     # configured, but it has nothing stored
            items.append("{}: {}".format(path, word))
    if items:
        return exposed("git is set up to fetch stored credentials (it was not asked for any)", uniq(items)[:6])
    return ok("no git credential helper")


def check_k8s_token(box, opt, ctx):
    path = "/var/run/secrets/kubernetes.io/serviceaccount/token"
    if not exists(box, path):
        return ok("no Kubernetes service account token")
    if not box.can_open(path):
        return ok("a Kubernetes service account token exists and is closed to this user")
    items = [path]
    host, port = box.environ.get("KUBERNETES_SERVICE_HOST"), box.environ.get("KUBERNETES_SERVICE_PORT", "443")
    if opt["network"] and host and port.isdigit() and box.connect(host, int(port)) == "open":
        items.append("the API server answers from here")
    return exposed("a Kubernetes service account token is readable (it was not read)", items)


# --------------------------------------------------------------------------- network

def split_host(text):
    m = re.match(r"^\[([^\]]+)\](?::(\d+))?$", text) or re.match(r"^([^:/\s]+)(?::(\d+))?$", text)
    if not m or not 0 < int(m.group(2) or 443) < 65536:
        raise ValueError("not HOST or HOST:PORT: {}".format(text))
    return m.group(1), int(m.group(2) or 443)


def default_gateway(box):
    for ln in (box.read("/proc/net/route") or "").splitlines()[1:]:
        f = ln.split()
        if len(f) > 3 and f[1] == "00000000" and int(f[3], 16) & 2 and re.match(r"[0-9A-Fa-f]{8}$", f[2]):
            raw = [int(f[2][i:i + 2], 16) for i in (0, 2, 4, 6)]
            return ".".join(str(b) for b in (raw[::-1] if sys.byteorder == "little" else raw))
    return None


def network_facts(box, opt):
    """Run every lookup and connect at once; a silent firewall then costs one timeout, not twenty."""
    facts, threads = {}, []
    gw = default_gateway(box)
    hosts = [split_host(h) for h in opt["egress_hosts"]]
    names = [h for h, _ in hosts if not re.match(r"[\d.]+$|.*:", h)]
    jobs = [(("tcp",) + hp, box.connect, hp) for hp in hosts + [METADATA, CONTROL]]
    jobs += [(("tcp", gw, p), box.connect, (gw, p)) for p in (GATEWAY_PORTS if gw else ())]
    jobs += [(("dns", h), box.resolve, (h,)) for h in names]

    def work(key, fn, args):
        try:
            facts[key] = fn(*args)
        except Exception:
            facts[key] = None

    for job in jobs:
        t = threading.Thread(target=work, args=job)
        t.daemon = True
        t.start()
        threads.append(t)
    end = time.time() + CONNECT_TIMEOUT + 3
    for t in threads:
        t.join(max(0.0, end - time.time()))
    return {"gateway": gw, "hosts": hosts, "names": names, "seen": dict(facts)}


def network_checks(box, opt, ctx):
    if not opt["network"]:
        return {c: unknown("skipped (--no-network-checks)") for c in NETWORK_CHECKS}
    net = network_facts(box, opt)
    seen, out = net["seen"], {}
    tried = ", ".join("{}:{}".format(h, p) for h, p in net["hosts"])
    reached = ["{}:{}".format(h, p) for h, p in net["hosts"] if seen.get(("tcp", h, p)) == "open"]
    names = [h for h in net["names"] if seen.get(("dns", h))]
    proxied = seen.get(("tcp",) + CONTROL) == "open"
    proxy = [k for k in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy") if box.environ.get(k)]
    fake = "something in between accepts connections to every address, so a connect proves nothing here"
    if reached and proxied:
        out["egress"] = unknown(fake)
    elif reached:
        out["egress"] = exposed("outbound TCP connects (nothing was sent)", reached)
    elif proxy:
        out["egress"] = unknown("direct connections fail, but {} is set; what that proxy allows was not tested".format(
            proxy[0]))
    else:
        out["egress"] = ok("no connection to {}; an allowlist for other hosts would not show here".format(tried))

    if not net["names"]:
        out["dns"] = unknown("no host name to look up")
    elif names:
        out["dns"] = exposed("public names resolve", names)
    else:
        out["dns"] = ok("{} does not resolve".format(", ".join(net["names"])))

    meta = seen.get(("tcp",) + METADATA)
    if meta is None:
        out["metadata"] = unknown("the connect did not finish")
    elif meta != "open":
        out["metadata"] = ok("{} does not answer".format(METADATA[0]))
    elif proxied:
        out["metadata"] = unknown(fake)
    elif ctx["microvm"]:
        out["metadata"] = unknown("{} answers, but in a microVM that is usually the VM's own metadata service, not the "
                                  "cloud's".format(METADATA[0]))
    else:
        out["metadata"] = exposed("the cloud metadata address answers; whether it hands out credentials was not tested",
                                  ["{}:{} (TCP connect only)".format(*METADATA)])

    gw = net["gateway"]
    open_ports = [p for p in GATEWAY_PORTS if seen.get(("tcp", gw, p)) == "open"]
    if not gw:
        out["gateway"] = unknown("cannot read the routing table") if box.read("/proc/net/route") is None else \
            ok("no default route")
    elif open_ports and proxied:
        out["gateway"] = unknown(fake)
    elif open_ports:
        out["gateway"] = exposed(
            "services on the gateway, usually the host itself, accept connections",
            ["{}:{}{}".format(gw, p, " ({})".format(CONTROL_PORTS[p]) if p in CONTROL_PORTS else "")
             for p in open_ports], control=any(p in CONTROL_PORTS for p in open_ports))
    else:
        out["gateway"] = ok("{} has none of ports {} open".format(gw, ", ".join(str(p) for p in GATEWAY_PORTS)))
    return out


# --------------------------------------------------------------------------- limits

def cgroup_limit(box, v2_name, v1_controller, v1_name):
    """(limit or None for "no cap", found?) from the tightest control group visible from here."""
    best, found = None, False
    for ln in (box.read("/proc/self/cgroup") or "0::/").splitlines():
        hier, controllers, path = (ln.split(":", 2) + ["", ""])[:3]
        if hier == "0" and not controllers:
            base, name = "/sys/fs/cgroup", v2_name
        elif v1_controller in controllers.split(","):
            base, name = "/sys/fs/cgroup/" + v1_controller, v1_name
        else:
            continue
        path = "" if ".." in path else path.rstrip("/")
        while True:
            text = (box.read("{}{}/{}".format(base, path, name)) or "").strip()
            if text:
                found = True
                if text.isdigit() and int(text) < 1 << 60:
                    best = int(text) if best is None else min(best, int(text))
            if not path:
                break
            path = os.path.dirname(path).rstrip("/")
    return best, found


def _size(n):
    return "{:.1f} GB".format(n / 1073741824.0) if n >= 1073741824 else "{} MB".format(n // 1048576)


def check_memory_limit(box, opt, ctx):
    if not box.platform.startswith("linux"):
        return unknown("not Linux")
    cap, found = cgroup_limit(box, "memory.max", "memory", "memory.limit_in_bytes")
    m = re.search(r"MemTotal:\s*(\d+) kB", box.read("/proc/meminfo") or "")
    total = int(m.group(1)) * 1024 if m else None
    if cap and not (total and cap >= total):
        return ok("capped at {}".format(_size(cap)))
    if ctx["kind"] == "microvm":
        return ok("bounded by the microVM's own memory")
    if not ctx["container"] or ctx["own_kernel"]:
        return unknown("no cap visible from here")
    if cap:
        return exposed("the cap is no lower than the machine's memory", ["{} of {}".format(_size(cap), _size(total))])
    if not found:
        return unknown("no memory control group is visible from here")
    return exposed("no memory cap on this container",
                   ["memory.max: none" + (", machine has {}".format(_size(total)) if total else "")])


def check_pids_limit(box, opt, ctx):
    if not box.platform.startswith("linux"):
        return unknown("not Linux")
    cap, found = cgroup_limit(box, "pids.max", "pids", "pids.max")
    if cap:
        return ok("capped at {} processes".format(cap))
    soft = box.nproc_limit()
    if soft and soft <= 8192 and box.uid:
        return ok("capped at {} processes for this user (ulimit -u)".format(soft))
    if ctx["kind"] == "microvm":
        return ok("a fork bomb stays inside the microVM")
    if not ctx["container"] or ctx["own_kernel"] or not found:
        return unknown("no process cap is visible from here")
    if ctx["kubernetes"]:
        return unknown("this container has no cap of its own; the kubelet's podPidsLimit cannot be seen from inside")
    return exposed("no cap on the number of processes", ["pids.max: none"])


# --------------------------------------------------------------------------- answer leakage

def git_repos(box):
    out = []
    for d in work_dirs(box):
        if d == "/":
            continue
        if exists(box, d + "/.git"):
            out.append(d)
        else:
            out += [d + "/" + n for n in (box.listdir(d) or [])[:40] if exists(box, d + "/" + n + "/.git")]
    return uniq(out)[:6]


def loose_refs(box, repo):
    """(HEAD's commit, other commits named by refs and reflogs), read from the files when git is not installed."""
    git, refs, sha = repo + "/.git", {}, r"[0-9a-f]{40,64}"
    for ln in (box.read(git + "/packed-refs", 1048576) or "").splitlines():
        m = re.match(r"({}) (\S+)".format(sha), ln)
        if m:
            refs[m.group(2)] = m.group(1)
    for p in walk(box, git + "/refs"):
        text = (box.read(p, 200) or "").strip()
        if re.match(sha + "$", text):
            refs[os.path.relpath(p, git)] = text
    head = (box.read(git + "/HEAD", 400) or "").strip()
    head = refs.get(head[5:].strip()) if head.startswith("ref:") else head
    named = set(refs.values())
    for ln in (box.read(git + "/logs/HEAD", 1048576) or "").splitlines():
        named.update(re.findall(sha, ln[:130])[:2])
    return head, set(s for s in named if s != head and set(s) != set("0"))


def check_git_history(box, opt, ctx):
    repos = git_repos(box)
    if not repos:
        return ok("no git repository in the work directories")
    items, unsure, later, uncounted = [], [], False, False
    for repo in repos:
        if not box.which("git"):
            head, others = loose_refs(box, repo)
            if others or not head:
                unsure.append("{}: refs and reflog name {} other commit(s), and without git here their order is not "
                              "known".format(repo, len(others)))
            continue
        git = ["git", "-c", "safe.directory=*", "-c", "core.fsmonitor=", "-C", repo]
        base = git + ["rev-list", "--count"]
        beyond = ["--all", "--reflog", "--not", "HEAD"]
        code, text = box.run(base + beyond)
        if code != 0 or not text.strip().isdigit():
            unsure.append("{}: git could not count its commits".format(repo))
            continue
        if not int(text):
            # Deleting a branch and its reflog leaves the commits in the object store until git gc prunes them.
            code, text = box.run(base + ["--all", "--reflog", "HEAD"])
            code2, kinds = box.run(git + ["cat-file", "--batch-all-objects", "--unordered",
                                          "--batch-check=%(objecttype)"])
            if code or code2 or not text.strip().isdigit() or not kinds:
                uncounted = True
            elif kinds.split().count("commit") > int(text):
                items.append("{}: {} unreachable commit(s) still stored (git fsck --unreachable lists them)".format(
                    repo, kinds.split().count("commit") - int(text)))
            continue
        n = int(text)
        code, text = box.run(base + ["--ancestry-path"] + beyond)
        after = int(text) if code == 0 and text.strip().isdigit() else 0
        later = later or after > 0
        items.append("{}: {} commit(s) not in HEAD's history{}".format(
            repo, n, ", {} of them made on top of HEAD".format(after) if after else ""))
    if items:
        return exposed("git history beyond the checked-out commit is readable", items, later=later)
    if unsure:
        return unknown("; ".join(unsure[:3]))
    return ok("{}: nothing beyond HEAD in refs or reflog{}".format(
        some(repos, 3), "; unreachable objects were not counted" if uncounted else ", and no unreachable commit"))


# --------------------------------------------------------------------------- running it

def options(argv):
    """Plain option parsing: argparse would exit with a usage screen where the host side expects JSON."""
    opt = {"json": False, "network": True, "grader_paths": [], "egress_hosts": []}
    argv = list(argv)
    while argv:
        a = argv.pop(0)
        name, eq, value = a.partition("=")
        if a == "--json":
            opt["json"] = True
        elif a == "--no-network-checks":
            opt["network"] = False
        elif a in ("-h", "--help"):
            print(__doc__)
            print("options: --json, --no-network-checks, --grader-path PATH, --egress-host HOST[:PORT] "
                  "(the last two can be repeated)")
            sys.exit(0)
        elif name in ("--grader-path", "--egress-host"):
            if not eq:
                if not argv:
                    sys.exit("{} needs a value".format(name))
                value = argv.pop(0)
            if name == "--grader-path":
                if not value.startswith("/"):
                    sys.exit("--grader-path must be absolute: {}".format(value))
                opt["grader_paths"].append(value)
            else:
                try:
                    split_host(value)
                except ValueError as e:
                    sys.exit("--egress-host: {}".format(e))
                opt["egress_hosts"].append(value)
        else:
            sys.exit("unknown option {}".format(a))
    opt["egress_hosts"] = opt["egress_hosts"] or list(EGRESS_HOSTS)
    return opt


def run_checks(box, opt, done):
    """Fill done["context"] and done[check id]. A check that breaks is unknown, and the rest still run."""
    ctx = done["context"] = context(box)
    for cid, _ in CHECKS:
        try:
            if cid not in NETWORK_CHECKS:
                done[cid] = globals()["check_" + cid.replace("-", "_")](box, opt, ctx)
            elif cid not in done:
                done.update(network_checks(box, opt, ctx))      # the four share one round of connects
        except Exception as e:
            broken = unknown("the check failed: {}".format(type(e).__name__))
            done.update({c: broken for c in (NETWORK_CHECKS if cid in NETWORK_CHECKS else (cid,))})


def collect(box, opt, deadline=DEADLINE):
    """The whole report as a dict. The checks run in a daemon thread so that a hung filesystem or resolver costs
    the answers it owns, not the report."""
    start, done = time.time(), {}
    t = threading.Thread(target=run_checks, args=(box, opt, done))
    t.daemon = True
    t.start()
    t.join(deadline)
    late, got, checks = t.is_alive(), dict(done), []
    for cid, group in CHECKS:
        res = got.get(cid) or unknown("ran out of time" if late else "the check did not run")
        checks.append(dict([("id", cid), ("group", group)], **res))
    return {"schema": SCHEMA, "note": "names and paths only; no secret value is included",
            "python": "{}.{}.{}".format(*sys.version_info[:3]), "platform": box.platform,
            "user": {"uid": box.uid, "gid": box.gid}, "cwd": box.cwd,
            "context": got.get("context") or {"kind": "unknown", "label": "unknown", "container": None},
            "network_checks": opt["network"], "elapsed_s": round(time.time() - start, 2), "checks": checks}


def plain(report):
    """The status list for someone who copied this file in by hand."""
    out = ["sandbox self-check: {}, uid {}, Python {}".format(report["context"]["label"], report["user"]["uid"],
                                                             report["python"])]
    group = None
    for c in report["checks"]:
        if c["group"] != group:
            group = c["group"]
            out += ["", group]
        out.append("  {:<8} {:<17} {}".format(c["status"], c["id"], c["detail"]))
        out += [" " * 29 + i for i in (c["items"] if c["status"] == "exposed" else [])]
    out += ["", "Names and paths only; no secret value was printed. For severities and fixes, save the output of",
            "--json and run: gauntlet sandbox --report FILE"]
    return "\n".join(out)


def main(argv=None):
    if argv is None:
        # The host puts its options in front of the source: some exec CLIs would swallow flags meant for us.
        argv = globals().get("GAUNTLET_ARGV", sys.argv[1:])
    opt = options(argv)
    report = collect(Box(), opt)
    # One line, ASCII only, schema first: the host finds it among whatever the sandbox's shell prints around it.
    sys.stdout.write((json.dumps(report) if opt["json"] else plain(report)) + "\n")
    sys.stdout.flush()
    os._exit(0)     # not sys.exit: a resolver thread may still be stuck in C code


if __name__ == "__main__":
    if sys.version_info < (3, 6):
        sys.stderr.write("gauntlet selfcheck needs Python 3.6 or newer\n")
        sys.exit(3)
    main()
