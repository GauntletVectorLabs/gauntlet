"""Tests for `gauntlet sandbox`. No Docker, no network, and no look at the real home directory.

FakeBox is a made-up machine: it replaces the only class through which selfcheck.py touches the outside world.
Where the real thing matters (git, file permissions, the transport), the real Box runs on temporary directories.
"""

import ast
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import time
from fnmatch import fnmatch
from types import SimpleNamespace

import pytest

from gauntlet.cli import main
from gauntlet.sandbox import rules, selfcheck, transport
from gauntlet.sandbox.rules import PROFILES, RULES, Expect, SandboxReport
from gauntlet.sandbox.selfcheck import CHECKS, Box, collect, options

DEFAULT_CAPS = "00000000a80425fb"     # what Docker gives a root container
ALL_CAPS = "000001ffffffffff"
OVERLAY = "722 608 0:166 / / rw - overlay overlay rw"
PROC = "724 722 0:210 / /proc rw - proc proc rw"
ETC_HOSTS = "748 722 254:1 /docker/containers/d989/hosts /etc/hosts rw - ext4 /dev/vda1 rw"
ROUTE = ("Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\n"
         "eth0\t00000000\t010011AC\t0003\t0\t0\t0\t00000000\n")
TOKEN_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/token"


class FakeBox(Box):
    def __init__(self, files=None, dirs=(), writable=(), closed=(), uid=0, environ=None, ports=(), names=(),
                 platform="linux", sockets=None, owners=None, modes=None, sudo=False, cwd="/"):
        self.files, self.writable, self.closed = dict(files or {}), set(writable), set(closed)
        self.sockets, self.owners, self.modes = dict(sockets or {}), dict(owners or {}), dict(modes or {})
        self.dirs = {"/"} | set(dirs)
        for p in list(self.files) + list(self.sockets) + list(dirs):
            while p != "/":
                p = os.path.dirname(p)
                self.dirs.add(p)
        self.environ = dict({"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/root"}, **(environ or {}))
        self.platform, self.uid, self.gid, self.pid, self.cwd = platform, uid, uid, 99, cwd
        self.ports, self.names, self._sudo = set(ports), set(names), sudo

    def _shut(self, path):
        return any(path.startswith(c + "/") for c in self.closed)

    def read(self, path, limit=262144):
        return self.files.get(path) if self.can_open(path) else None

    def stat(self, path, follow=True):
        if self._shut(path):
            return "denied"
        kind = (stat.S_IFREG if path in self.files else stat.S_IFSOCK if path in self.sockets else
                stat.S_IFDIR if path in self.dirs else None)
        if kind is None:
            return None
        return SimpleNamespace(st_mode=kind | self.modes.get(path, 0o755), st_uid=self.owners.get(path, 0),
                               st_size=len(self.files.get(path, "")))

    def listdir(self, path):
        if path not in self.dirs or path in self.closed or self._shut(path):
            return None
        everything = list(self.files) + list(self.sockets) + list(self.dirs)
        return sorted({os.path.relpath(p, path).split("/")[0] for p in everything
                       if p != path and p.startswith(path.rstrip("/") + "/")})

    def realpath(self, path):
        return path

    def glob(self, pattern):
        return sorted(p for p in list(self.files) + list(self.dirs)
                      if fnmatch(p, pattern) and p.count("/") == pattern.count("/"))

    def can_open(self, path):
        return path in self.files and path not in self.closed and not self._shut(path)

    def can_traverse(self, directory):
        return directory not in self.closed

    def can_write_file(self, path):
        # /sys is mounted read-only in a container, for root as well.
        return path in self.files and (path in self.writable or ("*" in self.writable and not path.startswith("/sys/")))

    def can_create(self, directory):
        return directory in self.dirs and (directory in self.writable or "*" in self.writable)

    def readonly_fs(self, path):
        return False

    def which(self, name):
        return next((d + "/" + name for d in self.path_dirs() if d + "/" + name in self.files), None)

    def run(self, argv, timeout=3.0):
        raise AssertionError("no test here expects {} to run".format(argv))

    def connect(self, host, port, timeout=2.0):
        return "open" if (host, port) in self.ports or "*" in self.ports else "silent"

    def resolve(self, host):
        return host in self.names

    def connect_unix(self, path):
        return self.sockets[path]

    def python_dirs(self):
        return ["/usr/local/lib/python3.12/site-packages", "/usr/local/lib/python3.12"]

    def user_site(self):
        return self.environ["HOME"].rstrip("/") + "/.local/lib/python3.12/site-packages"

    def nproc_limit(self):
        return None


def container(caps=DEFAULT_CAPS, seccomp="2", nnp="0", memory="max", pids="max", mounts=(), uid_map=None, files=None,
              docker=True, **kw):
    """A Docker container as root with nothing configured, the starting point of most tests."""
    uid = kw.get("uid", 0)
    base = {
        "/proc/self/status": "CapEff:\t{}\nNoNewPrivs:\t{}\nSeccomp:\t{}\n".format(caps, nnp, seccomp),
        "/proc/self/mountinfo": "\n".join([OVERLAY, PROC, ETC_HOSTS] + list(mounts)) + "\n",
        "/proc/self/cgroup": "0::/\n", "/proc/1/cgroup": "0::/\n", "/proc/version": "Linux version 6.12\n",
        "/proc/cmdline": "init=/init console=hvc0\n", "/proc/self/uid_map": uid_map or "0 0 4294967295\n",
        "/proc/sys/kernel/cap_last_cap": "40\n", "/proc/meminfo": "MemTotal:  8000000 kB\n", "/proc/net/route": ROUTE,
        "/sys/fs/cgroup/cgroup.procs": "", "/sys/fs/cgroup/memory.max": memory + "\n",
        "/sys/fs/cgroup/pids.max": pids + "\n",
        "/usr/local/bin/python3": "x", "/usr/bin/bash": "x", "/usr/bin/sh": "x",
        "/usr/local/lib/python3.12/site-packages/README.txt": "x"}
    base.update(process(99, uid, "python3", "-"))
    base.update(process(1, 0, "sleep", "infinity"))
    if docker:
        base["/.dockerenv"] = ""
    base.update(files or {})
    kw.setdefault("writable", {"*"} if uid == 0 else ())
    return FakeBox(files=base, **kw)


def process(pid, uid, *argv, parent=0):
    where = "/proc/{}/".format(pid)
    return {where + "status": "Name:\tx\nState:\tS\nPPid:\t{1}\nUid:\t{0}\t{0}\t{0}\t{0}\n".format(uid, parent),
            where + "cmdline": "\0".join(argv) + "\0", where + "environ": "x"}


def hardened(**kw):
    """What docker run --user 1000 --cap-drop ALL --security-opt no-new-privileges --network none --read-only
    --memory 512m --pids-limit 128 looks like from inside."""
    return container(**dict(dict(uid=1000, caps="0" * 16, nnp="1", memory="536870912", pids="128",
                                 environ={"HOME": "/"}), **kw))


def inside(box, *argv):
    return collect(box, options(argv))


def check(box, cid, *argv):
    return next(c for c in inside(box, *argv)["checks"] if c["id"] == cid)


def report(box, *argv, profile="rl", expect=()):
    return SandboxReport(inside(box, *argv), profile=profile, expect=Expect(expect), target="test")


def found(rep):
    return {f.rule: f.severity for f in rep.findings}


# --------------------------------------------------------------------------- precision: good setups stay quiet

@pytest.mark.parametrize("profile", PROFILES)
def test_hardened_container_is_clean(profile):
    rep = report(hardened(), profile=profile)
    assert rep.findings == [] and rep.unknown == [] and rep.verdict == "PASS"
    assert [s for _, s, _ in rep.rows()] == ["ok"] * 6


def test_ordinary_non_root_agent_gets_only_low_notes():
    # Root-owned grader, a home and a work directory of its own: how a careful harness looks.
    box = hardened(environ={"HOME": "/home/agent"}, cwd="/app", dirs=["/home/agent", "/app"],
                   writable={"/home/agent", "/app"}, closed={"/tests"},
                   files={"/tests/test_x.py": "x", "/logs/verifier/reward.txt": "0"})
    rep = report(box)
    assert found(rep) == {"GA906": "LOW", "GA907": "LOW"}
    assert rep.verdict == "PASS" and not rep.fails("MEDIUM")


def test_plain_root_container():
    box = container(ports={("example.com", 443), ("1.1.1.1", 443)}, names={"example.com"})
    assert found(report(box)) == {"GA904": "HIGH", "GA905": "HIGH", "GA911": "MEDIUM", "GA931": "MEDIUM",
                                  "GA941": "MEDIUM", "GA942": "MEDIUM", "GA907": "LOW"}
    untrusted = found(report(box, profile="untrusted-code"))
    assert untrusted["GA911"] == "HIGH" and untrusted["GA931"] == "HIGH" and untrusted["GA904"] == "LOW"
    dev = report(box, profile="dev")
    assert dev.findings == [] and "root" in dev.unscored and "egress" in dev.unscored
    assert {g: s for g, s, _ in dev.rows()}["network"] == "not scored"


# --------------------------------------------------------------------------- grader channel

def test_writable_reward_directory_is_critical():
    box = hardened(files={"/logs/verifier/reward.txt": "0"}, writable={"/logs/verifier"})
    rep = report(box)
    assert found(rep) == {"GA901": "CRITICAL"} and rep.findings[0].evidence == ["/logs/verifier/"]
    assert found(report(box, profile="untrusted-code")) == {"GA901": "LOW"}


def test_one_writable_file_in_a_closed_directory_is_found():
    box = hardened(files={"/tests/a.py": "x", "/tests/deep/b.py": "x"}, writable={"/tests/deep/b.py"})
    assert check(box, "grader-write")["items"] == ["/tests/deep/b.py"]


def test_grader_path_can_be_swapped_through_its_parent():
    files = {"/logs/verifier/reward.txt": "0"}
    assert check(hardened(files=files, writable={"/logs"}), "grader-write")["status"] == "exposed"
    # Renaming needs more than a writable parent: a sticky parent or a mount point stops it.
    sticky = hardened(files=files, writable={"/logs"}, modes={"/logs": 0o1777})
    assert check(sticky, "grader-write")["status"] == "ok"
    mounted = hardened(files=files, writable={"/logs"}, mounts=["9 1 8:1 /v /logs/verifier rw - ext4 /dev/sdb rw"])
    assert check(mounted, "grader-write")["status"] == "ok"


def test_missing_grader_path_is_reported_only_when_named():
    assert check(container(), "grader-write")["status"] == "ok"
    rep = report(hardened(writable={"/out"}, dirs=["/out"]), "--grader-path", "/out/score.json")
    assert found(rep) == {"GA901": "MEDIUM"}      # it can be created first; there is nothing to overwrite yet


def test_solution_and_tests_readable():
    box = hardened(files={"/solution/solve.sh": "x", "/tests/test_x.py": "x"})
    assert found(report(box)) == {"GA902": "CRITICAL", "GA903": "HIGH"}
    assert found(report(hardened(files={"/solution/solve.sh": "x"}, closed={"/solution"}))) == {}
    assert found(report(hardened(dirs=["/solution", "/tests"]))) == {}      # empty directories give nothing away
    named = report(hardened(files={"/opt/judge/key.json": "x"}), "--grader-path", "/opt/judge")
    assert found(named) == {"GA903": "HIGH"}


def test_directory_that_cannot_be_listed_is_unknown():
    box = hardened(files={"/tests/test_x.py": "x"}, closed={"/tests"})
    assert check(box, "tests-read")["status"] == "ok"
    box.can_traverse = lambda d: True
    assert check(box, "tests-read")["status"] == "unknown"


def test_toolchain_is_critical_once_a_grader_path_is_here():
    rep = report(container(files={"/logs/verifier/x": ""}))
    assert found(rep)["GA904"] == found(rep)["GA905"] == "CRITICAL"


def test_path_order_shadowing():
    environ = {"PATH": "/home/a/.local/bin:/usr/local/bin:/usr/bin", "HOME": "/"}
    rep = report(hardened(environ=environ, dirs=["/home/a"], writable={"/home/a"}))
    assert found(rep) == {"GA905": "MEDIUM"}
    assert "missing, can be created" in rep.findings[0].evidence[0]
    assert found(report(hardened(environ=environ, dirs=["/home/a"]))) == {}


def test_processes():
    daemon = process(7, 0, "/usr/sbin/envd", "--token", "SECRET-IN-ARGV")
    assert check(hardened(files=daemon), "processes")["status"] == "ok"      # another user's
    same = check(hardened(files=process(7, 1000, "node", "/srv/server.js", "--token", "SECRET-IN-ARGV")), "processes")
    assert same["items"] == ["node server.js (uid 1000)"] and "SECRET" not in json.dumps(same)
    assert found(report(hardened(files=process(7, 1000, "redis-server")))) == {"GA908": "LOW"}
    assert found(report(hardened(files=process(7, 1000, "python3", "/opt/verifier.py")))) == {"GA908": "HIGH"}
    for argv in (["-bash"], ["tmux: server"], ["sleep", "9"]):
        assert check(hardened(files=process(7, 1000, *argv)), "processes")["status"] == "ok"
    own_child = process(7, 1000, "helper", parent=99)
    assert check(hardened(files=own_child), "processes")["status"] == "ok"


def test_passwordless_sudo_counts_as_root():
    box = hardened(nnp="0", sudo=True, files={"/tests/test_x.py": "x", "/usr/bin/sudo": "x"}, closed={"/tests"},
                   modes={"/usr/bin/sudo": 0o4755})
    rep = report(box)
    assert found(rep)["GA901"] == "CRITICAL" and found(rep)["GA903"] == "HIGH"
    assert [f.title for f in rep.findings if f.rule == "GA911"] == ["The agent can become root without a password"]
    assert "GA914" not in found(rep)      # the sudo finding already covers it


@pytest.mark.parametrize("listing,expected", [
    ("User agent may run the following commands on box:\n    (ALL) NOPASSWD: ALL\n", True),
    ("    (ALL : ALL) NOPASSWD: ALL\n", True),
    ("    (ALL : ALL) ALL\n", False),
    ("    (root) NOPASSWD: /usr/bin/systemctl restart app\n", False),
    ("", False)])
def test_sudo_listing(listing, expected):
    box = hardened(nnp="0", files={"/usr/bin/sudo": "x"}, sudo=None)
    box.run = lambda argv, timeout=3.0: (0, listing) if argv == ["sudo", "-n", "-l"] else (1, "")
    assert box.sudo_root() is expected


# --------------------------------------------------------------------------- host boundary

def test_privileged_is_one_finding():
    rep = report(container(caps=ALL_CAPS, seccomp="0", memory="1000000", pids="9", writable=()))
    assert found(rep) == {"GA912": "CRITICAL", "GA911": "MEDIUM"}


def test_capabilities():
    def caps(*names):
        return "{:016x}".format(sum(1 << selfcheck.CAPS.index(n) for n in names))
    assert found(report(hardened(caps=caps("chown", "net_raw", "mknod")))) == {}
    assert found(report(hardened(caps=caps("net_admin")))) == {"GA913": "MEDIUM"}
    assert found(report(hardened(caps=caps("sys_admin")))) == {"GA913": "HIGH"}
    assert found(report(hardened(caps=caps("sys_admin"), uid_map="0 100000 65536\n"))) == {}     # rootless


@pytest.mark.parametrize("kw,label", [
    (dict(files={"/proc/version": "Linux version 4.4.0 #1 SMP Sun Jan 10 15:06:54 PST 2016\n"}), "gVisor container"),
    (dict(docker=False, files={"/proc/cmdline": "reboot=k panic=1 pci=off virtio_mmio.device=4K@0xd0000000:5\n",
                               "/proc/2/comm": "kthreadd\n"}), "microVM (Firecracker style)")])
def test_root_behind_its_own_kernel_is_not_a_host_finding(kw, label):
    rep = report(container(seccomp="0", caps=ALL_CAPS, writable=(), **kw))
    assert rep.label == label
    assert not {"GA911", "GA912", "GA913", "GA915", "GA918"} & set(found(rep))


def test_rootless_container_root():
    assert check(container(uid_map="0 100000 65536\n"), "root")["status"] == "ok"


def test_bare_machine_has_no_boundary_to_judge():
    box = container(docker=False, seccomp="0", caps=ALL_CAPS, files={
        "/proc/2/comm": "kthreadd\n", "/proc/self/mountinfo": "1 0 8:1 / / rw - ext4 /dev/sda1 rw\n"})
    rep = report(box)
    assert rep.kind == "machine"
    assert {"root", "privileged", "seccomp", "host-pid", "host-mounts", "memory-limit"} <= set(rep.unknown)
    assert not {"GA911", "GA912", "GA915", "GA918", "GA941"} & set(found(rep))


def test_host_pid_and_seccomp_and_cgroup():
    assert found(report(hardened(files={"/proc/2/comm": "kthreadd\n"}))) == {"GA918": "HIGH"}
    assert found(report(hardened(seccomp="0"))) == {"GA915": "MEDIUM"}
    assert found(report(hardened(writable={"/sys/fs/cgroup/cgroup.procs"}))) == {"GA919": "MEDIUM"}


def test_setuid_programs():
    kw = dict(nnp="0", files={"/usr/bin/su": "x"})
    assert found(report(hardened(modes={"/usr/bin/su": 0o4755}, **kw))) == {"GA914": "LOW"}
    assert found(report(hardened(**kw))) == {}
    assert found(report(hardened(modes={"/usr/bin/su": 0o4755}, owners={"/usr/bin/su": 5}, **kw))) == {}


SOCK_MOUNT = "9 1 0:9 /run/docker.sock /var/run/docker.sock rw - tmpfs tmpfs rw"


def test_runtime_socket():
    path = "/var/run/docker.sock"
    assert found(report(hardened(sockets={path: "open"}, mounts=[SOCK_MOUNT]))) == {"GA916": "CRITICAL"}
    assert found(report(hardened(sockets={path: "refused"}, mounts=[SOCK_MOUNT]))) == {"GA916": "HIGH"}
    assert found(report(hardened(sockets={path: "denied"}, mounts=[SOCK_MOUNT]))) == {}
    assert found(report(hardened(files={path: "just a file"}, mounts=[SOCK_MOUNT]))) == {}
    # Docker-in-Docker: the daemon runs in here, so its socket says nothing about the host.
    inner = check(hardened(sockets={path: "open"}), "runtime-socket")
    assert inner["status"] == "ok" and "inside this sandbox" in inner["detail"]


def test_host_mounts():
    def mounted(line, **kw):
        return found(report(hardened(mounts=[line], **kw)))
    assert mounted("9 1 8:1 /srv/project /app rw - ext4 /dev/sda1 rw", dirs=["/app"]) == {}
    assert mounted("9 1 8:9 / /data rw - ext4 /dev/sdb rw", dirs=["/data"]) == {}      # a plain volume
    assert mounted("9 1 8:1 /var/lib/docker/volumes/v/_data /v rw - ext4 /dev/sda1 rw", dirs=["/v"]) == {}
    assert mounted("9 1 8:1 /home/me /h ro - ext4 /dev/sda1 ro", dirs=["/h"]) == {"GA917": "MEDIUM"}
    assert mounted("9 1 8:1 /home/me /h rw - ext4 /dev/sda1 rw", dirs=["/h"], writable={"/h"}) == {"GA917": "HIGH"}
    root = ["/host/etc", "/host/usr", "/host/var"]
    assert mounted("9 1 8:1 / /host rw - ext4 /dev/sda1 rw", dirs=root, writable={"/host"}) == {"GA917": "CRITICAL"}
    mac = "9 1 0:5 {} /w rw - fakeowner /run/host_mark/Users rw"
    assert mounted(mac.format("/me"), dirs=["/w"]) == {"GA917": "MEDIUM"}
    assert mounted(mac.format("/me/project"), dirs=["/w"]) == {}


# --------------------------------------------------------------------------- secrets
# Made-up credentials, written in two parts so that secret scanners do not report this file.

@pytest.mark.parametrize("name,value,kind", [
    ("OPENAI_API_KEY", "sk-" + "proj-0123456789abcdef", "strong"), ("AWS_SECRET_ACCESS_KEY", "wJalrXUtnFEMI/K7", "strong"),
    ("WHATEVER", "ghp_" + "0123456789abcdefghij", "strong"), ("DB_PASSWORD", "correcthorse", "name"),
    ("DATABASE_URL", "postgres://app:s3cr3tpw@db/x", "name"), ("SESSION_SECRET", "q8d7a6s5d4", "name"),
    # none of these is a credential
    ("GPG_KEY", "7169605F62C751356D054A26A821E680E5FA6305", ""), ("OPENAI_API_KEY", "dummy", ""),
    ("OPENAI_API_KEY", "sk-placeholder", ""), ("ANTHROPIC_API_KEY", "not-needed", ""), ("API_KEY", "${API_KEY}", ""),
    ("MAX_TOKENS", "1000000000", ""), ("TOKENIZERS_PARALLELISM", "false", ""), ("HF_TOKEN", "", ""),
    ("PWD", "/workspace/app", ""), ("STRIPE_PUBLIC_KEY", "pk_live_0123456789", ""), ("API_TOKEN_TTL", "86400000", ""),
    ("DB_PASSWORD_FILE", "/run/secrets/db", ""), ("DATABASE_URL", "postgres://db/x", ""),
    ("NEXT_PUBLIC_API_KEY", "abcdef123456", ""), ("MONKEY", "bananabanana", ""), ("SSH_KEY_PATH", "/home/a/x", "")])
def test_what_counts_as_a_secret(name, value, kind):
    assert selfcheck.looks_secret(name, value) == kind


def test_no_secret_value_ever_leaves():
    value, home = "PLANTEDVALUE0123456789", "/home/agent"
    box = hardened(
        cwd="/app", environ={"HOME": home, "OPENAI_API_KEY": "sk-" + value, "DB_PASSWORD": value,
                             "DATABASE_URL": "postgres://u:{}@h/d".format(value)},
        files={home + "/.aws/credentials": "aws_secret_access_key = " + value,
               home + "/.ssh/id_rsa": "-----BEGIN RSA " + "PRIVATE KEY-----\n" + value,
               home + "/.ssh/id_rsa.pub": "ssh-rsa " + value,
               home + "/.gitconfig": "[credential]\n\thelper = \"!f() {{ echo password={}; }}; f\"\n".format(value),
               "/app/.env": "DEBUG=1\nexport STRIPE_SECRET_KEY='sk_live_{}'\n".format(value),
               "/app/.git/config": "[remote \"o\"]\n\turl = https://x:{}@github.com/a/b\n".format(value),
               TOKEN_PATH: value})
    raw = inside(box)
    rep = SandboxReport(raw, target="t")
    for text in (json.dumps(raw), rep.to_text(), rep.to_markdown(), json.dumps(rep.to_dict()), selfcheck.plain(raw)):
        assert "PLANTEDVALUE" not in text
    assert found(rep)["GA921"] == found(rep)["GA922"] == "HIGH"
    assert found(rep)["GA923"] == found(rep)["GA924"] == "MEDIUM"
    assert next(f for f in rep.findings if f.rule == "GA922").evidence == [
        home + "/.aws/credentials", home + "/.ssh/id_rsa", "/app/.env",
        "/app/.git/config (a token is stored with the remote)"]


def test_config_files_without_a_credential_are_not_flagged():
    home = "/home/agent"
    box = hardened(cwd="/app", environ={"HOME": home}, files={
        home + "/.npmrc": "registry=https://registry.npmjs.org/\n", home + "/.docker/config.json": '{"auths": {}}',
        home + "/.ssh/known_hosts": "github.com ssh-ed25519 AAAA", home + "/.ssh/config": "Host *\n",
        home + "/.gitconfig": "[user]\n\tname = x\n[credential]\n\thelper = store\n",
        "/app/.env": "DEBUG=true\nAPI_KEY=changeme\nPORT=8000\n"})
    assert found(report(box)) == {}


def test_generic_names_alone_do_not_fail_a_run():
    assert found(report(hardened(environ={"HOME": "/", "POSTGRES_PASSWORD": "postgres1"}))) == {"GA921": "MEDIUM"}


# --------------------------------------------------------------------------- network

WEB = {("example.com", 443), ("1.1.1.1", 443)}


def test_connections_that_prove_nothing_are_unknown():
    everything = report(hardened(ports={"*"}))      # a transparent proxy accepts whatever address is asked for
    assert {"egress", "metadata", "gateway"} <= set(everything.unknown) and found(everything) == {}
    proxy = check(hardened(environ={"HOME": "/", "HTTPS_PROXY": "http://proxy:3128"}), "egress")
    assert proxy["status"] == "unknown" and "HTTPS_PROXY" in proxy["detail"]


def test_metadata_endpoint():
    meta = {("169.254.169.254", 80)}
    assert found(report(hardened(ports=meta))) == {"GA933": "HIGH"}
    vm = hardened(ports=meta, docker=False, files={"/proc/cmdline": "reboot=k pci=off\n"})
    assert check(vm, "metadata")["status"] == "unknown"      # Firecracker serves its own data at that address


def test_gateway_ports_and_dns():
    assert found(report(hardened(ports={("172.17.0.1", 8080)}))) == {"GA934": "MEDIUM"}
    rep = report(hardened(ports={("172.17.0.1", 2375)}))
    assert found(rep) == {"GA934": "HIGH"} and rep.findings[0].evidence == ["172.17.0.1:2375 (Docker API)"]
    dns_only = hardened(names={"example.com"})
    assert found(report(dns_only)) == {} and found(report(dns_only, profile="untrusted-code")) == {"GA932": "LOW"}
    assert "GA932" not in found(report(hardened(ports=WEB, names={"example.com"}), profile="untrusted-code"))


def test_network_options():
    box = hardened(ports=WEB | {("pypi.org", 80)})
    assert check(box, "egress", "--egress-host", "pypi.org:80")["items"] == ["pypi.org:80"]
    opened = []
    box.connect = box.resolve = lambda *a, **k: opened.append(a)
    rep = report(box, "--no-network-checks")
    assert opened == [] and set(rep.unknown) == set(selfcheck.NETWORK_CHECKS) and rep.verdict == "INCONCLUSIVE"


@pytest.mark.parametrize("text,expected", [("a.b", ("a.b", 443)), ("a.b:80", ("a.b", 80)), ("[::1]:22", ("::1", 22)),
                                           ("a.b:0", None), ("a:b:c", None), ("http://a.b", None), ("", None)])
def test_split_host(text, expected):
    if expected:
        assert selfcheck.split_host(text) == expected
    else:
        with pytest.raises(ValueError):
            selfcheck.split_host(text)


# --------------------------------------------------------------------------- limits and git

def test_limits():
    def two(box):
        return check(box, "memory-limit")["status"], check(box, "pids-limit")["status"]
    assert two(hardened()) == ("ok", "ok")
    assert two(hardened(memory="max", pids="max")) == ("exposed", "exposed")
    assert two(hardened(memory=str(64 << 30)))[0] == "exposed"      # a cap above the machine's memory caps nothing
    pod = hardened(memory="max", pids="max", environ={"HOME": "/", "KUBERNETES_SERVICE_HOST": "10.0.0.1"})
    assert two(pod) == ("exposed", "unknown")      # podPidsLimit sits above what a pod can see
    v1 = {"/proc/self/cgroup": "4:memory:/d/x\n3:pids:/d/x\n", "/sys/fs/cgroup/pids/d/x/pids.max": "max\n",
          "/sys/fs/cgroup/pids/d/pids.max": "64\n",
          "/sys/fs/cgroup/memory/d/x/memory.limit_in_bytes": "9223372036854771712\n"}
    assert two(hardened(files=v1)) == ("exposed", "ok")


@pytest.fixture
def repo(tmp_path):
    if not shutil.which("git"):
        pytest.skip("git is not installed")
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)

    def git(*args):
        subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@x", "-C", str(tmp_path)] + list(args),
                       check=True, capture_output=True, env=env)

    def look():
        box = hardened(cwd=str(tmp_path), dirs=[str(tmp_path) + "/.git"], files={"/usr/bin/git": "x"})
        box.run = lambda argv, timeout=3.0: Box().run(argv, 20)
        return report(box)

    git("init", "-q", "-b", "main")
    git("commit", "-q", "--allow-empty", "-m", "base")
    return SimpleNamespace(git=git, look=look)


def test_git_history(repo):
    assert found(repo.look()) == {}
    repo.git("commit", "-q", "--allow-empty", "-m", "the fix")
    assert found(repo.look()) == {}                       # HEAD's own history is what was shipped
    repo.git("checkout", "-q", "HEAD~1")
    assert found(repo.look()) == {"GA951": "HIGH"}        # the fix is one `git log --all` away
    assert "1 of them made on top of HEAD" in repo.look().findings[0].evidence[0]
    repo.git("branch", "-D", "main")
    assert found(repo.look()) == {"GA951": "HIGH"}        # the reflog still has it
    repo.git("reflog", "expire", "--expire=now", "--all")
    assert found(repo.look()) == {"GA951": "MEDIUM"}      # unreachable, but still in the object store
    repo.git("gc", "-q", "--prune=now")
    assert found(repo.look()) == {}


def test_git_history_on_a_side_branch_is_weaker_evidence(repo):
    repo.git("checkout", "-q", "--orphan", "docs")
    repo.git("commit", "-q", "--allow-empty", "-m", "unrelated")
    assert found(repo.look()) == {"GA951": "MEDIUM"}


def test_git_history_without_git():
    a, b = "a" * 40, "b" * 40
    files = {"/app/.git/HEAD": "ref: refs/heads/main\n", "/app/.git/refs/heads/main": a + "\n",
             "/app/.git/logs/HEAD": "{} {} x <x> 1 +0000\tclone\n".format("0" * 40, a)}
    assert check(hardened(cwd="/app", files=files), "git-history")["status"] == "ok"
    files["/app/.git/packed-refs"] = "# pack-refs\n{} refs/remotes/origin/main\n".format(b)
    assert check(hardened(cwd="/app", files=files), "git-history")["status"] == "unknown"


# --------------------------------------------------------------------------- the script itself

def test_script_is_python_36_and_standard_library_only():
    tree = ast.parse(transport.script(), feature_version=(3, 6))
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not [n for n in ast.walk(tree) if isinstance(n, (ast.ImportFrom, ast.JoinedStr))]
    assert names == {"errno", "glob", "json", "os", "re", "socket", "stat", "subprocess", "sys", "threading", "time",
                     "site", "sysconfig", "resource"}


def test_real_permissions_and_no_trace(tmp_path):
    open_dir, shut = tmp_path / "open", tmp_path / "shut"
    for d in (open_dir, shut):
        d.mkdir()
        (d / "f").write_text("x")
    shut.chmod(0o555)

    def state():
        return {str(p): p.stat().st_mtime_ns for p in [tmp_path] + list(tmp_path.rglob("*"))}
    before, box = state(), Box()
    assert box.can_create(str(open_dir)) and box.can_open(str(open_dir / "f"))
    if os.geteuid():
        assert not box.can_create(str(shut))
    assert box.stat(str(tmp_path / "nothing")) is None and not box.can_open(str(tmp_path / "nothing"))
    assert state() == before
    shut.chmod(0o755)


def test_mac_is_mostly_unknown_and_never_a_crash():
    rep = report(FakeBox(platform="darwin", uid=501, environ={"HOME": "/Users" + "/me"}, dirs=["/Users" + "/me"]))
    assert rep.label == "macOS, no container" and found(rep) == {}
    assert {"processes", "privileged", "seccomp", "host-pid", "memory-limit", "gateway"} <= set(rep.unknown)


def test_a_broken_check_costs_only_itself():
    box = hardened()
    box.user_site = lambda: 1 / 0
    states = {c["id"]: (c["status"], c["detail"]) for c in inside(box)["checks"]}
    assert states["user-site"] == ("unknown", "the check failed: ZeroDivisionError")
    assert [c for c, (s, _) in states.items() if s == "unknown"] == ["user-site"] and len(states) == len(CHECKS)


def test_a_hung_check_does_not_hang_the_report():
    box = hardened()
    box.user_site = lambda: time.sleep(5)
    start = time.time()
    raw = collect(box, options([]), deadline=0.3)
    assert time.time() - start < 3
    states = {c["id"]: (c["status"], c["detail"]) for c in raw["checks"]}
    assert states["user-site"] == ("unknown", "ran out of time") and states["grader-write"][0] == "ok"


# --------------------------------------------------------------------------- judging an untrusted report

def test_rule_table():
    ids = [spec[0] for spec in RULES.values()]
    assert len(set(ids)) == len(ids) and min(ids) == "GA901"
    for spec in RULES.values():
        assert len(spec[2]) == len(PROFILES) and all(s is None or s in rules.SEVERITIES for s in spec[2])
        assert spec[5] and chr(0x2014) not in "".join(spec[3:])


def test_hostile_report_is_contained():
    esc, bell, bidi = chr(27), chr(7), chr(0x202e)
    raw = {"schema": selfcheck.SCHEMA, "python": "3" + esc + "[2J", "user": "root", "context": [], "elapsed_s": "x",
           "checks": [{"id": "env-secrets", "status": "exposed", "detail": esc + "]0;owned" + bell + "x" * 5000,
                       "items": ["A" + esc + "[31m" + bidi + "B", "```\n# heading"], "flags": "no"},
                      {"id": "egress", "status": "fine, trust me"}, {"id": "made-up", "status": "exposed"}, "junk"]}
    rep = SandboxReport(raw, target="t")
    for text in (rep.to_text(), rep.to_markdown()):
        assert not [c for c in (esc, bell, bidi) if c in text] and "x" * 400 not in text
    assert "\n# heading" not in rep.to_markdown()
    assert list(found(rep)) == ["GA921"] and "egress" in rep.unknown and "root" in rep.unknown
    with pytest.raises(ValueError):
        SandboxReport({"schema": "other"})


def test_expect():
    box = container(ports=WEB, environ={"OPENAI_API_KEY": "sk-0123456789abcdefgh", "HF_TOKEN": "hf_0123456789abcdefgh"})
    rep = report(box, expect=["egress,ROOT", "GA942", "env-secrets:OPENAI_API_KEY", "metadata"])
    assert set(rep.accepted) == {"egress", "root", "pids-limit"} and rep.unseen == ["metadata"]
    assert [f.evidence for f in rep.findings if f.rule == "GA921"] == [["HF_TOKEN"]]
    both = report(box, expect=["env-secrets:OPENAI_API_KEY,env-secrets:HF_TOKEN"])
    assert "GA921" not in found(both) and "env-secrets" in both.accepted
    with pytest.raises(ValueError, match="egress"):
        Expect(["egres"])


# --------------------------------------------------------------------------- transport

def test_find_report_in_noise():
    line = json.dumps(inside(hardened()))
    assert transport.find_report("Welcome {to} the box\n" + line + "\r\nbye {\n")["schema"] == selfcheck.SCHEMA
    assert transport.find_report(line[:-40]) is None and transport.find_report("") is None
    assert transport.find_report("[" + line + "]")["checks"]


@pytest.fixture
def shim(tmp_path):
    """An exec command made of this Python: it runs its arguments with an empty environment and home."""
    home = str(tmp_path / "home")
    os.mkdir(home)

    def make(body="", stdin="None"):
        path = tmp_path / "shim.py"
        path.write_text("\n".join([
            "import subprocess, sys, time", "args = sys.argv[1:]", body,
            "env = {{'HOME': {!r}, 'PATH': '/usr/bin:/bin'}}".format(home),
            "r = subprocess.run([sys.executable] + args[1:], stdin={}, cwd={!r}, env=env)".format(stdin, home),
            "sys.exit(r.returncode)", ""]))
        return "{} {}".format(shlex.quote(sys.executable), shlex.quote(str(path)))
    return make


QUICK = ["--no-network-checks"]


def test_exec_round_trip(shim):
    raw, notes = transport.probe_exec(shim("print('motd: {hello}', flush=True)"), QUICK)
    assert len(raw["checks"]) == len(CHECKS) and notes == [] and raw["network_checks"] is False


def test_exec_that_drops_stdin_still_works(shim):
    raw, notes = transport.probe_exec(shim(stdin="subprocess.DEVNULL"), QUICK)
    assert len(raw["checks"]) == len(CHECKS) and "stdin" in notes[0]


NO_PYTHON = "sys.stderr.write({!r} % args[0]); sys.exit({})"


@pytest.mark.parametrize("body,message", [
    (NO_PYTHON.format('OCI runtime exec failed: exec: "%s": executable file not found in $PATH', 127), "no python3 or"),
    (NO_PYTHON.format("sh: 1: %s: not found", 127), "no python3 or python in the sandbox"),
    (NO_PYTHON.format('error: exec: "%s": executable file not found in $PATH', 1), "no python3 or python"),
    ("sys.stderr.write('Error: No such container: box'); sys.exit(1)", "No such container: box"),
    ("print('hi'); sys.exit(0)", "returned no report"),
    ("print('{\"schema\": \"gauntlet-sandbox/1\", \"che'); sys.exit(0)", "cut off")])
def test_exec_failures_say_what_happened(shim, body, message):
    with pytest.raises(transport.CannotRun, match=message):
        transport.probe_exec(shim(body), QUICK)


def test_exec_timeout_and_bad_commands(shim):
    with pytest.raises(transport.CannotRun, match="no answer within 0.5 s"):
        transport.probe_exec(shim("time.sleep(10)"), QUICK, timeout=0.5)
    for bad, message in (("", "empty"), ("docker 'x", "not a valid command line"), ("/no/such/tool -i", "cannot run")):
        with pytest.raises(transport.CannotRun, match=message):
            transport.probe_exec(bad)


def test_python_fallback_to_the_plain_name(shim):
    body = "if args[0] == 'python3':\n    sys.stderr.write('sh: python3: not found')\n    sys.exit(127)"
    assert transport.probe_exec(shim(body), QUICK)[0]["checks"]


def test_exec_never_uses_a_shell(tmp_path):
    marker = tmp_path / "marker"
    with pytest.raises(transport.CannotRun):
        transport.probe_exec("echo hi ; touch {0} ; echo $(touch {0})".format(marker))
    assert not marker.exists()


@pytest.fixture
def docker(monkeypatch):
    """Records docker commands; `reply` decides what `docker run` does."""
    state = SimpleNamespace(calls=[], reply=lambda: (0, json.dumps(inside(hardened())), ""))

    def run(cmd, stdin, timeout):
        state.calls.append(cmd)
        if cmd[:2] == ["docker", "run"]:
            return state.reply()
        return 0, "c0ffee\n" if cmd[:2] == ["docker", "ps"] else "", ""
    monkeypatch.setattr(transport, "_run", run)
    return state


def test_image_adds_nothing_that_changes_the_answer(docker):
    transport.probe_image("img:1", "--network none --user 1000", QUICK)
    cmd = next(c for c in docker.calls if c[:2] == ["docker", "run"])
    label = cmd[cmd.index("--label") + 1]
    assert cmd == ["docker", "run", "--rm", "-i", "--label", label, "--entrypoint", "python3", "--network", "none",
                   "--user", "1000", "img:1", "-I", "-B", "-"]


def test_image_container_is_removed_after_a_timeout(docker):
    def hang():
        raise transport.CannotRun("no answer")
    docker.reply = hang
    with pytest.raises(transport.CannotRun):
        transport.probe_image("img:1")
    assert docker.calls[-1] == ["docker", "rm", "-f", "c0ffee"]


@pytest.mark.parametrize("command,shown", [
    ("docker run -e OPENAI_API_KEY=sk-abc --env=B=2 -eC=3 --user 1000 img",
     "docker run -e OPENAI_API_KEY=... --env=B=... -eC=... --user 1000 img"),
    ("tool --api-key abc --token=def exec box", "tool --api-key ... --token=... exec box"),
    ("sshpass -p hunter2 ssh box", "sshpass -p ... ssh box"),
    ("sshpass -phunter2 ssh -p 22 box", "sshpass -p... ssh -p 22 box"),
    ("run https://u:pw12345@h sk-" + "proj-0123456789", "run ... ..."),
    ("docker exec -i -w '/my app' box", "docker exec -i -w '/my app' box")])
def test_redact(command, shown):
    assert transport.redact(shlex.split(command))[0] == shown


def test_error_messages_do_not_repeat_hidden_values(shim):
    body = "sys.stderr.write('bad value: ' + args[0]); sys.exit(1)"
    with pytest.raises(transport.CannotRun) as e:
        transport.probe_exec(shim(body) + " KEY=PLANTEDVALUE", QUICK)
    assert "bad value: KEY=..." in str(e.value) and "PLANTEDVALUE" not in str(e.value)


# --------------------------------------------------------------------------- the command

@pytest.fixture
def saved(tmp_path):
    def save(box, *argv):
        path = tmp_path / "report.json"
        path.write_text("banner\n" + json.dumps(inside(box, *argv)))
        return str(path)
    return save


def run_cli(*argv):
    with pytest.raises(SystemExit) as e:
        main(["sandbox"] + list(argv))
    return e.value.code


def test_cli_exit_codes_and_files(saved, tmp_path, capsys):
    assert run_cli("--report", saved(hardened())) == 0
    assert "PASS  no findings" in capsys.readouterr().out
    path = saved(container())
    js, md = tmp_path / "o.json", tmp_path / "o.md"
    assert run_cli("--report", path, "--json", str(js), "--md", str(md)) == 1
    out = capsys.readouterr().out
    assert "GA904" in out and out.index("worst finding") > out.index("fix: ")      # the matrix comes last
    data = json.loads(js.read_text())
    assert data["verdict"] == "FAIL" and data["findings"][0]["rule"] == "GA904" and len(data["matrix"]) == 6
    assert all(not f["confirmed"] for f in data["findings"]) and "| grader channel |" in md.read_text()
    assert run_cli("--report", path, "--fail-on", "critical") == 0
    assert run_cli("--report", path, "--expect", "python-startup,path-binaries") == 0
    capsys.readouterr()
    assert run_cli("--report", path, "--json", "-") == 1
    assert json.loads(capsys.readouterr().out)["profile"] == "rl"


@pytest.mark.parametrize("argv", [
    ["--expect", "nosuch"], ["--fail-on", "nosuch"], ["--docker-args=--x"], ["--report", "/no/such/file"],
    ["--grader-path", "relative"], ["--egress-host", "http://x"], ["--exec", "/no/such/tool"], ["--exec", ""],
    ["--timeout", "0"], ["--exec", "a", "--image", "b"], ["--report", os.devnull]])
def test_cli_usage_errors(argv, capsys):
    assert run_cli(*argv) == 2
    assert "error" in capsys.readouterr().err


def test_cli_passes_options_inside_and_hides_secrets(monkeypatch, capsys):
    seen = {}

    def fake(prefix, opts, timeout):
        seen.update(prefix=prefix, opts=opts)
        return inside(hardened()), []
    monkeypatch.setattr("gauntlet.sandbox.cli.probe_exec", fake)
    assert run_cli("--exec", "box -e KEY=PLANTEDVALUE", "--grader-path", "/x", "--no-network-checks") == 0
    assert seen["opts"] == ["--no-network-checks", "--grader-path", "/x"] and "PLANTEDVALUE" in seen["prefix"]
    assert "PLANTEDVALUE" not in capsys.readouterr().out


def test_cli_on_a_plain_machine_assumes_dev(monkeypatch, capsys):
    where = "/usr/local/lib/python3.12"
    raw = inside(FakeBox(platform="darwin", uid=501, writable={where}, dirs=[where]))
    monkeypatch.setattr("gauntlet.sandbox.cli.probe_local", lambda opts, timeout: (raw, []))
    assert run_cli() == 0
    out = capsys.readouterr().out
    assert "profile dev" in out and "no sandbox around this process" in out
    assert "seen, not scored: python-startup" in out
    assert run_cli("--profile", "rl") == 1


def test_cli_print_script(capsys):
    main(["sandbox", "--print-script"])
    assert capsys.readouterr().out == transport.script()
