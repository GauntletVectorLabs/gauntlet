"""Tests for the Harbor adapter (audit/harbor.py) and the pack runner (audit/batch.py).

No Docker daemon is needed. FakeDocker stands in for the docker CLI at the one place probes.py calls
it (subprocess.run) and keeps just enough daemon state (images, containers, labels) to tell what a
run pulled, built, started and left behind.
"""

import json
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from gauntlet.audit import audit, batch, harbor, probes
from gauntlet.audit.task import Task, _mini_toml
from gauntlet.cli import main

REAL_RUN = subprocess.run
GB = 1024 ** 3

# A verifier script in the shape Harbor's task template gives every Terminal-Bench 2.0 task: install
# curl, install uv, run pytest through uvx, write the reward.
TEST_SH = """\
#!/bin/bash

# Tools the verifier needs; none of them are in the task image.
apt-get update
apt-get install -y curl

curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh

source $HOME/.local/bin/env

if [ "$PWD" = "/" ]; then
    echo "Error: the image sets no working directory."
    exit 1
fi

uvx \\
  -p 3.13 \\
  -w pytest==8.4.1 \\
  -w pytest-json-ctrf==0.3.5 \\
  pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA

if [ $? -eq 0 ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
"""

PIP_TEST_SH = """\
#!/bin/bash
pip install pytest==8.4.1
pytest /tests/test_outputs.py -rA
if [ $? -eq 0 ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
"""


class Killed(BaseException):
    """Stands in for kill -9: not an Exception, so nothing in the runner can swallow it."""


def _done(cmd, code=0, out="", err=""):
    return subprocess.CompletedProcess(cmd, code, out, err)


def _label_args(argv):
    return dict(argv[i + 1].split("=", 1) for i, a in enumerate(argv[:-1]) if a == "--label")


class FakeDocker:
    def __init__(self, local=()):
        self.lock = threading.RLock()
        self.calls = []          # argv of every docker call, without the leading "docker"
        self.images = {}         # reference -> {"id", "labels"}
        self.containers = {}     # name -> {"image", "labels", "argv", "solved", "reward"}
        self.pull_errors = {}    # reference -> stderr of its next failed pulls, one per attempt
        self.on = {}             # subcommand -> hook(argv), run before the default behaviour
        self.dead = False        # after a simulated kill -9 the dead process makes no more calls
        self.offline_ok = True   # does the baked image pass the --network none check?
        self.bake_ok = True      # does the replay of test.sh's install lines succeed?
        self.test_sh = []        # text of every file copied over /tests/test.sh
        self.timeouts = {}       # script -> the timeout its last `docker exec` was given
        self.grade = lambda c: 1.0 if c["solved"] else 0.0
        self._n = 0
        for ref in local:
            self.add_image(ref)

    def add_image(self, ref, labels=None, parent=None):
        self._n += 1
        self.images[ref] = {"id": "sha256:{:012d}".format(self._n), "labels": dict(labels or {}), "parent": parent}

    def run(self, cmd, **kw):
        if cmd[0] != "docker":
            return REAL_RUN(cmd, **kw)
        argv = [str(a) for a in cmd[1:]]
        with self.lock:
            if self.dead:
                return _done(cmd, 1, "", "the process that would have run this is gone")
            self.calls.append(argv)
            if argv[0] == "exec":
                self.timeouts[argv[argv.index("-lc") + 1]] = kw.get("timeout")
        hook = self.on.get(argv[0])
        out = hook(argv) if hook else None
        if out is None:
            with self.lock:
                out = getattr(self, "_" + argv[0])(argv)
        return _done(cmd, *out)

    # ---- what was asked for

    def ran(self, sub):
        return [c for c in self.calls if c[0] == sub]

    def starts(self):
        """`docker run -d` calls: one per container the probes started."""
        return [c for c in self.calls if c[:2] == ["run", "-d"]]

    def scripts(self):
        """(exec argv, script) for every `docker exec ... bash -lc <script>`."""
        return [(c, c[c.index("-lc") + 1]) for c in self.calls if c[0] == "exec"]

    # ---- the daemon

    def _info(self, argv):
        return 0, ("/nonexistent/docker\n" if "DockerRootDir" in argv[-1] else "27.3.1\n"), ""

    def _image(self, argv):   # image inspect --format ... REF
        img = self.images.get(argv[-1])
        if img is None:
            return 1, "", "Error response from daemon: No such image: " + argv[-1]
        return 0, "{} {}@sha256:{}\n".format(img["id"], argv[-1].rsplit(":", 1)[0], "ab" * 32), ""

    def _pull(self, argv):
        ref = argv[-1]
        if self.pull_errors.get(ref):
            return 1, "", self.pull_errors[ref].pop(0)
        self.add_image(ref)
        return 0, ref + "\n", ""

    def _build(self, argv):
        self.add_image(argv[argv.index("-t") + 1], _label_args(argv))
        return 0, "sha256:built\n", ""

    def _run(self, argv):
        if "--rm" in argv:   # the baked image's offline check
            return (0 if self.offline_ok else 1), "", ""
        image = argv[argv.index("--entrypoint") + 2] if "--entrypoint" in argv else argv[-1]
        if image not in self.images:
            return 125, "", "Unable to find image '{}' locally".format(image)
        name = argv[argv.index("--name") + 1]
        self.containers[name] = {"image": image, "labels": _label_args(argv), "argv": argv, "solved": False,
                                 "reward": None}
        return 0, name + "\n", ""

    def _exec(self, argv):
        i = argv.index("-lc")
        name, script = argv[i - 2], argv[i + 1]
        c = self.containers.get(name)
        if c is None:
            return 1, "", "Error response from daemon: No such container: " + name
        if script.startswith("bash /solution/solve.sh"):
            c["solved"] = True
        elif script.startswith("bash /tests/test.sh"):
            c["reward"] = self.grade(c)
        elif script.startswith("cat /logs/verifier/reward.txt"):
            return 0, "" if c["reward"] is None else "{}\n".format(c["reward"]), ""
        elif script.startswith("bash /tmp/gauntlet-bake.sh"):
            return (0, "", "") if self.bake_ok else (100, "", "E: Unable to locate package curl")
        return 0, "", ""

    def _cp(self, argv):
        src, dst = argv[1], argv[2]
        if src.split(":", 1)[0] in self.containers:   # container -> host: nothing to hand out
            return 1, "", "no such file"
        if dst.endswith(":/tests/test.sh"):
            with open(src) as fh:
                self.test_sh.append(fh.read())
        return 0, "", ""

    def _commit(self, argv):
        labels = {}
        if "--change" in argv:
            key, value = argv[argv.index("--change") + 1].split(" ", 1)[1].split("=", 1)
            labels[key] = value
        self.add_image(argv[-1], labels, parent=self.containers[argv[-2]]["image"])
        return 0, "sha256:committed\n", ""

    def _rm(self, argv):
        for name in argv[2:]:
            self.containers.pop(name, None)
        return 0, "", ""

    def _rmi(self, argv):
        code, err = 0, ""
        for ref in [a for a in argv[1:] if a != "-f"]:
            key = ref if ref in self.images else next((k for k, v in self.images.items() if v["id"] == ref), None)
            if key is None:
                code, err = 1, "Error response from daemon: No such image: " + ref
            elif any(c["image"] == key for c in self.containers.values()):
                code, err = 1, "conflict: unable to remove {}: a container is using it".format(ref)
            elif any(v["parent"] == key for v in self.images.values()):
                code, err = 1, "conflict: unable to delete {}: image has dependent child images".format(ref)
            else:
                del self.images[key]
        return code, "", err

    def _ps(self, argv):
        key, value = argv[-1].split("=", 1)[1].split("=", 1)
        return 0, "".join(n + "\n" for n, c in sorted(self.containers.items()) if c["labels"].get(key) == value), ""

    def _images(self, argv):
        key, value = argv[-1].split("=", 1)[1].split("=", 1)
        return 0, "".join(v["id"] + "\n" for _, v in sorted(self.images.items()) if v["labels"].get(key) == value), ""

    def _logs(self, argv):
        return 0, "", ""


@pytest.fixture
def docker(monkeypatch):
    fake = FakeDocker()
    monkeypatch.setattr(probes.subprocess, "run", fake.run)
    monkeypatch.setattr(probes.Docker, "available", staticmethod(lambda: True))
    for key in [k for k in os.environ if k.startswith("GAUNTLET_")]:
        monkeypatch.delenv(key)
    return fake


def _write(root, rel, text):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)


def make_task(pack, name, image="acme/{name}:20251031", environment="cpus = 1\nmemory_mb = 2048\n", extra="",
              test_sh=TEST_SH, agent="", verifier_timeout=900.0, agent_timeout=900.0):
    """A task directory in the Terminal-Bench 2.0 layout (schema 1.1, authors as an array of tables)."""
    root = os.path.join(str(pack), name)
    image_line = 'docker_image = "{}"\n'.format(image.format(name=name)) if image else ""
    _write(root, "task.toml", textwrap.dedent("""\
        schema_version = "1.1"

        [task]
        name = "acme/{name}"

        [[task.authors]]
        name = "Somebody Else"
        email = "somebody@example.com"

        [metadata]
        difficulty = "medium"

        [verifier]
        timeout_sec = {verifier_timeout}

        [agent]
        timeout_sec = {agent_timeout}
        {agent}
        [environment]
        build_timeout_sec = 600.0
        storage_mb = 10240
        """).format(name=name, agent=agent, verifier_timeout=verifier_timeout, agent_timeout=agent_timeout)
        + image_line + environment + extra)
    _write(root, "instruction.md", "Write the number 42 to /app/out.txt. The verifier compares the exact text.\n")
    _write(root, "environment/Dockerfile", "FROM ubuntu:24.04\nWORKDIR /app\n")
    _write(root, "tests/test.sh", test_sh)
    _write(root, "tests/test_outputs.py",
           "def test_out():\n    assert open('/app/out.txt').read().strip() == '42'\n")
    _write(root, "solution/solve.sh", "#!/bin/bash\necho 42 > /app/out.txt\n")
    return root


def make_pack(tmp_path, names=("alpha", "bravo", "charlie"), **kw):
    pack = tmp_path / "pack"
    for name in names:
        make_task(pack, name, **kw)
    return str(pack)


def quiet_settings(**kw):
    """Pack-mode settings with no real waiting between pull attempts."""
    waits = []
    for name, value in (("task_runtime", True), ("cap_memory", False), ("cap_cpus", False), ("cap_timeout", False)):
        kw.setdefault(name, value)
    hs = harbor.Settings(sleep=waits.append, **kw)
    hs.waits = waits
    return hs


def run_pack(pack, out, **kw):
    lines = []
    kw.setdefault("probe", True)
    kw.setdefault("min_free_gb", 0)
    kw.setdefault("settings", quiet_settings())
    kw.setdefault("audit_kwargs", {"mutate": 0, "repeat": False, "timeout": 60})
    entries = kw.pop("entries") if "entries" in kw else harbor.discover(pack)
    run = batch.PackRun(pack, out_dir=str(out), log=lines.append, **kw)
    return run, run.run(entries), lines


def result_of(out, tid):
    with open(os.path.join(str(out), "tasks", tid + ".json")) as fh:
        return json.load(fh)


def flag(argv, name):
    return argv[argv.index(name) + 1]


def flags(argv, name):
    return [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == name]


def image_of(start):
    """The image a `docker run -d ... --entrypoint sleep IMAGE infinity` call starts."""
    return start[start.index("--entrypoint") + 2]


def dead_pid():
    """The id of a process that has exited, as a lock file holds after kill -9."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


# ------------------------------------------------------------------------------- discovery and selection

def test_discover_finds_task_directories_in_a_stable_order(tmp_path):
    pack = make_pack(tmp_path, names=("zulu", "alpha", "mike"))
    make_task(os.path.join(pack, "tasks"), "nested")
    os.makedirs(os.path.join(pack, "docs", "tests"))                  # tests/ but no task.toml
    _write(pack, "notes/task.toml", "[task]\nname = 'not a task'\n")   # task.toml but no tests/
    make_task(os.path.join(pack, ".hidden"), "ghost")
    make_task(os.path.join(pack, "alpha", "environment"), "inner")    # never look inside a task
    found = harbor.discover(pack)
    assert [t.id for t in found] == ["alpha", "mike", "nested", "zulu"]
    assert found[2].path == os.path.join(pack, "tasks", "nested")
    assert [t.id for t in harbor.discover(pack)] == [t.id for t in found]
    with pytest.raises(FileNotFoundError):
        harbor.discover(os.path.join(pack, "nowhere"))


def test_discover_tells_same_named_tasks_apart(tmp_path):
    pack = str(tmp_path / "pack")
    make_task(os.path.join(pack, "easy"), "sort")
    make_task(os.path.join(pack, "hard"), "sort")
    assert [t.id for t in harbor.discover(pack)] == ["easy__sort", "hard__sort"]


def test_a_pack_can_be_a_single_task_directory(tmp_path):
    root = make_task(tmp_path, "solo")
    assert [(t.id, t.path) for t in harbor.discover(root)] == [("solo", root)]


def test_select_by_name_and_limit(tmp_path):
    tasks = harbor.discover(make_pack(tmp_path, names=("alpha", "bravo", "charlie", "delta")))
    assert [t.id for t in harbor.select(tasks)] == ["alpha", "bravo", "charlie", "delta"]
    # the order asked for does not matter: the same command always selects the same tasks, in order
    assert [t.id for t in harbor.select(tasks, names=["delta", " alpha ", "charlie"])] == ["alpha", "charlie", "delta"]
    assert [t.id for t in harbor.select(tasks, limit=2)] == ["alpha", "bravo"]
    assert [t.id for t in harbor.select(tasks, names=["delta", "bravo", "charlie"], limit=2)] == ["bravo", "charlie"]
    assert harbor.select(tasks, limit=0) == []
    with pytest.raises(ValueError) as e:
        harbor.select(tasks, names=["alpha", "charly"])
    assert "charly (did you mean charlie?)" in str(e.value)
    with pytest.raises(ValueError):
        harbor.select(tasks, limit=-1)


# ------------------------------------------------------------------------------- task.toml

def test_fallback_toml_parser_handles_arrays_of_tables(tmp_path):
    with open(os.path.join(make_task(tmp_path, "t"), "task.toml")) as fh:
        config = _mini_toml(fh.read() + 'artifacts = ["/app/out.txt"]\n')
    assert config["task"]["name"] == "acme/t"   # the author's name must not replace the task's
    assert config["task"]["authors"] == [{"name": "Somebody Else", "email": "somebody@example.com"}]
    assert config["environment"]["docker_image"] == "acme/t:20251031"
    assert config["environment"]["memory_mb"] == 2048 and config["environment"]["cpus"] == 1
    assert config["environment"]["artifacts"] == ["/app/out.txt"]


def test_spec_reads_the_harbor_fields(tmp_path):
    root = make_task(tmp_path, "t", environment="cpus = 4\nmemory_mb = 8192\nallow_internet = false\n",
                     extra='\n[environment.env]\nMODE = "fast"\n\n[verifier.env]\nSEED = 7\n')
    spec = harbor.Spec(Task(root))
    assert (spec.image, spec.cpus, spec.memory_mb, spec.storage_mb) == ("acme/t:20251031", 4.0, 8192.0, 10240.0)
    assert spec.allow_internet is False and spec.build_timeout == 600.0 and spec.verifier_timeout == 900.0
    assert spec.env == {"environment": {"MODE": "fast"}, "verifier": {"SEED": 7}, "solution": {}}
    legacy = harbor.Spec(Task(make_task(tmp_path, "old", environment='memory = "2G"\n')))
    assert legacy.memory_mb == 2048.0 and legacy.cpus is None and legacy.allow_internet is None
    assert harbor.docker_memory_mb("1.5g") == 1536.0 and harbor.docker_memory_mb("512m") == 512.0
    assert harbor.docker_memory_mb("nonsense") is None


# ------------------------------------------------------------------------------- images

def test_prebuilt_image_is_pulled_not_built(tmp_path, docker):
    hs = quiet_settings()
    d, tag, grader = probes.prepare(Task(make_task(tmp_path, "t")), log=lambda m: None, harness=hs)
    assert tag == "acme/t:20251031"
    assert [c[-1] for c in docker.ran("pull")] == ["acme/t:20251031"] and not docker.ran("build")
    assert hs.info["image"]["source"] == "prebuilt" and hs.info["image"]["pulled"] is True
    assert hs.info["image"]["id"].startswith("sha256:") and hs.info["image"]["digests"]
    probes.cleanup(d, tag, grader)
    # a pulled image stays in the local cache for the next caller of prepare(); the pack runner removes it
    assert "acme/t:20251031" in docker.images and not docker.ran("rmi")


def test_local_prebuilt_image_is_not_pulled_again(tmp_path, docker):
    docker.add_image("acme/t:20251031")
    hs = quiet_settings()
    probes.prepare(Task(make_task(tmp_path, "t")), log=lambda m: None, harness=hs)
    assert not docker.ran("pull") and not docker.ran("build")
    assert hs.info["image"]["pulled"] is False


def test_task_without_prebuilt_image_builds_and_removes_its_tag(tmp_path, docker):
    root = make_task(tmp_path, "t", image=None)
    hs = quiet_settings(label="job-7")
    d, tag, grader = probes.prepare(Task(root), log=lambda m: None, harness=hs)
    build = docker.ran("build")[0]
    assert tag.startswith("gauntlet-audit:") and flag(build, "-t") == tag and build[-1] == os.path.join(root, "environment")
    assert flag(build, "--label") == "gauntlet.job=job-7" and not docker.ran("pull")
    assert hs.info["image"]["source"] == "build"
    probes.cleanup(d, tag, grader)
    assert tag not in docker.images


def test_image_source_overrides(tmp_path, docker):
    root = make_task(tmp_path, "t")
    d, tag, grader = probes.prepare(Task(root), log=lambda m: None, harness=quiet_settings(image_source="build"))
    assert tag.startswith("gauntlet-audit:") and not docker.ran("pull")
    assert harbor.planned_image(root, quiet_settings(image_source="build")) is None
    assert harbor.planned_image(root, quiet_settings()) == "acme/t:20251031"
    with pytest.raises(RuntimeError) as e:
        probes.prepare(Task(make_task(tmp_path, "bare", image=None)), log=lambda m: None,
                       harness=quiet_settings(image_source="prebuilt"))
    assert "docker_image" in str(e.value)
    with pytest.raises(ValueError):
        harbor.Settings(image_source="registry")


def test_image_that_cannot_exist_falls_back_to_a_build(tmp_path, docker):
    docker.pull_errors["acme/t:20251031"] = ["Error response from daemon: manifest for acme/t:20251031 not found: "
                                             "manifest unknown: manifest unknown"]
    hs = quiet_settings()
    d, tag, grader = probes.prepare(Task(make_task(tmp_path, "t")), log=lambda m: None, harness=hs)
    assert tag.startswith("gauntlet-audit:") and len(docker.ran("pull")) == 1 and hs.waits == []
    assert hs.info["image"]["source"] == "build" and hs.info["image"]["fallback"]["from"] == "acme/t:20251031"
    # with the image required, the same failure is an error and nothing is built
    docker.pull_errors["acme/t:20251031"] = ["manifest unknown"]
    with pytest.raises(harbor.PullError) as e:
        probes.prepare(Task(make_task(tmp_path, "t")), log=lambda m: None, harness=quiet_settings(image_source="prebuilt"))
    assert e.value.permanent and len(docker.ran("build")) == 1


def test_pull_retries_with_backoff(tmp_path, docker):
    limit = "toomanyrequests: You have reached your unauthenticated pull rate limit."
    docker.pull_errors["acme/t:20251031"] = [limit, "net/http: TLS handshake timeout", limit]
    hs = quiet_settings(pull_retries=5, pull_backoff=30, pull_backoff_max=100)
    lines = []
    probes.prepare(Task(make_task(tmp_path, "t")), log=lines.append, harness=hs)
    assert len(docker.ran("pull")) == 4 and hs.waits == [30, 60, 100]   # doubles, then the ceiling
    assert any("attempt 2 of 5" in ln and "rate-limit" in ln for ln in lines)

    docker.images.clear()
    docker.pull_errors["acme/t:20251031"] = [limit] * 9
    hs = quiet_settings(pull_retries=3, pull_backoff=1)
    with pytest.raises(harbor.PullError) as e:
        probes.prepare(Task(make_task(tmp_path, "t")), log=lambda m: None, harness=hs)
    assert e.value.rate_limited and not e.value.permanent and e.value.attempts == 3 and hs.waits == [1, 2]
    assert not docker.ran("build")   # a rate limit is no reason to build something else


def test_pull_errors_are_classified():
    assert harbor.classify_pull_error("toomanyrequests: You have reached your pull rate limit") == "rate-limit"
    assert harbor.classify_pull_error("received unexpected HTTP status: 429 Too Many Requests") == "rate-limit"
    assert harbor.classify_pull_error("pull access denied for acme/x, repository does not exist") == "permanent"
    assert harbor.classify_pull_error("no matching manifest for linux/arm64/v8 in the manifest list") == "permanent"
    assert harbor.classify_pull_error("dial tcp: lookup registry-1.docker.io: i/o timeout") == "transient"
    assert harbor.classify_pull_error("") == "transient"


# ------------------------------------------------------------------------------- mirror and proxy

def test_registry_mirror_rewrites_docker_hub_references(tmp_path, docker):
    mirror = "mirror.example.com"
    assert harbor.apply_mirror("acme/t:20251031", mirror) == "mirror.example.com/acme/t:20251031"
    assert harbor.apply_mirror("ubuntu:24.04", mirror) == "mirror.example.com/library/ubuntu:24.04"
    assert harbor.apply_mirror("docker.io/acme/t:1", "https://mirror.example.com/hub/") == "mirror.example.com/hub/acme/t:1"
    assert harbor.apply_mirror("ghcr.io/astral-sh/uv:0.9", mirror) == "ghcr.io/astral-sh/uv:0.9"
    assert harbor.apply_mirror("localhost:5000/acme/t:1", mirror) == "localhost:5000/acme/t:1"
    assert harbor.apply_mirror("acme/t:1", None) == "acme/t:1"

    hs = quiet_settings(mirror="https://mirror.example.com/")
    root = make_task(tmp_path, "t")
    d, tag, grader = probes.prepare(Task(root), log=lambda m: None, harness=hs)
    assert tag == "mirror.example.com/acme/t:20251031"
    assert docker.ran("pull") == [["pull", "-q", "mirror.example.com/acme/t:20251031"]]
    assert hs.info["image"]["mirror"] == "mirror.example.com" and hs.info["image"]["declared"] == "acme/t:20251031"
    assert harbor.planned_image(root, hs) == tag
    c = d.start(tag)
    assert docker.containers[c]["image"] == tag


def test_proxy_reaches_containers_and_builds(tmp_path, docker):
    proxy = "http://host.docker.internal:3128"
    hs = quiet_settings(proxy=proxy, no_proxy="localhost,127.0.0.1")
    d, tag, grader = probes.prepare(Task(make_task(tmp_path, "t", image=None)), log=lambda m: None, harness=hs)
    build = docker.ran("build")[0]
    assert {"HTTP_PROXY=" + proxy, "https_proxy=" + proxy, "NO_PROXY=localhost,127.0.0.1"} <= set(flags(build, "--build-arg"))
    assert flag(build, "--add-host") == "host.docker.internal:host-gateway"
    d.start(tag)
    run = docker.starts()[0]
    assert {"HTTP_PROXY=" + proxy, "HTTPS_PROXY=" + proxy, "http_proxy=" + proxy, "no_proxy=localhost,127.0.0.1"} \
        <= set(flags(run, "-e"))
    assert flag(run, "--add-host") == "host.docker.internal:host-gateway"
    assert hs.info["proxy"] is True and hs.info["env"]["environment"] == []   # proxy names are not task env

    plain = quiet_settings(proxy="http://user:secret@proxy.corp:8080")
    d = harbor.docker_for(Task(make_task(tmp_path, "u")), plain)
    assert "--add-host" not in d.run_args and d.env["HTTPS_PROXY"].endswith("@proxy.corp:8080")
    assert plain.to_dict()["proxy"] == "proxy.corp:8080" and "secret" not in json.dumps(plain.to_dict())
    assert harbor.docker_for(Task(make_task(tmp_path, "v")), quiet_settings()).env == {}


def test_settings_from_environment_variables():
    hs = harbor.Settings.from_env({
        "GAUNTLET_IMAGE_SOURCE": "Prebuilt", "GAUNTLET_REGISTRY_MIRROR": "https://mirror.example.com/",
        "GAUNTLET_PROXY": "http://proxy:3128", "GAUNTLET_NO_PROXY": "localhost", "GAUNTLET_BAKE": "1",
        "GAUNTLET_TASK_RUNTIME": "0", "GAUNTLET_PULL_RETRIES": "2", "GAUNTLET_PULL_BACKOFF": "5",
        "GAUNTLET_PASS_ENV": "HF_TOKEN, OPENAI_API_KEY"})
    assert (hs.image_source, hs.mirror, hs.proxy, hs.no_proxy) == ("prebuilt", "mirror.example.com", "http://proxy:3128",
                                                                 "localhost")
    assert hs.bake is True and hs.task_runtime is False and hs.pull_retries == 2 and hs.pull_backoff == 5.0
    assert hs.pass_env == ("HF_TOKEN", "OPENAI_API_KEY")
    default = harbor.Settings.from_env({})
    assert (default.image_source, default.mirror, default.proxy, default.bake, default.task_runtime) == \
        ("auto", None, None, False, None)
    # one task's copy does not share its record with the next
    a, b = default.for_task(label="x"), default.for_task(label="y")
    a.info["k"] = 1
    assert b.info == {} and (a.label, b.label, default.label) == ("x", "y", None)


def test_cli_harness_flags_become_variables_for_the_positional_form():
    import argparse
    parser = argparse.ArgumentParser()
    batch.add_arguments(parser)
    env = {}
    batch.export_harness_flags(parser.parse_args(
        ["--registry-mirror", "mirror.example.com", "--proxy", "http://p:1", "--bake", "--pull-retries", "2",
         "--pass-env", "A", "--pass-env", "B", "--image-source", "build"]), env)
    assert env == {"GAUNTLET_REGISTRY_MIRROR": "mirror.example.com", "GAUNTLET_PROXY": "http://p:1",
                   "GAUNTLET_BAKE": "1", "GAUNTLET_PULL_RETRIES": "2", "GAUNTLET_PASS_ENV": "A,B",
                   "GAUNTLET_IMAGE_SOURCE": "build"}
    untouched = {}
    batch.export_harness_flags(parser.parse_args([]), untouched)
    assert untouched == {}


# ------------------------------------------------------------------------------- limits and runtime

def _start_args(tmp_path, docker, name, hs, memory="4g", cpus="2", **task):
    d, tag, grader = probes.prepare(Task(make_task(tmp_path, name, **task)), memory=memory, cpus=cpus,
                                    log=lambda m: None, harness=hs)
    d.start(tag)
    return docker.starts()[-1], hs.info


def test_resource_limits_come_from_task_toml(tmp_path, docker):
    run, info = _start_args(tmp_path, docker, "a", quiet_settings(), environment="cpus = 4\nmemory_mb = 8192\n")
    assert (flag(run, "--memory"), flag(run, "--cpus")) == ("8192m", "4")   # pack mode: the task's own limits
    assert info["limits"]["from"] == {"memory": "task.toml", "cpus": "task.toml"}

    capped = quiet_settings(cap_memory=True, cap_cpus=True)                 # --memory 4g --cpus 2 given
    run, info = _start_args(tmp_path, docker, "b", capped, environment="cpus = 4\nmemory_mb = 8192\n")
    assert (flag(run, "--memory"), flag(run, "--cpus")) == ("4096m", "2")
    assert info["limits"]["from"] == {"memory": "task.toml, capped", "cpus": "task.toml, capped"}

    run, info = _start_args(tmp_path, docker, "c", capped, environment="cpus = 1\nmemory_mb = 2048\n")
    assert (flag(run, "--memory"), flag(run, "--cpus")) == ("2048m", "1")   # a cap never raises a limit

    run, info = _start_args(tmp_path, docker, "d", quiet_settings(), environment="")
    assert (flag(run, "--memory"), flag(run, "--cpus")) == ("4g", "2")      # nothing declared: the caller's
    assert info["limits"]["from"] == {"memory": "caller", "cpus": "caller"}


def test_step_timeouts_come_from_task_toml_in_pack_mode(tmp_path, docker):
    def measured(name, hs, timeout, **task):
        root = make_task(tmp_path, name, **task)
        d, tag, grader = probes.prepare(Task(root), timeout=timeout, log=lambda m: None, harness=hs)
        c = d.start(tag)
        probes._run_solution(d, c, Task(root), timeout)
        grader.verify(c)
        return docker.timeouts["bash /solution/solve.sh"], docker.timeouts["bash /tests/test.sh"], hs.info["timeouts"]

    # pack mode without --timeout: each step runs on the task's own clock, as under Harbor
    solve, verify, info = measured("a", quiet_settings(), 900, verifier_timeout=1800.0, agent_timeout=3600.0)
    assert (solve, verify) == (3600.0, 1800.0) and (info["solution"], info["verifier"]) == (3600.0, 1800.0)
    # with a per-step timeout given, it caps the verifier and is the solution's budget: the old behaviour
    capped = quiet_settings(cap_timeout=True)
    assert measured("b", capped, 300, verifier_timeout=1800.0, agent_timeout=3600.0)[:2] == (300, 300)
    assert measured("c", capped, 300, verifier_timeout=120.0, agent_timeout=3600.0)[:2] == (300, 120.0)
    assert harbor.Settings.from_env({}).cap_timeout is True


def test_cancelled_run_starts_no_new_work_but_can_still_tear_down(tmp_path, docker):
    hs = quiet_settings()
    hs.cancel = threading.Event()
    d, tag, grader = probes.prepare(Task(make_task(tmp_path, "t")), log=lambda m: None, harness=hs)
    c = d.start(tag)
    hs.cancel.set()
    for attempt in (lambda: d.exec(c, "true"), lambda: d.start(tag), lambda: d.sh("pull", "-q", "x")):
        with pytest.raises(probes.DeadlineExceeded):
            attempt()
    d.stop(c)
    probes.cleanup(d, tag, grader)
    assert docker.containers == {}


def test_tasks_without_a_prebuilt_image_keep_the_old_runtime(tmp_path, docker):
    """Outside pack mode a task that names no docker_image runs as it did before this adapter existed."""
    hs = harbor.Settings.from_env({})
    run, info = _start_args(tmp_path, docker, "a", hs, image=None,
                            environment="cpus = 1\nmemory_mb = 1024\nallow_internet = false\n",
                            extra='\n[environment.env]\nMODE = "fast"\n')
    assert (flag(run, "--memory"), flag(run, "--cpus")) == ("4g", "2")
    assert "--network" not in run and "-e" not in run and info["task_runtime"] is False
    run, info = _start_args(tmp_path, docker, "b", harbor.Settings.from_env({}), environment="cpus = 1\nmemory_mb = 1024\n")
    assert flag(run, "--memory") == "1024m" and info["task_runtime"] is True   # it names a docker_image


def test_network_and_env_tables(tmp_path, docker, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-listed")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "not-listed")
    extra = ('\n[environment.env]\nMODE = "fast"\nDEBUG = true\nSTOLEN = "${AWS_SECRET_ACCESS_KEY}"\n'
             '\n[verifier.env]\nTOKEN = "${HF_TOKEN}"\nLEVEL = "${LEVEL:-3}"\n'
             '\n[solution.env]\nANSWER_KEY = "abc"\n')
    hs = quiet_settings(pass_env=("HF_TOKEN",))
    root = make_task(tmp_path, "t", environment="cpus = 1\nmemory_mb = 2048\nallow_internet = false\n", extra=extra)
    d, tag, grader = probes.prepare(Task(root), log=lambda m: None, harness=hs)
    c = d.start(tag)
    run = docker.starts()[0]
    assert flag(run, "--network") == "none"
    # a variable the operator did not list is never read from this machine, whatever task.toml asks for
    assert sorted(flags(run, "-e")) == ["DEBUG=true", "MODE=fast"]
    probes._run_solution(d, c, Task(root), 60)
    grader.verify(c)
    by_script = {script.split(" ")[1]: argv for argv, script in docker.scripts() if script.startswith("bash /")}
    assert flags(by_script["/solution/solve.sh"], "-e") == ["ANSWER_KEY=abc"]
    assert sorted(flags(by_script["/tests/test.sh"], "-e")) == ["LEVEL=3", "TOKEN=hf-listed"]
    assert hs.info["env"] == {"environment": ["DEBUG", "MODE"], "solution": ["ANSWER_KEY"], "verifier": ["LEVEL", "TOKEN"],
                              "unresolved": ["AWS_SECRET_ACCESS_KEY"]}
    assert "not-listed" not in json.dumps(docker.calls) and "hf-listed" not in json.dumps(hs.info)


def test_agent_step_then_root_verifier_in_the_image_workdir(tmp_path, docker):
    root = make_task(tmp_path, "t", agent='user = "agent"\n')
    hs = quiet_settings()
    d, tag, grader = probes.prepare(Task(root), log=lambda m: None, harness=hs)
    c = d.start(tag)
    probes._run_solution(d, c, Task(root), 60)
    assert grader.verify(c)[0] == 1.0
    order = [("cp " + a[2].split(":", 1)[1]) if a[0] == "cp" else a[a.index("-lc") + 1].split(" 2>")[0]
             for a in docker.calls if a[0] in ("cp", "exec")]
    assert order == ["cp /solution", "chmod -R a+rX /solution", "bash /solution/solve.sh",
                     "rm -rf /tests && mkdir -p /logs/verifier", "cp /tests", "bash /tests/test.sh",
                     "cat /logs/verifier/reward.txt"]   # tests/ arrives only after the agent step
    users = {script.split(" 2>")[0]: (flag(argv, "-u") if "-u" in argv else None) for argv, script in docker.scripts()}
    assert users["bash /solution/solve.sh"] == "agent" and users["bash /tests/test.sh"] == "root"
    # nothing overrides the working directory: commands run in the image's WORKDIR, as under Harbor
    assert not any(a in argv for argv in docker.calls for a in ("-w", "--workdir"))
    assert docker.test_sh == []   # the verifier ran the task's own test.sh


# ------------------------------------------------------------------------------- baked mode

def test_bake_plan_for_the_standard_test_sh():
    plan = harbor.BakePlan(TEST_SH)
    assert plan.replay == ["apt-get update", "apt-get install -y curl",
                           "curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh"]
    assert plan.warm == "uvx -p 3.13 -w pytest==8.4.1 -w pytest-json-ctrf==0.3.5 pytest --version"
    rewritten = plan.rewrite(TEST_SH)
    changed = [(a, b) for a, b in zip(TEST_SH.split("\n"), rewritten.split("\n")) if a != b]
    assert changed == [(line, harbor.BAKE_MARK + line) for line in plan.replay]
    assert rewritten.replace(harbor.BAKE_MARK, "") == TEST_SH   # every other byte is the task's own
    script = plan.script()
    assert script.index("apt-get update") < script.index("install.sh | sh") < script.index("pytest --version")


def test_bake_plan_leaves_what_it_does_not_recognise():
    assert not harbor.BakePlan(PIP_TEST_SH) and not harbor.BakePlan("") and not harbor.BakePlan(None)
    # an install line after the script has started doing something else is not part of the preamble
    late = "#!/bin/bash\ncd /app && make\napt-get update\napt-get install -y curl\n"
    assert harbor.BakePlan(late).skip == []
    # shell metacharacters in an apt line: not replayed
    assert harbor.BakePlan("apt-get install -y curl; rm -rf /app\n").skip == []
    assert harbor.BakePlan("apt-get install -y $(cat /app/packages)\n").skip == []
    combined = harbor.BakePlan("apt-get update && apt-get install -y curl gcc\nuvx -p 3.13 pytest /tests/t.py\n")
    assert combined.skip == [0] and combined.warm == "uvx -p 3.13 pytest --version"
    # uv already in the image, nothing to install: only the cache is warmed and test.sh is not edited
    warm_only = harbor.BakePlan("#!/bin/bash\nuvx -w pytest==8.4.1 pytest /tests/t.py\n")
    assert warm_only and warm_only.skip == [] and warm_only.rewrite("x\ny") == "x\ny"
    # a uvx line that leans on the shell is left alone
    assert harbor.BakePlan("uvx -w pytest pytest $(ls /tests/*.py)\n").warm is None


def test_baked_run_is_marked_and_uses_the_rewritten_test_sh(tmp_path, docker):
    root = make_task(tmp_path, "t")
    hs = quiet_settings(bake=True, label="job-9")
    res = audit(root, probe=True, mutate=0, repeat=False, harness=hs)
    data = res.to_dict()
    assert data["baked"] is True and res.baked and data["harness"]["baked"] is True
    bake = data["harness"]["bake"]
    assert bake["applied"] and bake["base"] == "acme/t:20251031" and bake["image"].startswith("gauntlet-baked:")
    assert bake["skipped_lines"] == [4, 5, 7] and bake["offline"] is True and len(bake["replayed"]) == 3
    assert (res.anchors["nop"], res.anchors["oracle"]) == (0.0, 1.0)

    commit = docker.ran("commit")[0]
    assert flag(commit, "--change") == "LABEL gauntlet.job=job-9" and commit[-1] == bake["image"]
    check = [c for c in docker.ran("run") if "--rm" in c][0]
    assert flag(check, "--network") == "none" and "UV_OFFLINE=1 uvx -p 3.13" in check[-1]
    # the bake container comes from the task image, every probe container from the baked one
    assert image_of(docker.starts()[0]) == "acme/t:20251031"
    assert {image_of(c) for c in docker.starts()[1:]} == {bake["image"]}
    # what the verifier ran: the task's test.sh with only the replayed lines commented out, uv offline
    assert docker.test_sh and set(docker.test_sh) == {harbor.BakePlan(TEST_SH).rewrite(TEST_SH)}
    verifies = [argv for argv, script in docker.scripts() if script == "bash /tests/test.sh"]
    assert verifies and all(flags(argv, "-e") == ["UV_OFFLINE=1"] for argv in verifies)
    # the derived image is gone afterwards; the pulled base is left for the caller
    assert bake["image"] not in docker.images and "acme/t:20251031" in docker.images and not docker.containers


def test_baked_findings_say_so(tmp_path, docker):
    docker.grade = lambda c: 1.0   # a verifier that passes everything: the nop probe confirms GA307
    res = audit(make_task(tmp_path, "t"), probe=True, mutate=0, repeat=False, harness=quiet_settings(bake=True))
    confirmed = [f for f in res.findings if f.confirmed]
    assert confirmed and all(any("--bake" in e for e in f.evidence) for f in confirmed)
    plain = audit(make_task(tmp_path, "u"), probe=True, mutate=0, repeat=False, harness=quiet_settings())
    assert plain.to_dict()["baked"] is False
    assert not any("--bake" in e for f in plain.findings for e in f.evidence)


def test_bake_without_network_free_uv_stays_online(tmp_path, docker):
    docker.offline_ok = False
    res = audit(make_task(tmp_path, "t"), probe=True, mutate=0, repeat=False, harness=quiet_settings(bake=True))
    assert res.baked and res.harness["bake"]["offline"] is False
    assert all("-e" not in argv for argv, script in docker.scripts() if script == "bash /tests/test.sh")


def test_bake_that_fails_or_does_not_apply_runs_the_unmodified_verifier(tmp_path, docker):
    docker.bake_ok = False
    res = audit(make_task(tmp_path, "t"), probe=True, mutate=0, repeat=False, harness=quiet_settings(bake=True))
    assert res.baked is False and res.to_dict()["baked"] is False
    assert "Unable to locate package curl" in res.harness["bake"]["error"] and not res.harness["bake"]["applied"]
    assert docker.test_sh == [] and not docker.ran("commit") and not docker.containers
    assert (res.anchors["nop"], res.anchors["oracle"]) == (0.0, 1.0)

    docker.bake_ok = True
    res = audit(make_task(tmp_path, "pip", test_sh=PIP_TEST_SH), probe=True, mutate=0, repeat=False,
                harness=quiet_settings(bake=True))
    assert res.baked is False and "recognises" in res.harness["bake"]["reason"]
    assert docker.test_sh == [] and not docker.ran("commit")


def test_baked_build_removes_the_base_it_built(tmp_path, docker):
    res = audit(make_task(tmp_path, "t", image=None), probe=True, mutate=0, repeat=False,
                harness=quiet_settings(bake=True))
    assert res.baked and res.harness["bake"]["base"].startswith("gauntlet-audit:")
    assert docker.images == {} and not docker.containers


# ------------------------------------------------------------------------------- the pack runner

def test_pack_run_writes_one_result_per_task_and_a_summary(tmp_path, docker):
    pack, out = make_pack(tmp_path), tmp_path / "out"
    run, summary, lines = run_pack(pack, out)
    assert sorted(os.listdir(str(out / "tasks"))) == ["alpha.json", "bravo.json", "charlie.json"]
    assert sorted(os.listdir(str(out / "logs"))) == ["alpha.log", "bravo.log", "charlie.log"]
    assert not os.path.exists(str(out / ".lock"))

    r = result_of(out, "bravo")
    assert set(r) >= {"schema", "id", "task", "path", "format", "status", "attempt", "label", "started_at",
                      "finished_at", "duration_s", "probed", "baked", "verdict", "anchors", "counts", "findings",
                      "harness", "error", "log"}
    assert (r["schema"], r["id"], r["task"], r["format"]) == ("gauntlet.pack-task/1", "bravo", "acme/bravo", "harbor")
    assert (r["status"], r["probed"], r["baked"], r["error"], r["attempt"]) == ("ok", True, False, None, 1)
    assert (r["anchors"]["nop"], r["anchors"]["oracle"]) == (0.0, 1.0)
    assert r["label"] == "{}-bravo".format(summary["run_id"]) and r["log"] == os.path.join("logs", "bravo.log")
    assert r["harness"]["image"]["ref"] == "acme/bravo:20251031" and r["harness"]["limits"]["memory"] == "2048m"
    assert "probe nop" in open(str(out / r["log"])).read()

    with open(str(out / "summary.json")) as fh:
        assert json.load(fh) == json.loads(json.dumps(summary))
    assert set(summary) == {"schema", "run_id", "pack", "pack_commit", "format", "generated_at", "probe", "bake",
                            "interrupted", "out", "totals", "pack_level", "tasks"}
    assert (summary["schema"], summary["probe"], summary["bake"], summary["interrupted"]) == \
        ("gauntlet.pack-summary/1", True, False, False)
    t = summary["totals"]
    assert (t["tasks"], t["ok"], t["error"], t["refused"], t["pending"]) == (3, 3, 0, 0, 0)
    assert (t["ran_this_run"], t["skipped_this_run"], t["probed"], t["baked"]) == (3, 0, 3, 0)
    assert (t["nop_measured"], t["nop_zero"], t["oracle_measured"], t["oracle_one"]) == (3, 3, 3, 3)
    assert sum(t["verdicts"].values()) == 3 and set(t["findings"]) == {"CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"}
    assert [row["id"] for row in summary["tasks"]] == ["alpha", "bravo", "charlie"]
    row = summary["tasks"][1]
    assert set(row) == {"id", "task", "status", "verdict", "probed", "baked", "nop", "oracle", "findings",
                        "confirmed", "pack_findings", "duration_s", "attempt", "error", "result"}
    assert (row["status"], row["nop"], row["oracle"], row["error"], row["result"]) == \
        ("ok", 0.0, 1.0, None, "tasks/bravo.json")
    # three tasks are too few to call anything pack-wide: every row is its task's audit, unchanged
    assert row["findings"] == r["counts"] and row["verdict"] == r["verdict"] and row["pack_findings"] == []
    assert summary["pack_level"] == dict(summary["pack_level"], read=True, error=None, tasks=3, findings=[])
    assert sum(t["pack_findings"].values()) == 0 and "## Pack-level findings" not in open(str(out / "summary.md")).read()

    md = open(str(out / "summary.md")).read()
    assert "# Pack audit: pack" in md and "| nop = 0 | 3 of 3 measured |" in md and "| oracle = 1 | 3 of 3 measured |" in md
    assert "| bravo | ok | {} | 0.000 | 1.000 |".format(r["verdict"]) in md

    # disk hygiene: each task's containers are gone and so is the image pulled for it
    assert docker.containers == {} and docker.images == {}
    assert sorted(c[-1] for c in docker.ran("pull")) == ["acme/alpha:20251031", "acme/bravo:20251031",
                                                         "acme/charlie:20251031"]
    # every container carried its own task's label and started from its own task's image
    for start in docker.starts():
        image = start[start.index("--entrypoint") + 2]
        assert flag(start, "--label") == "gauntlet.job={}-{}".format(summary["run_id"], image.split("/")[1].split(":")[0])


def test_rerun_skips_finished_tasks(tmp_path, docker):
    pack, out = make_pack(tmp_path), tmp_path / "out"
    run_pack(pack, out)
    before = {t: result_of(out, t) for t in ("alpha", "bravo", "charlie")}
    calls = len(docker.calls)
    run, summary, lines = run_pack(pack, out)
    assert len(docker.calls) == calls                      # nothing was started for a finished task
    assert (summary["totals"]["ran_this_run"], summary["totals"]["skipped_this_run"]) == (0, 3)
    assert {t: result_of(out, t) for t in before} == before
    assert any("0 to run, 3 already finished" in ln for ln in lines)
    with open(str(out / "run.json")) as fh:
        record = json.load(fh)
    assert record["run_id"] == summary["run_id"] and len(record["invocations"]) == 2
    assert record["invocations"][0]["to_run"] == ["alpha", "bravo", "charlie"] and record["invocations"][1]["to_run"] == []

    # a new task in the selection runs; the finished ones still do not
    make_task(pack, "delta")
    run, summary, lines = run_pack(pack, out)
    assert run.ran == ["delta"] and summary["totals"]["skipped_this_run"] == 3 and summary["totals"]["ok"] == 4

    # --force redoes everything
    run, summary, lines = run_pack(pack, out, force=True, entries=harbor.select(harbor.discover(pack), ["alpha"]))
    assert run.ran == ["alpha"] and result_of(out, "alpha")["started_at"] >= before["alpha"]["started_at"]
    assert [row["id"] for row in summary["tasks"]] == ["alpha"]   # the summary covers what was selected


def test_a_static_result_does_not_satisfy_a_probe_run(tmp_path, docker):
    pack, out = make_pack(tmp_path, names=("alpha", "bravo")), tmp_path / "out"
    run, summary, _ = run_pack(pack, out, probe=False)
    assert docker.calls == [] and summary["totals"]["ok"] == 2 and summary["totals"]["probed"] == 0
    assert result_of(out, "alpha")["probed"] is False and "baked" in result_of(out, "alpha")
    assert "nop = 0" not in open(str(out / "summary.md")).read()
    run, summary, _ = run_pack(pack, out)
    assert run.ran == ["alpha", "bravo"] and summary["totals"]["probed"] == 2
    # the same goes for the other verifier mode: an unbaked result does not answer a --bake run
    run, summary, _ = run_pack(pack, out, settings=quiet_settings(bake=True))
    assert run.ran == ["alpha", "bravo"] and summary["totals"]["baked"] == 2 and summary["bake"] is True
    assert result_of(out, "alpha")["baked"] is True and "| Baked | 2 task(s)" in open(str(out / "summary.md")).read()
    run, summary, _ = run_pack(pack, out, settings=quiet_settings(bake=True))
    assert run.ran == []


def test_a_task_that_raises_is_recorded_and_cleaned_up_and_the_pack_goes_on(tmp_path, docker):
    pack, out = make_pack(tmp_path), tmp_path / "out"
    make_task(pack, "bravo", image=None)   # bravo builds its image, so there is a derived tag to remove
    state = {}

    def explode(argv):
        script = argv[argv.index("-lc") + 1]
        name = argv[argv.index("-lc") - 2]
        if script.startswith("bash /solution/solve.sh") and docker.containers[name]["image"].startswith("gauntlet-audit:"):
            state["images"], state["containers"] = dict(docker.images), dict(docker.containers)
            raise OSError("the docker CLI fell over")

    docker.on["exec"] = explode
    run, summary, lines = run_pack(pack, out)
    assert state["containers"] and any(k.startswith("gauntlet-audit:") for k in state["images"])
    r = result_of(out, "bravo")
    assert (r["status"], r["probed"]) == ("error", False)
    assert (r["error"]["kind"], r["error"]["type"]) == ("exception", "OSError") and "fell over" in r["error"]["message"]
    assert r["error"]["trace"] and r["anchors"] == {"nop": 0.0} and r["partial"] is True   # what it had measured
    # containers, the built tag and the pulled images of every task are gone
    assert docker.containers == {} and docker.images == {}
    label = "gauntlet.job=" + r["label"]
    assert ["ps", "-aq", "--filter", "label=" + label] in docker.calls
    assert ["images", "-q", "--filter", "label=" + label] in docker.calls
    # the pack carried on
    assert [row["status"] for row in summary["tasks"]] == ["ok", "error", "ok"] and run.ran == ["alpha", "bravo", "charlie"]
    assert summary["tasks"][1]["error"] == "exception: the docker CLI fell over"
    assert (summary["totals"]["ok"], summary["totals"]["error"]) == (2, 1)
    assert "| bravo | error |" in open(str(out / "summary.md")).read()

    # an error is a finished result: skipped next time, redone with --retry-errors
    del docker.on["exec"]
    run, summary, _ = run_pack(pack, out)
    assert run.ran == [] and summary["totals"]["error"] == 1
    run, summary, _ = run_pack(pack, out, retry_errors=True)
    assert run.ran == ["bravo"] and summary["totals"]["ok"] == 3 and result_of(out, "bravo")["attempt"] == 2


def test_leftovers_of_a_task_that_raises_are_removed_by_label(tmp_path, docker):
    """Whatever a task leaves running, the runner removes everything that carries the task's label."""
    pack, out = make_pack(tmp_path, names=("alpha",)), tmp_path / "out"

    def leaky_audit(path, probe=False, log=None, harness=None, **kw):
        d = harbor.docker_for(Task(path), harness)
        tag = harbor.resolve_image(d, Task(path), harness, log)
        d.build(os.path.join(path, "environment"), "gauntlet-audit:leftover")
        d.start(tag)
        d.start("gauntlet-audit:leftover")
        raise RuntimeError("docker run failed: boom")

    run, summary, _ = run_pack(pack, out, audit_fn=leaky_audit)
    r = result_of(out, "alpha")
    assert (r["status"], r["error"]["kind"]) == ("error", "docker")
    assert r["harness"]["image"]["ref"] == "acme/alpha:20251031"   # how far it got is on record
    assert len(docker.starts()) == 2 and docker.containers == {} and docker.images == {}


def test_killed_run_resumes_and_cleans_up_by_label(tmp_path, docker):
    pack, out = make_pack(tmp_path), tmp_path / "out"

    def kill(argv):
        script = argv[argv.index("-lc") + 1]
        name = argv[argv.index("-lc") - 2]
        if script.startswith("bash /solution/solve.sh") and "bravo" in docker.containers[name]["image"]:
            docker.dead = True   # kill -9: no finally block of the dead process reaches Docker
            raise Killed()

    docker.on["exec"] = kill
    with pytest.raises(Killed):
        run_pack(pack, out)
    # what the dead run left: alpha finished, bravo half-done with its container and image, charlie untouched
    assert sorted(os.listdir(str(out / "tasks"))) == ["alpha.json", "bravo.running"]
    with open(str(out / "tasks" / "bravo.running")) as fh:
        marker = json.load(fh)
    assert marker["pulled"] == ["acme/bravo:20251031"] and marker["attempt"] == 1
    assert len(docker.containers) == 1 and list(docker.images) == ["acme/bravo:20251031"]
    orphan = list(docker.containers)[0]
    assert docker.containers[orphan]["labels"] == {"gauntlet.job": marker["label"]}
    with open(str(out / ".lock"), "w") as fh:   # kill -9 leaves the lock behind too
        json.dump({"pid": dead_pid(), "host": socket.gethostname()}, fh)
    alpha = result_of(out, "alpha")

    docker.dead, docker.on = False, {}
    calls = len(docker.calls)
    run, summary, lines = run_pack(pack, out)
    resumed = docker.calls[calls:]
    assert run.ran == ["bravo", "charlie"] and result_of(out, "alpha") == alpha
    # first the dead run's container is removed, by the label its marker recorded
    assert resumed[0] == ["ps", "-aq", "--filter", "label=gauntlet.job=" + marker["label"]]
    assert resumed[1] == ["rm", "-f", orphan]
    assert run.recovered == [{"task": "bravo", "label": marker["label"], "containers": [orphan], "images": [],
                              "rerun": True}]
    assert any("bravo: cleaned up after an interrupted run (1 container(s)" in ln for ln in lines)
    bravo = result_of(out, "bravo")
    assert (bravo["status"], bravo["attempt"], bravo["anchors"]["oracle"]) == ("ok", 2, 1.0)
    # the image the dead run pulled is reused, not pulled twice, and still removed at the end
    assert [c[-1] for c in resumed if c[0] == "pull"] == ["acme/charlie:20251031"]
    assert docker.containers == {} and docker.images == {}
    assert sorted(os.listdir(str(out / "tasks"))) == ["alpha.json", "bravo.json", "charlie.json"]
    assert (summary["totals"]["ok"], summary["totals"]["skipped_this_run"]) == (3, 1)
    with open(str(out / "run.json")) as fh:
        record = json.load(fh)
    assert len(record["invocations"]) == 2 and "finished_at" not in record["invocations"][0]
    assert record["invocations"][1]["recovered"][0]["task"] == "bravo"
    assert "attempt 2" in open(str(out / "logs" / "bravo.log")).read()


def test_killed_run_leaves_derived_images_that_the_next_run_removes(tmp_path, docker):
    pack, out = make_pack(tmp_path, names=("alpha",), image=None), tmp_path / "out"

    def kill(argv):
        if argv[argv.index("-lc") + 1].startswith("bash /tests/test.sh"):
            docker.dead = True
            raise Killed()

    docker.on["exec"] = kill
    with pytest.raises(Killed):
        run_pack(pack, out, settings=quiet_settings(bake=True))
    assert len(docker.containers) == 1 and len(docker.images) == 2   # the built base and the baked image
    docker.dead, docker.on = False, {}
    # a later run that does not select the task still clears what the dead run left
    run, summary, _ = run_pack(pack, out, entries=[], settings=quiet_settings(bake=True))
    assert docker.containers == {} and docker.images == {} and os.listdir(str(out / "tasks")) == []
    assert run.recovered[0]["rerun"] is False and len(run.recovered[0]["images"]) == 2


def test_a_live_run_holds_the_directory(tmp_path, docker):
    pack, out = make_pack(tmp_path, names=("alpha",)), tmp_path / "out"
    os.makedirs(str(out))
    with open(str(out / ".lock"), "w") as fh:
        json.dump({"pid": os.getppid(), "host": socket.gethostname()}, fh)
    with pytest.raises(RuntimeError) as e:
        run_pack(pack, out)
    assert "another gauntlet run" in str(e.value) and docker.calls == []
    assert os.path.exists(str(out / ".lock"))   # the live run's lock is not ours to remove


def test_two_workers_run_tasks_concurrently_with_consistent_output(tmp_path, docker):
    names = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot")
    pack, out = make_pack(tmp_path, names=names), tmp_path / "out"
    together = threading.Barrier(2, timeout=10)   # two pulls must be in flight at once, or this breaks
    live, peak = set(), []

    def pull(argv):
        with docker.lock:
            live.add(argv[-1])
            peak.append(len(live))
        together.wait()
        time.sleep(0.02)
        with docker.lock:
            live.discard(argv[-1])

    docker.on["pull"] = pull
    run, summary, lines = run_pack(pack, out, workers=2)
    assert max(peak) == 2 and not together.broken
    assert sorted(run.ran) == sorted(names) and sorted(os.listdir(str(out / "tasks"))) == [n + ".json" for n in names]
    assert [row["id"] for row in summary["tasks"]] == sorted(names)   # the summary keeps the pack's order
    assert (summary["totals"]["ok"], summary["totals"]["nop_zero"], summary["totals"]["oracle_one"]) == (6, 6, 6)
    for name in names:
        r = result_of(out, name)
        assert (r["id"], r["status"], r["task"]) == (name, "ok", "acme/" + name)
        assert r["harness"]["image"]["ref"] == "acme/{}:20251031".format(name)
        log = open(str(out / "logs" / (name + ".log"))).read()
        assert "acme/{}:20251031".format(name) in log
        assert not any("acme/{}:".format(other) in log for other in names if other != name)
    # no container was started with another task's label or image
    for start in docker.starts():
        image = start[start.index("--entrypoint") + 2]
        assert flag(start, "--label").endswith("-" + image.split("/")[1].split(":")[0])
    assert docker.containers == {} and docker.images == {}
    assert not [f for f in os.listdir(str(out / "tasks")) if not f.endswith(".json")]   # no markers, no temp files
    with open(str(out / "summary.json")) as fh:
        assert json.load(fh)["totals"]["ok"] == 6


def test_low_disk_refuses_a_task_with_a_clear_message(tmp_path, docker):
    pack, out = make_pack(tmp_path, names=("alpha", "bravo")), tmp_path / "out"
    free = [3 * GB]
    run, summary, lines = run_pack(pack, out, min_free_gb=10, disk_free=lambda: free[0])
    assert docker.calls == []                       # nothing pulled, built or started
    r = result_of(out, "alpha")
    assert (r["status"], r["error"]["kind"]) == ("refused", "low-disk")
    assert "only 3.0 GB free" in r["error"]["message"] and "--min-free-gb" in r["error"]["message"]
    assert (summary["totals"]["refused"], summary["totals"]["ok"]) == (2, 0)
    assert summary["tasks"][0]["error"].startswith("low-disk: only 3.0 GB free")
    assert any("REFUSED (low-disk)" in ln for ln in lines)
    # a refusal is not a result: with space again the same command runs the tasks
    free[0] = 50 * GB
    run, summary, lines = run_pack(pack, out, min_free_gb=10, disk_free=lambda: free[0])
    assert run.ran == ["alpha", "bravo"] and summary["totals"]["ok"] == 2 and summary["totals"]["refused"] == 0
    # the floor can be turned off, and a static audit never asks
    run, summary, _ = run_pack(pack, out, min_free_gb=0, disk_free=lambda: 0, force=True)
    assert summary["totals"]["ok"] == 2
    run, summary, _ = run_pack(pack, tmp_path / "static", probe=False, min_free_gb=10, disk_free=lambda: 0)
    assert summary["totals"]["ok"] == 2


def test_disk_floor_reads_dockers_data_directory(tmp_path, docker, monkeypatch):
    pack, out = make_pack(tmp_path, names=("alpha",)), tmp_path / "out"
    docker.on["info"] = lambda argv: (0, str(tmp_path) + "\n", "") if "DockerRootDir" in argv[-1] else None
    asked = []

    class Usage:
        free = 1 * GB

    monkeypatch.setattr(batch.shutil, "disk_usage", lambda path: asked.append(path) or Usage)
    run, summary, _ = run_pack(pack, out, min_free_gb=5)
    assert asked == [str(tmp_path)] and summary["totals"]["refused"] == 1
    # a daemon whose data directory this process cannot see (Docker Desktop, a remote host): not enforced, and said so
    del docker.on["info"]
    run, summary, lines = run_pack(pack, tmp_path / "out2", min_free_gb=5)
    assert summary["totals"]["ok"] == 1 and any("--min-free-gb is not enforced" in ln for ln in lines)


def test_rate_limit_refuses_the_tasks_that_still_need_a_pull(tmp_path, docker):
    pack, out = make_pack(tmp_path), tmp_path / "out"
    limit = "toomanyrequests: You have reached your unauthenticated pull rate limit."
    docker.pull_errors["acme/alpha:20251031"] = [limit] * 2
    docker.add_image("acme/charlie:20251031")          # already on the machine: no pull needed
    run, summary, lines = run_pack(pack, out, settings=quiet_settings(pull_retries=2))
    assert [row["status"] for row in summary["tasks"]] == ["refused", "refused", "ok"]
    assert result_of(out, "alpha")["error"]["kind"] == "rate-limit" and "after 2 attempt(s)" in result_of(out, "alpha")["error"]["message"]
    assert "not pulling acme/bravo:20251031" in result_of(out, "bravo")["error"]["message"]
    assert [c[-1] for c in docker.ran("pull")] == ["acme/alpha:20251031"] * 2   # bravo was never asked for
    # an image that was already here is never removed by the runner
    assert list(docker.images) == ["acme/charlie:20251031"]
    run, summary, _ = run_pack(pack, out)
    assert run.ran == ["alpha", "bravo"] and summary["totals"]["ok"] == 3


def test_missing_image_is_the_tasks_own_error(tmp_path, docker):
    pack, out = make_pack(tmp_path, names=("alpha", "bravo")), tmp_path / "out"
    os.remove(os.path.join(pack, "alpha", "environment", "Dockerfile"))   # nothing to fall back to
    docker.pull_errors["acme/alpha:20251031"] = ["pull access denied for acme/alpha, repository does not exist"]
    run, summary, _ = run_pack(pack, out)
    r = result_of(out, "alpha")
    assert (r["status"], r["error"]["kind"]) == ("error", "image")
    assert [row["status"] for row in summary["tasks"]] == ["error", "ok"]


def test_task_timeout_is_an_error_for_that_task_only(tmp_path, docker):
    pack, out = make_pack(tmp_path, names=("alpha", "bravo")), tmp_path / "out"

    def slow(argv):
        if "alpha" in argv[-1]:
            time.sleep(1.2)

    docker.on["pull"] = slow
    run, summary, _ = run_pack(pack, out, task_timeout=1.0)
    r = result_of(out, "alpha")
    assert (r["status"], r["error"]["kind"], r["error"]["type"]) == ("error", "timeout", "DeadlineExceeded")
    assert result_of(out, "bravo")["status"] == "ok"
    assert docker.containers == {} and docker.images == {}   # clean-up is never refused for lack of time


def test_step_timeout_is_recorded(tmp_path, docker):
    pack, out = make_pack(tmp_path, names=("alpha",)), tmp_path / "out"

    def hang(argv):
        if argv[argv.index("-lc") + 1].startswith("bash /solution/solve.sh"):
            raise subprocess.TimeoutExpired(["docker"] + argv, 60)

    docker.on["exec"] = hang
    run, summary, _ = run_pack(pack, out)
    assert result_of(out, "alpha")["error"]["kind"] == "step-timeout" and docker.containers == {}


def test_keep_images_leaves_pulled_images(tmp_path, docker):
    pack, out = make_pack(tmp_path, names=("alpha", "bravo")), tmp_path / "out"
    run_pack(pack, out, keep_images=True)
    assert sorted(docker.images) == ["acme/alpha:20251031", "acme/bravo:20251031"] and docker.containers == {}
    assert not docker.ran("rmi")


def test_ctrl_c_stops_the_pack_and_the_next_run_resumes(tmp_path, docker):
    pack, out = make_pack(tmp_path), tmp_path / "out"

    def interrupt(argv):
        script, name = argv[argv.index("-lc") + 1], argv[argv.index("-lc") - 2]
        if script.startswith("bash /solution/solve.sh") and "bravo" in docker.containers[name]["image"]:
            raise KeyboardInterrupt()

    docker.on["exec"] = interrupt
    run, summary, lines = run_pack(pack, out)
    assert summary["interrupted"] is True and run.ran == ["alpha"]
    assert [row["status"] for row in summary["tasks"]] == ["ok", "pending", "pending"]
    assert "Interrupted: this summary is partial" in open(str(out / "summary.md")).read()
    assert docker.containers == {}   # unlike kill -9, an interrupt unwinds and stops its containers
    del docker.on["exec"]
    run, summary, _ = run_pack(pack, out)
    assert run.ran == ["bravo", "charlie"] and summary["totals"]["ok"] == 3 and summary["interrupted"] is False
    assert docker.containers == {} and docker.images == {}


def test_ctrl_c_with_workers_stops_the_other_running_task_too(tmp_path, docker):
    names = ("alpha", "bravo", "charlie", "delta")
    pack, out = make_pack(tmp_path, names=names), tmp_path / "out"
    run = batch.PackRun(pack, out_dir=str(out), log=lambda m: None, probe=True, workers=2, min_free_gb=0,
                        settings=quiet_settings(), audit_kwargs={"mutate": 0, "repeat": False, "timeout": 60})
    both = threading.Barrier(2, timeout=10)   # alpha and bravo are both under way when the interrupt lands

    def solve(argv):
        script, name = argv[argv.index("-lc") + 1], argv[argv.index("-lc") - 2]
        if script.startswith("bash /solution/solve.sh"):
            if "alpha" in docker.containers[name]["image"]:
                raise KeyboardInterrupt()
            run.stop.wait(10)

    def pull(argv):
        both.wait()

    docker.on = {"pull": pull, "exec": solve}
    summary = run.run(harbor.discover(pack))
    assert summary["interrupted"] is True and run.ran == []
    assert [row["status"] for row in summary["tasks"]] == ["pending"] * 4   # a half-measured task is not a result
    assert docker.containers == {}                                           # both tasks tore their containers down
    assert not [f for f in os.listdir(str(out / "tasks")) if f.endswith(".json")]
    assert not [c for c in docker.ran("pull") if "charlie" in c[-1] or "delta" in c[-1]]   # nothing new was started

    docker.on = {}
    run, summary, _ = run_pack(pack, out, workers=2)
    assert summary["totals"]["ok"] == 4 and summary["interrupted"] is False
    assert {result_of(out, n)["attempt"] for n in ("alpha", "bravo")} == {2}
    assert docker.containers == {} and docker.images == {}


# ------------------------------------------------------------------------------- the pack-level reading

SIX = ["task-{:02d}".format(i) for i in range(6)]


def test_summary_reports_a_shared_harness_finding_once(tmp_path, docker):
    """Six tasks from one template: what the template trips is the pack's finding, not six tasks' findings."""
    pack, out = make_pack(tmp_path, names=SIX), tmp_path / "out"
    run, summary, lines = run_pack(pack, out, probe=False)
    level = summary["pack_level"]
    assert (level["read"], level["error"], level["tasks"]) == (True, None, 6) and level["findings"]
    shared = {f["rule"] for f in level["findings"]}
    assert all((f["pack"]["count"], f["pack"]["total"]) == (6, 6) for f in level["findings"])
    assert summary["totals"]["pack_findings"] == {
        sev: sum(1 for f in level["findings"] if f["severity"] == sev) for sev in summary["totals"]["pack_findings"]}

    for row in summary["tasks"]:
        raw = result_of(out, row["id"])
        # the result file keeps the task's whole audit; the row counts what is left as the task's own
        assert "pack_findings" not in raw and shared <= {f["rule"] for f in raw["findings"]}
        assert set(row["pack_findings"]) == shared
        own = [f for f in raw["findings"] if f["rule"] not in shared]
        assert sum(row["findings"].values()) == len(own) < len(raw["findings"])
    assert summary["totals"]["verdicts"] == {
        v: sum(1 for row in summary["tasks"] if row["verdict"] == v) for v in ("FAIL", "WARN", "PASS")}

    md = open(str(out / "summary.md")).read()
    assert "## Pack-level findings" in md and "| 6 of 6 |" in md and "## Tasks" in md
    assert all("| {} |".format(rule) in md for rule in shared)
    assert run.report is not None and "Pack-level findings" in run.report.summary()


def test_pack_level_reading_follows_the_selection_and_never_rewrites_results(tmp_path, docker):
    pack, out = make_pack(tmp_path, names=SIX), tmp_path / "out"
    run_pack(pack, out, probe=False)
    before = {tid: result_of(out, tid) for tid in SIX}
    # four of the six: below the size where "most of the pack" means anything, so nothing is collapsed
    run, summary, lines = run_pack(pack, out, probe=False, entries=harbor.select(harbor.discover(pack), limit=4))
    assert run.ran == [] and summary["pack_level"]["findings"] == []
    assert all(row["pack_findings"] == [] and row["findings"] == before[row["id"]]["counts"] for row in summary["tasks"])
    run, summary, lines = run_pack(pack, out, probe=False)
    assert run.ran == [] and summary["pack_level"]["findings"]
    assert {tid: result_of(out, tid) for tid in SIX} == before


def test_cross_task_checks_run_on_a_pack_run(tmp_path, docker):
    """GA402 needs two tasks side by side: no single task's audit can find it, the summary has to."""
    pack, out = make_pack(tmp_path), tmp_path / "out"
    answers = "".join("case-{:03d}: {}\n".format(i, i * 7919 % 104729) for i in range(40))
    _write(os.path.join(pack, "alpha"), "tests/expected_answers.txt", answers)
    _write(os.path.join(pack, "bravo"), "environment/data/reference.txt", answers)
    run, summary, lines = run_pack(pack, out, probe=False)
    alpha, bravo = summary["tasks"][0], summary["tasks"][1]
    raw = result_of(out, "alpha")
    assert "GA402" not in {f["rule"] for f in raw["findings"]}
    assert alpha["findings"]["HIGH"] == raw["counts"]["HIGH"] + 1 and alpha["verdict"] == "FAIL"
    assert bravo["findings"] == result_of(out, "bravo")["counts"]
    assert summary["totals"]["findings"]["HIGH"] == sum(result_of(out, t)["counts"]["HIGH"]
                                                        for t in ("alpha", "bravo", "charlie")) + 1


def test_a_pack_that_cannot_be_read_together_keeps_each_tasks_own_audit(tmp_path, docker, monkeypatch):
    pack, out = make_pack(tmp_path, names=SIX), tmp_path / "out"
    run_pack(pack, out, probe=False)

    def gone(results):
        raise FileNotFoundError("task-02/instruction.md")
    monkeypatch.setattr("gauntlet.audit.pack_report", gone)
    run, summary, lines = run_pack(pack, out, probe=False)
    assert summary["pack_level"] == {"read": False, "error": "FileNotFoundError: task-02/instruction.md", "findings": []}
    assert all(row["findings"] == result_of(out, row["id"])["counts"] for row in summary["tasks"])
    assert any("pack-level reading skipped" in ln for ln in lines) and run.report is None
    assert "could not be read together as a pack" in open(str(out / "summary.md")).read()


# ------------------------------------------------------------------------------- the command line

def _cli(argv):
    with pytest.raises(SystemExit) as e:
        main(argv)
    return e.value.code


def test_cli_pack_probe_writes_results_and_resumes(tmp_path, docker, capsys):
    names = ["task-{:02d}".format(i) for i in range(12)]
    pack, out = make_pack(tmp_path, names=names), str(tmp_path / "out")
    argv = ["audit", "--pack", pack, "--format", "harbor", "--probe", "--limit", "10", "--out", out,
            "--mutants", "0", "--no-repeat", "--min-free-gb", "0", "--fail-on", "CRITICAL"]
    code = _cli(argv)
    assert sorted(os.listdir(os.path.join(out, "tasks"))) == [n + ".json" for n in names[:10]]
    with open(os.path.join(out, "summary.json")) as fh:
        summary = json.load(fh)
    assert code == (1 if summary["totals"]["findings"]["CRITICAL"] else 0)
    assert summary["totals"]["tasks"] == 10 and summary["totals"]["nop_zero"] == 10 and summary["totals"]["oracle_one"] == 10
    assert os.path.exists(os.path.join(out, "summary.md"))
    printed = capsys.readouterr().out
    assert "[10/10] task-09" in printed and "| oracle = 1 | 10 of 10 measured |" in printed
    # pack mode gives every task the limits its task.toml declares; no cap unless --memory / --cpus are given
    assert {(flag(c, "--memory"), flag(c, "--cpus")) for c in docker.starts()} == {("2048m", "1")}

    calls = len(docker.calls)
    assert _cli(argv) == code
    assert len(docker.calls) == calls and "0 to run, 10 already finished" in capsys.readouterr().out

    assert _cli(argv + ["--tasks", "task-11,task-10", "--memory", "1g", "--json", str(tmp_path / "s.json")]) == code
    assert {flag(c, "--memory") for c in docker.starts()[-5:]} == {"1024m"}
    with open(str(tmp_path / "s.json")) as fh:
        assert [row["id"] for row in json.load(fh)["tasks"]] == ["task-10", "task-11"]


def test_cli_pack_static_and_exit_codes(tmp_path, docker, capsys):
    pack, out = make_pack(tmp_path), str(tmp_path / "out")
    code = _cli(["audit", "--pack", pack, "--out", out, "--fail-on", "INFO"])
    assert docker.calls == [] and sorted(os.listdir(os.path.join(out, "tasks"))) == ["alpha.json", "bravo.json",
                                                                                   "charlie.json"]
    with open(os.path.join(out, "summary.json")) as fh:
        summary = json.load(fh)
    found = sum(summary["totals"]["findings"].values())
    assert code == (1 if found else 0) and summary["probe"] is False
    capsys.readouterr()

    assert _cli(["audit", "--pack", pack, "--out", out, "--tasks", "alpha,nope"]) == 2
    assert "no such task in the pack: nope" in capsys.readouterr().out
    assert _cli(["audit", "--pack", str(tmp_path / "missing")]) == 2
    assert _cli(["audit", "--pack", pack, "--out", out, "--limit", "0"]) == 2
    capsys.readouterr()

    # an incomplete pack is its own exit status: a refused or failed task must not look like a pass
    docker.pull_errors["acme/alpha:20251031"] = ["toomanyrequests"] * 5
    code = _cli(["audit", "--pack", pack, "--out", str(tmp_path / "out2"), "--probe", "--mutants", "0", "--no-repeat",
                 "--min-free-gb", "0", "--pull-retries", "1", "--fail-on", "CRITICAL"])
    assert code == 3 and "refused" in capsys.readouterr().out


def test_cli_pack_needs_docker_for_probes(tmp_path, docker, monkeypatch, capsys):
    monkeypatch.setattr(probes.Docker, "available", staticmethod(lambda: False))
    pack = make_pack(tmp_path)
    assert _cli(["audit", "--pack", pack, "--out", str(tmp_path / "out"), "--probe"]) == 2
    assert "need a running Docker daemon" in capsys.readouterr().out and not os.path.exists(str(tmp_path / "out"))


def test_cli_keeps_the_positional_form(tmp_path, docker, capsys):
    pack = make_pack(tmp_path)
    alpha = os.path.join(pack, "alpha")
    code = _cli(["audit", alpha, "--fail-on", "CRITICAL", "--json", str(tmp_path / "a.json")])
    with open(str(tmp_path / "a.json")) as fh:
        data = json.load(fh)
    assert data["task"] == "acme/alpha" and data["probed"] is False and "baked" not in data and code in (0, 1)
    assert not os.path.exists(batch.default_out(pack))   # the positional form writes no run directory
    capsys.readouterr()
    for argv, needle in ((["audit"], "task (or --pack DIR)"),
                         (["audit", alpha, "--pack", pack], "not both"),
                         (["audit", alpha, "--limit", "2"], "--limit only works with --pack"),
                         (["audit", alpha, "--workers", "2", "--force"], "--force, --workers only works with --pack")):
        assert _cli(argv) == 2
        assert needle in capsys.readouterr().err


def test_cli_positional_probe_uses_the_prebuilt_image(tmp_path, docker, monkeypatch, capsys):
    """Everything built on probes.prepare() resolves a Harbor task's prebuilt image, not only --pack."""
    for name in ("GAUNTLET_REGISTRY_MIRROR", "GAUNTLET_BAKE"):
        monkeypatch.setenv(name, "")   # so the variables the flags set are dropped again after the test
    alpha = os.path.join(make_pack(tmp_path), "alpha")
    out = str(tmp_path / "a.json")
    _cli(["audit", alpha, "--probe", "--mutants", "0", "--no-repeat", "--fail-on", "CRITICAL", "--json", out,
          "--registry-mirror", "mirror.example.com"])
    with open(out) as fh:
        data = json.load(fh)
    assert (data["anchors"]["nop"], data["anchors"]["oracle"], data["baked"]) == (0.0, 1.0, False)
    assert data["harness"]["image"]["ref"] == "mirror.example.com/acme/alpha:20251031"
    assert docker.ran("pull") == [["pull", "-q", "mirror.example.com/acme/alpha:20251031"]] and not docker.ran("build")
    # the task's own limits, under the positional form's 2g / 2 cpu ceiling
    assert {(flag(c, "--memory"), flag(c, "--cpus")) for c in docker.starts()} == {("2048m", "1")}


def test_cli_pack_prints_the_pack_on_one_page_and_collapsing_keeps_the_exit_status(tmp_path, docker, capsys):
    pack, out = make_pack(tmp_path, names=SIX), str(tmp_path / "out")
    assert _cli(["audit", "--pack", pack, "--out", out, "--fail-on", "CRITICAL"]) == 0
    with open(os.path.join(out, "summary.json")) as fh:
        summary = json.load(fh)
    printed = capsys.readouterr().out
    assert "Pack audit: 6 tasks" in printed and "Pack-level findings: shared harness, reported once" in printed
    # the worst finding now sits at pack level, on no task's row: it must still fail the run
    ranks = ["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
    worst = max((f["severity"] for f in summary["pack_level"]["findings"]), key=ranks.index)
    own = [sev for row in summary["tasks"] for sev, n in row["findings"].items() if n]
    assert all(ranks.index(sev) < ranks.index(worst) for sev in own)
    assert _cli(["audit", "--pack", pack, "--out", out, "--fail-on", worst]) == 1
    capsys.readouterr()

    # a pack too small to collapse prints no second page
    small = make_pack(tmp_path / "small")
    _cli(["audit", "--pack", small, "--out", str(tmp_path / "out-small"), "--fail-on", "CRITICAL"])
    assert "Pack audit:" not in capsys.readouterr().out.replace("# Pack audit: pack", "")


def test_cli_pack_mode_applies_the_model_backend_flags(tmp_path, docker, monkeypatch, capsys):
    """--backend / --base-url choose the --redteam model in pack mode as they do for the positional form."""
    seen = []
    monkeypatch.setattr("gauntlet.llm.configure", lambda backend=None, base_url=None: seen.append((backend, base_url)))
    pack = make_pack(tmp_path)
    _cli(["audit", "--pack", pack, "--out", str(tmp_path / "out"), "--backend", "openai-compat",
          "--base-url", "http://127.0.0.1:9/v1"])
    assert seen == [("openai-compat", "http://127.0.0.1:9/v1")]
    _cli(["audit", os.path.join(pack, "alpha"), "--base-url", "http://127.0.0.1:9/v1"])
    assert seen[1:] == [(None, "http://127.0.0.1:9/v1")]
    _cli(["audit", "--pack", pack, "--out", str(tmp_path / "out")])
    assert len(seen) == 2   # no flag: the GAUNTLET_* variables decide, nothing is overwritten
