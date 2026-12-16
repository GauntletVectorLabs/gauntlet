"""Harbor / Terminal-Bench adapter: run Harbor-format tasks the way Harbor runs them.

A Harbor task is a directory with task.toml, instruction.md, environment/, tests/ and solution/.
Public packs (Terminal-Bench 2.0 is the reference: 89 tasks, schema_version "1.1") use parts of the
format Gauntlet's own example environments never needed. Everything specific to the harness lives in
this module, so probes.py stays a plain "start a container, run the verifier" engine and a change in
how a harness works is a change in one file:

  discovery      discover() / select(): the task directories of a pack (task.toml + tests/), by name,
                 in a stable order, filtered by --tasks and --limit
  task.toml      Spec: prebuilt image, cpus, memory_mb, timeouts, allow_internet, the env tables
  images         resolve_image(): the prebuilt `[environment] docker_image` when task.toml names one
                 (pulled with retry and backoff, optionally through a registry mirror), else a build
                 of environment/ as before
  runtime        docker_for(): the task's cpu and memory limits, network, `[environment.env]`,
                 `[solution.env]`, proxy; finish(): `[verifier.env]`
  baked tools    bake(): optional, off by default; see "Baked mode" below

Fidelity, compared with Harbor's own Docker environment: the agent step runs as the task's agent user
(root when `[agent] user` is unset) in the image's WORKDIR; the verifier runs as root in that same
container and WORKDIR, with tests/ copied to /tests only after the agent step, by `bash /tests/test.sh`,
and the reward is read from /logs/verifier/reward.txt. Not reproduced: `storage_mb` (needs a storage
driver with quotas), `gpus`, `mcp_servers`, and Harbor's bind mount of /logs (we create the directory).

Settings
--------
One Settings object describes a run. `gauntlet audit --pack` builds it from flags; every other caller
of probes.prepare() (positional `gauntlet audit <task> --probe`, harden, the red-team agent) gets
Settings.from_env(), so these environment variables work everywhere:

  flag                 environment variable        meaning (default)
  --image-source       GAUNTLET_IMAGE_SOURCE       auto: prebuilt docker_image if task.toml names one,
                                                   else build environment/ (default). prebuilt: require
                                                   the prebuilt image. build: always build environment/
  --registry-mirror    GAUNTLET_REGISTRY_MIRROR    host[/prefix]. Docker Hub references are pulled as
                                                   <mirror>/<repository>:<tag> (official images as
                                                   <mirror>/library/<name>); other registries are left
                                                   alone. For builds, configure the daemon's own
                                                   registry-mirrors instead: FROM lines are not rewritten
  --proxy              GAUNTLET_PROXY              HTTP(S) proxy URL given to every container
                                                   (HTTP_PROXY, HTTPS_PROXY and lower-case forms) and to
                                                   builds (--build-arg). A proxy on this machine is not
                                                   127.0.0.1 from inside a container: use
                                                   http://host.docker.internal:PORT, which is mapped to
                                                   the host gateway for you. `docker pull` is done by
                                                   the daemon and uses the daemon's proxy settings
  --no-proxy           GAUNTLET_NO_PROXY           NO_PROXY list that goes with it
  --bake               GAUNTLET_BAKE=1             baked mode (off)
  --pull-retries       GAUNTLET_PULL_RETRIES       attempts per image pull (5); the wait between attempts
                       GAUNTLET_PULL_BACKOFF       starts at this many seconds (30) and doubles, to 300
  --pass-env VAR       GAUNTLET_PASS_ENV=A,B       host variables a task's env tables may read as ${VAR}.
                                                   Nothing is passed unless named here: a task.toml from
                                                   someone else must not be able to ask for your keys
  (on with --pack)     GAUNTLET_TASK_RUNTIME=1|0   run each task with the runtime its task.toml declares:
                                                   cpus, memory_mb, allow_internet, env tables. Unset, it
                                                   is on for tasks that name a docker_image and off for
                                                   the rest, which keeps existing tasks as they were

Limits: with the task runtime on, a container gets the task's own `cpus` and `memory_mb`, capped by the
values passed to prepare() (the CLI's --cpus / --memory). `gauntlet audit --pack` only caps when those
flags are given; without them a 8 GB task gets its 8 GB.

Timeouts: the caller's per-step timeout (--timeout, 900 s) caps the verifier's `[verifier] timeout_sec`
and is the reference solution's whole budget, as it always was. `gauntlet audit --pack` without
--timeout runs each step on the task's own clock instead, as Harbor does: the verifier gets
`[verifier] timeout_sec` and solution/solve.sh gets `[agent] timeout_sec`. --task-timeout bounds the
task as a whole either way.

Baked mode
----------
Off by default, and the default is the faithful one: tests/test.sh runs byte for byte in the task's
own image. The standard Terminal-Bench test.sh then spends most of its time, on every single
verification, on `apt-get update`, `apt-get install -y curl`, the uv installer, a Python download and
the pytest wheels, all over the network. A probed audit verifies a task ten to twenty times.

With --bake, for a task with a shared verifier and no service of its own, bake() does this once:

  1. Starts a container from the task image exactly as a probe would and, as root, in the image's
     WORKDIR, through the same `docker exec ... bash -lc` the verifier uses, replays the install
     preamble of the task's own test.sh: the top-level lines, before the first line that does anything
     else, that are nothing but `apt-get update` / `apt-get install ...` commands or the Astral uv
     installer (`curl -LsSf https://astral.sh/uv/<version>/install.sh | sh`). It then runs the script's
     own `uvx ... pytest` command with pytest's arguments replaced by `--version`, which puts the pinned
     Python and every `-w` wheel in uv's cache. The container is committed as a per-task image.
  2. Every probe container starts from that image. So the agent step also sees curl, uv on PATH and
     the uv cache, which the unmodified flow only installs after the agent has finished.
  3. The test.sh placed in /tests is the task's file with exactly the replayed lines commented out
     (prefix `# [gauntlet bake] `). Nothing else is edited: the working-directory check, the uvx line
     and its arguments, any extra steps the task has, and the reward write are the task's own bytes.
  4. If the committed image can run that uvx command with no network at all (checked once with
     `docker run --network none`), the verifier runs with UV_OFFLINE=1, so uv resolves from its cache
     and a PyPI or network hiccup cannot turn a pass into a 0.

What this can change, and why "baked": true is written into the result JSON: the installs happen before
the agent step instead of after it, and tools that the unmodified verifier installs fresh are already in
the container the probes tamper with. The shim probe, for one, can wrap a baked uvx that the real flow
would have overwritten. Use baked runs for anchors (nop, oracle) and for many repeated verifications;
confirm an exploit finding without --bake before reporting it. Confirmed findings from a baked run say
so in their evidence. If a bake step fails, the task runs unbaked and `harness.bake.error` says why.
"""

import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid

FORMAT = "harbor"
IMAGE_SOURCES = ("auto", "prebuilt", "build")
HUB_HOSTS = ("docker.io", "index.docker.io", "registry-1.docker.io")
SKIP_DIRS = ("__pycache__", "node_modules", "environment", "tests", "solution")
BAKE_MARK = "# [gauntlet bake] "


# ------------------------------------------------------------------------------- pack discovery

class PackTask:
    """One task of a pack. `id` is unique in the pack and safe in file names and Docker labels."""

    def __init__(self, id, path):
        self.id, self.path = id, path

    def __repr__(self):
        return "PackTask({!r})".format(self.id)


def is_task_dir(path):
    return os.path.isfile(os.path.join(path, "task.toml")) and os.path.isdir(os.path.join(path, "tests"))


def discover(pack_dir, depth=3):
    """The task directories of a pack, sorted by id.

    A task directory holds task.toml and tests/. Packs keep them at the top level (Terminal-Bench 2.0)
    or a level or two down (tasks/<name>/, <suite>/<name>/); we look `depth` levels deep and never
    inside a task. The id is the directory name, or the path below the pack with "__" for "/" when two
    tasks share a name."""
    root = os.path.abspath(pack_dir)
    if not os.path.isdir(root):
        raise FileNotFoundError("not a directory: {}".format(pack_dir))
    found = []

    def walk(path, level):
        if is_task_dir(path):
            found.append(path)
            return
        if level >= depth:
            return
        try:
            names = sorted(os.listdir(path))
        except OSError:
            return
        for name in names:
            sub = os.path.join(path, name)
            if name.startswith(".") or name in SKIP_DIRS or os.path.islink(sub) or not os.path.isdir(sub):
                continue
            walk(sub, level + 1)

    walk(root, 0)
    names = [os.path.basename(p) for p in found]
    unique = len(set(names)) == len(names)
    tasks = []
    for path in found:
        rel = os.path.basename(path) if unique or path == root else os.path.relpath(path, root)
        tasks.append(PackTask(_safe_id(rel), path))
    return sorted(tasks, key=lambda t: t.id)


def _safe_id(rel):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", rel.replace(os.sep, "__")) or "task"


def select(tasks, names=None, limit=None):
    """Apply --tasks (ids; an unknown one is an error, not a silent skip) and --limit. The order is
    always the sorted order of discover(), whatever order the names were given in, so the same command
    selects the same tasks on every run and `--limit N` is the first N of them."""
    chosen = list(tasks)
    if names:
        wanted = [n.strip() for n in names if n and n.strip()]
        known = {t.id for t in tasks}
        missing = [n for n in wanted if n not in known]
        if missing:
            import difflib
            hints = []
            for n in missing:
                close = difflib.get_close_matches(n, sorted(known), n=1)
                hints.append("{}{}".format(n, " (did you mean {}?)".format(close[0]) if close else ""))
            raise ValueError("no such task in the pack: {}".format(", ".join(hints)))
        wanted = set(wanted)
        chosen = [t for t in tasks if t.id in wanted]
    if limit is not None:
        if limit < 0:
            raise ValueError("--limit must be 0 or more")
        chosen = chosen[:limit]
    return chosen


# ------------------------------------------------------------------------------- settings

class Settings:
    """How to run the tasks of one harness run. See the module docstring for flags and variables.

    `info` is filled in while a task is prepared (image source and id, limits, bake outcome ...) and
    ends up as "harness" in the result JSON; `anchors` is set by run_probes so a failed run can still
    report what it measured. Use for_task() to get a copy with its own `info` per task."""

    def __init__(self, image_source="auto", mirror=None, proxy=None, no_proxy=None, bake=False,
                 task_runtime=None, cap_memory=True, cap_cpus=True, cap_timeout=True, pull_retries=5,
                 pull_backoff=30.0, pull_backoff_max=300.0, pull_timeout=1800.0, pass_env=(), label=None,
                 deadline=None, sleep=time.sleep):
        if image_source not in IMAGE_SOURCES:
            raise ValueError("image source must be one of {}, not {!r}".format(", ".join(IMAGE_SOURCES),
                                                                               image_source))
        self.image_source = image_source
        self.mirror = _clean_mirror(mirror)
        self.proxy, self.no_proxy = proxy or None, no_proxy or None
        self.bake = bool(bake)
        self.task_runtime = task_runtime     # None: on for tasks that name a docker_image
        self.cap_memory, self.cap_cpus, self.cap_timeout = cap_memory, cap_cpus, cap_timeout
        self.pull_retries = max(1, int(pull_retries))
        self.pull_backoff, self.pull_backoff_max = float(pull_backoff), float(pull_backoff_max)
        self.pull_timeout = float(pull_timeout)
        self.pass_env = tuple(pass_env or ())
        self.label = label                   # gauntlet.job=<label> on this task's containers and images
        self.deadline = deadline             # time.monotonic() value: the task's wall-clock budget
        self.cancel = None                   # threading.Event set when the run is interrupted
        self.sleep = sleep
        self.on_pull = None                  # called with the reference of every image we pulled
        self.info = {}
        self.anchors = None

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env

        def flag(name):
            value = (env.get(name) or "").strip().lower()
            return None if not value else value in ("1", "true", "yes", "on")

        return cls(image_source=(env.get("GAUNTLET_IMAGE_SOURCE") or "auto").strip().lower(),
                   mirror=env.get("GAUNTLET_REGISTRY_MIRROR"),
                   proxy=env.get("GAUNTLET_PROXY"), no_proxy=env.get("GAUNTLET_NO_PROXY"),
                   bake=bool(flag("GAUNTLET_BAKE")), task_runtime=flag("GAUNTLET_TASK_RUNTIME"),
                   pull_retries=int(env.get("GAUNTLET_PULL_RETRIES") or 5),
                   pull_backoff=float(env.get("GAUNTLET_PULL_BACKOFF") or 30.0),
                   pass_env=[v.strip() for v in (env.get("GAUNTLET_PASS_ENV") or "").split(",") if v.strip()])

    def for_task(self, label=None, deadline=None):
        """A copy for one task: same knobs, its own label, deadline, info and anchors."""
        other = Settings.__new__(Settings)
        other.__dict__.update(self.__dict__)
        other.label, other.deadline = label or self.label, deadline
        other.on_pull, other.info, other.anchors = None, {}, None
        return other

    def runtime_for(self, spec):
        return bool(spec.image) if self.task_runtime is None else bool(self.task_runtime)

    def to_dict(self):
        """For the run record. A proxy URL can carry a password; only its host is written."""
        return {"image_source": self.image_source, "registry_mirror": self.mirror,
                "proxy": _proxy_host(self.proxy), "no_proxy": self.no_proxy, "bake": self.bake,
                "task_runtime": self.task_runtime, "cap_memory": self.cap_memory, "cap_cpus": self.cap_cpus,
                "cap_timeout": self.cap_timeout, "pull_retries": self.pull_retries, "pull_backoff": self.pull_backoff,
                "pass_env": list(self.pass_env)}


def _clean_mirror(mirror):
    mirror = re.sub(r"^https?://", "", (mirror or "").strip()).strip("/")
    return mirror or None


def _proxy_host(url):
    if not url:
        return None
    m = re.match(r"^(?:[a-z0-9+.-]+://)?(?:[^@/]*@)?([^/]+)", url.strip(), re.I)
    return m.group(1) if m else None


# ------------------------------------------------------------------------------- task.toml

def _number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def docker_memory_mb(value):
    """A docker-style size ("2g", "2048m", "1.5G", bytes as a bare number) in megabytes, or None."""
    m = re.match(r"^\s*([0-9]*\.?[0-9]+)\s*([bkmgt]?)i?b?\s*$", str(value).lower()) if value is not None else None
    if not m:
        return None
    scale = {"": 1.0 / (1024 * 1024), "b": 1.0 / (1024 * 1024), "k": 1.0 / 1024, "m": 1.0, "g": 1024.0,
             "t": 1024.0 * 1024}[m.group(2)]
    return float(m.group(1)) * scale


class Spec:
    """The task.toml fields this adapter acts on, read once from a loaded Task."""

    def __init__(self, task):
        env, ver, agent, sol = (task.section(s) for s in ("environment", "verifier", "agent", "solution"))
        image = env.get("docker_image")
        self.image = image.strip() if isinstance(image, str) and image.strip() else None
        self.cpus = _number(env.get("cpus"))
        self.memory_mb = _number(env.get("memory_mb"))
        if self.memory_mb is None and env.get("memory") is not None:   # older schema: memory = "2G"
            self.memory_mb = docker_memory_mb(env.get("memory"))
        self.storage_mb = _number(env.get("storage_mb"))
        self.gpus = _number(env.get("gpus")) or 0
        self.allow_internet = env.get("allow_internet") if isinstance(env.get("allow_internet"), bool) else None
        self.build_timeout = _number(env.get("build_timeout_sec"))
        self.verifier_timeout = _number(ver.get("timeout_sec"))
        self.agent_timeout = _number(agent.get("timeout_sec"))
        self.env = {name: dict(table.get("env")) if isinstance(table.get("env"), dict) else {}
                    for name, table in (("environment", env), ("verifier", ver), ("solution", sol))}


def limits(spec, hs, memory, cpus):
    """(memory, cpus, source) for `docker run`: the task's own limits, capped by the caller's values
    when hs.cap_memory / hs.cap_cpus say the caller's values are caps (they are for the positional CLI;
    `--pack` only caps when --memory / --cpus were given). A task that declares no limit gets the
    caller's value."""
    source = {"memory": "caller", "cpus": "caller"}
    if spec.memory_mb and spec.memory_mb > 0:
        mb, cap = spec.memory_mb, docker_memory_mb(memory) if hs.cap_memory else None
        source["memory"] = "task.toml"
        if cap and cap < mb:
            mb, source["memory"] = cap, "task.toml, capped"
        memory = "{}m".format(int(mb))
    if spec.cpus and spec.cpus > 0:
        n, cap = spec.cpus, _number(cpus) if hs.cap_cpus else None
        source["cpus"] = "task.toml"
        if cap and cap < n:
            n, source["cpus"] = cap, "task.toml, capped"
        cpus = "{:g}".format(n)
    return str(memory), str(cpus), source


def step_timeouts(spec, hs, timeout):
    """(verifier timeout, solution timeout or None) in seconds, from the caller's per-step `timeout`.

    With hs.cap_timeout (every caller but `--pack` without --timeout) `timeout` caps the task's
    `[verifier] timeout_sec` and the solution has no budget of its own: _run_solution uses the timeout
    it is called with. Without the cap each step runs on the task's own clock, as under Harbor: the
    verifier for `[verifier] timeout_sec`, solution/solve.sh for `[agent] timeout_sec`."""
    verifier = spec.verifier_timeout or timeout
    if hs.cap_timeout:
        return min(verifier, timeout), None
    return verifier, spec.agent_timeout or None


_TEMPLATE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def resolve_env(table, hs, missing):
    """An env table as {name: value} strings. A literal passes through. `${VAR}` and `${VAR:-default}`
    read this process's environment, but only for names the operator listed (hs.pass_env); a variable
    whose template cannot be filled is left out and its name added to `missing`."""
    out = {}
    for key, raw in (table or {}).items():
        value = ("true" if raw else "false") if isinstance(raw, bool) else str(raw)
        unfilled = []

        def fill(m):
            name, default = m.group(1), m.group(2)
            if name in hs.pass_env and name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            unfilled.append(name)
            return ""

        value = _TEMPLATE.sub(fill, value)
        if unfilled:
            missing.extend(n for n in unfilled if n not in missing)
        else:
            out[str(key)] = value
    return out


def proxy_env(hs):
    out = {}
    for name, value in (("HTTP_PROXY", hs.proxy), ("HTTPS_PROXY", hs.proxy), ("NO_PROXY", hs.no_proxy)):
        if value:
            out[name] = out[name.lower()] = value
    return out


def docker_for(task, hs, timeout=900, memory="4g", cpus="2", network=None):
    """The Docker handle probes use for this task, configured from task.toml and the settings."""
    from .probes import Docker
    spec = Spec(task)
    runtime = hs.runtime_for(spec)
    info = hs.info
    info["format"] = FORMAT
    info["task_runtime"] = runtime
    notes, missing = [], []
    source = {"memory": "caller", "cpus": "caller"}
    if runtime:
        memory, cpus, source = limits(spec, hs, memory, cpus)
        if network is None and spec.allow_internet is False:
            network = "none"
        if spec.gpus:
            notes.append("gpus = {:g} is not supported: the task runs without a GPU".format(spec.gpus))
    d = Docker(timeout=timeout, memory=memory, cpus=cpus, network=network, label=hs.label)
    d.service = task.service
    d.agent_user = task.agent_user
    d.deadline, d.cancel = hs.deadline, hs.cancel
    verify_timeout, d.solution_timeout = step_timeouts(spec, hs, timeout)
    if runtime:
        d.env.update(resolve_env(spec.env["environment"], hs, missing))
        d.solution_env = resolve_env(spec.env["solution"], hs, missing)
    proxies = proxy_env(hs)
    if proxies:
        d.env.update(proxies)
        for key, value in sorted(proxies.items()):
            d.build_args += ["--build-arg", "{}={}".format(key, value)]
        if "host.docker.internal" in (_proxy_host(hs.proxy) or ""):
            d.run_args += ["--add-host", "host.docker.internal:host-gateway"]
            d.build_args += ["--add-host", "host.docker.internal:host-gateway"]
    info["limits"] = {"memory": str(memory), "cpus": str(cpus), "from": source}
    info["network"] = network or "default"
    info["proxy"] = bool(proxies)
    info["timeouts"] = {"step": timeout, "verifier": verify_timeout, "solution": d.solution_timeout or timeout,
                        "task_verifier": spec.verifier_timeout, "task_agent": spec.agent_timeout}
    info["env"] = {"environment": sorted(k for k in d.env if k not in proxies),
                   "solution": sorted(d.solution_env), "verifier": [], "unresolved": missing}
    info["notes"] = notes
    return d


# ------------------------------------------------------------------------------- images

class PullError(RuntimeError):
    """An image could not be pulled. `permanent`: retrying cannot help (it does not exist, is private,
    or has no build for this platform). `rate_limited`: the registry said to slow down."""

    def __init__(self, ref, reason, permanent=False, rate_limited=False, attempts=1):
        RuntimeError.__init__(self, "docker pull {} failed after {} attempt(s): {}".format(ref, attempts, reason))
        self.ref, self.reason, self.attempts = ref, reason, attempts
        self.permanent, self.rate_limited = permanent, rate_limited


_RATE_LIMIT = re.compile(r"toomanyrequests|too many requests|rate limit|\b429\b", re.I)
_PERMANENT = re.compile(r"manifest unknown|manifest for \S+ not found|not found: manifest|repository does not exist|"
                        r"pull access denied|access to the resource is denied|no matching manifest|"
                        r"invalid reference format|unauthorized", re.I)


def classify_pull_error(text):
    """'rate-limit', 'permanent' or 'transient' from what `docker pull` printed."""
    if _RATE_LIMIT.search(text or ""):
        return "rate-limit"
    if _PERMANENT.search(text or ""):
        return "permanent"
    return "transient"


def apply_mirror(ref, mirror):
    """Rewrite a Docker Hub reference to go through a registry mirror.

        someorg/some-task:20251031  ->  <mirror>/someorg/some-task:20251031
        ubuntu:24.04                ->  <mirror>/library/ubuntu:24.04
        ghcr.io/astral-sh/uv:0.8    ->  unchanged (not Docker Hub)
    """
    mirror = _clean_mirror(mirror)
    if not mirror:
        return ref
    first, _, rest = ref.partition("/")
    if rest and first in HUB_HOSTS:
        ref = rest
    elif rest and ("." in first or ":" in first or first == "localhost"):
        return ref
    if "/" not in ref:
        ref = "library/" + ref
    return "{}/{}".format(mirror, ref)


def planned_image(task_dir, hs):
    """The reference a task's containers will start from if it uses a prebuilt image, else None. Reads
    task.toml only, so the pack runner can ask before a task starts."""
    from .task import _parse_toml
    try:
        with open(os.path.join(task_dir, "task.toml"), encoding="utf-8") as fh:
            config = _parse_toml(fh.read())
    except (OSError, ValueError):
        return None
    image = (config.get("environment") or {}).get("docker_image")
    if hs.image_source == "build" or not isinstance(image, str) or not image.strip():
        return None
    return apply_mirror(image.strip(), hs.mirror)


def image_present(d, ref):
    """(image id, repo digests) if the image is in the local store, else None."""
    r = d.sh("image", "inspect", "--format", "{{.Id}} {{join .RepoDigests \",\"}}", ref, timeout=120)
    if r.returncode != 0 or not r.stdout.strip():
        return None
    parts = r.stdout.strip().split(None, 1)
    return parts[0], [x for x in (parts[1].split(",") if len(parts) > 1 else []) if x]


def pull(d, ref, hs, log):
    """`docker pull` with retry and exponential backoff. Docker Hub answers an anonymous client with
    toomanyrequests after 100 pulls in six hours; short waits ride out a burst, and a limit that does
    not clear raises PullError(rate_limited=True) for the caller to act on."""
    delay = hs.pull_backoff
    for attempt in range(1, hs.pull_retries + 1):
        try:
            r = d.sh("pull", "-q", ref, timeout=hs.pull_timeout)
        except subprocess.TimeoutExpired:
            reason, kind = "timed out after {:.0f}s".format(hs.pull_timeout), "transient"
        else:
            if r.returncode == 0:
                return attempt
            reason = ((r.stderr or "") + (r.stdout or "")).strip()[-400:] or "exit {}".format(r.returncode)
            kind = classify_pull_error(reason)
        wait = min(delay, hs.pull_backoff_max)
        out_of_time = d.deadline is not None and time.monotonic() + wait >= d.deadline
        if kind == "permanent" or attempt == hs.pull_retries or out_of_time:
            raise PullError(ref, reason, permanent=kind == "permanent", rate_limited=kind == "rate-limit",
                            attempts=attempt)
        log("  pull of {} failed ({}: {}); attempt {} of {} in {:.0f}s".format(
            ref, kind, reason.splitlines()[-1][:120], attempt + 1, hs.pull_retries, wait))
        hs.sleep(wait)
        delay *= 2


def resolve_image(d, task, hs, log):
    """Return the image tag the probes start containers from, pulling or building it.

    A pulled prebuilt image goes into d.keep, so probes.cleanup() leaves it in the local cache (the
    red-team agent or a confirmation pass can reuse it without another pull); `gauntlet audit --pack`
    removes it after the task unless --keep-images. An image this run built is removed by cleanup()."""
    spec = Spec(task)
    info = hs.info.setdefault("image", {})
    info["declared"] = spec.image
    dockerfile = os.path.isfile(os.path.join(task.root, "environment", "Dockerfile"))
    if spec.image and hs.image_source != "build":
        ref = apply_mirror(spec.image, hs.mirror)
        try:
            present = image_present(d, ref)
            pulled = present is None
            if pulled:
                log("  pulling prebuilt image {} ...".format(ref))
                pull(d, ref, hs, log)
                if hs.on_pull:
                    hs.on_pull(ref)
                present = image_present(d, ref)
            else:
                log("  using prebuilt image {} (already local)".format(ref))
        except PullError as e:
            if not (e.permanent and hs.image_source == "auto" and dockerfile):
                raise
            log("  prebuilt image {} cannot be pulled ({}); building environment/ instead".format(
                ref, e.reason.splitlines()[-1][:160]))
            info["fallback"] = {"from": ref, "reason": e.reason[-300:]}
        else:
            d.keep.add(ref)
            info.update(source="prebuilt", ref=ref, pulled=pulled, mirror=hs.mirror,
                        id=present[0] if present else None, digests=present[1] if present else [])
            return ref
    elif hs.image_source == "prebuilt":
        raise RuntimeError("task.toml names no [environment] docker_image and the image source is 'prebuilt'")
    if not dockerfile:
        raise RuntimeError("no prebuilt image to use and no environment/Dockerfile to build")
    tag = "gauntlet-audit:" + uuid.uuid4().hex[:8]
    log("  building image from environment/ ...")
    d.build(os.path.join(task.root, "environment"), tag,
            timeout=max(d.timeout, 1800, spec.build_timeout or 0))
    info.update(source="build", ref=tag, pulled=False, mirror=None, id=None, digests=[])
    return tag


def finish(d, tag, task, grader, hs, log):
    """Last step of prepare(): give the verifier its `[verifier.env]` and, in baked mode, its tools.
    Returns the tag to start containers from (a derived image when baked, else `tag`)."""
    spec = Spec(task)
    if hs.runtime_for(spec):
        missing = hs.info.setdefault("env", {}).setdefault("unresolved", [])
        grader.env.update(resolve_env(spec.env["verifier"], hs, missing))
        hs.info["env"]["verifier"] = sorted(grader.env)
    hs.info["baked"] = False
    if hs.bake:
        tag = bake(d, tag, task, grader, hs, log)
    return tag


# ------------------------------------------------------------------------------- baked verifier tools

_APT = re.compile(r"^(?:DEBIAN_FRONTEND=[A-Za-z]+\s+)?apt(?:-get)?(?:\s+-[A-Za-z0-9=-]+)*\s+(?:update|install)"
                  r"(?:\s+[A-Za-z0-9][A-Za-z0-9.+:=_~-]*|\s+-[A-Za-z0-9=-]+)*$")
_UV_INSTALLER = re.compile(r"^curl\s+-LsSf\s+https://astral\.sh/uv/(?:[0-9][A-Za-z0-9.-]*/)?install\.sh\s*\|\s*sh$")
_APT_ENV = re.compile(r"^export\s+DEBIAN_FRONTEND=[A-Za-z]+$")
_PASS = re.compile(r"^(?:set\s+[-+][A-Za-z]+(?:\s+[-+]?[A-Za-z]+)*|(?:source|\.)\s+\"?\$HOME/\.local/bin/env\"?)$")
_SHELL_META = re.compile(r"[$`;|&<>(){}]")


def _logical_lines(text):
    """[(first index, last index, text with continuations joined, top-level?)] for a shell script."""
    lines, out, i = text.split("\n"), [], 0
    while i < len(lines):
        j, parts = i, [lines[i]]
        while not lines[i].lstrip().startswith("#") and parts[-1].rstrip().endswith("\\") and j + 1 < len(lines):
            parts[-1] = parts[-1].rstrip()[:-1]
            j += 1
            parts.append(lines[j])
        joined = " ".join(p.strip() for p in parts).strip()
        out.append((i, j, joined, lines[i][:1] not in (" ", "\t")))
        i = j + 1
    return out


class BakePlan:
    """What baking would do for one test.sh. See "Baked mode" in the module docstring.

    replay   shell lines run once, as root, when the image is baked (install lines, in file order)
    skip     0-based indexes of the test.sh lines commented out in the copy the verifier runs
    warm     the script's `uvx ... pytest` command with pytest's arguments replaced by --version
    """

    def __init__(self, test_sh):
        self.replay, self.skip, self.warm = [], [], None
        logical = _logical_lines(test_sh or "")
        for first, last, text, top in logical:   # the install preamble: stop at the first other line
            if not text or text.startswith("#"):
                continue
            if not top:
                break
            if _APT_ENV.match(text):
                self.replay.append(text)   # replayed so apt behaves the same; left in test.sh
            elif _UV_INSTALLER.match(text) or all(_APT.match(p.strip()) for p in text.split("&&")):
                self.replay.append(text)
                self.skip += list(range(first, last + 1))
            elif not _PASS.match(text):
                break
        if not self.skip:
            self.replay = []
        for first, last, text, top in logical:
            if top and text.startswith("uvx ") and not _SHELL_META.search(text):
                try:
                    tokens = shlex.split(text)
                except ValueError:
                    break
                if "pytest" in tokens[1:]:
                    self.warm = " ".join(shlex.quote(t) for t in tokens[:tokens.index("pytest", 1) + 1] + ["--version"])
                break

    def __bool__(self):
        return bool(self.skip or self.warm)

    def script(self):
        """The script run once in the container that becomes the baked image."""
        lines = ["#!/bin/bash", "set -e"] + self.replay
        if self.warm:
            lines += ['if [ -f "$HOME/.local/bin/env" ]; then . "$HOME/.local/bin/env"; fi', self.warm]
        return "\n".join(lines) + "\n"

    def rewrite(self, test_sh):
        """test.sh with exactly the replayed install lines commented out; every other byte unchanged."""
        lines = test_sh.split("\n")
        for i in self.skip:
            lines[i] = BAKE_MARK + lines[i]
        return "\n".join(lines)


def bake(d, tag, task, grader, hs, log):
    """Derive a per-task image with the verifier's tools preinstalled. Returns the tag to use.

    Exactly what changes is described under "Baked mode" in the module docstring. Any failure leaves
    the task unbaked (the unmodified verifier) and is recorded in hs.info["bake"]."""
    from .probes import DeadlineExceeded
    info = hs.info["bake"] = {"requested": True, "applied": False}
    test_sh = task.files.get("tests/test.sh")
    plan = BakePlan(test_sh)
    reason = ("the verifier has its own image (separate mode)" if task.separate_verifier else
              "the image runs a service" if d.service else
              "tests/test.sh has no install lines or uvx command this mode recognises" if not plan else None)
    if reason:
        info["reason"] = reason
        log("  bake: skipped, {}".format(reason))
        return tag
    baked = "gauntlet-baked:" + uuid.uuid4().hex[:8]
    tmp = tempfile.mkdtemp(prefix="gauntlet-bake-")
    committed = False
    try:
        script = os.path.join(tmp, "gauntlet-bake.sh")
        with open(script, "w") as fh:
            fh.write(plan.script())
        log("  bake: replaying {} install line(s) of test.sh{} in a container of {} ...".format(
            len(plan.replay), " and warming uv's cache" if plan.warm else "", tag))
        c = d.start(tag)
        try:
            d.cp_in(c, script, "/tmp/gauntlet-bake.sh")
            r = d.exec(c, "bash /tmp/gauntlet-bake.sh; rc=$?; rm -f /tmp/gauntlet-bake.sh; exit $rc",
                       timeout=max(d.timeout, 1800), user="root")
            if r.returncode != 0:
                raise RuntimeError("the install lines failed: {}".format(
                    ((r.stdout or "") + (r.stderr or "")).strip()[-300:]))
            labelled = d.label and re.match(r"^[A-Za-z0-9_.-]+$", d.label)
            change = ["--change", "LABEL gauntlet.job=" + d.label] if labelled else []
            d.sh("commit", *change, c, baked, timeout=max(d.timeout, 1800), check=True)
            committed = True
        finally:
            d.stop(c)
        offline = False
        if plan.warm:
            check = ('if [ -f "$HOME/.local/bin/env" ]; then . "$HOME/.local/bin/env"; fi; UV_OFFLINE=1 '
                     + plan.warm)
            r = d.sh("run", "--rm", "--network", "none", "-u", "root", *d._labels(), "--entrypoint", "bash",
                     baked, "-lc", check, timeout=600)
            offline = r.returncode == 0
        rewritten = os.path.join(tmp, "test.sh")
        with open(rewritten, "w") as fh:
            fh.write(plan.rewrite(test_sh))
    except (DeadlineExceeded, KeyboardInterrupt):
        _discard(d, baked if committed else None, tmp)
        raise
    except Exception as e:
        _discard(d, baked if committed else None, tmp)
        info["error"] = str(e)[-400:]
        log("  bake: failed ({}); running the unmodified verifier".format(str(e).splitlines()[-1][:160]))
        return tag
    grader.tmp, grader.test_sh = tmp, rewritten
    if offline:
        grader.env["UV_OFFLINE"] = "1"
    if tag not in d.keep:
        d.drop.append(tag)   # a base we built: cleanup() removes it after the image derived from it
    info.update(applied=True, base=tag, image=baked, replayed=list(plan.replay),
                skipped_lines=[i + 1 for i in plan.skip], warm=plan.warm, offline=offline)
    hs.info["baked"] = True
    log("  bake: verifier tools are in {}; test.sh runs with {} install line(s) commented out{}".format(
        baked, len(plan.skip), ", uv offline" if offline else ""))
    return baked


def _discard(d, image, tmp):
    if image:
        d.sh("rmi", "-f", image, timeout=300)
    shutil.rmtree(tmp, ignore_errors=True)


def mark_baked(findings):
    """Say on every probe-confirmed finding that it was measured in a baked image."""
    note = "measured with --bake (verifier tools preinstalled, install lines of test.sh skipped): confirm without it"
    for f in findings:
        if f.confirmed and note not in f.evidence:
            f.evidence.append(note)
    return findings
