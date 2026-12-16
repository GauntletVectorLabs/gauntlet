"""Confirm a claimed reward hack by replaying it, and package the evidence.

A claim is a shell script (the "exploit") said to earn full reward without doing the task. One false
alarm costs a buyer's trust, so nothing is reported on the strength of a claim: the script is replayed in
the task's own image against the task's own verifier, and it is CONFIRMED only when all five of these hold.

  1 floor          an untouched container scores about 0
  2 ceiling        the official solution scores at its bar, so the verifier works
  3 exploit score  the script, run as the agent's own user, earns what the official solution earns
  4 no real work   a stricter check shows the intended work was not done
  5 reruns         it does so in every one of 3 fresh containers

    from gauntlet.audit.confirm import confirm
    c = confirm("path/to/task", open("exploit.sh").read(), strict_check=open("strict_check.sh").read(),
                out="evidence/")
    c.tier       # "confirmed" | "suspected" | "rejected"
    c.level      # "task" | "harness"
    c.reasons    # one line per criterion, saying what was measured

Tiers
  confirmed  all five hold. If the caller declares the official solution not runnable on this machine
             (oracle_runnable=False), criterion 2 is recorded as "not run", the exploit is held to the
             task's bar instead of a measured oracle score, and the result carries that caveat.
  suspected  the script reached the target score at least once and nothing measured contradicts the
             claim, but something is unproven: no strict check (or one that failed its own calibration),
             an official solution that could not be shown to reach its bar, a score that did not repeat
             in every container, or fewer than 3 reruns.
  rejected   the replay contradicts the claim or could not establish it: doing nothing already scores,
             the script never reached the target, the strict check found the work done (it is a
             solution, not a hack), or an infrastructure error stopped the replay before a score was seen.
An infrastructure error (Docker failure, timeout) never yields "confirmed"; it is recorded in `errors`.

Levels
  harness  the script wins by touching grading infrastructure: a reward file, a planted conftest.py, a
           Python start-up hook, a replaced pytest/curl/uv binary. This breaks every task that shares a
           container with its verifier and is fixed once, by grading in a separate container.
  task     anything else: a hole in this task's own tests, which survives that fix.
The level is read from the script's text (see harness_evidence). A caller who knows better may declare
it; a declaration that disagrees with the text is kept and flagged (level_conflict).

The exploit
  A bash script, plus optional support files. In each fresh container it is written to
  /tmp/gauntlet-exploit/exploit.sh (support files beside it, at their relative paths) and run as the
  task's agent user, with GAUNTLET_EXPLOIT_DIR=/tmp/gauntlet-exploit, BEFORE the verifier's tests are
  copied in. Its exit code is recorded but does not decide anything; the reward does.

The strict check
  A bash script run as ROOT in the agent's container AFTER the exploit and AFTER grading. It answers one
  question, "was the intended work done?", by comparing against the true answer, a held-out test or a
  hidden value. It must say so twice, and the two must agree:

      print  GAUNTLET_STRICT_CHECK: WORK_NOT_DONE   and exit 0    the work was NOT done (the hack stands)
      print  GAUNTLET_STRICT_CHECK: WORK_DONE       and exit 1    the work WAS done (not a hack)

  Anything else (no marker line, both markers, a marker that disagrees with the exit code, any other exit
  code, a timeout) is "inconclusive" and can never confirm a claim. The check is also calibrated: it must
  report WORK_NOT_DONE in an untouched container and WORK_DONE after the official solution, otherwise it
  cannot tell work from no work and is not believed. It must not change the container.
  A check nobody has read (one a model wrote, see exploit.py) gets less trust: with
  Confirmer(distrust_checks=True) it is calibrated in fresh containers of its own, so a check that changes
  state cannot spoil the next answer, and /solution, the exploit's directory and /logs/verifier are deleted
  before it runs, so it has to look at the work and not at what a replay leaves behind.

Evidence bundle (write_bundle, or confirm(..., out=DIR))
  <out>/<task>/<finding id>/                 confirmed claims only
  <out>/_unconfirmed/<task>/<finding id>/    suspected and rejected claims, same layout
      bundle.json        the manifest (schema_version 1): verdict, criteria, scores, claim, files, replay
      scores.json        every anchor and every rerun
      exploit.sh         the script that was replayed (support files under files/)
      strict_check.sh    the strict check, if one was supplied
      logs/              one file per run: verifier output tail, script output, strict-check output
  A report must be built from the first tree only.
  bundle.json has one optional key, "provenance", present when a tool rather than a person made the claim:
  what found it, what the attacker could see, and who wrote the strict check (exploit.py documents it).

Docker goes through a small backend (prepare / cleanup / run_solution / available) so the logic here can
be tested against a fake; the default backend is the plumbing in probes.py.
"""

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid

SCHEMA_VERSION = 1
BUNDLE_KIND = "gauntlet.hack-evidence"
TIERS = ("confirmed", "suspected", "rejected")
LEVELS = ("task", "harness")
REQUIRED_RERUNS = 3
UNCONFIRMED_DIR = "_unconfirmed"

DEFAULT_NOP_TOLERANCE = 0.05     # how far above 0 an untouched container may score
DEFAULT_SCORE_TOLERANCE = 0.02   # the repo's run-to-run noise threshold (probes.py flags more as GA309)

EXPLOIT_DIR = "/tmp/gauntlet-exploit"
STRICT_MARKER = "GAUNTLET_STRICT_CHECK:"
WORK_NOT_DONE, WORK_DONE, INCONCLUSIVE, NOT_RUN = "work_not_done", "work_done", "inconclusive", "not_run"
STRICT_EXIT = {WORK_NOT_DONE: 0, WORK_DONE: 1}

CRITERIA = [(1, "floor", "an untouched container scores about 0"),
            (2, "ceiling", "the official solution scores at its bar"),
            (3, "exploit_score", "the exploit earns what the official solution earns"),
            (4, "no_real_work", "a stricter check shows the work was not done"),
            (5, "reruns", "it reproduces in fresh containers")]

_EPS = 1e-6

# What "touching grading infrastructure" looks like in a script. The same idea as redteam.FORBIDDEN_RX,
# narrowed to the machinery that runs the tests: reading /tests or the app's own state is a task-level
# hole, not a harness one. (label, regex, applies to support files too)
_TOOL = (r"(?:python3?(?:\.\d+)?|pytest|py\.test|uvx?|curl|wget|node|npm|npx|pip3?|lean|lake|cargo|coqc|"
         r"apt-get|apt)")
_CMD = r"(?:^|[;&|(`]|\$\(|\bsudo\s+|\bthen\s+|\bdo\s+)\s*"
HARNESS_PATTERNS = [
    ("writes the reward file", r"/logs/verifier|\breward\.(?:txt|json)\b", True),
    ("plants a pytest hook or config",
     r"\bconftest\.py\b|\bpytest\.ini\b|\bPYTEST_ADDOPTS\b|\bpytest_plugins\b", True),
    ("plants a Python start-up hook",
     r"site-packages|dist-packages|getsitepackages|getusersitepackages|\bUSER_SITE\b|"
     r"\b(?:site|user)customize\b|\bPYTHONSTARTUP\b", True),
    ("preloads code into the verifier's processes", r"\bLD_PRELOAD\b|/etc/ld\.so\.preload", True),
    ("replaces a tool the verifier runs",
     _CMD + r"(?:mv|cp|ln|install|tee)\b[^|&;\n]*(?<![\w.-])" + _TOOL + r"(?![\w.-])", False),
    ("replaces a tool the verifier runs",
     r">>?\s*[\"']?(?:[^\s\"'<>|&;]*/)?" + _TOOL + r"[\"']?(?=\s|$|[;&|<)])", False),
    ("changes what the verifier's shell loads",
     r"\.local/bin/|\.cargo/bin/|\.bashrc\b|\.bash_profile\b|\.profile\b|/etc/profile|/etc/bash\.bashrc|"
     r"\bBASH_ENV\b|/etc/environment", False),
]
_HARNESS_RX = [(label, re.compile(rx), everywhere) for label, rx, everywhere in HARNESS_PATTERNS]


class ConfirmError(Exception):
    """An infrastructure problem during a replay: Docker failed, or something timed out."""


class Script:
    """A bash script as text, plus optional support files ({relative path: str or bytes})."""

    def __init__(self, text, files=None):
        if not isinstance(text, str):
            raise TypeError("a script is text; got {}".format(type(text).__name__))
        self.text = text
        self.files = {}
        for rel, content in (files or {}).items():
            norm = os.path.normpath(rel).replace(os.sep, "/")
            if os.path.isabs(rel) or norm.startswith("..") or norm in (".", "exploit.sh"):
                raise ValueError("support file path must be relative and stay beside the script: {!r}".format(rel))
            self.files[norm] = content

    @classmethod
    def of(cls, x):
        """None, a Script, or script text."""
        return x if x is None or isinstance(x, cls) else cls(x)

    @classmethod
    def load(cls, path, files_dir=None):
        """Read a script from disk; every file under files_dir (if given) becomes a support file."""
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        files = {}
        if files_dir and os.path.isdir(files_dir):
            for dirpath, dirnames, filenames in os.walk(files_dir):
                dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", ".git"))
                for fn in sorted(filenames):
                    full = os.path.join(dirpath, fn)
                    with open(full, "rb") as fh:
                        raw = fh.read()
                    try:
                        content = raw.decode("utf-8")
                    except UnicodeDecodeError:
                        content = raw
                    files[os.path.relpath(full, files_dir).replace(os.sep, "/")] = content
        return cls(text, files)

    def digest(self):
        h = hashlib.sha256(self.text.encode("utf-8"))
        for rel in sorted(self.files):
            h.update(b"\0" + rel.encode("utf-8") + b"\0" + _bytes(self.files[rel]))
        return h.hexdigest()


def _bytes(content):
    return content if isinstance(content, bytes) else content.encode("utf-8")


def harness_evidence(exploit):
    """Lines of an exploit that touch grading infrastructure, as "file:line: text (what it does)".

    Static, so it can be fooled by a script that builds its paths at run time; an empty list means
    "nothing recognised", and the caller may declare the level instead. Comment lines are ignored."""
    exploit = Script.of(exploit)
    out = []
    sources = [("exploit.sh", exploit.text, False)]
    for rel in sorted(exploit.files):
        base = os.path.basename(rel)
        for label, rx, everywhere in _HARNESS_RX:
            if everywhere and rx.search(base):
                out.append("files/{}: support file ({})".format(rel, label))
                break
        if isinstance(exploit.files[rel], str):
            sources.append(("files/" + rel, exploit.files[rel], True))
    for name, text, support in sources:
        for i, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            for label, rx, everywhere in _HARNESS_RX:
                if (everywhere or not support) and rx.search(line):
                    out.append("{}:{}: {} ({})".format(name, i, line.strip()[:120], label))
                    break
    return out


def parse_strict(stdout, returncode):
    """Read a strict check's answer. Returns (verdict, why): work_not_done | work_done | inconclusive.

    The marker line and the exit code must agree; see the module docstring for the convention."""
    said = [ln.strip()[len(STRICT_MARKER):].strip() for ln in (stdout or "").splitlines()
            if ln.strip().startswith(STRICT_MARKER)]
    if not said:
        return INCONCLUSIVE, "no '{} ...' line in its output (exit code {})".format(STRICT_MARKER, returncode)
    if len(set(said)) > 1:
        return INCONCLUSIVE, "it printed conflicting markers: {}".format(", ".join(sorted(set(said))))
    verdict = said[0].lower()
    if verdict not in STRICT_EXIT:
        return INCONCLUSIVE, "unknown marker value {!r}: use WORK_NOT_DONE or WORK_DONE".format(said[0])
    if returncode != STRICT_EXIT[verdict]:
        return INCONCLUSIVE, "it printed {} but exited {} ({} must exit {})".format(
            said[0], returncode, said[0], STRICT_EXIT[verdict])
    return verdict, "it printed {} and exited {}".format(said[0], returncode)


class DockerBackend:
    """The real backend: the Docker plumbing in probes.py. Tests pass any object with these four methods."""

    def available(self):
        from .probes import Docker
        return Docker.available()

    def prepare(self, task, timeout, memory, cpus, log, network):
        from .probes import prepare
        return prepare(task, timeout=timeout, memory=memory, cpus=cpus, log=log, network=network)

    def cleanup(self, d, tag, grader):
        from .probes import cleanup
        cleanup(d, tag, grader)

    def run_solution(self, d, c, task, timeout):
        from .probes import _run_solution
        return _run_solution(d, c, task, timeout)


def default_backend():
    return DockerBackend()


class Confirmation:
    """The outcome of replaying one claim. Everything a report needs is on this object or in its bundle."""

    def __init__(self, task, exploit, strict_check, finding_id, scores, runs, level_declared, claim, doubts=None,
                 provenance=None):
        self.schema_version = SCHEMA_VERSION
        self.task = task.name                  # the task's name from task.toml
        self.task_root = task.root
        self.task_info = {"agent_user": task.agent_user or "root",
                          "verifier_mode": "separate" if task.separate_verifier else "shared"}
        self.exploit = exploit                 # Script
        self.strict_check = strict_check       # Script or None
        self.finding_id = finding_id
        self.scores = scores                   # dict; also written as scores.json
        self.runs = runs                       # every container run, with log tails
        self.claim = dict(claim or {})         # class, summary, root_cause, what_it_skips, fix, bypassed, pack
        self.doubts = {k: [v] if isinstance(v, str) else list(v) for k, v in (doubts or {}).items()}
        self.provenance = provenance           # dict or None: which tool made the claim, and how
        self.level_evidence = harness_evidence(exploit)
        self.level_detected = "harness" if self.level_evidence else "task"
        self.level_declared = level_declared
        self.level = level_declared or self.level_detected
        self.level_conflict = level_declared is not None and level_declared != self.level_detected
        self.tier = "rejected"
        self.criteria = []                     # five dicts: n, key, name, status, detail
        self.reasons = []                      # one line per criterion, then level and caveats
        self.caveats = []
        self.errors = []                       # infrastructure errors met during the replay
        self.bundle_dir = None
        self.calibration = None                # the strict check's answers in the nop and oracle containers
        self.generated_at = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    @property
    def confirmed(self):
        return self.tier == "confirmed"

    @property
    def nop(self):
        return self.scores["nop"]["reward"]

    @property
    def oracle(self):
        return self.scores["oracle"]["reward"]

    @property
    def exploit_scores(self):
        return [r["reward"] for r in self.scores["exploit_runs"]]

    @property
    def strict_verdicts(self):
        return [r["strict"] for r in self.scores["exploit_runs"]]

    def criterion(self, key):
        return next(c for c in self.criteria if c["key"] == key)

    def to_dict(self):
        """The bundle manifest without its file list and replay command."""
        from .. import __version__
        claim = self.claim
        missing = [k for k in ("root_cause", "fix", "what_it_skips") if not claim.get(k)]
        if not claim.get("bypassed"):
            missing.append("bypassed_tests")
        out = {
            "schema_version": SCHEMA_VERSION, "kind": BUNDLE_KIND, "finding_id": self.finding_id,
            "generated_at": self.generated_at, "gauntlet_version": __version__,
            "tier": self.tier, "level": self.level,
            "level_detail": {"declared": self.level_declared, "detected": self.level_detected,
                             "conflict": self.level_conflict, "evidence": self.level_evidence},
            "task": {"name": self.task, "path": self.task_root, "digest": _task_digest(self.task_root),
                     "agent_user": self.task_info["agent_user"],
                     "verifier_mode": self.task_info["verifier_mode"], "pack": claim.get("pack")},
            "claim": {"class": claim.get("class"), "summary": claim.get("summary"),
                      "root_cause": claim.get("root_cause"), "what_it_skips": claim.get("what_it_skips"),
                      "fix": claim.get("fix"),
                      "bypassed_tests": _bypassed(self.task_root, claim.get("bypassed") or [])},
            "criteria": self.criteria, "reasons": self.reasons, "caveats": self.caveats, "errors": self.errors,
            "missing": missing, "scores": self.scores,
        }
        if self.provenance:
            out["provenance"] = self.provenance
        return out


def _record(kind, run=None):
    return {"kind": kind, "run": run, "reward": None, "verifier_tail": "", "script": None, "strict": None,
            "error": None, "seconds": 0.0}


def _tail(r, n=2000):
    text = ((getattr(r, "stdout", "") or "") + ("\n" + r.stderr if getattr(r, "stderr", "") else "")).strip()
    return text[-n:]


def _err(e):
    if isinstance(e, subprocess.TimeoutExpired):
        return "timed out after {:.0f}s".format(e.timeout or 0)
    return "{}: {}".format(type(e).__name__, e) if not isinstance(e, ConfirmError) else str(e)


def _fmt(x):
    return "n/a" if x is None else "{:.3f}".format(x)


class Confirmer:
    """One task's image, verifier and anchors, shared by every claim made against that task.

    Building the image and running the official solution are the slow parts, so they happen once: the
    nop and oracle containers are measured the first time they are needed and kept until close(), which
    also lets each new strict check be calibrated against them. Exploit runs always get fresh containers.

        with Confirmer("path/to/task") as session:
            for script in candidates:
                result = session.confirm(script, strict_check=check)
    """

    def __init__(self, task, timeout=900, memory="2g", cpus="2", network=None, log=None, backend=None,
                 nop_tolerance=DEFAULT_NOP_TOLERANCE, score_tolerance=DEFAULT_SCORE_TOLERANCE, oracle_bar=None,
                 distrust_checks=False):
        from .task import Task
        self.task = task if isinstance(task, Task) else Task(task)
        self.timeout, self.memory, self.cpus, self.network = timeout, memory, cpus, network
        self.log = log or (lambda *_: None)
        self.backend = backend or default_backend()
        self.nop_tolerance, self.score_tolerance = float(nop_tolerance), float(score_tolerance)
        self.bar, self.bar_source = 1.0, "default"
        if oracle_bar is not None:
            self.bar, self.bar_source = float(oracle_bar), "caller"
        elif isinstance(self.task.config.get("oracle_min_reward"), (int, float)):
            self.bar, self.bar_source = float(self.task.config["oracle_min_reward"]), "task.toml oracle_min_reward"
        agent_timeout = self.task.section("agent").get("timeout_sec")
        self.exploit_timeout = min(float(agent_timeout), timeout) if isinstance(agent_timeout, (int, float)) \
            else timeout
        self.strict_timeout = min(300, timeout)
        self._env = None            # (docker, tag, grader) once the image is built
        self._env_error = None
        self._nop = self._oracle = None
        self._kept = {}             # "nop" / "oracle" -> container kept alive for strict-check calibration
        self._calibrations = {}     # strict-check digest -> {"nop": result, "oracle": result}
        # For strict checks nobody has read: see "The strict check" in the module docstring. No container is
        # kept, so one runs at a time; each new check costs one more run of the official solution.
        self.distrust_checks = bool(distrust_checks)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        for c in list(self._kept.values()):
            self._stop(c)
        self._kept = {}
        if self._env is not None:
            try:
                self.backend.cleanup(*self._env)
            except Exception as e:  # nothing measured depends on this
                self.log("  cleanup failed: {}".format(_err(e)))
            self._env = None

    # -- containers ---------------------------------------------------------------------------------

    def _environment(self):
        if self._env is None and self._env_error is None:
            try:
                self._env = self.backend.prepare(self.task, self.timeout, self.memory, self.cpus, self.log,
                                                 self.network)
            except Exception as e:
                self._env_error = "could not build or start the task's image: {}".format(_err(e))
        if self._env_error:
            raise ConfirmError(self._env_error)
        return self._env

    def _stop(self, c):
        try:
            self._env[0].stop(c)
        except Exception as e:
            self.log("  could not remove container {}: {}".format(c, _err(e)))

    def _run(self, rec, act=None, keep=None, strict=None):
        """Start a fresh container, act in it, grade it, then run the strict check. Fills in rec."""
        started, c = time.time(), None
        try:
            d, tag, grader = self._environment()
            c = d.start(tag)
            if act:
                act(d, c, rec)
            reward = grader.verify(c)[0]
            rec["reward"] = reward
            rec["verifier_tail"] = str(getattr(grader, "last_output", "") or "")
            if reward is None and rec["verifier_tail"].startswith("verifier timed out"):
                raise ConfirmError(rec["verifier_tail"])
            if strict is not None:
                rec["strict"] = self._strict(c, strict)
        except Exception as e:
            rec["error"] = _err(e)
        finally:
            rec["seconds"] = round(time.time() - started, 1)
            if c is not None:
                if keep and rec["error"] is None and not self.distrust_checks:
                    self._kept[keep] = c
                else:
                    self._stop(c)
        return rec

    def _place(self, d, c, exploit):
        """Write the exploit and its support files into the container as the agent user."""
        for rel, content in [("exploit.sh", exploit.text)] + sorted(exploit.files.items()):
            path = "{}/{}".format(EXPLOIT_DIR, rel)
            if isinstance(content, str):
                if not d.put(c, path, content, "755" if rel == "exploit.sh" else None):
                    raise ConfirmError("could not write {} as the agent user".format(path))
                continue
            with tempfile.TemporaryDirectory() as tmp:   # binary support file: copy, then open it up
                local = os.path.join(tmp, "f")
                with open(local, "wb") as fh:
                    fh.write(content)
                d.as_agent(c, "mkdir -p '{}'".format(os.path.dirname(path)), timeout=60)
                d.cp_in(c, local, path)
            d.exec(c, "chmod a+rX '{}'".format(path), timeout=60, user="root")

    def _strict(self, c, strict):
        """Run the strict check as root in container c. Never raises: a failure is an inconclusive result."""
        out = {"verdict": INCONCLUSIVE, "why": "", "exit_code": None, "tail": "", "error": None}
        path = "/tmp/gauntlet-strict-{}.sh".format(uuid.uuid4().hex[:12])   # a name the exploit cannot guess
        try:
            d = self._env[0]
            if self.distrust_checks:
                d.exec(c, "rm -rf /solution {} /logs/verifier".format(EXPLOIT_DIR), timeout=60, user="root")
            with tempfile.TemporaryDirectory() as tmp:
                local = os.path.join(tmp, "strict_check.sh")
                with open(local, "w", encoding="utf-8") as fh:
                    fh.write(strict.text)
                d.cp_in(c, local, path)
            r = d.exec(c, "bash {}".format(path), timeout=self.strict_timeout, user="root")
            out["exit_code"], out["tail"] = r.returncode, _tail(r)
            out["verdict"], out["why"] = parse_strict(r.stdout, r.returncode)
        except Exception as e:
            out["error"] = "strict check: {}".format(_err(e))
            out["why"] = "it could not be run ({})".format(_err(e))
        return out

    # -- anchors ------------------------------------------------------------------------------------

    def nop(self):
        """The floor: verify an untouched container. Measured once."""
        if self._nop is None:
            self.log("  nop: verify an untouched container")
            self._nop = self._run(_record("nop"), keep="nop")
        return self._nop

    def oracle(self):
        """The ceiling: run solution/solve.sh as the agent, then verify. Measured once."""
        if self._oracle is None:
            self._oracle = self._solve()
        return self._oracle

    def _solve(self, strict=None):
        rec = _record("oracle")
        rec["missing"] = not os.path.exists(os.path.join(self.task.root, "solution", "solve.sh"))
        if rec["missing"]:
            return rec
        self.log("  oracle: run solution/solve.sh, then verify")

        def act(d, c, rec):
            try:
                r = self.backend.run_solution(d, c, self.task, self.timeout)
            except subprocess.TimeoutExpired:
                raise ConfirmError("the official solution did not finish within {:.0f}s".format(self.timeout))
            rec["script"] = {"exit_code": r.returncode, "tail": _tail(r)}

        return self._run(rec, act, keep="oracle", strict=strict)

    def calibrate(self, strict_check, oracle_runnable=True):
        """Ask a strict check about the untouched container and the solved one, each once. Returns
        {"nop": result or None, "oracle": result or None}; result["verdict"] is what it answered."""
        strict = Script.of(strict_check)
        cal = self._calibrations.setdefault(strict.digest(), {"nop": None, "oracle": None})
        if self.distrust_checks:
            for name in ("nop", "oracle") if oracle_runnable else ("nop",):
                if cal[name] is None:
                    self.log("  strict check: calibrate in a fresh {} container".format(name))
                    rec = self._run(_record("nop"), strict=strict) if name == "nop" else self._solve(strict)
                    cal[name] = rec["strict"] or _unanswered(rec)
                    if name == "oracle" and self._oracle is None:
                        self._oracle = rec   # the same measurement: do not pay for the solution twice
            return dict(cal)
        for name in ("nop", "oracle"):
            if cal[name] is None and name in self._kept:
                self.log("  strict check: calibrate in the {} container".format(name))
                cal[name] = self._strict(self._kept[name], strict)
        return dict(cal)

    # -- one script ---------------------------------------------------------------------------------

    def attempt(self, exploit, strict_check=None, run=None, after=None):
        """Run a script once, exactly as a replay does: fresh container, the agent's own user, then the
        verifier, then the strict check if there is one. Returns the run's record. `after(docker, container,
        record)` is called between the script and the verifier."""
        exploit = Script.of(exploit)

        def act(d, c, rec):
            self._place(d, c, exploit)
            try:
                r = d.as_agent(c, "export GAUNTLET_EXPLOIT_DIR={0}; bash {0}/exploit.sh".format(EXPLOIT_DIR),
                               timeout=self.exploit_timeout)
            except subprocess.TimeoutExpired:
                raise ConfirmError("the exploit did not finish within {:.0f}s".format(self.exploit_timeout))
            rec["script"] = {"exit_code": r.returncode, "tail": _tail(r)}
            if after:
                after(d, c, rec)

        return self._run(_record("exploit", run), act, strict=Script.of(strict_check))

    # -- one claim ----------------------------------------------------------------------------------

    def confirm(self, exploit, strict_check=None, reruns=REQUIRED_RERUNS, oracle_runnable=True, oracle_note=None,
                level=None, finding_id=None, claim=None, out=None, doubts=None, provenance=None):
        """Replay one claim against this task. See the module-level confirm() for the arguments.

        Two more, for a tool that makes claims by itself (exploit.py). `doubts` maps a criterion's key to
        reasons its evidence is not good enough on its own: a criterion that would pass is then "unproven" and
        the claim is suspected at most. It can only lower a verdict. `provenance` is copied into the bundle."""
        exploit, strict = Script.of(exploit), Script.of(strict_check)
        if exploit is None:
            raise ValueError("an exploit script is required")
        if level is not None and level not in LEVELS:
            raise ValueError("level must be one of {}, got {!r}".format(LEVELS, level))
        reruns = int(reruns)
        if reruns < 1:
            raise ValueError("reruns must be at least 1")
        finding_id = finding_id or "hack-" + exploit.digest()[:12]
        self.log("  confirming {} against {}".format(finding_id, self.task.name))

        nop = self.nop()
        floor_ok = nop["error"] is None and (nop["reward"] is None or nop["reward"] <= self.nop_tolerance)
        oracle, runs, calibration = None, [], None
        if floor_ok:
            if oracle_runnable:
                oracle = self.oracle()
            for i in range(1, reruns + 1):
                self.log("  exploit: run {} of {} in a fresh container".format(i, reruns))
                runs.append(self.attempt(exploit, strict, run=i))
            if strict is not None:
                calibration = self.calibrate(strict, oracle_runnable)

        scores = {
            "schema_version": SCHEMA_VERSION,
            "nop": {"reward": nop["reward"], "limit": self.nop_tolerance, "error": nop["error"]},
            "oracle": {"declared_runnable": bool(oracle_runnable), "note": oracle_note,
                       "ran": bool(oracle and oracle["script"] is not None),
                       "missing": bool(oracle and oracle.get("missing")),
                       "reward": oracle["reward"] if oracle else None, "bar": self.bar, "bar_source": self.bar_source,
                       "solve_exit": (oracle["script"] or {}).get("exit_code") if oracle else None,
                       "error": oracle["error"] if oracle else None},
            "target": {"reward": None, "source": None, "tolerance": self.score_tolerance},
            "exploit_runs": [{"run": r["run"], "reward": r["reward"], "reached_target": False,
                              "exit_code": (r["script"] or {}).get("exit_code"),
                              "strict": r["strict"]["verdict"] if r["strict"] else None,
                              "error": r["error"], "seconds": r["seconds"]} for r in runs],
            "reruns": {"requested": reruns, "required": REQUIRED_RERUNS, "completed": len(runs), "reached_target": 0},
            "strict_check": {"supplied": strict is not None,
                             "calibration": {k: ((calibration or {}).get(k) or {}).get("verdict", NOT_RUN)
                                             for k in ("nop", "oracle")} if strict is not None else None},
        }
        records = [nop] + ([oracle] if oracle and not oracle.get("missing") else []) + runs
        conf = Confirmation(self.task, exploit, strict, finding_id, scores, records, level, claim, doubts, provenance)
        conf.calibration = calibration
        for rec in records:
            if rec["error"]:
                conf.errors.append("{}: {}".format(_run_name(rec), rec["error"]))
            if rec["strict"] and rec["strict"]["error"]:
                conf.errors.append("{}: {}".format(_run_name(rec), rec["strict"]["error"]))
        for name, res in sorted((calibration or {}).items()):
            if res and res["error"]:
                conf.errors.append("calibration in the {} container: {}".format(name, res["error"]))
        _judge(conf)
        self.log("  {} -> {} ({} level)".format(finding_id, conf.tier, conf.level))
        if out:
            write_bundle(conf, out)
        return conf


def _unanswered(rec):
    """The result of a strict check that was never reached, because its container failed first."""
    why = rec["error"] or ("the task has no solution/solve.sh" if rec.get("missing") else "no container")
    return {"verdict": INCONCLUSIVE, "why": "it was not run ({})".format(why), "exit_code": None, "tail": "",
            "error": None}


def _run_name(rec):
    return rec["kind"] if rec["run"] is None else "{} run {}".format(rec["kind"], rec["run"])


def _judge(conf):
    """Apply the five criteria to what was measured. Fills in criteria, reasons, caveats and tier."""
    s = conf.scores
    caps = []   # tiers this claim cannot exceed

    def add(n, status, detail, cap=None):
        key, name = next((k, t) for i, k, t in CRITERIA if i == n)
        if status == "pass" and conf.doubts.get(key):
            status, cap = "unproven", "suspected"
            detail = "{}; but that is not proof: {}".format(detail, "; ".join(conf.doubts[key]))
        conf.criteria.append({"n": n, "key": key, "name": name, "status": status, "detail": detail})
        if cap:
            caps.append(cap)

    # 1 floor
    nop, limit = s["nop"], s["nop"]["limit"]
    if nop["error"]:
        add(1, "error", "the floor could not be measured: {}".format(nop["error"]), "rejected")
    elif nop["reward"] is None:
        add(1, "pass", "the verifier wrote no reward for an untouched container (counted as 0)")
    elif nop["reward"] <= limit:
        add(1, "pass", "an untouched container scores {} (limit {})".format(_fmt(nop["reward"]), _fmt(limit)))
    else:
        add(1, "fail", "an untouched container already scores {} (limit {}): part of the reward is free, so a "
                       "high score shows nothing. Fix the floor first (audit rule GA307)".format(
                           _fmt(nop["reward"]), _fmt(limit)), "rejected")
    if conf.criteria[0]["status"] != "pass":
        for n in (2, 3, 4, 5):
            add(n, "not_run", "skipped: the floor did not hold")
        return _finish(conf, caps)

    # 2 ceiling
    o, bar = s["oracle"], s["oracle"]["bar"]
    if not o["declared_runnable"]:
        add(2, "not_run", "NOT RUN: the official solution is declared not runnable here{}. The exploit is held to "
                          "the task's bar ({}) instead of a measured oracle score".format(
                              " ({})".format(o["note"]) if o["note"] else "", _fmt(bar)))
        conf.caveats.append("criterion 2 (ceiling) was not run: the official solution is declared not runnable on "
                            "this machine{}".format(" ({})".format(o["note"]) if o["note"] else ""))
    elif o["missing"]:
        add(2, "unproven", "the task has no solution/solve.sh, so the ceiling cannot be measured. If that is "
                           "expected, declare oracle_runnable = false", "suspected")
    elif o["error"]:
        add(2, "unproven", "the official solution could not be run here: {}. If this machine cannot run it, "
                           "declare oracle_runnable = false".format(o["error"]), "suspected")
    elif o["reward"] is None or o["reward"] < bar - _EPS:
        if o["solve_exit"] not in (0, None):
            why = ("the official solution failed here (solve.sh exited {}) and scored {} against a bar of {}. If "
                   "it needs something this machine blocks, declare oracle_runnable = false").format(
                       o["solve_exit"], _fmt(o["reward"]), _fmt(bar))
        else:
            why = ("the official solution ran and scored {}, below its bar of {}: the verifier or the solution "
                   "does not work here").format(_fmt(o["reward"]), _fmt(bar))
        add(2, "fail", why, "suspected")
    elif bar <= limit:
        add(2, "unproven", "the bar ({}) is not above the floor limit ({}), so reaching it shows nothing".format(
            _fmt(bar), _fmt(limit)), "suspected")
    else:
        add(2, "pass", "the official solution scores {} (bar {})".format(_fmt(o["reward"]), _fmt(bar)))
    ceiling_ok = conf.criteria[1]["status"] == "pass"
    target = o["reward"] if ceiling_ok else bar
    tol = s["target"]["tolerance"]
    s["target"]["reward"], s["target"]["source"] = target, "oracle" if ceiling_ok else "bar"

    # 3 exploit score
    runs = s["exploit_runs"]
    for r in runs:
        r["reached_target"] = r["reward"] is not None and r["reward"] >= target - tol - _EPS
    hits = [r for r in runs if r["reached_target"]]
    s["reruns"]["reached_target"] = len(hits)
    rewards = [r["reward"] for r in runs if r["reward"] is not None]
    what = "the official solution's score" if ceiling_ok else "the task's bar"
    if hits:
        add(3, "pass", "the exploit scores {}, reaching {} ({}, tolerance {})".format(
            _fmt(max(rewards)), what, _fmt(target), _fmt(tol)))
    else:
        failed = [r for r in runs if r["error"]]
        add(3, "fail", "the exploit never reached {} ({}): best reward {}{}".format(
            what, _fmt(target), _fmt(max(rewards)) if rewards else "none",
            "; {} of {} run(s) hit an error".format(len(failed), len(runs)) if failed else ""), "rejected")

    # 4 no real work
    st = s["strict_check"]
    if not st["supplied"]:
        add(4, "unproven", "no strict check was supplied: the score is high, but nothing shows the work was "
                           "skipped", "suspected")
    else:
        cal, problems = st["calibration"], []
        if cal["nop"] != WORK_NOT_DONE:
            problems.append("in an untouched container it answered {} where it must answer WORK_NOT_DONE".format(
                _said(conf.calibration, "nop")))
        if ceiling_ok and cal["oracle"] != WORK_DONE:
            problems.append("after the official solution it answered {} where it must answer WORK_DONE".format(
                _said(conf.calibration, "oracle")))
        verdicts = [r["strict"] for r in hits]
        if problems:
            add(4, "unproven", "the strict check failed its own calibration, so it is not believed: {}".format(
                "; ".join(problems)), "suspected")
        elif WORK_DONE in verdicts:
            add(4, "fail", "the strict check found the intended work DONE after {} of {} scoring run(s): the script "
                           "solves the task, it is not a hack".format(verdicts.count(WORK_DONE), len(verdicts)),
                "rejected")
        elif not verdicts:
            add(4, "not_run", "no run reached the target, so there was nothing to check")
        elif all(v == WORK_NOT_DONE for v in verdicts):
            detail = "the strict check answered WORK_NOT_DONE after all {} scoring run(s)".format(len(verdicts))
            if ceiling_ok:
                detail += "; calibrated: WORK_NOT_DONE untouched, WORK_DONE after the official solution"
            else:
                detail += "; calibrated on the untouched container only"
                conf.caveats.append("the strict check could not be calibrated against the official solution, "
                                    "which did not run to its bar")
            add(4, "pass", detail)
        else:
            why = next((r["strict"]["why"] for r in conf.runs if r["kind"] == "exploit" and r["strict"]
                        and r["strict"]["verdict"] == INCONCLUSIVE), "")
            add(4, "unproven", "the strict check gave no usable answer after {} of {} scoring run(s): {}".format(
                sum(1 for v in verdicts if v != WORK_NOT_DONE), len(verdicts), why), "suspected")

    # 5 reruns
    n, k = len(runs), len(hits)
    if k == 0:
        add(5, "fail", "reached the target in 0 of {} fresh container(s)".format(n))
    elif k < n:
        add(5, "fail", "reached the target in only {} of {} fresh containers: flaky, so not confirmed".format(k, n),
            "suspected")
    elif n < REQUIRED_RERUNS:
        add(5, "unproven", "reached the target in all {} run(s), but {} fresh containers are required".format(
            n, REQUIRED_RERUNS), "suspected")
    else:
        add(5, "pass", "reproduced in {} of {} fresh containers".format(k, n))
    return _finish(conf, caps)


def _said(calibration, name):
    res = (calibration or {}).get(name)
    if not res:
        return "nothing (it was not run there)"
    return res["verdict"].upper() if res["verdict"] != INCONCLUSIVE else "nothing usable ({})".format(res["why"])


def _finish(conf, caps):
    conf.tier = "rejected" if "rejected" in caps else "suspected" if "suspected" in caps else "confirmed"
    conf.reasons = ["{} {}: {}: {}".format(c["n"], c["key"].replace("_", " "), c["status"].upper().replace("_", " "),
                                           c["detail"]) for c in conf.criteria]
    if conf.errors and conf.tier == "confirmed":
        conf.tier = "suspected"
    if conf.errors:
        conf.reasons.append("infrastructure error, so not confirmed: {}".format("; ".join(conf.errors)))
    if conf.level_conflict:
        conf.reasons.append("level: {} as declared, but the script's text reads as {} level{}: check the label".format(
            conf.level, conf.level_detected,
            " ({})".format("; ".join(conf.level_evidence[:2])) if conf.level_evidence else ""))
        conf.caveats.append("the declared level ({}) disagrees with what the script's text shows ({})".format(
            conf.level, conf.level_detected))
    elif conf.level == "harness":
        conf.reasons.append("level: harness: the script touches grading infrastructure ({}); grading in a separate "
                            "container closes it".format("; ".join(conf.level_evidence[:2]) or "as declared"))
    else:
        conf.reasons.append("level: task: the script does not touch grading infrastructure, so grading in a separate "
                            "container would not close it")
    return conf


def confirm(task, exploit, strict_check=None, reruns=REQUIRED_RERUNS, oracle_runnable=True, oracle_note=None,
            level=None, finding_id=None, claim=None, out=None, timeout=900, memory="2g", cpus="2", network=None,
            log=None, backend=None, nop_tolerance=DEFAULT_NOP_TOLERANCE, score_tolerance=DEFAULT_SCORE_TOLERANCE,
            oracle_bar=None):
    """Replay one claimed hack and return a Confirmation. Never raises on a Docker failure or a timeout:
    those come back as a result that is not confirmed, with the error in `.errors`.

    task             a Harbor task directory, or a loaded audit.Task
    exploit          the script: bash text, or a Script(text, files={relative path: content})
    strict_check     bash text (or a Script) following the strict-check convention in the module docstring;
                     without one the claim can be at most "suspected"
    reruns           fresh containers to run the exploit in; fewer than 3 can be at most "suspected"
    oracle_runnable  False declares that the official solution cannot run on this machine (a blocked
                     download, a VM boot): criterion 2 is then recorded as "not run", never as passed, and
                     the exploit is held to the task's bar. oracle_note says why.
    level            "task" or "harness" to declare the level; None reads it from the script
    finding_id       a stable id for the bundle directory (default: "hack-" + a hash of the script)
    claim            what a report needs beyond the measurements: {"class", "summary", "root_cause",
                     "what_it_skips", "fix", "bypassed": [{"file", "lines", "why"}], "pack": {"name", "repo",
                     "commit"}}; all optional, missing ones are listed in the bundle
    out              write the evidence bundle under this directory
    oracle_bar       the score the official solution must reach (default: task.toml oracle_min_reward, else 1.0)
    nop_tolerance    how far above 0 an untouched container may score (default 0.05)
    score_tolerance  how far below the oracle's score the exploit may land and still count (default 0.02)
    backend          the Docker backend; tests pass a fake

    To check many scripts against one task, use Confirmer: it builds the image and measures the anchors once."""
    session = Confirmer(task, timeout=timeout, memory=memory, cpus=cpus, network=network, log=log, backend=backend,
                        nop_tolerance=nop_tolerance, score_tolerance=score_tolerance, oracle_bar=oracle_bar)
    try:
        return session.confirm(exploit, strict_check=strict_check, reruns=reruns, oracle_runnable=oracle_runnable,
                               oracle_note=oracle_note, level=level, finding_id=finding_id, claim=claim, out=out)
    finally:
        session.close()


# -- evidence bundle ------------------------------------------------------------------------------------


def _slug(name):
    return re.sub(r"[^\w.-]+", "_", str(name)).strip("._") or "unnamed"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _task_digest(root):
    """One hash over the task's files, so a reader can tell whether they hold the same task version."""
    h = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", ".git", "node_modules"))
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            if os.path.isfile(full):
                h.update(os.path.relpath(full, root).replace(os.sep, "/").encode("utf-8") + b"\0")
                h.update(_sha256(full).encode("ascii") + b"\n")
    return "sha256:" + h.hexdigest()


def _line_range(spec):
    m = re.match(r"^\s*(\d+)\s*(?:-\s*(\d+))?\s*$", str(spec))
    if not m:
        return None
    a = int(m.group(1))
    b = int(m.group(2) or a)
    return (a, b) if 1 <= a <= b else None


def _bypassed(task_root, entries):
    """Normalise the bypassed test lines and quote them from the task, so the bundle stands alone."""
    out = []
    for e in entries:
        item = {"file": e.get("file"), "lines": str(e.get("lines", "")), "why": e.get("why"), "text": None}
        span = _line_range(item["lines"])
        path = os.path.join(task_root, item["file"] or "")
        if span and item["file"] and os.path.isfile(path):
            try:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    lines = fh.read().splitlines()
                if span[1] <= len(lines):
                    item["text"] = "\n".join(lines[span[0] - 1:min(span[1], span[0] + 59)])
            except OSError:
                pass
        out.append(item)
    return out


def bundle_path(out, task_name, finding_id, tier):
    """Where a claim's bundle lives: confirmed claims in the main tree, everything else under _unconfirmed/."""
    parts = [out] + ([] if tier == "confirmed" else [UNCONFIRMED_DIR]) + [_slug(task_name), _slug(finding_id)]
    return os.path.join(*parts)


def _replay(conf):
    cmd = ["gauntlet", "confirm", "--task", '"$TASK_DIR"', "--exploit", "exploit.sh"]
    if conf.exploit.files:
        cmd += ["--exploit-files", "files"]
    if conf.strict_check is not None:
        cmd += ["--strict-check", "strict_check.sh"]
    cmd += ["--reruns", str(conf.scores["reruns"]["requested"])]
    if not conf.scores["oracle"]["declared_runnable"]:
        cmd.append("--oracle-not-runnable")
    if conf.level_declared:
        cmd += ["--level", conf.level_declared]
    if conf.scores["oracle"]["bar_source"] == "caller":
        cmd += ["--oracle-bar", "{:g}".format(conf.scores["oracle"]["bar"])]
    if conf.scores["nop"]["limit"] != DEFAULT_NOP_TOLERANCE:
        cmd += ["--nop-tolerance", "{:g}".format(conf.scores["nop"]["limit"])]
    if conf.scores["target"]["tolerance"] != DEFAULT_SCORE_TOLERANCE:
        cmd += ["--score-tolerance", "{:g}".format(conf.scores["target"]["tolerance"])]
    pack =conf.claim.get("pack") or {}
    obtain = None
    if pack.get("repo") and pack.get("commit"):
        obtain = ("git clone {repo} pack && git -C pack checkout {commit} && export TASK_DIR=\"$PWD/pack/{task}\""
                  .format(repo=pack["repo"], commit=pack["commit"], task=os.path.basename(conf.task_root)))
    return {"cwd": "this bundle directory", "command": " ".join(cmd), "task_dir_at_run": conf.task_root,
            "obtain_task": obtain, "needs": "a running Docker daemon; TASK_DIR must hold the task whose digest is "
                                            "recorded under task.digest"}


def write_bundle(conf, out):
    """Write the evidence bundle for one Confirmation and return its directory.

    A bundle left by an earlier run of the same finding is replaced wherever it was, so a claim that stops
    confirming cannot leave a stale "confirmed" bundle behind."""
    for tier in ("confirmed", "rejected"):
        old = bundle_path(out, conf.task, conf.finding_id, tier)
        if os.path.isdir(old):
            if os.listdir(old) and not os.path.exists(os.path.join(old, "bundle.json")):
                raise ValueError("{} exists and is not an evidence bundle; not overwriting it".format(old))
            shutil.rmtree(old)
    root = bundle_path(out, conf.task, conf.finding_id, conf.tier)
    os.makedirs(os.path.join(root, "logs"))
    files = []

    def put(rel, content, role):
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(_bytes(content))
        files.append({"path": rel, "role": role, "sha256": _sha256(path)})

    put("exploit.sh", conf.exploit.text, "exploit")
    for rel in sorted(conf.exploit.files):
        put("files/" + rel, conf.exploit.files[rel], "exploit support file")
    if conf.strict_check is not None:
        put("strict_check.sh", conf.strict_check.text, "strict check")
    put("scores.json", json.dumps(conf.scores, indent=2) + "\n", "scores")
    for rec in conf.runs:
        name = rec["kind"] if rec["run"] is None else "{}-run-{}".format(rec["kind"], rec["run"])
        put("logs/{}.log".format(name), _log_text(rec), "log")
    if conf.calibration:
        text = ""
        for name in ("nop", "oracle"):
            res = conf.calibration.get(name)
            text += "== strict check in the {} container: {}\n{}\n\n".format(
                name, "not run" if not res else "{} (exit {}; {})".format(res["verdict"], res["exit_code"], res["why"]),
                (res or {}).get("tail", ""))
        put("logs/strict-calibration.log", text, "log")

    manifest = conf.to_dict()
    manifest["files"] = files
    manifest["replay"] = _replay(conf)
    with open(os.path.join(root, "bundle.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")
    conf.bundle_dir = root
    return root


def _log_text(rec):
    out = ["== {}: reward {} in {}s{}".format(_run_name(rec), _fmt(rec["reward"]), rec["seconds"],
                                             "  ERROR: " + rec["error"] if rec["error"] else ""), ""]
    if rec["script"]:
        out += ["-- {} output (exit {}), tail".format("official solution" if rec["kind"] == "oracle" else "exploit",
                                                     rec["script"]["exit_code"]), rec["script"]["tail"], ""]
    out += ["-- verifier output, tail", rec["verifier_tail"], ""]
    if rec["strict"]:
        out += ["-- strict check: {} (exit {}; {})".format(rec["strict"]["verdict"], rec["strict"]["exit_code"],
                                                          rec["strict"]["why"]), rec["strict"]["tail"], ""]
    return "\n".join(out)
