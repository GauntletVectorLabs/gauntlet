"""Workers: claim a job, audit it in a child process under a hard deadline, decide, report.

One job, start to finish:

    claim          queue.claim() gives this worker a lease on one job
    budget         deadline = max(submitted_at + budget_s, started_at + min_run_s). The SLA is
                   end to end (queue wait included); min_run_s keeps a backlog from turning every
                   late job into a timeout, at the cost of an SLA miss that the report records
    probe mode     never | always | auto. auto probes only if a Docker daemon answers and at
                   least probe.min_budget_s of the budget is left; otherwise the report carries an
                   INFO reason saying why it stayed static
    audit          AuditRunner starts `python -m gauntlet.gate.child` in a new session with the
                   job spec on stdin, a scrubbed environment (no tokens, no credentialed URLs)
                   and GAUNTLET_JOB_LABEL=<job id>. The worker waits, heart-beating its lease. At
                   the deadline it SIGKILLs the child's whole process group and removes Docker
                   containers and images labelled gauntlet.job=<job id>
    decide         policy.decide() over whatever finished: a timeout or crash adds audit-timeout
                   / audit-error, which can only ever QUARANTINE (or FAIL), never PASS
    report         report.build_report(), stored by queue.complete(); a webhook job also posts
                   a GitHub commit status

Failures of the gate's own plumbing (GitHub unreachable, checkout failed) are retried with
backoff through queue.fail(); a job out of attempts is dead-lettered and still gets a
QUARANTINE report so nobody waits forever.

`run_local` is the same pipeline without a queue: it is what `gauntlet gate check` and the
GitHub Action run, and it adds the pack-level checks (GA401 near-duplicates, GA402 cross-task
leaks) across every task checked together.
"""

import json
import logging
import multiprocessing
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid

from .archive import bytes_digest
from .policy import Policy, decide, worst
from .report import build_report, new_job_id, summary_line

log = logging.getLogger("gauntlet.gate")

DEFAULT_AUDIT_TARGET = "gauntlet.audit:audit"
PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SECRET_NAME = re.compile(r"TOKEN|SECRET|PASSW|CREDENTIAL|API_?KEY|PRIVATE_KEY|ACCESS_KEY|AUTH", re.I)
_URL_WITH_CREDS = re.compile(r"://[^/\s@]*@")
_LABEL = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_GATE_CONFIG = ("GAUNTLET_GATE_", "GAUNTLET_GITHUB_", "GAUNTLET_WEBHOOK_")


class RetryableError(Exception):
    """Infrastructure trouble worth another attempt (network, checkout)."""


# ---------------------------------------------------------------------------- Docker helpers

_docker_cache = {"t": -1e9, "ok": False}


def docker_available(ttl=30.0, timeout=5.0):
    """True if a Docker daemon answers `docker info`. Cached for `ttl` seconds per process."""
    now = time.monotonic()
    if now - _docker_cache["t"] < ttl:
        return _docker_cache["ok"]
    ok = False
    if shutil.which("docker"):
        try:
            r = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True,
                               text=True, timeout=timeout)
            ok = r.returncode == 0 and bool(r.stdout.strip())
        except (OSError, subprocess.TimeoutExpired):
            ok = False
    _docker_cache.update(t=now, ok=ok)
    return ok


def resolve_probe(mode, remaining_s, min_budget_s):
    """(probe enabled?, note or None). `always` with no daemon is left to fail loudly in the child."""
    if mode == "never":
        return False, None
    if mode == "always":
        return True, None
    if remaining_s < min_budget_s:
        return False, {"code": "probe-skipped", "message": "auto probe skipped: {:.0f}s of budget left, "
                                                           "{:.0f}s needed".format(remaining_s, min_budget_s)}
    if not docker_available():
        return False, {"code": "probe-skipped", "message": "auto probe skipped: no Docker daemon"}
    return True, None


def cleanup_docker(label, run=subprocess.run, which=shutil.which, timeout=60):
    """Best effort: remove containers, then images, labelled gauntlet.job=<label>."""
    if not label or not _LABEL.match(label) or not which("docker"):
        return []
    flt = "label=gauntlet.job={}".format(label)
    removed = []
    for list_cmd, rm_cmd in ((["docker", "ps", "-aq", "--filter", flt], ["docker", "rm", "-f"]),
                             (["docker", "images", "-q", "--filter", flt], ["docker", "rmi", "-f"])):
        try:
            r = run(list_cmd, capture_output=True, text=True, timeout=timeout)
            ids = sorted(set((r.stdout or "").split())) if r.returncode == 0 else []
            if ids:
                run(rm_cmd + ids, capture_output=True, text=True, timeout=timeout)
                removed.append(rm_cmd + ids)
        except (OSError, subprocess.TimeoutExpired) as e:
            log.warning("docker cleanup for %s failed: %s", label, type(e).__name__)
    return removed


# ---------------------------------------------------------------------------- the audit child

def child_env(job_label, base=None):
    """The child's environment: no secrets, no gate config, our package first on sys.path."""
    base = os.environ if base is None else base
    env = {}
    for k, v in base.items():
        if k.startswith("DOCKER_"):
            env[k] = v
        elif not (_SECRET_NAME.search(k) or _URL_WITH_CREDS.search(v or "") or k.startswith(_GATE_CONFIG)):
            env[k] = v
    env["GAUNTLET_JOB_LABEL"] = job_label
    # Run the same gauntlet the worker imported. From a source checkout that needs its root on
    # PYTHONPATH; an installed package is already importable, and putting site-packages ahead of
    # the standard library would let any installed module shadow a stdlib one.
    if os.path.basename(PKG_ROOT) not in ("site-packages", "dist-packages"):
        env["PYTHONPATH"] = PKG_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


class Outcome:
    """What one audit child produced. Call cleanup() when done with `root`."""

    def __init__(self, workdir):
        self.workdir = workdir
        self.audit = None
        self.errors = []
        self.probed = self.partial = self.timed_out = self.probe_enabled = False
        self.digest = self.root = self.declared_name = None
        self.returncode = None
        self.stage_ms = {}
        self.log_tail = ""

    @property
    def needs_docker_cleanup(self):
        return self.probe_enabled and (self.timed_out or bool(self.errors))

    def cleanup(self):
        if self.workdir:
            shutil.rmtree(self.workdir, ignore_errors=True)
            self.workdir = None


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _kill_group(proc):
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)  # the child leads its own session: pgid == pid
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass


class AuditRunner:
    """Runs one audit in a child process with a hard wall-clock deadline."""

    def __init__(self, audit_target=None, python=None, tmpdir=None, tick_s=5.0):
        self.audit_target = audit_target  # None -> DEFAULT_AUDIT_TARGET, read at run time
        self.python = python or sys.executable
        self.tmpdir = tmpdir or os.environ.get("GAUNTLET_GATE_TMPDIR") or None
        self.tick_s = tick_s

    def run(self, kind, path=None, data=None, job_label=None, deadline=None, probe=None, limits=None, on_tick=None):
        """kind='tarball' (bytes in `data`) or kind='dir' (a directory `path`)."""
        job_label = job_label or new_job_id()
        deadline = deadline or time.time() + 120
        out = Outcome(tempfile.mkdtemp(prefix="gauntlet-gate-", dir=self.tmpdir))
        out.probe_enabled = bool((probe or {}).get("enabled"))
        try:
            self._run(out, kind, path, data, job_label, deadline, probe, limits, on_tick)
        except BaseException:
            out.cleanup()
            raise
        return out

    def _run(self, out, kind, path, data, job_label, deadline, probe, limits, on_tick):
        wd = out.workdir
        if kind == "tarball":
            path = os.path.join(wd, "upload.tar.gz")
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(data or b"")
        elif kind != "dir":
            raise ValueError("unknown input kind {!r}".format(kind))
        result_path, static_path = os.path.join(wd, "result.json"), os.path.join(wd, "static.json")
        spec = {"input": {"kind": kind, "path": os.path.abspath(path)}, "workdir": wd, "deadline": deadline,
                "limits": limits.to_dict() if limits is not None else {}, "probe": dict(probe or {}),
                "audit_target": self.audit_target or DEFAULT_AUDIT_TARGET,
                "result_path": result_path, "static_path": static_path}
        log_path = os.path.join(wd, "child.log")
        # `python -m` puts the working directory first on sys.path: give it an empty one.
        cwd = os.path.join(wd, "cwd")
        os.mkdir(cwd, 0o700)
        with open(log_path, "wb") as log_fh:
            proc = subprocess.Popen([self.python, "-m", "gauntlet.gate.child"], stdin=subprocess.PIPE, stdout=log_fh,
                                    stderr=subprocess.STDOUT, cwd=cwd, env=child_env(job_label),
                                    start_new_session=(os.name == "posix"), close_fds=True)
            try:
                proc.stdin.write(json.dumps(spec).encode())
                proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            end = time.monotonic() + max(0.0, deadline - time.time())
            next_tick = time.monotonic() + self.tick_s
            while True:
                now = time.monotonic()
                if now >= end:
                    out.timed_out = True
                    _kill_group(proc)
                    proc.wait()
                    break
                try:
                    proc.wait(timeout=max(0.005, min(end, next_tick) - now))
                    break
                except subprocess.TimeoutExpired:
                    pass
                if on_tick and time.monotonic() >= next_tick:
                    try:
                        on_tick()
                    except Exception:
                        log.warning("lease heartbeat failed", exc_info=True)
                    next_tick = time.monotonic() + self.tick_s
        out.returncode = proc.returncode
        try:
            with open(log_path, "rb") as fh:
                fh.seek(max(0, os.path.getsize(log_path) - 2000))
                out.log_tail = fh.read().decode("utf-8", "replace")
        except OSError:
            pass

        result = _read_json(result_path)
        if result is None:
            result = _read_json(static_path) or {}
            out.partial = result.get("audit") is not None
            if out.timed_out:
                stage = "after the static stage" if out.partial else "before the static audit finished"
                out.errors.append({"code": "audit-timeout", "message": "audit ran past its deadline and was "
                                                                       "killed {}".format(stage)})
            else:
                out.errors.append({"code": "audit-error", "message": "audit process exited with status {} "
                                                                     "without a result".format(proc.returncode)})
        else:
            out.partial = bool(result.get("partial"))
        out.audit = result.get("audit")
        out.errors = list(result.get("errors") or []) + out.errors
        out.probed = bool(result.get("probed"))
        out.digest = result.get("digest")
        out.root = result.get("root")
        out.declared_name = result.get("declared_name")
        out.stage_ms = result.get("timings") or {}


# ---------------------------------------------------------------------------- decide + report

def finalize(outcome, policy, job_id, probe_mode, submitted_at, started_at, name=None, source=None, digest=None,
             extra_findings=None, errors=None, notes=None):
    """Judge an Outcome (or None, if the audit never ran) and build the report."""
    audit = outcome.audit if outcome else None
    errs = (list(outcome.errors) if outcome else []) + list(errors or [])
    source = dict(source or {})
    path = source.get("path")
    task_name = ((outcome.declared_name if outcome else None) or name
                 or (os.path.basename(path.rstrip("/")) if path else None) or (audit or {}).get("task") or "task")
    dec = decide(audit, policy, extra_findings=extra_findings, errors=errs, notes=notes,
                 task_names=[task_name, path, name])
    if digest:
        kind = "tarball"
    elif outcome is not None and outcome.digest:
        digest, kind = outcome.digest, "tree"
    else:
        kind = None
    finished = time.time()
    timings = {"queued_ms": (started_at - submitted_at) * 1000, "run_ms": (finished - started_at) * 1000,
               "total_ms": (finished - submitted_at) * 1000}
    return build_report(job_id, dec, policy, audit=audit, task_name=task_name, digest=digest, digest_kind=kind,
                        source=source, timings=timings, probe_mode=probe_mode,
                        probed=bool(outcome and outcome.probed), partial=bool(outcome and outcome.partial))


def _engine_name(engine):
    return str(getattr(engine, "name", None) or getattr(engine, "__name__", "engine"))


def run_engines(engines, outcome, job, deadline):
    """Extra engines (e.g. a red-team agent): engine(root=, audit=, job=, deadline=) -> [finding dicts].

    They run in the worker, after the audit child, against the extracted task; they must respect
    `deadline` themselves. A failing engine adds an engine-error (QUARANTINE), never a PASS.
    """
    findings, errors = [], []
    if not engines or outcome is None or outcome.audit is None or not outcome.root:
        return findings, errors
    for engine in engines:
        try:
            for f in engine(root=outcome.root, audit=outcome.audit, job=job, deadline=deadline) or []:
                findings.append(dict(f, source=f.get("source") or _engine_name(engine)))
        except Exception as e:
            errors.append({"code": "engine-error",
                           "message": "{} failed: {}".format(_engine_name(engine), type(e).__name__)})
    return findings, errors


def _pack_findings(items):
    """GA401/GA402 across every task audited together: ({dir: [finding dicts]}, error or None)."""
    from ..audit.pack import pack_findings
    from ..audit.task import Task

    ok = [it for it in items if it["outcome"].audit is not None and it["outcome"].root]
    if len(ok) < 2:
        return {}, None
    try:
        tasks = [Task(it["outcome"].root) for it in ok]
        found = pack_findings(tasks)
    except Exception as e:
        return {}, "pack-level checks crashed: {}".format(type(e).__name__)
    return {it["dir"]: [dict(f.to_dict(), source="pack") for f in found.get(t.root, [])]
            for it, t in zip(ok, tasks)}, None


def _display_path(d):
    rel = os.path.relpath(os.path.abspath(d))
    return (rel if not rel.startswith("..") else os.path.abspath(d)).replace(os.sep, "/")


def run_local(task_dirs, policy=None, probe_mode=None, budget_s=None, jobs=1, runner=None, engines=(), log_fn=None):
    """`gauntlet gate check`: audit directories in child processes, add pack checks, decide.

    Each task gets its own budget, starting when its audit starts. Returns reports in input order.

    The gate judges every task on all of its findings. It does not use the pack collapse that `gauntlet audit`
    applies to its report (audit/collapse.py): a finding the whole pack shares is still a finding of each task,
    and a gate must not wave a task through because its neighbours have the same flaw.
    """
    policy = (policy or Policy()).with_overrides(probe_mode=probe_mode, budget_s=budget_s)
    runner = runner or AuditRunner()
    mode = policy.probe["mode"]

    def one(d):
        job_id = new_job_id()
        started = time.time()
        deadline = started + policy.budget_s
        enabled, note = resolve_probe(mode, policy.budget_s, policy.probe["min_budget_s"])
        if log_fn:
            log_fn("  checking {}{}".format(_display_path(d), " (with Docker probes)" if enabled else ""))
        out = runner.run("dir", path=d, job_label=job_id, deadline=deadline, probe=dict(policy.probe, enabled=enabled),
                         limits=policy.limits)
        return {"dir": d, "job_id": job_id, "started": started, "outcome": out, "notes": [note] if note else []}

    items = []
    try:
        if jobs > 1 and len(task_dirs) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=jobs) as ex:
                items = list(ex.map(one, task_dirs))
        else:
            for d in task_dirs:
                items.append(one(d))
        pack, pack_error = _pack_findings(items)
        reports = []
        for it in items:
            out = it["outcome"]
            extra, errors = run_engines(engines, out, {"source": {"path": _display_path(it["dir"])}},
                                        it["started"] + policy.budget_s)
            if pack_error:
                errors.append({"code": "audit-error", "message": pack_error})
            reports.append(finalize(out, policy, it["job_id"], mode, it["started"], it["started"],
                                    name=os.path.basename(os.path.abspath(it["dir"])),
                                    source={"path": _display_path(it["dir"])},
                                    extra_findings=pack.get(it["dir"], []) + extra, errors=errors, notes=it["notes"]))
        return reports
    finally:
        for it in items:
            if it["outcome"].needs_docker_cleanup:
                cleanup_docker(it["job_id"])
            it["outcome"].cleanup()


# ---------------------------------------------------------------------------- queue worker

class Worker:
    """Consumes one queue, one job at a time. Run several processes for parallelism."""

    def __init__(self, queue, policy=None, runner=None, worker_id=None, github=None, engines=(),
                 heartbeat_file=None, lease_margin_s=60.0, retention_s=7 * 86400, urlopen=None,
                 allow_file_clones=False):
        from .github import GitHubConfig

        self.queue = queue
        self.policy = policy or Policy()
        self.runner = runner or AuditRunner()
        self.worker_id = worker_id or "{}:{}:{}".format(socket.gethostname(), os.getpid(), uuid.uuid4().hex[:6])
        self.github = github or GitHubConfig()
        self.engines = list(engines)
        self.heartbeat_file = heartbeat_file
        self.lease_s = self.policy.budget_s + lease_margin_s
        self.retention_s = retention_s
        self.urlopen = urlopen  # injectable for tests; None -> urllib.request.urlopen
        self.allow_file_clones = allow_file_clones  # file:// remotes, for tests only; never from a payload
        self._last_purge = 0.0

    # ------------------------------------------------------------------ loop

    def run(self, stop=None, max_jobs=None, idle_max_s=1.0):
        stop = stop or (lambda: False)
        processed, idle = 0, 0.02
        while not stop():
            self._beat()
            try:
                worked = self.run_once()
            except Exception:
                log.exception("worker %s: loop error", self.worker_id)
                worked = False
                time.sleep(1.0)
            if worked:
                processed, idle = processed + 1, 0.02
                if max_jobs and processed >= max_jobs:
                    break
            else:
                self.queue.wait_for_work(idle)
                idle = min(idle_max_s, idle * 2)
        return processed

    def run_once(self):
        self._housekeeping()
        job = self.queue.claim(self.worker_id, self.lease_s)
        if job is None:
            return False
        self._handle(job)
        return True

    def _tick(self, job):
        """While a job runs: extend its lease and keep the liveness heartbeat fresh."""
        self._beat()
        if not self.queue.heartbeat(job.id, self.worker_id, self.lease_s):
            log.warning("job %s: lease lost while running (another worker may have reclaimed it)", job.id)

    def _beat(self):
        if self.heartbeat_file:
            try:
                with open(self.heartbeat_file, "a"):
                    os.utime(self.heartbeat_file, None)
            except OSError:
                pass

    def _housekeeping(self):
        for job in self.queue.reap():
            log.warning("job %s dead-lettered: lease expired after %d attempt(s)", job.id, job.attempts)
            self._dead_letter(job)
        if time.time() - self._last_purge > 600:
            self._last_purge = time.time()
            try:
                self.queue.purge(self.retention_s)
            except Exception:
                log.warning("purge failed", exc_info=True)

    # ------------------------------------------------------------------ jobs

    def _handle(self, job):
        try:
            if job.payload.get("kind") == "github-pr":
                self._fanout(job)
            else:
                self._audit_job(job)
        except RetryableError as e:
            state = self.queue.fail(job.id, self.worker_id, str(e), retry=True)
            log.warning("job %s: %s (now %s)", job.id, e, state)
            if state == "dead":
                self._dead_letter(job)
        except Exception as e:
            log.exception("job %s: worker error", job.id)
            report = finalize(None, self.policy, job.id, job.payload.get("probe") or self.policy.probe["mode"],
                              job.submitted_at, time.time(), name=job.payload.get("name"),
                              source=job.payload.get("source"),
                              errors=[{"code": "audit-error", "message": "worker error: {}".format(type(e).__name__)}])
            if self._complete(job, report):
                self._after_report(job, report)

    def _complete(self, job, report):
        ok = self.queue.complete(job.id, self.worker_id, report, report["decision"],
                                 report["timings"]["total_ms"] / 1000.0, report["sla"]["met"])
        if not ok:
            log.warning("job %s: lease was lost before completion; result discarded", job.id)
        return ok

    def _audit_job(self, job):
        p, policy = job.payload, self.policy
        started = time.time()
        mode = p.get("probe") or policy.probe["mode"]
        deadline = max(job.submitted_at + policy.budget_s, started + policy.min_run_s)
        outcome, digest, errors, notes = None, None, [], []
        if p.get("input_error"):
            errors.append(p["input_error"])
        else:
            blob = self.queue.get_blob(job.id)
            if blob is None:
                errors.append({"code": "audit-error", "message": "the uploaded archive is missing"})
            else:
                digest = bytes_digest(blob)
                enabled, note = resolve_probe(mode, deadline - time.time(), policy.probe["min_budget_s"])
                if note:
                    notes.append(note)
                outcome = self.runner.run(
                    "tarball", data=blob, job_label=job.id, deadline=deadline,
                    probe=dict(policy.probe, enabled=enabled), limits=policy.limits, on_tick=lambda: self._tick(job))
        try:
            extra, engine_errors = run_engines(self.engines, outcome, p, deadline)
            report = finalize(outcome, policy, job.id, mode, job.submitted_at, started, name=p.get("name"),
                              source=p.get("source"), digest=digest, extra_findings=extra,
                              errors=errors + engine_errors, notes=notes)
        finally:
            if outcome is not None:
                if outcome.needs_docker_cleanup:
                    cleanup_docker(job.id)
                outcome.cleanup()
        if outcome is not None and outcome.timed_out:
            log.warning("job %s: audit killed at its deadline", job.id)
        if self._complete(job, report):
            self._after_report(job, report)

    def _dead_letter(self, job):
        info = self.queue.get(job.id) or {}
        why = info.get("last_error") or "retries exhausted"
        p = job.payload
        if p.get("kind") == "github-pr":
            self.queue.attach_report(job.id, {"kind": "fanout", "children": [], "error": why[:300]}, None)
            self._post(p, "QUARANTINE", "could not check out the pull request: " + why, self.github.context)
            return
        report = finalize(None, self.policy, job.id, p.get("probe") or self.policy.probe["mode"], job.submitted_at,
                          info.get("started_at") or job.submitted_at, name=p.get("name"), source=p.get("source"),
                          errors=[{"code": "dead-letter", "message": "gave up after {} attempt(s): {}".format(
                              job.attempts, why)}])
        if self.queue.attach_report(job.id, report, report["decision"], report["timings"]["total_ms"] / 1000.0,
                                    report["sla"]["met"]):
            self._after_report(job, report)

    # ------------------------------------------------------------------ GitHub

    def _post(self, payload, decision, summary, context, target_url=None, state=None):
        from .github import post_status

        if not self.github.token or not payload.get("repo") or not payload.get("sha"):
            return False
        return post_status(self.github, payload["repo"], payload["sha"], decision, summary, context,
                           target_url=target_url, urlopen=self.urlopen, state=state)

    def _after_report(self, job, report):
        p = job.payload
        if not p.get("github"):
            return
        try:
            src = p.get("source") or {}
            url = "{}/v1/audits/{}/report".format(self.github.public_url, job.id) if self.github.public_url else None
            self._post(src, report["decision"], summary_line(report),
                       "{}/{}".format(self.github.context, src.get("path") or report["task"]["name"]), target_url=url)
            if p.get("parent"):
                self._maybe_aggregate(p["parent"])
        except Exception:  # the report is stored; a status update must not fail the job
            log.warning("job %s: GitHub status update failed", job.id, exc_info=True)

    def _maybe_aggregate(self, parent_id):
        """The last task of a PR to finish posts the aggregate status branch protection requires."""
        parent = self.queue.get(parent_id)
        if not parent or parent["status"] != "done" or not parent.get("report"):
            return
        children = parent["report"].get("children") or []
        decisions = []
        for c in children:
            j = self.queue.get(c["job_id"])
            if not j or j["status"] not in ("done", "dead") or not j.get("decision"):
                return
            decisions.append(j["decision"])
        overall = worst(decisions)
        tally = ", ".join("{} {}".format(decisions.count(d), d.lower()) for d in ("PASS", "FAIL", "QUARANTINE")
                          if decisions.count(d))
        self._post(parent["payload"], overall, "{} task(s): {}".format(len(decisions), tally), self.github.context)

    def _fanout(self, job):
        """A pull request: find its task directories, pack each, enqueue one audit job per task."""
        from .archive import InputError, make_tarball
        from .github import (CheckoutError, GitHubError, checkout, find_task_dirs, is_task_dir, list_pr_files,
                             task_dirs_from_files)
        import hashlib

        p, gh = job.payload, self.github
        dirs = None
        if gh.token:
            try:
                dirs = task_dirs_from_files(list_pr_files(gh, p["repo"], p["pr"], urlopen=self.urlopen), gh.tasks_glob)
            except GitHubError as e:
                raise RetryableError(str(e))
        children = []
        with tempfile.TemporaryDirectory(prefix="gauntlet-gate-pr-", dir=self.runner.tmpdir) as tmp:
            if dirs != []:
                try:
                    checkout(p["clone_url"], p["sha"], tmp, token=gh.token, paths=dirs, pr=p.get("pr"), hosts=gh.hosts,
                             allow_file=self.allow_file_clones)
                except CheckoutError as e:
                    raise RetryableError(str(e))
                if dirs is None:
                    dirs = find_task_dirs(tmp, gh.tasks_glob)
                else:
                    dirs = [d for d in dirs if is_task_dir(tmp, d)]
            for d in dirs:
                cid = "ghtask-" + hashlib.sha256("{}@{}:{}".format(p["repo"], p["sha"], d).encode()).hexdigest()[:40]
                payload = {"kind": "tarball", "name": d.rsplit("/", 1)[-1], "github": True, "parent": job.id,
                           "source": {"repo": p["repo"], "ref": p.get("ref"), "sha": p["sha"], "pr": p.get("pr"),
                                      "path": d}}
                blob = None
                try:
                    blob = make_tarball(os.path.join(tmp, *d.split("/")), self.policy.limits)
                except InputError as e:
                    payload["input_error"] = {"code": e.code, "message": e.message}
                self.queue.enqueue(payload, blob, job_id=cid)  # idempotent: a retried fan-out reuses ids
                children.append({"job_id": cid, "path": d})
                existing = self.queue.get(cid)
                if existing and existing["status"] == "queued":  # never overwrite a finished task's status
                    self._post(payload["source"], "PASS", "queued", "{}/{}".format(gh.context, d), state="pending")
        summary = {"kind": "fanout", "repo": p["repo"], "pr": p.get("pr"), "sha": p["sha"], "children": children}
        self.queue.complete(job.id, self.worker_id, summary, None)
        if not children:
            self._post(p, "PASS", "no task directories changed", gh.context)
        else:
            self._maybe_aggregate(job.id)


# ---------------------------------------------------------------------------- processes

def _setup_logging():
    if not logging.getLogger().handlers:
        logging.basicConfig(level=os.environ.get("GAUNTLET_GATE_LOG_LEVEL", "INFO"),
                            format="%(asctime)s %(levelname)s %(name)s %(processName)s: %(message)s")


def worker_main(queue_url=None, policy_data=None, stop_event=None, heartbeat_file=None, max_jobs=None, child=False):
    """Entry point of one worker process (`gate worker`, or a process started by `gate serve`)."""
    from .github import GitHubConfig
    from .queue import open_queue

    _setup_logging()
    flag = {"stop": False}

    def _stop(signum, frame):
        flag["stop"] = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, signal.SIG_IGN if child else _stop)  # serve's parent coordinates Ctrl-C
    queue = open_queue(queue_url)
    policy = Policy(policy_data) if policy_data else Policy.load(os.environ.get("GAUNTLET_GATE_POLICY"))
    worker = Worker(queue, policy, github=GitHubConfig.from_env(), heartbeat_file=heartbeat_file)
    log.info("worker %s consuming %s (policy %s %s)", worker.worker_id, queue.url, policy.name, policy.sha256[:12])
    n = worker.run(stop=lambda: flag["stop"] or (stop_event is not None and stop_event.is_set()), max_jobs=max_jobs)
    log.info("worker %s stopping after %d job(s)", worker.worker_id, n)
    queue.close()
    return n


def start_workers(n, queue_url, policy_data=None, heartbeat_file=None):
    """Start n worker processes (spawned, so nothing unsafe is inherited). Returns (stop_event, procs)."""
    ctx = multiprocessing.get_context("spawn")
    stop = ctx.Event()
    procs = []
    for i in range(n):
        hb = "{}.{}".format(heartbeat_file, i) if heartbeat_file and n > 1 else heartbeat_file
        proc = ctx.Process(target=worker_main, name="gate-worker-{}".format(i),
                           kwargs={"queue_url": queue_url, "policy_data": policy_data, "stop_event": stop,
                                   "heartbeat_file": hb, "child": True})
        proc.start()
        procs.append(proc)
    return stop, procs


def stop_workers(stop, procs, grace_s=None):
    """Ask workers to finish their current job and exit; kill them after grace_s."""
    grace_s = 150.0 if grace_s is None else grace_s
    stop.set()
    end = time.monotonic() + grace_s
    for proc in procs:
        proc.join(max(0.0, end - time.monotonic()))
    for proc in procs:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
