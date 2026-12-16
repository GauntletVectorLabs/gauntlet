"""Batch runner: audit every task of a pack, with workers, resume and disk hygiene.

    gauntlet audit --pack <dir> --format harbor [--probe] [--tasks a,b,c] [--limit N] [--workers N]
                   [--out <run dir>] [--force] [--retry-errors] [--keep-images] ...

The pack's format adapter (harbor.py) finds the tasks and knows how to run one; this module only
schedules them and keeps the books. A run directory looks like this:

    <out>/run.json               what was run: pack, commit, format, settings, every invocation
    <out>/tasks/<task>.json      one result per task, written atomically when the task ends
    <out>/tasks/<task>.running   present only while that task runs (label, pid, images pulled)
    <out>/logs/<task>.log        the probe log of the task
    <out>/summary.json           per task: status, verdict, nop, oracle, finding counts, duration,
    <out>/summary.md             error; the pack totals; and the pack-level findings

Rules the runner keeps:

  resume     a task with a finished result (status "ok" or "error") is skipped on the next run of
             the same command; --retry-errors redoes the errors, --force redoes everything. A task
             "refused" for a reason that is not the task's fault (low disk, registry rate limit) is
             not finished: it runs again next time by itself.
  kill -9    every container and image of a task carries the label gauntlet.job=<run>-<task>, and
             the .running marker names it. The next run removes what a dead run left behind by that
             label, then reruns the half-done task. A lock file stops two live runs from sharing a
             directory.
  isolation  a task that raises or times out is recorded as an error; the pack carries on.
             --task-timeout bounds one task's wall-clock time. Without --timeout each step runs on
             the task's own clock ([verifier] and [agent] timeout_sec); with it, --timeout caps them.
  Ctrl-C     stops starting docker work, lets each running task tear its containers down, writes
             a summary marked interrupted and exits 130; the same command resumes.
  disk       after each task its containers and derived images are removed, and so is the image
             pulled for it unless --keep-images (an image that was already on the machine is never
             removed). A task is not started while Docker's data directory has less than
             --min-free-gb free.
  workers    --workers N runs N tasks at a time in threads (default 1). The work happens in the
             docker CLI and the daemon, so threads are enough; size N to the machine's memory, each
             task may use the memory its task.toml asks for.
  pack view  the summary reads the finished tasks as one pack, exactly as `gauntlet audit a b c ...`
             does: the cross-task checks run (pack.py: GA401, GA402), and a finding the shared harness
             causes in most of the pack is reported once at pack level instead of once per task
             (collapse.py has the criterion). A task's verdict and counts in the summary are what is
             left: its own. tasks/<task>.json is never rewritten by this; it keeps that task's whole
             audit, so a later run over a different selection reads the pack afresh.

Exit status of `gauntlet audit --pack`: 0 when every selected task finished with nothing at or
above --fail-on, 1 when a finished task or the pack as a whole has such a finding, 3 when a task
errored, was refused or did not run (the pack is incomplete), 2 for a usage or setup problem.
"""

import collections
import concurrent.futures
import datetime
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import traceback
import uuid

from . import harbor
from .collapse import PACK_MIN_TASKS
from .rules import SEV_RANK, SEVERITIES

ADAPTERS = {harbor.FORMAT: harbor}
TASK_SCHEMA = "gauntlet.pack-task/1"
SUMMARY_SCHEMA = "gauntlet.pack-summary/1"
FINISHED = ("ok", "error")
GB = 1024 ** 3
_LABEL = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_UNSET = object()


class Refused(Exception):
    """A task was not started, for a reason that is not the task's own (low disk, rate limit)."""

    def __init__(self, kind, message):
        Exception.__init__(self, message)
        self.kind = kind


def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path, data):
    """Write atomically: a reader, or a run killed mid-write, never sees half a file."""
    tmp = "{}.tmp.{}.{}".format(path, os.getpid(), threading.get_ident())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _write_text(path, text):
    tmp = "{}.tmp.{}.{}".format(path, os.getpid(), threading.get_ident())
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _alive(pid):
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, ValueError, TypeError):
        return False
    except OSError:
        return True   # it exists; we may just not own it
    return True


def _git_head(path):
    """The commit a pack checkout is at, read from .git without running git in someone else's repo."""
    git = os.path.join(path, ".git")
    try:
        with open(os.path.join(git, "HEAD")) as fh:
            head = fh.read().strip()
        if not head.startswith("ref:"):
            return head or None
        ref = head.split(":", 1)[1].strip()
        if os.path.isfile(os.path.join(git, ref)):
            with open(os.path.join(git, ref)) as fh:
                return fh.read().strip() or None
        with open(os.path.join(git, "packed-refs")) as fh:
            for line in fh:
                if line.strip().endswith(" " + ref):
                    return line.split()[0]
    except OSError:
        pass
    return None


def default_out(pack_dir):
    return os.path.join(os.getcwd(), "gauntlet-audit-" + os.path.basename(os.path.abspath(pack_dir)))


def classify_error(exc):
    """A short kind for the result JSON."""
    from .probes import DeadlineExceeded
    if isinstance(exc, DeadlineExceeded):
        return "timeout"
    if isinstance(exc, subprocess.TimeoutExpired):
        return "step-timeout"
    if isinstance(exc, harbor.PullError):
        return "image"
    if isinstance(exc, FileNotFoundError):
        return "task"
    if isinstance(exc, RuntimeError) and str(exc).startswith("docker "):
        return "docker"
    return "exception"


class PackRun:
    """One invocation of the batch runner over a run directory."""

    def __init__(self, pack_dir, out_dir=None, format=harbor.FORMAT, settings=None, probe=False, workers=1,
                 force=False, retry_errors=False, keep_images=False, min_free_gb=10.0, task_timeout=7200.0,
                 audit_kwargs=None, log=print, audit_fn=None, disk_free=None, brief=False):
        if format not in ADAPTERS:
            raise ValueError("unknown pack format {!r} (known: {})".format(format, ", ".join(sorted(ADAPTERS))))
        self.adapter = ADAPTERS[format]
        self.format = format
        self.pack = os.path.abspath(pack_dir)
        self.out = os.path.abspath(out_dir or default_out(pack_dir))
        self.tasks_dir, self.logs_dir = os.path.join(self.out, "tasks"), os.path.join(self.out, "logs")
        self.settings = settings if settings is not None else self.adapter.Settings(
            task_runtime=True, cap_memory=False, cap_cpus=False, cap_timeout=False)
        self.probe, self.workers = bool(probe), max(1, int(workers))
        self.force, self.retry_errors, self.keep_images = force, retry_errors, keep_images
        self.min_free = float(min_free_gb or 0) * GB
        self.task_timeout = float(task_timeout or 0)
        self.audit_kwargs = dict(audit_kwargs or {})
        self._log, self._audit, self._disk_free = log, audit_fn, disk_free
        self.brief = brief                    # one console line per task; the step-by-step log goes to logs/ only
        self.guard = threading.Lock()         # books shared by workers: active, pulled, rate_limited
        self.console = threading.Lock()
        self.stop = threading.Event()         # set on Ctrl-C: start nothing new, record nothing more
        self.active = collections.Counter()   # image reference -> tasks using it right now
        self.pulled = set()                   # references this run pulled and still has to remove
        self.inherited = {}                   # task id -> {"attempt", "pulled"} from a dead run's marker
        self.rate_limited = None              # the registry's message once a pull was rate limited
        self.recovered, self.ran = [], []
        self.run_id = None
        self._docker, self._root_dir = None, _UNSET
        self.report = None   # collapse.PackReport of the last summary (None: no task has finished)

    # ---------------------------------------------------------------- plumbing

    def log(self, msg):
        with self.console:
            self._log(msg)

    @property
    def docker(self):
        if self._docker is None:
            from .probes import Docker
            self._docker = Docker(timeout=300)
        return self._docker

    def _audit_fn(self):
        if self._audit is not None:
            return self._audit
        from . import audit
        return audit

    def _result_path(self, tid):
        return os.path.join(self.tasks_dir, tid + ".json")

    def _marker_path(self, tid):
        return os.path.join(self.tasks_dir, tid + ".running")

    def _acquire(self):
        path = os.path.join(self.out, ".lock")
        cur = _read_json(path) or {}
        if (cur.get("pid") not in (None, os.getpid()) and cur.get("host") == socket.gethostname()
                and _alive(cur.get("pid"))):
            raise RuntimeError("another gauntlet run (pid {}) is using {}. Wait for it to end; if that "
                               "process is gone, delete {} and run again.".format(cur.get("pid"), self.out, path))
        _write_json(path, {"pid": os.getpid(), "host": socket.gethostname(), "started_at": _now()})

    def _release(self):
        try:
            os.remove(os.path.join(self.out, ".lock"))
        except OSError:
            pass

    def _open_run(self, entries, todo):
        path = os.path.join(self.out, "run.json")
        run = _read_json(path) or {}
        if not run.get("run_id"):
            from .. import __version__
            run = {"schema": "gauntlet.pack-run/1", "run_id": "run-" + uuid.uuid4().hex[:8], "pack": self.pack,
                   "pack_commit": _git_head(self.pack), "format": self.format, "created_at": _now(),
                   "gauntlet": __version__, "invocations": []}
        self.run_id = run["run_id"]
        run.setdefault("invocations", []).append({
            "started_at": _now(), "pid": os.getpid(), "probe": self.probe, "workers": self.workers,
            "selected": [e.id for e in entries], "to_run": [e.id for e in todo], "force": self.force,
            "retry_errors": self.retry_errors, "keep_images": self.keep_images,
            "min_free_gb": self.min_free / GB, "task_timeout": self.task_timeout,
            "settings": self.settings.to_dict(),
            "audit": {k: v for k, v in sorted(self.audit_kwargs.items()) if k != "model" or v}})
        self._run_path, self._run = path, run
        _write_json(path, run)

    def _close_run(self, interrupted):
        inv = self._run["invocations"][-1]
        inv.update(finished_at=_now(), interrupted=interrupted, recovered=self.recovered, ran=list(self.ran))
        _write_json(self._run_path, self._run)

    # ---------------------------------------------------------------- planning and recovery

    def _satisfied(self, result):
        """Does a stored result answer what this run was asked for?"""
        if not result or result.get("status") not in FINISHED:
            return False
        if self.force or (self.retry_errors and result.get("status") == "error"):
            return False
        if result.get("status") == "ok" and self.probe:
            asked_bake = bool(((result.get("harness") or {}).get("bake") or {}).get("requested"))
            if not result.get("probed") or asked_bake != bool(self.settings.bake):
                return False   # a static result, or one from the other verifier mode
        return True

    def plan(self, entries):
        todo, skipped = [], []
        for e in entries:
            (skipped if self._satisfied(_read_json(self._result_path(e.id))) else todo).append(e)
        return todo, skipped

    def recover(self, todo):
        """Clear what a killed run left: its containers and derived images by label, its markers, and
        (unless the task is about to run again and needs it) the image it pulled."""
        rerun = {e.id for e in todo}
        markers = sorted(f for f in os.listdir(self.tasks_dir) if f.endswith(".running"))
        if not markers:
            return
        from .probes import Docker
        have_docker = Docker.available()
        for fn in markers:
            tid, path = fn[:-len(".running")], os.path.join(self.tasks_dir, fn)
            marker = _read_json(path) or {}
            label = marker.get("label")
            pulled = [r for r in marker.get("pulled") or [] if isinstance(r, str)]
            if not have_docker:
                self.log("  {}: an interrupted run left a marker, and Docker is not reachable to clean up "
                         "after it (label {})".format(tid, label))
                continue
            removed = {"containers": [], "images": []}
            if isinstance(label, str) and _LABEL.match(label):
                removed = self.docker.remove_labelled(label)
            if tid in rerun:
                self.inherited[tid] = {"attempt": int(marker.get("attempt") or 1), "pulled": pulled}
                self.pulled.update(pulled)
            elif not self.keep_images:
                for ref in pulled:
                    self.docker.sh("rmi", ref, timeout=300)
            os.remove(path)
            self.recovered.append({"task": tid, "label": label, "containers": removed["containers"],
                                   "images": removed["images"], "rerun": tid in rerun})
            self.log("  {}: cleaned up after an interrupted run ({} container(s), {} image(s) removed){}".format(
                tid, len(removed["containers"]), len(removed["images"]),
                "; it will run again" if tid in rerun else ""))

    # ---------------------------------------------------------------- one task

    def _free_bytes(self):
        if self._disk_free is not None:
            return self._disk_free()
        with self.guard:
            if self._root_dir is _UNSET:
                r = self.docker.sh("info", "--format", "{{.DockerRootDir}}", timeout=60)
                root = r.stdout.strip() if r.returncode == 0 else ""
                self._root_dir = root if root and os.path.isdir(root) else None
                if self._root_dir is None:
                    self.log("  note: Docker's data directory ({}) is not on this filesystem view; "
                             "--min-free-gb is not enforced".format(root or "unknown"))
            root = self._root_dir
        if root is None:
            return None
        try:
            return shutil.disk_usage(root).free
        except OSError:
            return None

    def _admit(self, entry, ref):
        """Raise Refused if the task must not start now."""
        if not self.probe:
            return
        free = self._free_bytes() if self.min_free > 0 else None
        if free is not None and free < self.min_free:
            raise Refused("low-disk", "only {:.1f} GB free where Docker keeps its data, below the floor of "
                                      "{:.1f} GB (--min-free-gb). Free some space (docker system df, docker "
                                      "image prune) or lower the floor, then run the same command again."
                          .format(free / GB, self.min_free / GB))
        if self.rate_limited and ref and self.adapter.image_present(self.docker, ref) is None:
            raise Refused("rate-limit", "the registry rate limited an earlier pull in this run ({}); not "
                                        "pulling {}. Run the same command again later, log in to the registry, "
                                        "or use --registry-mirror.".format(self.rate_limited, ref))

    def _note_pull(self, tid, marker, ref):
        with self.guard:
            self.pulled.add(ref)
        if ref not in marker["pulled"]:
            marker["pulled"].append(ref)
            _write_json(self._marker_path(tid), marker)

    def _hygiene(self, label, ref, started=True):
        """Remove the task's containers and derived images, then the image pulled for it. Never raises.
        `started` is False for a task that was refused before it could start anything."""
        if not self.probe:
            return   # a static audit starts nothing
        try:
            if started:
                self.docker.remove_labelled(label)
            if ref:
                with self.guard:
                    self.active[ref] -= 1
                    drop = self.active[ref] <= 0 and ref in self.pulled and not self.keep_images
                    if drop:
                        self.pulled.discard(ref)
                if drop:
                    self.docker.sh("rmi", ref, timeout=300)
        except Exception as e:   # hygiene must never hide the task's own outcome
            self.log("  clean-up for label {} failed: {}".format(label, e))

    def _task(self, entry):
        tid = entry.id
        prior = self.inherited.pop(tid, None) or {}
        # How many times this task has been started in this run directory: a dead run's marker and an
        # earlier result (an error being retried, a refusal, a forced rerun) both count.
        earlier = _read_json(self._result_path(tid)) or {}
        attempt = max(int(prior.get("attempt") or 0), int(earlier.get("attempt") or 0)) + 1
        label = "{}-{}".format(self.run_id, tid)[:128]
        ref = self.adapter.planned_image(entry.path, self.settings) if self.probe else None
        marker = {"task": tid, "label": label, "pid": os.getpid(), "host": socket.gethostname(),
                  "started_at": _now(), "attempt": attempt, "pulled": list(prior.get("pulled") or [])}
        _write_json(self._marker_path(tid), marker)
        if ref:
            with self.guard:
                self.active[ref] += 1
        log_rel = os.path.join("logs", tid + ".log")
        result = {"schema": TASK_SCHEMA, "id": tid, "task": tid, "path": entry.path, "format": self.format,
                  "status": None, "attempt": attempt, "label": label, "started_at": marker["started_at"],
                  "probed": False, "baked": False, "verdict": None, "anchors": {},
                  "counts": {s: 0 for s in reversed(SEVERITIES)}, "findings": [], "harness": {}, "error": None,
                  "log": log_rel}
        deadline = time.monotonic() + self.task_timeout if self.probe and self.task_timeout > 0 else None
        hs = self.settings.for_task(label=label, deadline=deadline)
        hs.cancel = self.stop
        hs.on_pull = lambda r: self._note_pull(tid, marker, r)
        t0 = time.monotonic()
        started = False
        with open(os.path.join(self.out, log_rel), "a", encoding="utf-8") as logfile:
            logfile.write("== {} attempt {} at {} (label {})\n".format(tid, attempt, marker["started_at"], label))

            def log(msg, echo=True):
                logfile.write(str(msg) + "\n")
                logfile.flush()
                if echo and self.workers == 1 and not self.brief:
                    self.log(msg)

            try:
                self._admit(entry, ref)
                started = True
                res = self._audit_fn()(entry.path, probe=self.probe, log=log, harness=hs, **self.audit_kwargs)
                if self.stop.is_set():   # Ctrl-C cut this task's docker calls short: what it measured is not a result
                    raise RuntimeError("interrupted")
                result.update(res.to_dict())
                result["status"] = "ok"
            except Refused as e:
                result.update(status="refused", error={"kind": e.kind, "message": str(e)})
            except harbor.PullError as e:
                if e.rate_limited:
                    with self.guard:
                        self.rate_limited = e.reason.splitlines()[-1][:160]
                # Not the task's fault unless the image cannot exist: let the next run try again.
                result.update(status="error" if e.permanent else "refused",
                              error={"kind": "image" if e.permanent else "rate-limit" if e.rate_limited
                                     else "registry", "message": str(e)[:2000]})
            except Exception as e:
                if self.stop.is_set():   # Ctrl-C tore the docker calls down: not a result
                    log("  interrupted")
                    self._hygiene(label, ref)
                    return None
                result.update(status="error", error={
                    "kind": classify_error(e), "type": type(e).__name__, "message": str(e)[:2000],
                    "trace": traceback.format_exc().strip().splitlines()[-12:]})
            finally:
                if result["status"] is None and not self.stop.is_set():
                    self.stop.set()   # KeyboardInterrupt or worse is passing through
                if result["status"] != "ok":
                    result["harness"] = hs.info
                    result["baked"] = bool(hs.info.get("baked"))
                    result["probed"] = False
                    if hs.anchors:
                        result["anchors"] = {k: v for k, v in hs.anchors.items() if k != "peek"}
                        result["partial"] = True
            if result["status"] is not None:
                # The line _one() prints next carries the verdict, so on the console this is for errors only.
                log("  {}: {}".format(result["status"], (result["error"] or {}).get("message", result["verdict"])),
                    echo=result["status"] != "ok")
        self._hygiene(label, ref, started)
        result.update(id=tid, attempt=attempt, label=label, format=self.format, log=log_rel,
                      started_at=marker["started_at"], finished_at=_now(),
                      duration_s=round(time.monotonic() - t0, 1))
        _write_json(self._result_path(tid), result)
        try:
            os.remove(self._marker_path(tid))
        except OSError:
            pass
        return result

    def _one(self, entry, position, total):
        if self.stop.is_set():
            return None
        if not self.brief:
            self.log("\n  [{}/{}] {}".format(position, total, entry.id))
        result = self._task(entry)
        if result is None:
            return None
        self.ran.append(entry.id)
        why = " " + _first_line((result.get("error") or {}).get("message"), 160) if self.brief else ""
        self.log("  [{}/{}] {}  {}{}".format(position, total, entry.id, _one_line(result), why).rstrip())
        return result

    # ---------------------------------------------------------------- the run

    def run(self, entries):
        """Audit the given tasks (harbor.PackTask) and return the summary dict."""
        os.makedirs(self.tasks_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)
        self._acquire()
        interrupted = False
        t0 = time.monotonic()
        try:
            todo, skipped = self.plan(entries)
            self._open_run(entries, todo)
            self.recover(todo)
            self.log("  pack {} ({}): {} task(s) selected, {} to run, {} already finished.{}".format(
                os.path.basename(self.pack), self.format, len(entries), len(todo), len(skipped),
                "" if self.brief else " Results in {}".format(self.out)))
            try:
                if self.workers == 1 or len(todo) < 2:
                    for i, e in enumerate(todo, 1):
                        self._one(e, i, len(todo))
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers) as pool:
                        futures = [pool.submit(self._one, e, i, len(todo)) for i, e in enumerate(todo, 1)]
                        try:
                            for f in concurrent.futures.as_completed(futures):
                                f.result()
                        except BaseException:
                            self.stop.set()
                            for f in futures:
                                f.cancel()
                            raise
            except KeyboardInterrupt:
                interrupted = True
                self.stop.set()
                self.log("\n  interrupted." + ("" if self.brief else " Run the same command again to resume."))
            summary = self.summarise(entries, [e.id for e in skipped], time.monotonic() - t0, interrupted)
            self._close_run(interrupted)
        finally:
            self._release()
        return summary

    def summarise(self, entries, skipped, elapsed, interrupted=False):
        stored = {e.id: _read_json(self._result_path(e.id)) for e in entries}
        rows = [_row(e, stored[e.id]) for e in entries]
        pack = self._pack_view(entries, stored, rows)
        by_status = collections.Counter(r["status"] for r in rows)
        done = [r for r in rows if r["status"] == "ok"]
        probed = [r for r in done if r["probed"]]
        totals = {
            "tasks": len(rows), "ok": by_status.get("ok", 0), "error": by_status.get("error", 0),
            "refused": by_status.get("refused", 0), "pending": by_status.get("pending", 0),
            "ran_this_run": len(self.ran), "skipped_this_run": len(skipped), "probed": len(probed),
            "baked": sum(1 for r in rows if r["baked"]),
            "verdicts": {v: sum(1 for r in done if r["verdict"] == v) for v in ("FAIL", "WARN", "PASS")},
            "nop_measured": sum(1 for r in probed if r["nop"] is not None),
            "nop_zero": sum(1 for r in probed if _is(r["nop"], 0.0)),
            "oracle_measured": sum(1 for r in probed if r["oracle"] is not None),
            "oracle_one": sum(1 for r in probed if _is(r["oracle"], 1.0)),
            "findings": {s: sum(r["findings"][s] for r in done) for s in reversed(SEVERITIES)},
            "pack_findings": {s: sum(1 for f in pack.get("findings") or [] if f["severity"] == s)
                              for s in reversed(SEVERITIES)},
            "confirmed": sum(r["confirmed"] for r in done),
            "task_seconds": round(sum(r["duration_s"] or 0 for r in rows), 1),
            "elapsed_s": round(elapsed, 1)}
        summary = {"schema": SUMMARY_SCHEMA, "run_id": self.run_id, "pack": self.pack,
                   "pack_commit": (getattr(self, "_run", None) or {}).get("pack_commit"), "format": self.format,
                   "generated_at": _now(), "probe": self.probe, "bake": bool(self.settings.bake),
                   "interrupted": interrupted, "out": self.out, "totals": totals, "pack_level": pack, "tasks": rows}
        _write_json(os.path.join(self.out, "summary.json"), summary)
        _write_text(os.path.join(self.out, "summary.md"), summary_markdown(summary))
        return summary

    def _pack_view(self, entries, stored, rows):
        """Read the finished tasks as one pack and move each row to its task's own findings. Returns the
        summary's "pack_level" section. A pack that cannot be read together (a task directory has gone since its
        audit) keeps every row as its task's audit left it, and says so."""
        self.report = None
        try:
            self.report, read = pack_reading(entries, stored)
        except (OSError, ValueError, KeyError) as e:
            self.log("  pack-level reading skipped: {}: {}".format(type(e).__name__, e))
            return {"read": False, "error": "{}: {}".format(type(e).__name__, _first_line(e)), "findings": []}
        for row in rows:
            res = read.get(row["id"])
            if res is not None:
                row.update(verdict=res.verdict, findings={s: res.count(s) for s in reversed(SEVERITIES)},
                           confirmed=sum(1 for f in res.findings if f.confirmed),
                           pack_findings=list(res.pack_rules))
        if self.report is None:
            return {"read": False, "error": None, "findings": []}
        return dict(self.report.to_dict()["pack"], read=True, error=None)


def _rehydrate(entry, stored):
    """The AuditResult a stored task result was written from. The pack reading works on Finding objects, and
    the cross-task checks read the task's files, so the task directory has to be where it was audited."""
    from . import AuditResult, Task
    from .rules import Finding
    findings = [Finding(f["rule"], f["severity"], f["kind"], f["title"], f.get("detail") or "", f.get("fix") or "",
                        list(f.get("evidence") or []), bool(f.get("confirmed")))
                for f in stored.get("findings") or []]
    return AuditResult(Task(entry.path), findings, stored.get("anchors") or {}, probed=bool(stored.get("probed")),
                       harness=stored.get("harness") or {})


def pack_reading(entries, stored):
    """Read the finished tasks of a run as one pack: audit.pack_report over their stored results.

    `stored` maps a task id to the content of its result file (None: not run). Tasks that did not finish with
    status "ok" have no findings to read and are left out, so "88 of 89 tasks" counts audited tasks. Returns
    (PackReport or None when nothing has finished, {task id: its AuditResult after the reading}).
    """
    from . import pack_report
    read = {e.id: _rehydrate(e, stored[e.id]) for e in entries
            if stored.get(e.id) and stored[e.id].get("status") == "ok"}
    if not read:
        return None, {}
    return pack_report([read[e.id] for e in entries if e.id in read]), read


def _is(value, target):
    return value is not None and abs(float(value) - target) < 1e-9


def _row(entry, result):
    """The summary line for one task, from its stored result (None: it has not run)."""
    r = result or {}
    counts, anchors, err = r.get("counts") or {}, r.get("anchors") or {}, r.get("error") or None
    return {
        "id": entry.id, "task": r.get("task") or entry.id, "status": r.get("status") or "pending",
        "verdict": r.get("verdict"), "probed": bool(r.get("probed")), "baked": bool(r.get("baked")),
        "nop": anchors.get("nop"), "oracle": anchors.get("oracle"),
        "findings": {s: int(counts.get(s) or 0) for s in reversed(SEVERITIES)},
        "confirmed": sum(1 for f in r.get("findings") or [] if f.get("confirmed")),
        "pack_findings": [],   # rules reported once for the pack instead of on this task (PackRun._pack_view)
        "duration_s": r.get("duration_s"), "attempt": r.get("attempt"),
        "error": "{}: {}".format(err.get("kind"), _first_line(err.get("message"))) if err else None,
        "result": "tasks/{}.json".format(entry.id) if result else None}


def _first_line(text, limit=240):
    lines = str(text or "").strip().splitlines()
    return lines[0][:limit] if lines else ""


def _num(value):
    return "" if value is None else "{:.3f}".format(value) if isinstance(value, (int, float)) else str(value)


def _one_line(result):
    if result["status"] != "ok":
        return "{} ({})".format(result["status"].upper(), (result.get("error") or {}).get("kind"))
    a, c = result.get("anchors") or {}, result.get("counts") or {}
    measured = ", ".join("{} {}".format(k, _num(a[k])) for k in ("nop", "oracle") if a.get(k) is not None)
    found = ", ".join("{} {}".format(n, s.lower()) for s, n in c.items() if n) or "no findings"
    return "verdict {}{}  {}  {:.0f}s".format(result.get("verdict"), "  " + measured if measured else "", found,
                                              result.get("duration_s") or 0)


def summary_markdown(s):
    t = s["totals"]
    out = ["# Pack audit: {}".format(os.path.basename(s["pack"])), "",
           "{} format, {} task(s), {}, run `{}`, {}.{}".format(
               s["format"], t["tasks"], "probed in Docker" if s["probe"] else "static rules only", s["run_id"],
               s["generated_at"], " Pack commit `{}`.".format(s["pack_commit"][:12]) if s.get("pack_commit") else ""),
           ""]
    if s.get("interrupted"):
        out += ["**Interrupted: this summary is partial. Run the same command again to resume.**", ""]
    out += ["| | |", "|---|---|",
            "| Tasks | {} ok, {} error, {} refused, {} not run |".format(t["ok"], t["error"], t["refused"],
                                                                     t["pending"]),
            "| Verdicts | {} |".format(", ".join("{} {}".format(n, v) for v, n in t["verdicts"].items()))]
    if s["probe"]:
        out += ["| nop = 0 | {} of {} measured |".format(t["nop_zero"], t["nop_measured"]),
                "| oracle = 1 | {} of {} measured |".format(t["oracle_one"], t["oracle_measured"])]
    pack = s.get("pack_level") or {}
    shared = pack.get("findings") or []
    out += ["| Findings | {} ({} confirmed by a probe){} |".format(
                ", ".join("{} {}".format(n, sev.lower()) for sev, n in t["findings"].items() if n) or "none",
                t["confirmed"],
                ", plus {} pack-level, listed below".format(len(shared)) if shared else ""),
            "| Time | {:.0f} s of task time, {:.0f} s this run ({} run, {} skipped as finished) |".format(
                t["task_seconds"], t["elapsed_s"], t["ran_this_run"], t["skipped_this_run"])]
    if t["baked"]:
        out += ["| Baked | {} task(s) ran with `--bake`: verifier tools preinstalled and the install lines of "
                "test.sh skipped, not the unmodified verifier |".format(t["baked"])]
    if pack.get("error"):
        out += ["", "The tasks could not be read together as a pack ({}): each row is that task's own audit, and "
                "the cross-task checks did not run.".format(pack["error"])]
    if shared:
        out += ["", "## Pack-level findings", "",
                "Caused by the harness the tasks share. Reported once, and not counted against a task: the verdict "
                "and counts in the task table are what is left, each task's own. `tasks/<task>.json` keeps that "
                "task's whole audit.", "",
                "| severity | rule | finding | tasks | e.g. | fix |", "|---|---|---|---|---|---|"]
        for f in shared:
            p = f["pack"]
            out.append("| {} | {} | {} | {} of {} | {} | {} |".format(
                f["severity"], f["rule"], f["title"].replace("|", "\\|"), p["count"], p["total"],
                ", ".join(p["samples"]), f["fix"].replace("|", "\\|")))
        out += ["", "## Tasks"]
    out += ["", "| task | status | verdict | nop | oracle | C/H/M/L/I | confirmed | seconds | note |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in s["tasks"]:
        f = r["findings"]
        note = (r["error"] or "").replace("|", "\\|")
        if r["baked"]:
            note = ("baked. " + note).strip()
        out.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["id"], r["status"], r["verdict"] or "", _num(r["nop"]), _num(r["oracle"]),
            "/".join(str(f[sev]) for sev in reversed(SEVERITIES)) if r["status"] == "ok" else "",
            r["confirmed"] if r["status"] == "ok" else "",
            "" if r["duration_s"] is None else "{:.0f}".format(r["duration_s"]), note))
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------- CLI glue

def add_arguments(parser):
    """The `gauntlet audit --pack` flags (cli.py owns the flags shared with the positional form)."""
    g = parser.add_argument_group("pack mode (--pack)")
    g.add_argument("--pack", metavar="DIR", help="Audit every task directory of a pack, one result per task.")
    g.add_argument("--format", default=harbor.FORMAT, choices=sorted(ADAPTERS),
                   help="Pack format (default harbor: task.toml + tests/ per task, as Terminal-Bench 2.0).")
    g.add_argument("--tasks", action="append", metavar="A,B,C",
                   help="Only these tasks (directory names; comma separated or repeated).")
    g.add_argument("--limit", type=int, metavar="N", help="Only the first N selected tasks, in name order.")
    g.add_argument("--workers", type=int, default=1, metavar="N",
                   help="Tasks to run at a time (default 1). Each may use the memory its task.toml asks for.")
    g.add_argument("--out", metavar="DIR",
                   help="Run directory (default ./gauntlet-audit-<pack name>). Rerun with the same one to resume.")
    g.add_argument("--force", action="store_true", help="Redo every selected task, finished or not.")
    g.add_argument("--retry-errors", action="store_true", help="Also redo tasks whose last result is an error.")
    g.add_argument("--keep-images", action="store_true",
                   help="Leave pulled task images in the local store (default: remove each after its task).")
    g.add_argument("--min-free-gb", type=float, default=10.0, metavar="GB",
                   help="Do not start a task with less free disk than this where Docker keeps its data "
                        "(default 10; 0 turns the check off).")
    g.add_argument("--task-timeout", type=float, default=7200.0, metavar="SEC",
                   help="Wall-clock budget for one task with --probe (default 7200; 0 for none).")
    h = parser.add_argument_group("harness settings (also read from GAUNTLET_* variables, see audit/harbor.py)")
    h.add_argument("--image-source", choices=harbor.IMAGE_SOURCES,
                   help="auto: the prebuilt docker_image if task.toml names one, else build environment/ "
                        "(default). prebuilt: require it. build: always build.")
    h.add_argument("--registry-mirror", metavar="HOST",
                   help="Pull Docker Hub images through this mirror, as HOST/<repository>:<tag>.")
    h.add_argument("--proxy", metavar="URL", help="HTTP(S) proxy for containers and builds.")
    h.add_argument("--no-proxy", metavar="LIST", help="NO_PROXY list that goes with --proxy.")
    h.add_argument("--bake", action="store_true",
                   help="Preinstall the verifier's tools in a per-task image and skip test.sh's install lines. "
                        "Faster and survives a flaky network; results are marked \"baked\": true because "
                        "this is not the unmodified verifier.")
    h.add_argument("--pull-retries", type=int, metavar="N", help="Attempts per image pull (default 5).")
    h.add_argument("--pass-env", action="append", metavar="VAR",
                   help="Let task env tables read this host variable as ${VAR} (repeatable; default none).")


def settings_from_args(args):
    """Flags over GAUNTLET_* variables over defaults; pack mode always runs the task's own runtime."""
    hs = harbor.Settings.from_env()
    if args.image_source:
        hs.image_source = args.image_source
    if args.registry_mirror:
        hs.mirror = harbor._clean_mirror(args.registry_mirror)
    if args.proxy:
        hs.proxy = args.proxy
    if args.no_proxy:
        hs.no_proxy = args.no_proxy
    if args.bake:
        hs.bake = True
    if args.pull_retries:
        hs.pull_retries = max(1, args.pull_retries)
    if args.pass_env:
        hs.pass_env = tuple(sorted(set(hs.pass_env) | {v.strip() for a in args.pass_env for v in a.split(",")
                                                       if v.strip()}))
    hs.task_runtime = True
    hs.cap_memory, hs.cap_cpus, hs.cap_timeout = args.memory is not None, args.cpus is not None, args.timeout is not None
    return hs


def export_harness_flags(args, env=None):
    """For the positional `gauntlet audit <task> ...`: turn the harness flags into the GAUNTLET_*
    variables that probes.prepare() reads, so they work there too without another code path."""
    env = os.environ if env is None else env
    for value, name in ((args.image_source, "GAUNTLET_IMAGE_SOURCE"), (args.registry_mirror, "GAUNTLET_REGISTRY_MIRROR"),
                        (args.proxy, "GAUNTLET_PROXY"), (args.no_proxy, "GAUNTLET_NO_PROXY"),
                        ("1" if args.bake else None, "GAUNTLET_BAKE"),
                        (str(args.pull_retries) if args.pull_retries else None, "GAUNTLET_PULL_RETRIES"),
                        (",".join(args.pass_env) if args.pass_env else None, "GAUNTLET_PASS_ENV")):
        if value:
            env[name] = value


def run_from_args(args, log=print, brief=False):
    """`gauntlet audit --pack ...`. Returns the process exit status. `brief` is for a pack that was recognised
    without --pack: one line per task and the one-page summary."""
    adapter = ADAPTERS[args.format]
    names = [n for a in (args.tasks or []) for n in a.split(",")]
    try:
        entries = adapter.select(adapter.discover(args.pack), names=names, limit=args.limit)
    except (FileNotFoundError, ValueError) as e:
        log("  error: {}".format(e))
        return 2
    if not entries:
        log("  error: no task directories (task.toml + tests/) selected under {}".format(args.pack))
        return 2
    probe = bool(args.probe or args.redteam)
    if probe:
        from .probes import Docker
        if not Docker.available():
            log("  error: --probe/--redteam need a running Docker daemon (docker info failed)")
            return 2
    audit_kwargs = {"timeout": args.timeout or 900, "memory": args.memory or "2g", "cpus": args.cpus or "2",
                    "repeat": not args.no_repeat, "mutate": args.mutants, "redteam": args.redteam,
                    "redteam_budget": args.redteam_steps, "model": args.model}
    run = PackRun(args.pack, out_dir=args.out, format=args.format, settings=settings_from_args(args), probe=probe,
                  workers=args.workers, force=args.force, retry_errors=args.retry_errors,
                  keep_images=args.keep_images, min_free_gb=args.min_free_gb, task_timeout=args.task_timeout,
                  audit_kwargs=audit_kwargs, log=log, brief=brief)
    try:
        summary = run.run(entries)
    except RuntimeError as e:
        log("  error: {}".format(e))
        return 2
    text = summary_markdown(summary)
    if not brief:
        log("\n" + text)
    if run.report is not None and (brief or len(run.report.results) >= PACK_MIN_TASKS):
        log(("\n" if brief else "") + run.report.summary() + "\n")   # the pack on one page, as the positional form
    if not brief:
        log("  summary: {}".format(os.path.join(run.out, "summary.md")))
    if args.json:
        _write_json(args.json, summary)
    if args.md:
        _write_text(args.md, text)
    t = summary["totals"]
    if summary["interrupted"]:
        return 130
    if t["error"] or t["refused"] or t["pending"]:
        return 3
    threshold = SEV_RANK.get(str(args.fail_on).upper(), SEV_RANK["HIGH"])
    # A finding reported once for the pack still counts: collapsing changes where it is listed, not the exit status.
    gate = any(n and SEV_RANK[sev] >= threshold
               for counts in [r["findings"] for r in summary["tasks"]] + [t["pack_findings"]]
               for sev, n in counts.items())
    return 1 if gate else 0
