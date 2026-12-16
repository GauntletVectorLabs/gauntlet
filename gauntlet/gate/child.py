"""The audit child: one fresh interpreter per job, killed by its parent if it runs long.

Started by worker.AuditRunner as `python -m gauntlet.gate.child` in a new session (so its pid is
also its process-group id, and the parent can kill it together with anything it spawned, e.g.
`docker` CLI calls). It reads a JSON spec on stdin and writes results as JSON files into its
working directory, never to stdout: probe logs and stray prints cannot corrupt the result.

Why a child process at all? Everything that touches untrusted input happens here:
decompressing and extracting the tarball, scanning the tree, running regex rules over
contractor-written files (a crafted file can make a regex backtrack for minutes), and driving
Docker in probe mode. If any of that hangs or blows up, the parent kills one process group and
reports QUARANTINE; the worker itself never runs the risky code.

Stages, each written as soon as it finishes so a timeout still leaves partial results:

    1. input    extract the tarball (archive.extract_tarball) or scan the directory
                (archive.scan_tree); InputError -> result with an error code, exit 0
    2. static   the static audit (always) -> static.json
    3. probe    the Docker probes (only when the parent enabled them) -> result.json

The parent removes secrets from the environment before starting this process and sets
GAUNTLET_JOB_LABEL so probe containers and images can be found and removed by label if this
process has to be killed. As a backstop against an orphaned child (its worker was SIGKILLed),
SIGALRM ends the process shortly after its deadline.
"""

import importlib
import json
import os
import signal
import subprocess
import sys
import time

from .archive import InputError, Limits, extract_tarball, find_task_root, scan_tree, tree_digest


def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp, path)  # atomic: the parent never reads a half-written file


def _load_target(target):
    module, _, name = target.partition(":")
    return getattr(importlib.import_module(module), name or "audit")


def _declared_name(root):
    try:
        from ..audit.task import _parse_toml

        with open(os.path.join(root, "task.toml"), encoding="utf-8", errors="replace") as fh:
            name = ((_parse_toml(fh.read()) or {}).get("task") or {}).get("name")
        return str(name)[:200] if name else None
    except Exception:
        return None


def _log(msg):
    sys.stderr.write(str(msg) + "\n")
    sys.stderr.flush()


def run(spec):
    result = {"errors": [], "audit": None, "probed": False, "partial": False, "digest": None,
              "root": None, "declared_name": None, "timings": {}}
    limits = Limits.from_dict(spec.get("limits") or {})
    t0 = time.time()

    # 1. input
    try:
        if spec["input"]["kind"] == "tarball":
            dest = os.path.join(spec["workdir"], "task")
            os.mkdir(dest, 0o700)
            extract_tarball(spec["input"]["path"], dest, limits)
            root = find_task_root(dest)
        else:
            root = os.path.abspath(spec["input"]["path"])
            if not os.path.isdir(root):
                raise InputError("not-a-task", "not a directory")
            scan_tree(root, limits)
            if not os.path.isfile(os.path.join(root, "task.toml")):
                raise InputError("not-a-task", "no task.toml in the task directory")
            result["digest"] = tree_digest(root)
    except InputError as e:
        result["errors"].append({"code": e.code, "message": e.message})
        result["timings"]["input_ms"] = int((time.time() - t0) * 1000)
        _write_json(spec["result_path"], result)
        return result
    result["root"] = root
    result["declared_name"] = _declared_name(root)
    result["timings"]["input_ms"] = int((time.time() - t0) * 1000)

    # 2. static audit (always)
    audit = _load_target(spec.get("audit_target") or "gauntlet.audit:audit")
    t1 = time.time()
    try:
        static = audit(root).to_dict()
        static.pop("path", None)  # an absolute temp path tells a reader nothing and leaks layout
    except Exception as e:  # a crash in a rule must not take the worker down
        result["errors"].append({"code": "audit-error",
                                 "message": "static audit crashed: {}: {}".format(type(e).__name__, str(e)[:200])})
        _write_json(spec["result_path"], result)
        return result
    result["audit"] = static
    result["timings"]["static_ms"] = int((time.time() - t1) * 1000)
    _write_json(spec["static_path"], result)

    # 3. probes (only if the parent decided there is budget and a daemon)
    probe = spec.get("probe") or {}
    if probe.get("enabled"):
        t2 = time.time()
        step = max(10.0, float(spec.get("deadline", time.time() + 900)) - time.time())
        try:
            res = audit(root, probe=True, timeout=step, memory=probe.get("memory", "2g"), cpus=probe.get("cpus", "2"),
                        log=_log, repeat=bool(probe.get("repeat", False)), mutate=int(probe.get("mutants", 4)))
            full = res.to_dict()
            full.pop("path", None)
            result["audit"], result["probed"] = full, True
        except subprocess.TimeoutExpired:
            result["errors"].append({"code": "audit-timeout", "message": "a probe step exceeded its timeout"})
            result["partial"] = True
        except RuntimeError as e:  # probes.py raises RuntimeError for Docker failures
            result["errors"].append({"code": "probe-infra-error", "message": str(e)[:300]})
            result["partial"] = True
        except Exception as e:
            result["errors"].append({"code": "audit-error",
                                     "message": "probe crashed: {}: {}".format(type(e).__name__, str(e)[:200])})
            result["partial"] = True
        result["timings"]["probe_ms"] = int((time.time() - t2) * 1000)
    _write_json(spec["result_path"], result)
    return result


def main():
    spec = json.loads(sys.stdin.read())
    hard = spec.get("deadline")
    if hard and hasattr(signal, "alarm"):
        signal.alarm(max(1, int(float(hard) - time.time()) + 15))
    run(spec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
