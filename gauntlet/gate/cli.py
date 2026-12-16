"""`gauntlet gate`: the command line for the gate.

    gauntlet gate check  <task dirs...> [--probe auto|never|always] [--budget 120] [--policy p.json]
                         [--json out.json] [--md summary.md] [--report-dir DIR] [--jobs N]
                         [--quarantine-exit N]
        Local, no server: audit each directory, print one decision per task, exit 0 (all PASS),
        1 (any FAIL) or the quarantine code (default 3; any QUARANTINE and no FAIL). This is what
        the GitHub Action runs.
    gauntlet gate serve  [--host 127.0.0.1] [--port 8080] [--queue URL] [--workers N] [--policy p.json]
        The HTTP API plus N worker processes on this machine (--workers 0: API only).
    gauntlet gate worker [--queue URL] [--concurrency N] [--policy p.json] [--heartbeat-file F]
        Worker processes only, for a separate worker tier (Kubernetes worker Deployment).
    gauntlet gate submit <task dir> --server URL [--token T] [--wait] [--timeout 120] [--json out.json]
        Pack a task directory, upload it to a running gate, optionally wait for the decision, and
        exit with its code. Prefer GAUNTLET_GATE_TOKEN in the environment to --token, which is
        visible to other users in the process list.

Wire into the main CLI with `add_parser(subparsers)`; `python -m gauntlet.gate.cli ...` also works.
"""

import argparse
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from .policy import PROBE_MODES, Policy, worst

DEFAULT_PORT = 8080


def add_parser(subparsers):
    """Register `gate` on an argparse subparsers object (the main `gauntlet` CLI's)."""
    g = subparsers.add_parser("gate", help="CI/CD gate: screen RL environment tasks and decide PASS / FAIL / "
                                           "QUARANTINE.", description=__doc__.split("\n\n")[0])
    gs = g.add_subparsers(dest="gate_command", metavar="{check,serve,worker,submit}")
    gs.required = True

    c = gs.add_parser("check", help="Gate task directories locally (no server). Exit 0 / 1 / quarantine code.")
    c.add_argument("tasks", nargs="+", help="Harbor task directories (each holds task.toml).")
    c.add_argument("--probe", choices=PROBE_MODES, default=None,
                   help="Docker probes: never, always, or auto (if a daemon is up and the budget allows). "
                        "Default: the policy's mode (auto).")
    c.add_argument("--budget", type=float, default=None,
                   help="Seconds per task before the audit is killed and the task quarantined (default: policy, 120).")
    c.add_argument("--policy", default=os.environ.get("GAUNTLET_GATE_POLICY"), help="Policy JSON file.")
    c.add_argument("--json", help="Write the report (one task) or a list of reports (several) here.")
    c.add_argument("--md", help="Write a Markdown summary (PR comment / step summary) here.")
    c.add_argument("--report-dir", help="Also write one <task>.json report per task into this directory.")
    c.add_argument("--jobs", type=int, default=1, help="Audit this many tasks at once (default 1).")
    c.add_argument("--quarantine-exit", type=int, default=None, help="Exit code for QUARANTINE (default 3).")
    c.set_defaults(gate_handler=cmd_check)

    s = gs.add_parser("serve", help="Run the HTTP API and N local worker processes.")
    s.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1; 0.0.0.0 in a container).")
    s.add_argument("--port", type=int, default=DEFAULT_PORT)
    s.add_argument("--queue", default=None, help="Queue URL: sqlite:///gate.db or redis://host:6379/0 "
                                                 "(default $GAUNTLET_GATE_QUEUE, else sqlite:///gauntlet-gate.db).")
    s.add_argument("--workers", type=int, default=1, help="Worker processes to run beside the API (0 = none).")
    s.add_argument("--policy", default=os.environ.get("GAUNTLET_GATE_POLICY"), help="Policy JSON file.")
    s.add_argument("--log-level", default="info")
    s.set_defaults(gate_handler=cmd_serve)

    w = gs.add_parser("worker", help="Run queue workers (no API).")
    w.add_argument("--queue", default=None, help="Queue URL (default $GAUNTLET_GATE_QUEUE).")
    w.add_argument("--concurrency", type=int, default=1, help="Worker processes (default 1).")
    w.add_argument("--policy", default=os.environ.get("GAUNTLET_GATE_POLICY"), help="Policy JSON file.")
    w.add_argument("--heartbeat-file", default=os.environ.get("GAUNTLET_GATE_HEARTBEAT_FILE"),
                   help="Touch this file every loop (for a liveness probe).")
    w.add_argument("--max-jobs", type=int, default=None, help="Exit after this many jobs (single process only).")
    w.set_defaults(gate_handler=cmd_worker)

    sb = gs.add_parser("submit", help="Upload a task to a running gate and (with --wait) exit with its decision.")
    sb.add_argument("task", help="Task directory to pack and upload.")
    sb.add_argument("--server", default=os.environ.get("GAUNTLET_GATE_SERVER"), help="Gate base URL.")
    sb.add_argument("--token", default=None, help="Bearer token (default $GAUNTLET_GATE_TOKEN).")
    sb.add_argument("--wait", action="store_true", help="Wait for the decision and exit with its code.")
    sb.add_argument("--timeout", type=float, default=120.0, help="Seconds to wait with --wait (default 120).")
    sb.add_argument("--probe", choices=PROBE_MODES, default=None)
    sb.add_argument("--name", default=None, help="Task label (default: the directory name).")
    sb.add_argument("--repo", default=None)
    sb.add_argument("--sha", default=None)
    sb.add_argument("--pr", type=int, default=None)
    sb.add_argument("--ref", default=None)
    sb.add_argument("--path", default=None, help="Repository path of the task, recorded in the report.")
    sb.add_argument("--json", help="Write the report here.")
    sb.add_argument("--quarantine-exit", type=int, default=3, help="Exit code when no decision arrives in time.")
    sb.set_defaults(gate_handler=cmd_submit)

    g.set_defaults(func=cmd_gate)
    return g


def cmd_gate(args):
    code = args.gate_handler(args)
    sys.exit(code)


# ---------------------------------------------------------------------------- check

def _print_report(r):
    from .report import summary_line

    name = r["task"]["source"].get("path") or r["task"]["name"]
    print("  {:<10}  {}".format(r["decision"], name))
    print("              {}".format(summary_line(r)[:150]))
    infos = [x for x in r["reasons"] if x["effect"] == "INFO"]
    for x in infos[:2]:
        print("              note: {}".format(x["message"][:150]))


def _report_filename(r, used):
    base = (r["task"]["source"].get("path") or r["task"]["name"] or "task").strip("/").replace("/", "__")
    base = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in base)[:120] or "task"
    name, i = base, 1
    while name in used:
        i += 1
        name = "{}-{}".format(base, i)
    used.add(name)
    return name + ".json"


def cmd_check(args):
    from .worker import run_local
    from .report import format_markdown

    policy = Policy.load(args.policy).with_overrides(quarantine_exit_code=args.quarantine_exit)
    missing = [t for t in args.tasks if not os.path.isdir(t)]
    if missing:
        print("  error: not a directory: {}".format(", ".join(missing)), file=sys.stderr)
        return 2
    t0 = time.time()
    reports = run_local(args.tasks, policy, probe_mode=args.probe, budget_s=args.budget, jobs=max(1, args.jobs),
                        log_fn=print)
    print()
    for r in reports:
        _print_report(r)
    decisions = [r["decision"] for r in reports]
    overall = worst(decisions)
    print("\n  Gate: {} ({} task(s): {}) in {:.1f}s, policy {} {}".format(
        overall, len(reports), ", ".join("{} {}".format(decisions.count(d), d.lower())
                                         for d in ("PASS", "FAIL", "QUARANTINE") if decisions.count(d)),
        time.time() - t0, reports[0]["policy"]["name"] if reports else policy.name,
        (reports[0]["policy"]["sha256"] if reports else policy.sha256)[:12]))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(reports[0] if len(reports) == 1 else reports, fh, indent=2)
    if args.report_dir:
        os.makedirs(args.report_dir, exist_ok=True)
        used = set()
        for r in reports:
            with open(os.path.join(args.report_dir, _report_filename(r, used)), "w") as fh:
                json.dump(r, fh, indent=2)
    if args.md:
        with open(args.md, "w") as fh:
            fh.write(format_markdown(reports))
    return policy.exit_code(overall)


# ---------------------------------------------------------------------------- serve / worker

def cmd_serve(args):
    from .service import serve

    try:
        serve(host=args.host, port=args.port, queue_url=args.queue, workers=max(0, args.workers),
              policy=Policy.load(args.policy), log_level=args.log_level)
    except RuntimeError as e:
        print("  error: {}".format(e), file=sys.stderr)
        return 2
    return 0


def cmd_worker(args):
    from .worker import start_workers, stop_workers, worker_main

    policy = Policy.load(args.policy)
    if args.concurrency <= 1:
        worker_main(queue_url=args.queue, policy_data=policy.to_dict(), heartbeat_file=args.heartbeat_file,
                    max_jobs=args.max_jobs)
        return 0
    import signal

    stop, procs = start_workers(args.concurrency, args.queue, policy.to_dict(), heartbeat_file=args.heartbeat_file)
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        while any(p.is_alive() for p in procs) and not stop.is_set():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    stop_workers(stop, procs)
    return 0


# ---------------------------------------------------------------------------- submit

def _http(method, url, token=None, data=None, timeout=60.0, content_type=None):
    headers = {"User-Agent": "gauntlet-gate-submit", "Accept": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read() or b"{}")
        except ValueError:
            body = {}
        return e.code, body


def cmd_submit(args):
    from .archive import InputError, make_tarball

    if not args.server or not args.server.startswith(("http://", "https://")):
        print("  error: --server must be an http(s) URL (or set GAUNTLET_GATE_SERVER)", file=sys.stderr)
        return 2
    token = args.token or os.environ.get("GAUNTLET_GATE_TOKEN") or None
    host = urllib.parse.urlsplit(args.server).hostname or ""
    if token and args.server.startswith("http://") and host not in ("localhost", "127.0.0.1", "::1"):
        print("  warning: sending a bearer token over plain http to {}".format(host), file=sys.stderr)
    try:
        blob = make_tarball(args.task)
    except InputError as e:
        print("  error: {}: {}".format(e.code, e.message), file=sys.stderr)
        return 2
    params = {"name": args.name or os.path.basename(os.path.abspath(args.task)), "probe": args.probe,
              "repo": args.repo, "sha": args.sha, "pr": args.pr, "ref": args.ref, "path": args.path}
    qs = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    base = args.server.rstrip("/")
    try:
        status, body = _http("POST", "{}/v1/audits?{}".format(base, qs), token, blob, content_type="application/gzip")
    except (urllib.error.URLError, OSError) as e:
        print("  error: cannot reach {}: {}".format(base, type(e).__name__), file=sys.stderr)
        return 2
    if status != 202 or "job_id" not in body:
        print("  error: upload rejected (HTTP {}): {}".format(status, body.get("detail", body)), file=sys.stderr)
        return 2
    job_id = body["job_id"]
    print("  submitted {} ({:.1f} KB) as job {}".format(args.task, len(blob) / 1024.0, job_id))
    if not args.wait:
        return 0
    end = time.monotonic() + args.timeout
    delay = 0.1
    report = None
    while time.monotonic() < end:
        try:
            status, body = _http("GET", "{}/v1/audits/{}/report".format(base, job_id), token, timeout=30)
        except (urllib.error.URLError, OSError):
            status, body = 0, {}
        if status == 200:
            report = body
            break
        if status not in (0, 202):
            print("  error: HTTP {} while waiting: {}".format(status, body.get("detail", body)), file=sys.stderr)
            return 2
        time.sleep(min(delay, max(0.0, end - time.monotonic())))
        delay = min(1.0, delay * 1.5)
    if report is None:
        # No decision is not a pass. Write a local QUARANTINE report so summaries list the task.
        from .worker import finalize

        msg = "no decision from {} within {:.0f}s (job {} still pending)".format(base, args.timeout, job_id)
        report = finalize(None, Policy().with_overrides(quarantine_exit_code=args.quarantine_exit), job_id,
                          args.probe or "auto", time.time() - args.timeout, time.time() - args.timeout,
                          name=params["name"], source={k: params[k] for k in ("repo", "ref", "sha", "pr", "path")},
                          errors=[{"code": "audit-timeout", "message": msg}])
    _print_report(report)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2)
    return int(report.get("exit_code", args.quarantine_exit))


# ---------------------------------------------------------------------------- standalone

def main(argv=None):
    """`python -m gauntlet.gate.cli <subcommand> ...` without the main gauntlet CLI."""
    logging.basicConfig(level=os.environ.get("GAUNTLET_GATE_LOG_LEVEL", "WARNING"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="gauntlet")
    sub = parser.add_subparsers(dest="command")
    sub.required = True
    add_parser(sub)
    args = parser.parse_args(["gate"] + list(sys.argv[1:] if argv is None else argv))
    args.func(args)


if __name__ == "__main__":
    main()
