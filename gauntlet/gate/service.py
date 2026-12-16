"""HTTP API for the gate (FastAPI). Install with the `gate` extra; imported lazily.

    POST /v1/audits               raw tar.gz body; ?name=&probe=&repo=&sha=&pr=&ref=&path=
                                  -> 202 {job_id, status, status_url, report_url}
    POST /v1/audits/sync          same, then long-polls up to ?timeout= seconds (default 120)
                                  -> 200 report when it finishes in time, else 202 like above
    GET  /v1/audits/{id}          job status (queued | running | done | dead) and decision
    GET  /v1/audits/{id}/report   200 report, 202 while pending, 404 unknown
    POST /v1/webhooks/github      GitHub pull_request webhooks (HMAC-verified), enqueues a fan-out
    GET  /healthz                 liveness: the process is serving
    GET  /readyz                  readiness: the queue answers
    GET  /metrics                 Prometheus text format

The API never audits anything itself: it validates, stores the upload in the queue and returns.
Workers (separate processes or pods) do the work, which keeps the request path fast and keeps
untrusted input out of the API process.

Security:
  * Bearer token (GAUNTLET_GATE_TOKEN) on every /v1/audits route when set, compared in constant
    time. The webhook route uses GitHub's HMAC signature instead (GAUNTLET_WEBHOOK_SECRET) and
    is disabled until a secret is configured. /healthz, /readyz and /metrics are open: restrict
    them at the network layer (see deploy/k8s/networkpolicy.yaml).
  * The upload limit is enforced twice: against Content-Length before reading, and on the
    bytes actually received while streaming, so a missing or lying header cannot get a larger
    body into memory. No multipart parsing: the body is the tarball.
  * Query parameters are validated against narrow patterns; errors never echo the queue URL or
    any credential.

/metrics is computed from the shared queue, so every API replica reports the same
cluster-wide numbers: aggregate with max(), not sum(), across replicas.
"""

import asyncio
import hmac
import json
import os
import re
import time
from typing import Optional

from .archive import MB
from .policy import PROBE_MODES, Policy

_JOB_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SHA = re.compile(r"^[0-9a-fA-F]{7,64}$")
_REPO = re.compile(r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
WEBHOOK_LIMIT = 10 * MB


def _require_fastapi():
    try:
        import fastapi  # noqa: F401
        import starlette  # noqa: F401
    except ImportError:
        raise RuntimeError("the gate HTTP service needs FastAPI and uvicorn: pip install 'gauntlet-agent[gate]'")


def render_metrics(m):
    """Prometheus text exposition (version 0.0.4) for queue.metrics()."""
    out = ["# HELP gauntlet_gate_jobs_total Tasks judged, by gate decision.",
           "# TYPE gauntlet_gate_jobs_total counter"]
    for decision, n in sorted(m["jobs"].items()):
        out.append('gauntlet_gate_jobs_total{{decision="{}"}} {}'.format(decision, n))
    out += ["# HELP gauntlet_gate_queue_depth Jobs waiting to be claimed, including delayed retries.",
            "# TYPE gauntlet_gate_queue_depth gauge", "gauntlet_gate_queue_depth {}".format(m["queue_depth"]),
            "# HELP gauntlet_gate_jobs_delayed Jobs waiting for a retry backoff to expire.",
            "# TYPE gauntlet_gate_jobs_delayed gauge", "gauntlet_gate_jobs_delayed {}".format(m["delayed"]),
            "# HELP gauntlet_gate_jobs_running Jobs currently leased by a worker.",
            "# TYPE gauntlet_gate_jobs_running gauge", "gauntlet_gate_jobs_running {}".format(m["running"]),
            "# HELP gauntlet_gate_dead_letter_total Jobs that ran out of attempts.",
            "# TYPE gauntlet_gate_dead_letter_total counter",
            "gauntlet_gate_dead_letter_total {}".format(m["dead_letter"]),
            "# HELP gauntlet_gate_sla_misses_total Reports that took longer than the budget, end to end.",
            "# TYPE gauntlet_gate_sla_misses_total counter", "gauntlet_gate_sla_misses_total {}".format(m["sla_miss"]),
            "# HELP gauntlet_gate_job_duration_seconds Submission-to-report time.",
            "# TYPE gauntlet_gate_job_duration_seconds histogram"]
    for le, n in m["duration_buckets"]:
        out.append('gauntlet_gate_job_duration_seconds_bucket{{le="{}"}} {}'.format(le, n))
    out += ["gauntlet_gate_job_duration_seconds_sum {:.6f}".format(m["duration_sum"]),
            "gauntlet_gate_job_duration_seconds_count {}".format(m["duration_count"])]
    return "\n".join(out) + "\n"


def _clean_text(value, limit):
    if value is None:
        return None
    text = "".join(ch for ch in str(value) if ch.isprintable())[:limit].strip()
    return text or None


def create_app(queue=None, queue_url=None, policy=None, token=None, webhook_secret=None, github=None,
               max_upload_bytes=None):
    """Build the FastAPI app. Arguments default to the environment:

    GAUNTLET_GATE_QUEUE, GAUNTLET_GATE_POLICY (path to policy JSON), GAUNTLET_GATE_TOKEN,
    GAUNTLET_WEBHOOK_SECRET, and the GAUNTLET_GITHUB_* settings in github.GitHubConfig.
    """
    _require_fastapi()
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, PlainTextResponse
    from starlette.concurrency import run_in_threadpool

    from .. import __version__
    from .github import GitHubConfig, clone_url_allowed, parse_pull_request, safe_rel_path, verify_signature
    from .queue import open_queue
    from .worker import finalize

    env = os.environ
    policy = policy or Policy.load(env.get("GAUNTLET_GATE_POLICY"))
    token = token if token is not None else (env.get("GAUNTLET_GATE_TOKEN") or None)
    secret = webhook_secret if webhook_secret is not None else (env.get("GAUNTLET_WEBHOOK_SECRET") or None)
    gh = github or GitHubConfig.from_env()
    q = queue or open_queue(queue_url)
    limit = int(max_upload_bytes or policy.limits.max_compressed_bytes)

    app = FastAPI(title="Gauntlet Gate", version=__version__,
                  description="Screens RL environment tasks and returns PASS / FAIL / QUARANTINE.")
    app.state.queue, app.state.policy = q, policy

    def authorize(request):
        if not token:
            return
        header = request.headers.get("authorization") or ""
        given = header[7:].strip() if header[:7].lower() == "bearer " else ""
        if not hmac.compare_digest(given.encode(), token.encode()):
            raise HTTPException(status_code=401, detail="missing or invalid bearer token",
                                headers={"WWW-Authenticate": "Bearer"})

    async def read_body(request, max_bytes):
        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                if int(declared) > max_bytes:
                    raise HTTPException(status_code=413, detail="body exceeds {} bytes".format(max_bytes))
            except ValueError:
                raise HTTPException(status_code=400, detail="bad Content-Length")
        buf = bytearray()
        async for chunk in request.stream():
            buf += chunk
            if len(buf) > max_bytes:
                raise HTTPException(status_code=413, detail="body exceeds {} bytes".format(max_bytes))
        return bytes(buf)

    def links(job_id):
        return {"status_url": "/v1/audits/{}".format(job_id), "report_url": "/v1/audits/{}/report".format(job_id)}

    def job_view(job):
        rep = job.get("report") or {}
        view = {"job_id": job["id"], "status": job["status"], "decision": job.get("decision"),
                "exit_code": rep.get("exit_code"), "attempts": job.get("attempts"),
                "kind": job["payload"].get("kind"),
                "task": (rep.get("task") or {}).get("name") or job["payload"].get("name"),
                "submitted_at": job.get("submitted_at"), "started_at": job.get("started_at"),
                "finished_at": job.get("finished_at")}
        if rep.get("kind") == "fanout":
            view["children"] = rep.get("children", [])
        view.update(links(job["id"]))
        return view

    def report_of(job):
        if job.get("report"):
            return job["report"]
        if job["status"] == "dead":  # dead-lettered, and the worker died before attaching a report
            p = job["payload"]
            return finalize(None, policy, job["id"], p.get("probe") or policy.probe["mode"],
                            job.get("submitted_at") or time.time(), job.get("started_at") or time.time(),
                            name=p.get("name"), source=p.get("source"),
                            errors=[{"code": "dead-letter", "message": job.get("last_error") or "retries exhausted"}])
        return None

    async def submit(request, name, probe, repo, sha, pr, ref, path):
        authorize(request)
        if probe is not None and probe not in PROBE_MODES:
            raise HTTPException(status_code=400, detail="probe must be one of " + "|".join(PROBE_MODES))
        if repo is not None and not _REPO.match(repo):
            raise HTTPException(status_code=400, detail="repo must look like owner/name")
        if sha is not None and not _SHA.match(sha):
            raise HTTPException(status_code=400, detail="sha must be a hex commit id")
        if pr is not None and pr < 1:
            raise HTTPException(status_code=400, detail="pr must be a positive integer")
        if path is not None and not safe_rel_path(path):
            raise HTTPException(status_code=400, detail="path must be a plain relative path")
        body = await read_body(request, limit)
        if not body:
            raise HTTPException(status_code=400, detail="empty body: send the task as a tar.gz")
        payload = {"kind": "tarball", "name": _clean_text(name, 200), "probe": probe,
                   "source": {"repo": repo, "ref": _clean_text(ref, 255), "sha": sha.lower() if sha else None,
                              "pr": pr, "path": path}}
        return await run_in_threadpool(q.enqueue, payload, body)

    @app.post("/v1/audits", status_code=202)
    async def create_audit(request: Request, name: Optional[str] = None, probe: Optional[str] = None,
                           repo: Optional[str] = None, sha: Optional[str] = None, pr: Optional[int] = None,
                           ref: Optional[str] = None, path: Optional[str] = None):
        job_id = await submit(request, name, probe, repo, sha, pr, ref, path)
        body = dict({"job_id": job_id, "status": "queued"}, **links(job_id))
        return JSONResponse(body, status_code=202, headers={"Location": body["status_url"]})

    @app.post("/v1/audits/sync")
    async def create_audit_sync(request: Request, timeout: float = 120.0, name: Optional[str] = None,
                                probe: Optional[str] = None, repo: Optional[str] = None, sha: Optional[str] = None,
                                pr: Optional[int] = None, ref: Optional[str] = None, path: Optional[str] = None):
        job_id = await submit(request, name, probe, repo, sha, pr, ref, path)
        end = time.monotonic() + max(0.0, min(float(timeout), 600.0))
        interval = 0.02
        while True:
            job = await run_in_threadpool(q.get, job_id)
            if job and job["status"] in ("done", "dead"):
                rep = report_of(job)
                if rep is not None:
                    return JSONResponse(rep, status_code=200)
            if time.monotonic() >= end:
                body = dict({"job_id": job_id, "status": job["status"] if job else "queued"}, **links(job_id))
                return JSONResponse(body, status_code=202, headers={"Location": body["status_url"]})
            await asyncio.sleep(interval)
            interval = min(0.5, interval * 1.5)

    @app.get("/v1/audits/{job_id}")
    def get_audit(job_id: str, request: Request):
        authorize(request)
        job = q.get(job_id) if _JOB_ID.match(job_id) else None
        if job is None:
            raise HTTPException(status_code=404, detail="no such job")
        return job_view(job)

    @app.get("/v1/audits/{job_id}/report")
    def get_report(job_id: str, request: Request):
        authorize(request)
        job = q.get(job_id) if _JOB_ID.match(job_id) else None
        if job is None:
            raise HTTPException(status_code=404, detail="no such job")
        rep = report_of(job) if job["status"] in ("done", "dead") else None
        if rep is None:
            return JSONResponse({"job_id": job_id, "status": job["status"]}, status_code=202)
        return JSONResponse(rep)

    @app.post("/v1/webhooks/github", status_code=202)
    async def github_webhook(request: Request):
        if not secret:
            raise HTTPException(status_code=503, detail="webhooks are disabled: set GAUNTLET_WEBHOOK_SECRET")
        body = await read_body(request, WEBHOOK_LIMIT)
        if not verify_signature(secret, body, request.headers.get("x-hub-signature-256")):
            raise HTTPException(status_code=401, detail="bad or missing X-Hub-Signature-256")
        event = request.headers.get("x-github-event", "")
        if event == "ping":
            return JSONResponse({"ok": True}, status_code=200)
        if event != "pull_request":
            return JSONResponse({"ignored": "event {}".format(_clean_text(event, 50))}, status_code=202)
        try:
            pr = parse_pull_request(json.loads(body))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if pr is None:
            return JSONResponse({"ignored": "action not gated"}, status_code=202)
        if not clone_url_allowed(pr.clone_url, gh.hosts):
            raise HTTPException(status_code=400, detail="repository host is not allowed")
        job_id = await run_in_threadpool(q.enqueue, pr.to_payload(), None, pr.job_id())
        return JSONResponse(dict({"job_id": job_id, "status": "queued"}, **links(job_id)), status_code=202)

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/readyz")
    def readyz():
        try:
            q.ping()
        except Exception:
            return JSONResponse({"ok": False, "queue": "unavailable"}, status_code=503)
        return {"ok": True, "queue": q.backend}

    @app.get("/metrics")
    def metrics():
        return PlainTextResponse(render_metrics(q.metrics()), media_type="text/plain; version=0.0.4")

    return app


def serve(host="127.0.0.1", port=8080, queue_url=None, workers=1, policy=None, log_level="info"):
    """Run the API with uvicorn, plus `workers` worker processes on this node (0 = API only)."""
    _require_fastapi()
    try:
        import uvicorn
    except ImportError:
        raise RuntimeError("gauntlet gate serve needs uvicorn: pip install 'gauntlet-agent[gate]'")
    from .queue import open_queue, redact_url
    from .worker import start_workers, stop_workers

    policy = policy or Policy.load(os.environ.get("GAUNTLET_GATE_POLICY"))
    queue = open_queue(queue_url)  # creates the SQLite schema before workers race to
    stop, procs = start_workers(workers, queue.url if queue.backend == "sqlite" else queue_url,
                                policy.to_dict()) if workers else (None, [])
    if not (os.environ.get("GAUNTLET_GATE_TOKEN")):
        print("  warning: GAUNTLET_GATE_TOKEN is not set; /v1/audits accepts unauthenticated requests")
    print("  gauntlet gate: http://{}:{}  queue {}  workers {}  policy {} ({})".format(
        host, port, redact_url(queue.url), workers, policy.name, policy.sha256[:12]))
    try:
        uvicorn.run(create_app(queue=queue, policy=policy), host=host, port=port, log_level=log_level)
    finally:
        if stop is not None:
            stop_workers(stop, procs)
