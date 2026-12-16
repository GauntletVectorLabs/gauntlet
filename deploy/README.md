# Deploying the Gauntlet gate

`gauntlet gate` screens contractor-submitted RL environment tasks and returns a
`gauntlet.gate/v1` report with PASS, FAIL or QUARANTINE, within a budget (default 120 s end to
end). It runs three ways:

| Mode | Command | Queue | Use |
|---|---|---|---|
| CI, no server | `gauntlet gate check tasks/*` | none | the GitHub Action, local runs |
| single node | `gauntlet gate serve --workers N --queue sqlite:///gate.db` | SQLite (WAL) | one VM |
| cluster | `deploy/k8s` (API + workers + Redis) | Redis | many submitters, probe mode |

## Architecture

```
 contractors / CI                GitHub (pull_request webhook)
   | POST /v1/audits (tar.gz)        | POST /v1/webhooks/github (HMAC-SHA256)
   v                                 v
 +------------------------------------------+
 | API (FastAPI, 2+ replicas)               |  validates, size-caps the body while reading,
 |   bearer token, constant-time compare    |  enqueues, answers 202 at once; never audits
 +------------------------------------------+
            | enqueue (job + tarball)            ^ status, reports, /metrics
            v                                    |
 +------------------------------------------+    |
 | queue: Redis (LMOVE + leases) or SQLite  |----+
 +------------------------------------------+
            | claim with a lease, heartbeat while running
            v
 +------------------------------------------+
 | worker (1 process per pod)               |  PR fan-out: files API, sparse shallow fetch,
 |   python -m gauntlet.gate.child  <-------|  one job per task directory
 |   new session, scrubbed env, deadline    |
 |     1 safe extraction (caps, no escapes) |  on deadline: SIGKILL the process group,
 |     2 static audit (always)              |  docker rm/rmi by label gauntlet.job=<id>,
 |     3 Docker probes (policy/budget)      |  report QUARANTINE (audit-timeout)
 |   decide (policy) -> report -> complete  |
 +------------------------------------------+
            | commit status per task + one aggregate status
            v
          GitHub
```

Decisions: FAIL needs evidence that holds without a human (a probe reproduced the exploit, or a
static rule found answers, the generator or graded tests where the agent can read them).
QUARANTINE holds a task for a person: an unconfirmed serious finding, or any failure of the gate
itself. The gate never returns PASS for something it could not check. See
`gauntlet/gate/policy.py`.

## Kubernetes

```bash
kubectl -n gauntlet-gate create secret generic gauntlet-gate-secrets \
  --from-literal=GAUNTLET_GATE_TOKEN="$(openssl rand -hex 32)" \
  --from-literal=GAUNTLET_WEBHOOK_SECRET="$(openssl rand -hex 32)" \
  --from-literal=GAUNTLET_GITHUB_TOKEN="<fine-grained token: contents read, PRs read, statuses write>" \
  --from-literal=REDIS_PASSWORD="$(openssl rand -hex 32)"
kubectl apply -k deploy/k8s
```

Build the image first (`deploy/Dockerfile.gate`, from the package root) and set its tag in
`k8s/kustomization.yaml`. The namespace must exist before the Secret, or apply once, create the
Secret, and the pods start (they wait on it: fail closed). `secret.example.yaml` documents the
keys and is deliberately not part of the kustomization.

| File | What |
|---|---|
| `namespace.yaml` | namespace enforcing the `restricted` Pod Security Standard |
| `configmap.yaml` | policy JSON (mounted at `/etc/gauntlet-gate/policy.json`) and settings |
| `redis.yaml` | Redis StatefulSet (AOF, `noeviction`, password) + headless Service |
| `api.yaml` | API Deployment (2 replicas, non-root, read-only root FS, startup/readiness/liveness probes, requests/limits) + Service |
| `ingress.yaml` | routes only `/v1`; 50 MB body, 180 s timeouts for the sync endpoint |
| `worker.yaml` | worker Deployment, heartbeat-file liveness probe, 180 s graceful stop |
| `hpa.yaml` | CPU HPA for workers (works on any cluster) |
| `pdb.yaml` | PodDisruptionBudgets for API and workers |
| `networkpolicy.yaml` | default deny; workers may reach Redis, DNS and public HTTPS only (no private ranges, no metadata endpoint) |
| `components/keda` | KEDA ScaledObject on the Redis `pending` list length; removes the CPU HPA |
| `components/probe-dind` | Docker-in-Docker native sidecar for probe mode (privileged: read its header) |

Enable components by uncommenting `components:` in `k8s/kustomization.yaml`.

Probe mode is off in the base install in practice: the policy says `auto`, and workers have no
Docker daemon, so each report notes `auto probe skipped: no Docker daemon`. The DinD component
gives workers a daemon. That container is privileged, and it builds Dockerfiles written by the
people you are screening, so prefer Sysbox (`runtimeClassName: sysbox-runc`) or rootless DinD
where you can, consider gVisor or Kata for kernel isolation, and run probe workers on a
dedicated, tainted node pool without cloud credentials. Details are in
`components/probe-dind/kustomization.yaml`.

Metrics (`GET /metrics` on the API, Prometheus text) are computed from the shared queue, so every
replica reports the same cluster-wide values. Aggregate with `max`, not `sum`:
`gauntlet_gate_jobs_total{decision}`, `gauntlet_gate_queue_depth`, `gauntlet_gate_jobs_running`,
`gauntlet_gate_jobs_delayed`, `gauntlet_gate_dead_letter_total`, `gauntlet_gate_sla_misses_total`,
`gauntlet_gate_job_duration_seconds` (histogram, submission to report).

## Measured throughput

`benchmarks/gate_throughput.py`, static mode (no Docker), synthetic Harbor tasks in the style of
`tests/test_audit.py` (40% clean, 30% leaky, 20% warn-only, 10% turn-capped; about 0.8 KB
compressed each). Machine: Apple M2, 8 cores, 16 GB; Python 3.11.11; SQLite queue. Each run
submits all tasks as one burst, so end-to-end latency includes the wait behind earlier tasks.

```bash
python benchmarks/gate_throughput.py --n 300 --workers 2
python benchmarks/gate_throughput.py --n 150 --workers 2 --mode http --clients 8
python benchmarks/gate_throughput.py --n 60  --workers 2 --mode http --clients 8
```

| Run | Tasks | Wall | Throughput | End-to-end p50 / p95 / p99 | Service time p50 / p95 / p99 | SLA misses | Decisions |
|---|---|---|---|---|---|---|---|
| queue, 2 workers (run 1) | 300 | 15.04 s | 1197 /min | 7832 / 14346 / 14875 ms | 88 / 138 / 147 ms | 0 / 300 | 180 PASS, 90 FAIL, 30 QUARANTINE |
| queue, 2 workers (run 2) | 300 | 14.89 s | 1209 /min | 7817 / 14202 / 14766 ms | 87 / 138 / 149 ms | 0 / 300 | 180 PASS, 90 FAIL, 30 QUARANTINE |
| HTTP (uvicorn), 2 workers, 8 clients | 150 | 7.73 s | 1164 /min | 424 / 669 / 857 ms | 86 / 136 / 143 ms | 0 / 150 | 90 PASS, 45 FAIL, 15 QUARANTINE |
| HTTP (uvicorn), 2 workers, 8 clients | 60 | 3.43 s | 1049 /min | 426 / 1022 / 1023 ms | 87 / 138 / 146 ms | 0 / 60 | 36 PASS, 18 FAIL, 6 QUARANTINE |

Service time is the audit itself: a fresh child interpreter (about 60 ms of the total), safe
extraction, the static rules, and the report. HTTP latency is measured on the client, from upload
to report. The roughly 1 s tail in the HTTP runs is the first requests of a burst waiting for an
idle worker's next poll (idle SQLite workers back off to one poll per second). An earlier queue
run on the same machine, before a final small change to the worker's heartbeat, measured 1075
tasks/min; treat about 10% as run-to-run noise.

## Sizing

- **Static mode** is CPU-bound and short: about 90 ms of service time per small task on one M2
  core, plus queue overhead, so one worker process handles roughly 600 small tasks per minute
  (two workers drained 300 in about 15 s). Real tasks take longer in proportion to their size (the
  audit reads every text file up to 400 KB; extraction handles up to 200 MB). Size for peak
  bursts: with W workers and a burst of B tasks the last report arrives after about
  B / (10 x W) seconds for tasks like these, and that must stay under the 120 s budget, so two
  workers absorb a burst of about 2,400 small tasks. Scaling beyond two workers was not measured.
- **Probe mode** is dominated by Docker: an image build plus a dozen or more container runs per
  task, often more than the 120 s budget. It was not measured here (no containers were run). Plan
  on about one task per worker per one to two minutes, give probe workers their own node pool,
  and expect `audit-timeout` quarantines when a task's image is slow to build.
- **API**: small. Two replicas for availability; memory is the limit because uploads (up to 50 MB)
  are buffered while being read, so 1 GiB covers about ten concurrent maximum-size uploads.
- **Redis**: memory is mostly waiting uploads (mean upload size x queue depth) plus about 20 KB per
  finished report for 7 days. The default `maxmemory 768mb` with `noeviction` holds roughly 15
  worst-case 50 MB uploads at once; raise it if contractors ship large data files.

## What this directory has not been tested against

`kubectl apply --dry-run=client --validate=false -k deploy/k8s` succeeds for the base install and
with `components/probe-dind` (kubectl v1.34 client, no cluster). With `components/keda` the
manifests render (`kubectl kustomize`), but a client dry-run cannot map the KEDA kinds without the
CRDs. Nothing here has run on a real cluster: the DinD sidecar, KEDA trigger, NetworkPolicies and
Redis StatefulSet are written to their documented APIs but unverified. The Docker image was not
built (building runs containers).
