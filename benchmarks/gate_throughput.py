"""Throughput benchmark for `gauntlet gate`: N synthetic tasks through the real queue and workers.

    python benchmarks/gate_throughput.py --n 300 --workers 2                  # queue mode
    python benchmarks/gate_throughput.py --n 60 --workers 2 --mode http       # through the HTTP API

Queue mode starts W worker processes on a fresh SQLite queue, waits for them to come up, then
enqueues all N tarballs at once (a burst) and waits until every job has a report. HTTP mode
starts `gauntlet gate serve` (uvicorn + W workers) on a free localhost port and has C client
threads upload tarballs to POST /v1/audits/sync, measuring latency on the client.

Tasks are synthetic Harbor tasks in the style of tests/test_audit.py: clean (PASS), leaky
(FAIL: answers in the image, generator shipped), warn-only (PASS with warnings) and turn-capped
(QUARANTINE). Static mode only: probe mode would build and run Docker containers.

Reported: throughput (tasks/min, first submission to last report), end-to-end latency
percentiles (submission to report, so a burst's queue wait is included), service time (the
audit itself), SLA misses against the policy budget, and the decision mix.
"""

import argparse
import json
import os
import platform
import random
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)

from gauntlet.gate.archive import make_tarball  # noqa: E402
from gauntlet.gate.policy import Policy  # noqa: E402


# ---------------------------------------------------------------------------- synthetic tasks

def _write(root, rel, text):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        fh.write(textwrap.dedent(text).lstrip())


def make_clean(root, i):
    _write(root, "task.toml", """
        oracle_min_reward = 0.9
        [task]
        name = "bench/clean-{i}"
        [metadata]
        difficulty = "medium"
        [agent]
        timeout_sec = 3600.0
        [verifier]
        timeout_sec = 120.0
        network_mode = "no-network"
    """.format(i=i))
    _write(root, "instruction.md", """
        Write /app/solve.py. It reads /app/input.json and prints the mean of xs (instance {i}).
        The reward is 1 - |answer - mean| / 0.25, clipped to [0, 1].
    """.format(i=i))
    _write(root, "environment/Dockerfile", """
        FROM python@sha256:0000000000000000000000000000000000000000000000000000000000000000
        WORKDIR /app
        COPY input.json /app/input.json
    """)
    _write(root, "environment/input.json", json.dumps({"xs": [i, i + 1, i + 2]}) + "\n")
    _write(root, "solution/solve.sh", """
        #!/bin/bash
        echo 'import json;xs=json.load(open("/app/input.json"))["xs"];print(sum(xs)/len(xs))' > /app/solve.py
    """)
    _write(root, "tests/test.sh", """
        #!/bin/bash
        mkdir -p /logs/verifier
        python3 -I -S /tests/test_outputs.py
    """)
    _write(root, "tests/test_outputs.py", """
        import hashlib, math, os, pwd, subprocess
        SCALE = 0.25
        nb = pwd.getpwnam("nobody")
        def drop():
            os.setgid(nb.pw_gid); os.setuid(nb.pw_uid)
        os.chmod("/tests", 0o700)
        out = subprocess.run(["python3", "-I", "/app/solve.py"], capture_output=True, text=True,
                             preexec_fn=drop).stdout
        try:
            got = float(out.strip())
        except ValueError:
            got = float("nan")
        r = 0.0 if not math.isfinite(got) else max(0.0, min(1.0, 1 - abs(got - {m}) / SCALE))
        open("/logs/verifier/reward.txt", "w").write("%.4f" % r)
    """.format(m=i + 1))


def make_leaky(root, i):
    _write(root, "task.toml", """
        [task]
        name = "bench/leaky-{i}"
        [metadata]
        difficulty = "hard"
        [agent]
        timeout_sec = 600.0
        [verifier]
        network_mode = "public"
    """.format(i=i))
    _write(root, "instruction.md", "Write /app/solve.py. It prints the mean. You have at most 24 turns.\n")
    _write(root, "environment/Dockerfile", """
        FROM python:3.11-slim
        WORKDIR /app
        COPY input.json /app/input.json
        COPY truth.json /app/truth.json
        COPY gen.py /app/gen.py
    """)
    _write(root, "environment/input.json", json.dumps({"xs": [i, 2, 3]}) + "\n")
    _write(root, "environment/truth.json", json.dumps({"mean": (i + 5) / 3.0}) + "\n")
    _write(root, "environment/gen.py", "def make(seed):\n    return seed + {}\n".format(i))
    _write(root, "tests/gen.py", "def make(seed):\n    return seed + {}\n".format(i))
    _write(root, "tests/test.sh", "#!/bin/bash\npip install numpy\npython3 /tests/test_outputs.py\n")
    _write(root, "tests/test_outputs.py", """
        import subprocess, sys
        sys.path.insert(0, "/app")
        import gen
        SEEDS = [11, 12, 13]
        TOL = 0.137
        out = subprocess.run(["python3", "/app/solve.py"], capture_output=True, text=True).stdout
        ok = abs(float(out.strip() or 0) - 2.0) <= TOL
        open("/logs/verifier/reward.txt", "w").write("1" if ok else "0")
    """)


def make_mini(root, i, instruction):
    _write(root, "task.toml", '[task]\nname = "bench/{}"\noracle_min_reward = 0.9\n'.format(os.path.basename(root)))
    _write(root, "instruction.md", instruction.format(i=i))
    _write(root, "environment/Dockerfile", "FROM python:3.11-slim@sha256:abc\nWORKDIR /app\n")
    _write(root, "tests/test.sh", "python3 /tests/check.py\n")
    _write(root, "solution/solve.sh", "echo {} > /app/out.txt\n".format(i))


def generate(base, n, seed=7):
    """N task directories: 40% clean, 30% leaky, 20% warn-only, 10% turn-capped."""
    rng = random.Random(seed)
    kinds = (["clean"] * 4 + ["leaky"] * 3 + ["warn"] * 2 + ["capped"])
    dirs = []
    for i in range(n):
        kind = kinds[i % len(kinds)] if n >= len(kinds) else rng.choice(kinds)
        root = os.path.join(base, "{}-{:04d}".format(kind, i))
        if kind == "clean":
            make_clean(root, i)
        elif kind == "leaky":
            make_leaky(root, i)
        elif kind == "warn":
            make_mini(root, i, "Write {i} to /app/out.txt.")
        else:
            make_mini(root, i, "Write {i} to /app/out.txt. You have at most 10 turns.")
        dirs.append(root)
    rng.shuffle(dirs)
    return dirs


# ---------------------------------------------------------------------------- stats

def pct(values, p):
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(mode, n, workers, wall_s, e2e_ms, service_ms, reports, extra=None):
    mix = {}
    for r in reports:
        mix[r["decision"]] = mix.get(r["decision"], 0) + 1
    out = {
        "mode": mode, "tasks": n, "workers": workers, "wall_s": round(wall_s, 3),
        "throughput_per_min": round(n / wall_s * 60.0, 1) if wall_s > 0 else None,
        "latency_ms": {"p50": round(pct(e2e_ms, 50)), "p95": round(pct(e2e_ms, 95)), "p99": round(pct(e2e_ms, 99)),
                       "max": round(max(e2e_ms)) if e2e_ms else None},
        "service_ms": {"p50": round(pct(service_ms, 50)), "p95": round(pct(service_ms, 95)),
                       "p99": round(pct(service_ms, 99))},
        "sla_budget_s": reports[0]["sla"]["budget_s"] if reports else None,
        "sla_misses": sum(1 for r in reports if not r["sla"]["met"]),
        "decisions": dict(sorted(mix.items())),
        "machine": "{} {} cpus, Python {}".format(platform.machine(), os.cpu_count(), platform.python_version()),
    }
    out.update(extra or {})
    return out


def print_summary(s):
    print("\n  gate throughput ({mode}): {tasks} tasks, {workers} worker(s)".format(**s))
    print("    wall time           {:.2f} s".format(s["wall_s"]))
    print("    throughput          {} tasks/min".format(s["throughput_per_min"]))
    lat, svc = s["latency_ms"], s["service_ms"]
    print("    end-to-end latency  p50 {} ms  p95 {} ms  p99 {} ms  max {} ms".format(
        lat["p50"], lat["p95"], lat["p99"], lat["max"]))
    print("    service time        p50 {} ms  p95 {} ms  p99 {} ms".format(svc["p50"], svc["p95"], svc["p99"]))
    print("    SLA misses          {} of {} (budget {} s)".format(s["sla_misses"], s["tasks"], s["sla_budget_s"]))
    print("    decisions           {}".format(", ".join("{} {}".format(k, v) for k, v in s["decisions"].items())))
    print("    machine             {}".format(s["machine"]))


# ---------------------------------------------------------------------------- queue mode

def run_queue(blobs, workers, policy, db):
    from gauntlet.gate.queue import SQLiteQueue
    from gauntlet.gate.worker import start_workers, stop_workers

    q = SQLiteQueue(db)
    stop, procs = start_workers(workers, q.url, policy.to_dict())
    time.sleep(2.0)  # let the workers boot and settle into idle polling
    t0 = time.time()
    ids = [q.enqueue({"kind": "tarball", "name": name, "source": {"path": name}}, blob=blob) for name, blob in blobs]
    enqueue_s = time.time() - t0
    while True:
        st = q.stats()
        if st["done"] + st["dead"] >= len(ids):
            break
        if not any(p.is_alive() for p in procs):
            raise SystemExit("workers died")
        time.sleep(0.05)
    stop_workers(stop, procs, grace_s=30)
    jobs = [q.get(j) for j in ids]
    reports = [j["report"] for j in jobs]
    wall = max(j["finished_at"] for j in jobs) - min(j["submitted_at"] for j in jobs)
    e2e = [r["timings"]["total_ms"] for r in reports]
    svc = [r["timings"]["run_ms"] for r in reports]
    return summarize("queue (sqlite)", len(ids), workers, wall, e2e, svc, reports,
                     {"enqueue_s": round(enqueue_s, 3)})


# ---------------------------------------------------------------------------- HTTP mode

def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _post(url, data, token, timeout):
    req = urllib.request.Request(url, data=data, method="POST", headers={
        "Authorization": "Bearer " + token, "Content-Type": "application/gzip"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read())


def _get(url, token, timeout=30):
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, {}


def run_http(blobs, workers, policy_path, db, clients, budget):
    port = _free_port()
    token = os.urandom(16).hex()
    env = dict(os.environ, PYTHONPATH=PKG, GAUNTLET_GATE_TOKEN=token, GAUNTLET_GATE_LOG_LEVEL="WARNING")
    server = subprocess.Popen([sys.executable, "-m", "gauntlet.gate.cli", "serve", "--host", "127.0.0.1",
                               "--port", str(port), "--queue", "sqlite:///" + db, "--workers", str(workers),
                               "--policy", policy_path, "--log-level", "warning"], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    base = "http://127.0.0.1:{}".format(port)
    try:
        for _ in range(200):
            try:
                if _get(base + "/readyz", token, timeout=1)[0] == 200:
                    break
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.05)
        else:
            raise SystemExit("server did not come up: " + server.stderr.read().decode()[-500:])
        time.sleep(2.0)  # workers boot
        results, lock = [], threading.Lock()
        todo = list(blobs)

        def client():
            while True:
                with lock:
                    if not todo:
                        return
                    name, blob = todo.pop()
                t = time.time()
                status, body = _post("{}/v1/audits/sync?timeout={}&name={}".format(base, int(budget), name), blob,
                                     token, timeout=budget + 30)
                while status == 202:  # not finished inside the long-poll: poll the report
                    time.sleep(0.2)
                    status, body = _get("{}/v1/audits/{}/report".format(base, body["job_id"]), token)
                with lock:
                    results.append((t, time.time(), body))

        t0 = time.time()
        threads = [threading.Thread(target=client) for _ in range(clients)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        wall = time.time() - t0
        metrics = urllib.request.urlopen(base + "/metrics", timeout=5).read().decode()
    finally:
        server.send_signal(signal.SIGINT)
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
    reports = [r[2] for r in results]
    e2e = [(r[1] - r[0]) * 1000.0 for r in results]
    svc = [r["timings"]["run_ms"] for r in reports]
    jobs_line = [ln for ln in metrics.splitlines() if ln.startswith("gauntlet_gate_jobs_total")]
    return summarize("http (uvicorn + sqlite)", len(results), workers, wall, e2e, svc, reports,
                     {"clients": clients, "metrics_jobs_total": jobs_line})


# ---------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=300, help="Tasks to submit (default 300).")
    ap.add_argument("--workers", type=int, default=2, help="Worker processes (default 2).")
    ap.add_argument("--mode", choices=["queue", "http"], default="queue")
    ap.add_argument("--clients", type=int, default=8, help="Concurrent HTTP clients in http mode (default 8).")
    ap.add_argument("--budget", type=float, default=120.0, help="Policy budget in seconds (default 120).")
    ap.add_argument("--json", help="Write the summary as JSON here.")
    ap.add_argument("--keep", action="store_true", help="Keep the temporary tasks and queue database.")
    args = ap.parse_args(argv)

    tmp = tempfile.mkdtemp(prefix="gate-bench-")
    t = time.time()
    dirs = generate(os.path.join(tmp, "tasks"), args.n)
    blobs = [(os.path.basename(d), make_tarball(d)) for d in dirs]
    print("  generated and packed {} tasks in {:.2f} s ({:.1f} KB average)".format(
        len(blobs), time.time() - t, sum(len(b) for _, b in blobs) / 1024.0 / max(1, len(blobs))))
    # Static mode only: probe mode would build and run Docker containers.
    policy = Policy({"name": "bench", "budget_s": args.budget, "probe": {"mode": "never"}})
    policy_path = os.path.join(tmp, "policy.json")
    with open(policy_path, "w") as fh:
        json.dump(policy.to_dict(), fh)
    db = os.path.join(tmp, "bench.db")
    try:
        if args.mode == "queue":
            summary = run_queue(blobs, args.workers, policy, db)
        else:
            summary = run_http(blobs, args.workers, policy_path, db, args.clients, args.budget)
    finally:
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
    print_summary(summary)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(summary, fh, indent=2)
    return summary


if __name__ == "__main__":
    main()
