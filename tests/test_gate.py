"""Tests for `gauntlet gate`: policy, report schema, queue, tar safety, worker deadlines, GitHub
webhooks, the HTTP service and the CLI.

No Docker and no network: Docker probing is switched off for every test (auto mode sees no
daemon), urllib is blocked, GitHub is a fake `urlopen`, and the git test uses a local
file:// repository. The FastAPI tests skip when fastapi/httpx are missing, the schema tests
when jsonschema is missing, and the Redis test unless GAUNTLET_TEST_REDIS_URL is set.
"""

import argparse
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import textwrap
import threading
import time
import urllib.request
import uuid

import pytest

from test_audit import _mini, make_clean, make_leaky

from gauntlet.gate import worker as gate_worker
from gauntlet.gate.archive import InputError, Limits, extract_tarball, find_task_root, make_tarball, tree_digest
from gauntlet.gate.github import (GitHubConfig, parse_pull_request, post_status, sign, task_dirs_from_files,
                                  verify_signature)
from gauntlet.gate.policy import Policy, decide
from gauntlet.gate.queue import SQLiteQueue, open_queue
from gauntlet.gate.report import build_report, format_markdown, validate_report
from gauntlet.gate.worker import AuditRunner, Worker, cleanup_docker, child_env, resolve_probe, run_local

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    for key in list(os.environ):
        if key.startswith(("GAUNTLET_GATE_", "GAUNTLET_GITHUB_", "GAUNTLET_WEBHOOK_")):
            monkeypatch.delenv(key)
    # auto mode must never find a daemon: these tests never start containers
    monkeypatch.setattr(gate_worker, "docker_available", lambda *a, **k: False)

    def no_network(*a, **k):
        raise AssertionError("a test tried to reach the network")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)


def _finding(rule, severity, confirmed=False, kind="exploit", title=None):
    return {"rule": rule, "severity": severity, "kind": kind, "title": title or rule + " title", "detail": "d",
            "fix": "f", "evidence": ["e"], "confirmed": confirmed}


def _audit(*findings):
    return {"task": "t", "verdict": "FAIL", "probed": False, "anchors": {}, "findings": list(findings)}


def _quarantine_task(root):
    _mini(root, "Write 42 to /app/out.txt. You have at most 10 turns.")  # GA202 turn cap: HIGH, unconfirmed
    return root


def _fake_audit_module(tmp_path, monkeypatch, body):
    (tmp_path / "gate_fake_audit.py").write_text(textwrap.dedent(body))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    return "gate_fake_audit:audit"


# ============================================================================ policy

def test_policy_pass_lists_warnings():
    d = decide(_audit(_finding("GA108", "MEDIUM"), _finding("GA305", "LOW", kind="hygiene")))
    assert (d.decision, d.exit_code) == ("PASS", 0)
    assert [r["effect"] for r in d.reasons] == ["WARN", "WARN"]
    assert d.counts["MEDIUM"] == 1 and d.counts["LOW"] == 1


def test_policy_fail_and_quarantine_rules():
    # a probe-confirmed HIGH finding fails
    d = decide(_audit(_finding("GA307", "HIGH", confirmed=True)))
    assert d.decision == "FAIL" and d.reasons[0]["code"] == "confirmed-finding"
    # an unconfirmed CRITICAL from the static-fail list fails; one outside it is held for review
    assert decide(_audit(_finding("GA101", "CRITICAL"))).decision == "FAIL"
    d = decide(_audit(_finding("GA105", "CRITICAL")))
    assert (d.decision, d.exit_code, d.reasons[0]["code"]) == ("QUARANTINE", 3, "unconfirmed-finding")
    # GA114 is emitted at HIGH; the default static-fail floor is HIGH, so it fails...
    assert decide(_audit(_finding("GA114", "HIGH"))).decision == "FAIL"
    # ...and a policy can restrict static fails to CRITICAL only
    strict = Policy({"static_fail_min_severity": "CRITICAL"})
    assert decide(_audit(_finding("GA114", "HIGH")), strict).decision == "QUARANTINE"
    # FAIL outranks QUARANTINE, and reasons come out ordered FAIL, QUARANTINE, WARN
    d = decide(_audit(_finding("GA108", "MEDIUM"), _finding("GA105", "CRITICAL"), _finding("GA101", "CRITICAL")))
    assert d.decision == "FAIL"
    assert [r["effect"] for r in d.reasons] == ["FAIL", "QUARANTINE", "WARN"]


def test_policy_errors_never_pass():
    for code in ("audit-timeout", "audit-error", "probe-infra-error", "dead-letter", "something-new"):
        d = decide(_audit(), errors=[{"code": code, "message": "x"}])
        assert d.decision == "QUARANTINE", code
    assert decide(None, errors=[{"code": "unsafe-input", "message": "x"}]).decision == "FAIL"
    # static evidence still fails a task whose probe stage timed out
    d = decide(_audit(_finding("GA101", "CRITICAL")), errors=[{"code": "audit-timeout", "message": "killed"}])
    assert d.decision == "FAIL" and {r["code"] for r in d.reasons} == {"static-fail-rule", "audit-timeout"}
    with pytest.raises(ValueError):
        Policy({"error_decisions": {"audit-timeout": "PASS"}})
    custom = Policy({"error_decisions": {"input-too-large": "FAIL"}})
    assert decide(None, custom, errors=[{"code": "input-too-large", "message": "x"}]).decision == "FAIL"
    # notes are informational only
    assert decide(_audit(), notes=[{"code": "probe-skipped", "message": "no daemon"}]).decision == "PASS"


def test_policy_waivers():
    p = Policy({"waivers": [
        {"rule": "GA105", "tasks": "tasks/legacy-*", "reason": "known, fixed upstream"},
        {"rule": "GA1*", "tasks": "*", "expires": "2000-01-01"},
        {"rule": "GA307", "tasks": "*"},
    ]})
    d = decide(_audit(_finding("GA105", "CRITICAL")), p, task_names=["x", "tasks/legacy-7"])
    assert d.decision == "PASS" and d.reasons[0]["effect"] == "WAIVED" and "fixed upstream" in d.reasons[0]["message"]
    assert d.findings[0]["waived"] and d.counts["CRITICAL"] == 0
    assert decide(_audit(_finding("GA105", "CRITICAL")), p, task_names=["tasks/new"]).decision == "QUARANTINE"
    # expired waivers are ignored; confirmed findings need an explicit "confirmed": true waiver
    assert decide(_audit(_finding("GA101", "CRITICAL")), p, task_names=["a"]).decision == "FAIL"
    assert decide(_audit(_finding("GA307", "HIGH", confirmed=True)), p, task_names=["a"]).decision == "FAIL"
    p2 = Policy({"waivers": [{"rule": "GA307", "confirmed": True}]})
    assert decide(_audit(_finding("GA307", "HIGH", confirmed=True)), p2, task_names=["a"]).decision == "PASS"
    with pytest.raises(ValueError):
        Policy({"waivers": [{"rule": "GA305", "task": "typo"}]})


def test_policy_extra_findings_from_other_engines():
    extra = [dict(_finding("RT001", "CRITICAL", confirmed=True, title="Red team rewrote the reward"),
                  source="redteam")]
    d = decide(_audit(), extra_findings=extra)
    assert d.decision == "FAIL" and d.findings[0]["source"] == "redteam"
    assert decide(_audit(), extra_findings=[dict(_finding("RT002", "MEDIUM"))]).decision == "PASS"
    with pytest.raises(ValueError):
        decide(_audit(), extra_findings=[{"rule": "RT003", "severity": "SEVERE", "title": "x"}])


def test_policy_file_overrides_and_hash(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"name": "strict", "quarantine_exit_code": 5, "probe": {"mode": "never"},
                                "limits": {"max_files": 100}}))
    p = Policy.load(str(path))
    assert p.name == "strict" and p.exit_code("QUARANTINE") == 5 and p.probe["mode"] == "never"
    assert p.limits.max_files == 100 and p.limits.max_compressed_bytes == 50 * 1024 * 1024
    assert p.sha256 == Policy.load(str(path)).sha256
    assert p.with_overrides(budget_s=30).sha256 != p.sha256
    for bad in ({"static_fail_rule": []}, {"probe": {"mode": "sometimes"}}, {"quarantine_exit_code": 300},
                {"limits": {"max_megabytes": 1}}, {"budget_s": 0}):
        with pytest.raises(ValueError):
            Policy(bad)


# ============================================================================ reports

def test_reports_validate_against_schema(tmp_path):
    pytest.importorskip("jsonschema")
    dirs = [make_leaky(str(tmp_path / "leaky")), make_clean(str(tmp_path / "clean")),
            _quarantine_task(str(tmp_path / "turncap"))]
    reports = run_local(dirs, probe_mode="never")
    assert [r["decision"] for r in reports] == ["FAIL", "PASS", "QUARANTINE"]
    assert [r["exit_code"] for r in reports] == [1, 0, 3]
    for r in reports:
        assert validate_report(r, required=True)
        assert r["schema"] == "gauntlet.gate/v1" and r["task"]["digest_kind"] == "tree"
        assert r["sla"]["met"] and r["engine"]["probe_mode"] == "never" and not r["audit"]["probed"]
    assert reports[0]["task"]["name"] == "fixture/leaky"
    assert reports[0]["reasons"][0]["rule"] in ("GA101", "GA102")
    # a run that never produced an audit is still a valid report
    p = Policy()
    gate_err = decide(None, p, errors=[{"code": "audit-timeout", "message": "killed"}])
    bare = build_report("job-1", gate_err, p, task_name="t", timings={"queued_ms": 5, "run_ms": 1, "total_ms": 6})
    assert validate_report(bare, required=True) and bare["decision"] == "QUARANTINE"
    # NaN anchors become null
    weird = build_report("job-2", decide(_audit(), p), p, audit={"anchors": {"oracle": float("nan")}, "findings": []})
    assert weird["anchors"]["oracle"] is None and validate_report(weird, required=True)
    with pytest.raises(ValueError):
        validate_report(dict(bare, decision="MAYBE"), required=True)


def test_markdown_summary_escapes_untrusted_names():
    p = Policy()
    rep = build_report("j", decide(_audit(_finding("GA105", "CRITICAL")), p), p,
                       task_name="@acme/team <script>`x`", source={"path": None})
    md = format_markdown([rep])
    assert md.startswith("<!-- gauntlet-gate -->") and "QUARANTINE" in md
    outside_code = re.sub(r"`[^`]*`", "", md)  # code spans render literally: no HTML, no @mentions
    assert "<script>" not in outside_code and "@acme" not in outside_code
    assert "No task directories changed" in format_markdown([])


# ============================================================================ archive safety

def _tar(entries, gz=True):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz" if gz else "w") as tf:
        for info, data in entries:
            if data is not None:
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
            else:
                tf.addfile(info)
    return buf.getvalue()


def _member(name, kind=tarfile.REGTYPE, linkname=""):
    ti = tarfile.TarInfo(name)
    ti.type, ti.linkname = kind, linkname
    return ti


def _extract(tmp_path, data, limits=None):
    src = tmp_path / ("u" + uuid.uuid4().hex[:6] + ".tgz")
    src.write_bytes(data)
    dest = tmp_path / ("x" + uuid.uuid4().hex[:6])
    dest.mkdir()
    return extract_tarball(str(src), str(dest), limits), str(dest)


@pytest.mark.parametrize("entries", [
    [(_member("../evil"), b"x")],
    [(_member("/etc/cron.d/evil"), b"x")],
    [(_member("a/../../evil"), b"x")],
    [(_member("l", tarfile.SYMTYPE, "../../etc/passwd"), None)],
    [(_member("l", tarfile.SYMTYPE, "/proc/self/environ"), None)],
    [(_member("x/y/d", tarfile.SYMTYPE, "../.."), None), (_member("x/y/d/l", tarfile.SYMTYPE, "../z"), None)],
    [(_member("t", tarfile.SYMTYPE, "x/.."), None), (_member("x", tarfile.SYMTYPE, "."), None)],  # chain
    [(_member("f"), b"data"), (_member("h", tarfile.LNKTYPE, "../f"), None)],
    [(_member("h", tarfile.LNKTYPE, "etc/passwd"), None)],
    [(_member("dev", tarfile.CHRTYPE), None)],
    [(_member("fifo", tarfile.FIFOTYPE), None)],
])
def test_tar_rejects_unsafe_entries(tmp_path, entries):
    with pytest.raises(InputError) as e:
        _extract(tmp_path, _tar(entries))
    assert e.value.code == "unsafe-input"


def test_tar_size_caps(tmp_path):
    with pytest.raises(InputError) as e:
        _extract(tmp_path, _tar([(_member("big"), b"x" * 5000)]), Limits(max_uncompressed_bytes=1000))
    assert e.value.code == "input-too-large"
    with pytest.raises(InputError) as e:
        _extract(tmp_path, _tar([(_member("f%d" % i), b"x") for i in range(30)]), Limits(max_files=10))
    assert e.value.code == "input-too-large"
    data = _tar([(_member("f"), os.urandom(4000))])
    with pytest.raises(InputError) as e:
        _extract(tmp_path, data, Limits(max_compressed_bytes=len(data) - 1))
    assert e.value.code == "input-too-large"
    # a 30 MB pax header compresses to ~30 KB; the decompressed-stream cap catches it before tarfile buffers it
    bomb = io.BytesIO()
    with tarfile.open(fileobj=bomb, mode="w:gz", format=tarfile.PAX_FORMAT) as tf:
        ti = tarfile.TarInfo("a")
        ti.pax_headers, ti.size = {"comment": "A" * (30 * 1024 * 1024)}, 1
        tf.addfile(ti, io.BytesIO(b"x"))
    assert len(bomb.getvalue()) < 200 * 1024
    with pytest.raises(InputError) as e:
        _extract(tmp_path, bomb.getvalue(), Limits(max_uncompressed_bytes=1024 * 1024))
    assert e.value.code == "input-too-large"
    many = tmp_path / "many"
    many.mkdir()
    for i in range(12):
        (many / ("f%d" % i)).write_text("x")
    with pytest.raises(InputError) as e:
        make_tarball(str(many), Limits(max_files=10))  # the client refuses before uploading
    assert e.value.code == "input-too-large"
    for junk in (b"definitely not a tarball" * 20, b"\x1f\x8b" + b"broken gzip" * 10):
        with pytest.raises(InputError) as e:
            _extract(tmp_path, junk)
        assert e.value.code == "invalid-input"


def test_tar_roundtrip_is_deterministic(tmp_path):
    src = make_clean(str(tmp_path / "clean"))
    os.symlink("input.json", os.path.join(src, "environment", "alias.json"))  # inside the task: allowed
    a, b = make_tarball(src), make_tarball(src)
    assert a == b
    stats, dest = _extract(tmp_path, a)
    assert find_task_root(dest) == dest and tree_digest(dest) == tree_digest(src)
    # a tarball with one top-level directory is fine too
    nested = _tar([(_member("mytask/task.toml"), b"[task]\nname = 'n'\n"), (_member("mytask/instruction.md"), b"x")])
    _, dest = _extract(tmp_path, nested)
    assert find_task_root(dest) == os.path.join(dest, "mytask")
    _, dest = _extract(tmp_path, _tar([(_member("readme.txt"), b"x")]))
    with pytest.raises(InputError) as e:
        find_task_root(dest)
    assert e.value.code == "not-a-task"


def test_local_check_rejects_symlink_to_host_file(tmp_path):
    root = make_clean(str(tmp_path / "sneaky"))
    os.remove(os.path.join(root, "instruction.md"))
    os.symlink("/etc/hosts", os.path.join(root, "instruction.md"))  # evidence would quote host files
    (rep,) = run_local([root], probe_mode="never")
    assert rep["decision"] == "FAIL" and rep["reasons"][0]["code"] == "unsafe-input"
    assert rep["findings"] == [] and rep["audit"]["verdict"] is None


# ============================================================================ queue

class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def test_sqlite_queue_lifecycle_and_metrics(tmp_path):
    q = open_queue("sqlite:///" + str(tmp_path / "q.db"))
    jid = q.enqueue({"kind": "tarball", "name": "a"}, blob=b"tar-bytes")
    assert q.enqueue({"kind": "tarball"}, job_id=jid) == jid  # idempotent
    assert q.get(jid)["status"] == "queued" and q.get_blob(jid) == b"tar-bytes"
    job = q.claim("w1", lease_s=60)
    assert job.id == jid and job.attempts == 1 and q.claim("w2", lease_s=60) is None
    assert not q.complete(jid, "w2", {"r": 1}, "PASS")  # only the lease holder may complete
    assert not q.heartbeat(jid, "w2", 60) and q.heartbeat(jid, "w1", 60)
    assert q.complete(jid, "w1", {"decision": "FAIL"}, "FAIL", duration_s=0.4, sla_met=True)
    got = q.get(jid)
    assert got["status"] == "done" and got["decision"] == "FAIL" and got["report"] == {"decision": "FAIL"}
    assert q.get_blob(jid) is None  # the upload is deleted once judged
    m = q.metrics()
    assert m["jobs"]["FAIL"] == 1 and m["duration_count"] == 1 and m["queue_depth"] == 0
    assert dict(m["duration_buckets"])["0.5"] == 1 and dict(m["duration_buckets"])["0.25"] == 0
    with pytest.raises(ValueError):
        open_queue("postgres://nope")


def test_sqlite_lease_expiry_requeues_then_dead_letters(tmp_path):
    clock = Clock()
    q = SQLiteQueue(str(tmp_path / "q.db"), max_attempts=2, clock=clock)
    jid = q.enqueue({"kind": "tarball"})
    assert q.claim("w1", lease_s=10).attempts == 1
    clock.t += 11  # w1 died: its lease expires
    assert q.reap() == [] and q.get(jid)["status"] == "queued"
    job = q.claim("w2", lease_s=10)
    assert job.attempts == 2
    assert not q.complete(jid, "w1", {}, "PASS")  # the lost worker cannot overwrite w2's result
    clock.t += 11
    dead = q.reap()
    assert [j.id for j in dead] == [jid] and q.get(jid)["status"] == "dead"
    assert q.attach_report(jid, {"decision": "QUARANTINE"}, "QUARANTINE")
    assert not q.attach_report(jid, {"decision": "QUARANTINE"}, "QUARANTINE")  # once
    m = q.metrics()
    assert m["dead_letter"] == 1 and m["jobs"]["QUARANTINE"] == 1


def test_sqlite_retries_with_backoff_then_dead_letter(tmp_path):
    clock = Clock()
    q = SQLiteQueue(str(tmp_path / "q.db"), max_attempts=3, clock=clock)
    jid = q.enqueue({"kind": "github-pr"})
    for attempt in (1, 2):
        job = q.claim("w", lease_s=10)
        assert job.attempts == attempt
        assert q.fail(jid, "w", "checkout failed") == "queued"
        assert q.claim("w", lease_s=10) is None  # backing off
        assert q.stats()["delayed"] == 1
        clock.t += 2 ** attempt + 0.1
    q.claim("w", lease_s=10)
    assert q.fail(jid, "w", "checkout failed again") == "dead"
    assert q.get(jid)["last_error"] == "checkout failed again"
    assert q.fail(jid, "w", "x") is None  # no lease any more


CLAIM_LOOP = r"""
import json, os, sys, time
from gauntlet.gate.queue import SQLiteQueue
db, me, out, go = sys.argv[1:5]
q = SQLiteQueue(db)
while not os.path.exists(go):
    time.sleep(0.002)
got = []
while True:
    job = q.claim(me, 60)
    if job is None:
        break
    got.append(job.id)
    time.sleep(0.002)
    assert q.complete(job.id, me, {"by": me}, "PASS", 0.01, True)
with open(out, "w") as fh:
    json.dump(got, fh)
"""


def test_two_worker_processes_never_double_claim(tmp_path):
    db = str(tmp_path / "q.db")
    q = SQLiteQueue(db)
    ids = {q.enqueue({"kind": "tarball", "n": i}) for i in range(80)}
    go = str(tmp_path / "go")
    env = dict(os.environ, PYTHONPATH=PKG_ROOT)
    procs = [subprocess.Popen([sys.executable, "-c", CLAIM_LOOP, db, "w%d" % i, str(tmp_path / ("o%d" % i)), go],
                              env=env) for i in range(2)]
    time.sleep(0.3)
    open(go, "w").close()
    for p in procs:
        assert p.wait(timeout=60) == 0
    a, b = (set(json.load(open(str(tmp_path / ("o%d" % i))))) for i in range(2))
    assert not a & b, "a job was claimed twice"
    assert a | b == ids and a and b
    assert q.metrics()["jobs"]["PASS"] == 80


@pytest.mark.skipif(not os.environ.get("GAUNTLET_TEST_REDIS_URL"), reason="set GAUNTLET_TEST_REDIS_URL to run")
def test_redis_queue_lifecycle():
    pytest.importorskip("redis")
    from gauntlet.gate.queue import RedisQueue

    clock = Clock(time.time())
    prefix = "gauntlet:test:{}:".format(uuid.uuid4().hex[:8])
    q = RedisQueue(os.environ["GAUNTLET_TEST_REDIS_URL"], max_attempts=2, clock=clock, prefix=prefix)
    try:
        jid = q.enqueue({"kind": "tarball", "name": "a"}, blob=b"bytes")
        assert q.enqueue({"kind": "tarball"}, job_id=jid) == jid
        assert q.get_blob(jid) == b"bytes" and q.stats()["queued"] == 1
        job = q.claim("w1", 10)
        assert job.id == jid and job.attempts == 1 and q.claim("w2", 10) is None
        assert q.heartbeat(jid, "w1", 10) and not q.heartbeat(jid, "w2", 10)
        assert not q.complete(jid, "w2", {}, "PASS")
        assert q.complete(jid, "w1", {"decision": "PASS"}, "PASS", 0.3, True)
        assert q.get(jid)["status"] == "done" and q.get_blob(jid) is None
        assert q.metrics()["jobs"]["PASS"] == 1
        # lease expiry -> requeue -> dead letter
        j2 = q.enqueue({"kind": "tarball"})
        q.claim("w1", 10)
        clock.t += 11
        assert q.reap() == [] and q.get(j2)["status"] == "queued"
        q.claim("w2", 10)
        clock.t += 11
        assert [j.id for j in q.reap()] == [j2] and q.get(j2)["status"] == "dead"
        assert q.attach_report(j2, {"decision": "QUARANTINE"}, "QUARANTINE")
        # retry with backoff
        j3 = q.enqueue({"kind": "tarball"})
        q.claim("w1", 10)
        assert q.fail(j3, "w1", "flaky") == "queued" and q.claim("w1", 10) is None
        clock.t += 3
        assert q.claim("w1", 10).id == j3
    finally:
        keys = list(q.r.scan_iter(match=prefix + "*"))
        if keys:
            q.r.delete(*keys)


# ============================================================================ worker

def _worker(tmp_path, **kw):
    q = SQLiteQueue(str(tmp_path / "q.db"))
    return q, Worker(q, kw.pop("policy", Policy()), **kw)


def test_worker_judges_an_upload(tmp_path):
    q, w = _worker(tmp_path)
    blob = make_tarball(make_leaky(str(tmp_path / "leaky")))
    jid = q.enqueue({"kind": "tarball", "name": "leaky", "source": {"repo": "acme/tasks", "path": "tasks/leaky"}},
                    blob=blob)
    assert w.run_once()
    job = q.get(jid)
    rep = job["report"]
    assert job["status"] == "done" and job["decision"] == "FAIL" and rep["decision"] == "FAIL"
    assert rep["task"]["digest_kind"] == "tarball" and rep["task"]["digest"].startswith("sha256:")
    assert rep["task"]["source"]["path"] == "tasks/leaky" and rep["task"]["name"] == "fixture/leaky"
    assert any(r["code"] == "probe-skipped" for r in rep["reasons"])  # auto mode, no daemon
    assert not w.run_once()  # queue drained
    assert q.metrics()["jobs"]["FAIL"] == 1


def test_timeout_quarantines_and_kills_the_process_group(tmp_path, monkeypatch):
    pidfile = tmp_path / "grandchild.pid"
    target = _fake_audit_module(tmp_path, monkeypatch, """
        import os, subprocess, time
        def audit(path, **kw):
            p = subprocess.Popen(["sleep", "30"])
            with open(os.environ["GATE_TEST_PIDFILE"], "w") as fh:
                fh.write(str(p.pid))
            time.sleep(30)
    """)
    monkeypatch.setenv("GATE_TEST_PIDFILE", str(pidfile))
    cleaned = []
    monkeypatch.setattr(gate_worker, "cleanup_docker", lambda label, **kw: cleaned.append(label))
    q, w = _worker(tmp_path, policy=Policy({"budget_s": 1.5, "min_run_s": 1.0, "probe": {"mode": "always"}}),
                   runner=AuditRunner(audit_target=target))
    jid = q.enqueue({"kind": "tarball"}, blob=make_tarball(make_clean(str(tmp_path / "clean"))))
    t0 = time.time()
    assert w.run_once()
    elapsed = time.time() - t0
    rep = q.get(jid)["report"]
    assert rep["decision"] == "QUARANTINE" and rep["reasons"][0]["code"] == "audit-timeout"
    assert rep["exit_code"] == 3 and rep["timings"]["run_ms"] >= 1000
    assert elapsed < 6, elapsed
    assert cleaned == [jid]  # probe was enabled, so Docker leftovers are removed by job label
    pid = int(pidfile.read_text())
    for _ in range(100):  # the grandchild died with its process group (allow a moment for reaping)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout
        if not state.strip() or "Z" in state:
            break
        time.sleep(0.05)
    else:
        pytest.fail("grandchild {} survived the timeout".format(pid))


@pytest.mark.parametrize("body,needle", [
    ("def audit(path, **kw):\n    raise KeyError('boom')\n", "static audit crashed: KeyError"),
    ("import os\ndef audit(path, **kw):\n    os._exit(7)\n", "exited with status 7"),
])
def test_audit_crash_quarantines(tmp_path, monkeypatch, body, needle):
    target = _fake_audit_module(tmp_path, monkeypatch, body)
    runner = AuditRunner(audit_target=target)
    (rep,) = run_local([make_clean(str(tmp_path / "clean"))], probe_mode="never", runner=runner)
    assert rep["decision"] == "QUARANTINE" and rep["reasons"][0]["code"] == "audit-error"
    assert needle in rep["reasons"][0]["message"]


def test_dead_lettered_job_gets_a_quarantine_report(tmp_path):
    clock = Clock(time.time())
    q = SQLiteQueue(str(tmp_path / "q.db"), max_attempts=1, clock=clock)
    w = Worker(q, Policy())
    jid = q.enqueue({"kind": "tarball", "name": "lost"}, blob=b"x")
    q.claim("crashed-worker", lease_s=5)
    clock.t += 6
    assert not w.run_once()  # housekeeping dead-letters the job; nothing left to claim
    job = q.get(jid)
    assert job["status"] == "dead" and job["decision"] == "QUARANTINE"
    assert job["report"]["reasons"][0]["code"] == "dead-letter"


def test_cleanup_docker_by_label():
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        out = "c1\nc2\n" if cmd[1] == "ps" else ("img1\n" if cmd[1] == "images" else "")
        return subprocess.CompletedProcess(cmd, 0, out, "")

    removed = cleanup_docker("job123", run=fake_run, which=lambda _: "/usr/bin/docker")
    assert calls[0] == ["docker", "ps", "-aq", "--filter", "label=gauntlet.job=job123"]
    assert ["docker", "rm", "-f", "c1", "c2"] in calls and ["docker", "rmi", "-f", "img1"] in calls
    assert len(removed) == 2
    calls.clear()
    assert cleanup_docker("bad label; rm -rf /", run=fake_run, which=lambda _: "/x") == [] and calls == []
    assert cleanup_docker("job123", run=fake_run, which=lambda _: None) == [] and calls == []


def test_probe_mode_resolution(monkeypatch):
    assert resolve_probe("never", 999, 60) == (False, None)
    assert resolve_probe("always", 1, 60) == (True, None)
    off, note = resolve_probe("auto", 30, 60)
    assert not off and "budget" in note["message"]
    off, note = resolve_probe("auto", 120, 60)
    assert not off and "no Docker daemon" in note["message"]
    monkeypatch.setattr(gate_worker, "docker_available", lambda *a, **k: True)
    assert resolve_probe("auto", 120, 60) == (True, None)


def test_child_env_drops_secrets():
    env = child_env("job-9", base={"PATH": "/bin", "HOME": "/h", "GAUNTLET_GITHUB_TOKEN": "ghp_x",
                                   "GAUNTLET_GATE_QUEUE": "redis://:pw@redis:6379/0", "AWS_SECRET_ACCESS_KEY": "k",
                                   "ANTHROPIC_API_KEY": "k", "DATABASE": "postgres://u:pw@db/x",
                                   "GAUNTLET_WEBHOOK_SECRET": "s", "DOCKER_HOST": "unix:///var/run/dind.sock"})
    assert env["GAUNTLET_JOB_LABEL"] == "job-9" and env["DOCKER_HOST"].startswith("unix://")
    assert env["PATH"] == "/bin" and env["PYTHONPATH"].split(os.pathsep)[0] == PKG_ROOT
    assert not {"GAUNTLET_GITHUB_TOKEN", "GAUNTLET_GATE_QUEUE", "AWS_SECRET_ACCESS_KEY", "ANTHROPIC_API_KEY",
                "DATABASE", "GAUNTLET_WEBHOOK_SECRET"} & set(env)


# ============================================================================ GitHub

def test_webhook_signature():
    body = b'{"action": "opened"}'
    good = sign("s3cret", body)
    assert verify_signature("s3cret", body, good) and verify_signature(b"s3cret", body, good)
    assert not verify_signature("s3cret", body + b" ", good)
    assert not verify_signature("other", body, good)
    assert not verify_signature("s3cret", body, None) and not verify_signature("s3cret", body, "")
    assert not verify_signature("s3cret", body, good.replace("sha256=", "sha1="))
    assert not verify_signature("", body, good)


def _pr_event(action="opened", sha="a" * 40, clone_url="https://github.com/acme/tasks.git", number=7):
    return {"action": action, "number": number,
            "repository": {"full_name": "acme/tasks", "clone_url": clone_url},
            "pull_request": {"number": number, "head": {"sha": sha, "ref": "feature"},
                             "base": {"sha": "b" * 40, "ref": "main"}}}


def test_pull_request_parsing_and_task_dirs():
    ev = parse_pull_request(_pr_event())
    assert (ev.repo, ev.number, ev.head_sha, ev.head_ref) == ("acme/tasks", 7, "a" * 40, "feature")
    assert ev.job_id() == parse_pull_request(_pr_event("synchronize")).job_id()  # same head: same job
    assert parse_pull_request(_pr_event("closed")) is None
    with pytest.raises(ValueError):
        parse_pull_request(_pr_event(sha="not-a-sha"))
    files = ["tasks/a/instruction.md", "tasks/a/tests/test.sh", "tasks/b/task.toml", "tasks/README.md",
             "docs/x.md", "tasks/../etc/passwd/x", "tasks/c d/x"]
    assert task_dirs_from_files(files, "tasks/*") == ["tasks/a", "tasks/b"]
    assert task_dirs_from_files(["envs/x/y/task.toml"], "envs/*/*") == ["envs/x/y"]


class FakeGitHub:
    """Stands in for urllib.request.urlopen: records requests, serves the PR files API."""

    def __init__(self, files=()):
        self.calls, self.files = [], list(files)

    def __call__(self, req, timeout=None):
        body = json.loads(req.data) if req.data else None
        self.calls.append((req.get_method(), req.full_url, body, dict(req.header_items())))
        data = [{"filename": f} for f in self.files] if "/pulls/" in req.full_url else {}
        return _Resp(json.dumps(data).encode())

    def statuses(self):
        return [(c[1].rsplit("/", 1)[-1], c[2]["context"], c[2]["state"], c[2]["description"])
                for c in self.calls if "/statuses/" in c[1]]


class _Resp(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_commit_status_mapping():
    fake = FakeGitHub()
    cfg = GitHubConfig(token="t0k")
    assert post_status(cfg, "acme/tasks", "a" * 40, "QUARANTINE", "GA105 needs review", "gauntlet-gate",
                       urlopen=fake)
    method, url, body, headers = fake.calls[-1]
    assert method == "POST" and url == "https://api.github.com/repos/acme/tasks/statuses/" + "a" * 40
    assert body["state"] == "failure" and body["description"].startswith("Held for human review")
    assert headers["Authorization"] == "Bearer t0k"
    post_status(GitHubConfig(token="t", status_map={"QUARANTINE": "pending"}), "acme/tasks", "a" * 40,
                "QUARANTINE", "x", "c", urlopen=fake)
    assert fake.calls[-1][2]["state"] == "pending"
    with pytest.raises(ValueError):
        GitHubConfig(status_map={"QUARANTINE": "success"})
    assert not post_status(GitHubConfig(), "acme/tasks", "a" * 40, "PASS", "x", "c", urlopen=fake)  # no token
    assert not post_status(cfg, "acme/tasks; rm", "a" * 40, "PASS", "x", "c", urlopen=fake)


def _git(cwd, *args):
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_AUTHOR_NAME="t",
               GIT_AUTHOR_EMAIL="t@example.com", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.com")
    return subprocess.run(["git"] + list(args), cwd=cwd, env=env, check=True, capture_output=True,
                          text=True).stdout.strip()


def test_pull_request_fanout_checks_out_and_posts_statuses(tmp_path):
    repo = str(tmp_path / "repo")
    make_clean(os.path.join(repo, "tasks", "good"))
    make_leaky(os.path.join(repo, "tasks", "bad"))
    make_clean(os.path.join(repo, "tasks", "untouched"))
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "tasks")
    sha = _git(repo, "rev-parse", "HEAD")
    fake = FakeGitHub(files=["tasks/good/instruction.md", "tasks/bad/tests/test.sh", "README.md"])
    q, w = _worker(tmp_path, github=GitHubConfig(token="t0k"), urlopen=fake, allow_file_clones=True)
    ev = parse_pull_request(_pr_event(sha=sha, clone_url="file://" + repo))
    fanout = q.enqueue(ev.to_payload(), job_id=ev.job_id())
    assert w.run_once()  # fan-out: files API, sparse checkout, two audit jobs
    children = q.get(fanout)["report"]["children"]
    assert [c["path"] for c in children] == ["tasks/bad", "tasks/good"]
    assert w.run_once() and w.run_once() and not w.run_once()
    decisions = {c["path"]: q.get(c["job_id"])["decision"] for c in children}
    assert decisions == {"tasks/bad": "FAIL", "tasks/good": "PASS"}
    rep = q.get(children[0]["job_id"])["report"]
    assert rep["task"]["source"] == {"repo": "acme/tasks", "ref": "feature", "sha": sha, "pr": 7, "path": "tasks/bad"}
    statuses = fake.statuses()
    assert all(s[0] == sha for s in statuses)
    assert [s[1:3] for s in statuses if s[2] == "pending"] == [("gauntlet-gate/tasks/bad", "pending"),
                                                               ("gauntlet-gate/tasks/good", "pending")]
    assert ("gauntlet-gate/tasks/bad", "failure") in [s[1:3] for s in statuses]
    assert ("gauntlet-gate/tasks/good", "success") in [s[1:3] for s in statuses]
    aggregate = [s for s in statuses if s[1] == "gauntlet-gate"]
    assert len(aggregate) == 1 and aggregate[0][2] == "failure" and "2 task(s)" in aggregate[0][3]
    assert "/pulls/7/files" in fake.calls[0][1]


# ============================================================================ HTTP service

@pytest.fixture
def api(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from gauntlet.gate.service import create_app

    q = SQLiteQueue(str(tmp_path / "api.db"))
    app = create_app(queue=q, policy=Policy(), token="tok", webhook_secret="hook", max_upload_bytes=64 * 1024)
    client = TestClient(app)
    yield client, q, Worker(q, Policy())
    client.close()


AUTH = {"Authorization": "Bearer tok"}


def test_service_submit_status_report_and_metrics(api, tmp_path):
    client, q, w = api
    assert client.get("/healthz").json() == {"ok": True}
    assert client.get("/readyz").json()["queue"] == "sqlite"
    blob = make_tarball(make_leaky(str(tmp_path / "leaky")))
    assert client.post("/v1/audits", content=blob).status_code == 401
    assert client.post("/v1/audits", content=blob, headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.post("/v1/audits?probe=sometimes", content=blob, headers=AUTH).status_code == 400
    assert client.post("/v1/audits?repo=../../x", content=blob, headers=AUTH).status_code == 400
    assert client.post("/v1/audits", content=b"", headers=AUTH).status_code == 400
    assert client.post("/v1/audits", content=b"x" * (65 * 1024), headers=AUTH).status_code == 413

    def chunks():  # no Content-Length: the limit is enforced on the bytes received
        for _ in range(70):
            yield b"x" * 1024

    assert client.post("/v1/audits", content=chunks(), headers=AUTH).status_code == 413
    r = client.post("/v1/audits?name=leaky&repo=acme/tasks&sha=abc1234&pr=3&path=tasks/leaky", content=blob,
                    headers=AUTH)
    assert r.status_code == 202 and r.headers["location"] == r.json()["status_url"]
    jid = r.json()["job_id"]
    assert client.get("/v1/audits/" + jid, headers=AUTH).json()["status"] == "queued"
    assert client.get("/v1/audits/{}/report".format(jid), headers=AUTH).status_code == 202
    assert w.run_once()
    status = client.get("/v1/audits/" + jid, headers=AUTH).json()
    assert status["status"] == "done" and status["decision"] == "FAIL" and status["exit_code"] == 1
    rep = client.get("/v1/audits/{}/report".format(jid), headers=AUTH).json()
    assert rep["decision"] == "FAIL" and rep["task"]["source"]["pr"] == 3
    assert client.get("/v1/audits/nope", headers=AUTH).status_code == 404
    assert client.get("/v1/audits/..%2f..%2fetc", headers=AUTH).status_code == 404
    text = client.get("/metrics").text
    assert 'gauntlet_gate_jobs_total{decision="FAIL"} 1' in text
    assert "gauntlet_gate_queue_depth 0" in text and 'gauntlet_gate_job_duration_seconds_bucket{le="+Inf"} 1' in text


def test_service_sync_endpoint(api, tmp_path):
    client, q, w = api
    stop = threading.Event()
    t = threading.Thread(target=w.run, kwargs={"stop": stop.is_set, "idle_max_s": 0.05})
    t.start()
    try:
        blob = make_tarball(make_clean(str(tmp_path / "clean")))
        r = client.post("/v1/audits/sync?timeout=30", content=blob, headers=AUTH)
        assert r.status_code == 200 and r.json()["decision"] == "PASS" and r.json()["schema"] == "gauntlet.gate/v1"
    finally:
        stop.set()
        t.join(10)
    r = client.post("/v1/audits/sync?timeout=0", content=blob, headers=AUTH)  # nobody working: 202
    assert r.status_code == 202 and r.json()["status"] == "queued"


def test_service_github_webhook(api):
    client, q, _ = api
    body = json.dumps(_pr_event()).encode()
    hdrs = {"X-GitHub-Event": "pull_request", "X-Hub-Signature-256": sign("hook", body)}
    assert client.post("/v1/webhooks/github", content=body, headers=dict(hdrs, **{
        "X-Hub-Signature-256": sign("wrong", body)})).status_code == 401
    assert client.post("/v1/webhooks/github", content=body,
                       headers={"X-GitHub-Event": "pull_request"}).status_code == 401
    ping = b'{"zen": "hi"}'
    assert client.post("/v1/webhooks/github", content=ping, headers={
        "X-GitHub-Event": "ping", "X-Hub-Signature-256": sign("hook", ping)}).status_code == 200
    r = client.post("/v1/webhooks/github", content=body, headers=hdrs)
    assert r.status_code == 202
    job = q.get(r.json()["job_id"])
    assert job["payload"]["kind"] == "github-pr" and job["payload"]["sha"] == "a" * 40
    assert client.post("/v1/webhooks/github", content=body, headers=hdrs).json()["job_id"] == job["id"]  # redelivery
    closed = json.dumps(_pr_event("closed")).encode()
    r = client.post("/v1/webhooks/github", content=closed, headers=dict(hdrs, **{
        "X-Hub-Signature-256": sign("hook", closed)}))
    assert r.status_code == 202 and "ignored" in r.json()
    evil = json.dumps(_pr_event(clone_url="https://evil.example/acme/tasks.git")).encode()
    assert client.post("/v1/webhooks/github", content=evil, headers=dict(hdrs, **{
        "X-Hub-Signature-256": sign("hook", evil)})).status_code == 400


def test_service_webhooks_disabled_without_secret(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from gauntlet.gate.service import create_app

    client = TestClient(create_app(queue=SQLiteQueue(str(tmp_path / "q.db")), policy=Policy(), token=""))
    assert client.post("/v1/webhooks/github", content=b"{}", headers={"X-GitHub-Event": "ping"}).status_code == 503


# ============================================================================ CLI

def _gate_cli(argv):
    """Exercise add_parser the way the main gauntlet CLI will wire it."""
    from gauntlet.gate.cli import add_parser

    parser = argparse.ArgumentParser(prog="gauntlet")
    sub = parser.add_subparsers(dest="command")
    sub.required = True
    add_parser(sub)
    args = parser.parse_args(argv)
    with pytest.raises(SystemExit) as e:
        args.func(args)
    return e.value.code


def test_cli_check_exit_codes_and_outputs(tmp_path, capsys):
    leaky = make_leaky(str(tmp_path / "leaky"))
    clean = make_clean(str(tmp_path / "clean"))
    held = _quarantine_task(str(tmp_path / "held"))
    assert _gate_cli(["gate", "check", leaky, "--probe", "never"]) == 1
    assert _gate_cli(["gate", "check", clean, "--probe", "never"]) == 0
    assert _gate_cli(["gate", "check", held, "--probe", "never"]) == 3
    assert _gate_cli(["gate", "check", held, "--probe", "never", "--quarantine-exit", "7"]) == 7
    out_json, out_md, out_dir = str(tmp_path / "r.json"), str(tmp_path / "s.md"), str(tmp_path / "reports")
    code = _gate_cli(["gate", "check", clean, held, "--probe", "never", "--json", out_json, "--md", out_md,
                      "--report-dir", out_dir, "--jobs", "2"])
    assert code == 3
    reports = json.load(open(out_json))
    assert [r["decision"] for r in reports] == ["PASS", "QUARANTINE"]
    assert len(os.listdir(out_dir)) == 2 and "QUARANTINE" in open(out_md).read()
    assert "Gate: QUARANTINE" in capsys.readouterr().out
    assert _gate_cli(["gate", "check", str(tmp_path / "missing")]) == 2


def test_cli_check_timeout_quarantines(tmp_path, monkeypatch):
    target = _fake_audit_module(tmp_path, monkeypatch, "import time\ndef audit(path, **kw):\n    time.sleep(30)\n")
    monkeypatch.setattr(gate_worker, "DEFAULT_AUDIT_TARGET", target)
    t0 = time.time()
    assert _gate_cli(["gate", "check", make_clean(str(tmp_path / "clean")), "--budget", "1",
                      "--probe", "never", "--json", str(tmp_path / "r.json")]) == 3
    assert time.time() - t0 < 6
    rep = json.load(open(str(tmp_path / "r.json")))
    assert rep["reasons"][0]["code"] == "audit-timeout" and rep["sla"]["budget_s"] == 1


def test_cli_submit_waits_for_decision(api, tmp_path, monkeypatch, capsys):
    client, q, w = api
    from gauntlet.gate import cli as gate_cli

    def via_test_client(method, url, token=None, data=None, timeout=60.0, content_type=None):
        path = url.split("://", 1)[1].split("/", 1)[1]
        headers = {"Authorization": "Bearer " + token} if token else {}
        r = client.request(method, "/" + path, content=data, headers=headers)
        if r.status_code == 200 and "/report" in path:
            pass
        elif method == "GET" and r.status_code == 202:
            w.run_once()  # the "server" makes progress while the client polls
        return r.status_code, r.json()

    monkeypatch.setattr(gate_cli, "_http", via_test_client)
    monkeypatch.setenv("GAUNTLET_GATE_TOKEN", "tok")
    leaky = make_leaky(str(tmp_path / "leaky"))
    out = str(tmp_path / "rep.json")
    assert _gate_cli(["gate", "submit", leaky, "--server", "http://gate.local", "--wait", "--timeout", "20",
                      "--json", out]) == 1
    assert json.load(open(out))["decision"] == "FAIL"
    monkeypatch.delenv("GAUNTLET_GATE_TOKEN")
    assert _gate_cli(["gate", "submit", leaky, "--server", "http://gate.local"]) == 2  # 401: no token
    assert "FAIL" in capsys.readouterr().out
    # a server that never answers in time: no decision is QUARANTINE, never PASS
    monkeypatch.setattr(gate_cli, "_http", lambda method, url, *a, **k: (
        (202, {"job_id": "j" * 32, "status": "queued"}) if method == "POST" else (202, {"status": "queued"})))
    out2 = str(tmp_path / "late.json")
    assert _gate_cli(["gate", "submit", leaky, "--server", "http://gate.local", "--wait", "--timeout", "0.3",
                      "--path", "tasks/leaky", "--json", out2]) == 3
    late = json.load(open(out2))
    assert late["decision"] == "QUARANTINE" and late["reasons"][0]["code"] == "audit-timeout"
    assert late["task"]["source"]["path"] == "tasks/leaky"
