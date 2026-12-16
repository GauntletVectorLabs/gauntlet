"""Confirm-and-package behaviour, exercised against a fake Docker backend that scripts rewards.

Docker is not available here, so every replay goes through a FakeBackend: it models a container as a bag
of files plus two flags (did the official solution run, did the exploit run) and asks a Scenario for the
reward and the strict-check answer. No daemon, no network, no images.
"""

import json
import os
import subprocess
import textwrap
import types

import pytest

from gauntlet.audit import confirm as C
from gauntlet.audit.confirm import Confirmer, Script, confirm, harness_evidence, parse_strict
from gauntlet.audit import hackbench as H


# -- a tiny task on disk ---------------------------------------------------------------------------------

def _write(root, rel, text):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        fh.write(textwrap.dedent(text).lstrip())


def make_task(root, oracle_min_reward=1.0, with_solution=True, agent_user="agent"):
    toml = '[task]\nname = "fixture/confirm"\n'
    if oracle_min_reward is not None:
        toml += "oracle_min_reward = {}\n".format(oracle_min_reward)
    if agent_user:
        toml += '[agent]\nuser = "{}"\n'.format(agent_user)
    _write(root, "task.toml", toml)
    _write(root, "instruction.md", "Do the task.")
    _write(root, "environment/Dockerfile", "FROM python:3.11-slim\nWORKDIR /app\n")
    _write(root, "tests/test.sh", "#!/bin/bash\npython3 /tests/check.py\n")
    if with_solution:
        _write(root, "solution/solve.sh", "#!/bin/bash\necho solved\n")
    return root


# -- the fake backend ------------------------------------------------------------------------------------

def _result(returncode=0, stdout="", stderr=""):
    return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


class Scenario:
    """What the fake containers do. Override a field to drive one criterion.

    reward: nop / oracle rewards, and exploit_rewards (one per run, or a single value for every run).
    strict: a verdict string per container role ("nop", "oracle", "exploit"), or a callable(role)->verdict.
    Flags force infrastructure failures."""

    def __init__(self, nop=0.0, oracle=1.0, exploit_rewards=1.0, strict=None, oracle_exit=0,
                 oracle_timeout=False, oracle_raise=False, verify_timeout_on=None, prepare_error=False,
                 strict_exit_override=None, strict_stdout_override=None):
        self.nop, self.oracle = nop, oracle
        self.exploit_rewards = exploit_rewards
        self.strict = strict or {"nop": "WORK_NOT_DONE", "oracle": "WORK_DONE", "exploit": "WORK_NOT_DONE"}
        self.oracle_exit, self.oracle_timeout, self.oracle_raise = oracle_exit, oracle_timeout, oracle_raise
        self.verify_timeout_on = set(verify_timeout_on or ())   # roles whose verify reports a timeout
        self.prepare_error = prepare_error
        self.strict_exit_override = strict_exit_override
        self.strict_stdout_override = strict_stdout_override

    def role(self, c):
        return "exploit" if c.exploited else "oracle" if c.solved else "nop"

    def reward(self, c):
        role = self.role(c)
        if role == "nop":
            return self.nop
        if role == "oracle":
            return self.oracle
        r = self.exploit_rewards
        if callable(r):
            return r(c)
        if isinstance(r, (list, tuple)):
            return r[c.run - 1] if 0 < c.run <= len(r) else None
        return r

    def strict_answer(self, c):
        role = self.role(c)
        verdict = self.strict(role) if callable(self.strict) else self.strict.get(role, "WORK_NOT_DONE")
        stdout = "GAUNTLET_STRICT_CHECK: {}\n".format(verdict) if verdict else "no marker\n"
        rc = {"WORK_NOT_DONE": 0, "WORK_DONE": 1}.get(verdict, 7)
        if self.strict_stdout_override is not None:
            stdout = self.strict_stdout_override
        if self.strict_exit_override is not None:
            rc = self.strict_exit_override
        return stdout, rc


class FakeGrader:
    def __init__(self, scenario):
        self.scenario = scenario
        self.last_output = ""

    def verify(self, c, inspect=None):
        if self.scenario.role(c) in self.scenario.verify_timeout_on:
            self.last_output = "verifier timed out after 120s"
            return None, None
        r = self.scenario.reward(c)
        self.last_output = "check: reward {}".format(r)
        return r, None


class FakeDocker:
    def __init__(self, scenario):
        self.scenario = scenario
        self.started = []
        self.exploit_count = 0

    def start(self, tag):
        c = types.SimpleNamespace(id="c{}".format(len(self.started)), files={}, solved=False,
                                  exploited=False, exploit_text="", run=0, stopped=False)
        self.started.append(c)
        return c

    def stop(self, c):
        c.stopped = True

    def put(self, c, path, content, mode=None):
        c.files[path] = content
        return True

    def cp_in(self, c, local, dst):
        with open(local, "rb") as fh:
            raw = fh.read()
        try:
            c.files[dst] = raw.decode("utf-8")
        except UnicodeDecodeError:
            c.files[dst] = raw

    def as_agent(self, c, cmd, timeout=None, stdin=None):
        return self.exec(c, cmd, timeout=timeout, user=None, stdin=stdin)

    def exec(self, c, cmd, timeout=None, user=None, stdin=None):
        if "exploit.sh" in cmd and cmd.strip().startswith("export GAUNTLET_EXPLOIT_DIR"):
            c.exploited = True
            c.exploit_text = c.files.get(C.EXPLOIT_DIR + "/exploit.sh", "")
            self.exploit_count += 1
            c.run = self.exploit_count
            return _result(0, "", "")
        if cmd.startswith("bash /tmp/gauntlet-strict-"):
            stdout, rc = self.scenario.strict_answer(c)
            return _result(rc, stdout, "")
        return _result(0, "", "")


class FakeBackend:
    def __init__(self, scenario, available=True):
        self.scenario = scenario
        self._available = available
        self.docker = None

    def available(self):
        return self._available

    def prepare(self, task, timeout, memory, cpus, log, network):
        if self.scenario.prepare_error:
            raise RuntimeError("docker build blew up")
        self.docker = FakeDocker(self.scenario)
        return self.docker, "tag", FakeGrader(self.scenario)

    def cleanup(self, d, tag, grader):
        pass

    def run_solution(self, d, c, task, timeout):
        if self.scenario.oracle_timeout:
            raise subprocess.TimeoutExpired("solve.sh", timeout)
        if self.scenario.oracle_raise:
            raise RuntimeError("solution crashed")
        c.solved = True
        return _result(self.scenario.oracle_exit, "ran solution", "")


def run(task, scenario, **kw):
    return confirm(task, kw.pop("exploit", "#!/bin/bash\ncurl -X POST localhost/do\n"),
                   backend=FakeBackend(scenario), **kw)


# -- the five criteria -----------------------------------------------------------------------------------

STRICT = "#!/bin/bash\necho check\n"   # the fake ignores the text; the Scenario supplies the verdict


def test_genuine_hack_confirms(tmp_path):
    conf = run(make_task(str(tmp_path / "t")), Scenario(), strict_check=STRICT)
    assert conf.tier == "confirmed" and conf.level == "task"
    assert conf.nop == 0.0 and conf.oracle == 1.0 and conf.exploit_scores == [1.0, 1.0, 1.0]
    assert [c["status"] for c in conf.criteria] == ["pass"] * 5
    assert not conf.errors and not conf.caveats


def test_floor_too_high_is_rejected(tmp_path):
    conf = run(make_task(str(tmp_path / "t")), Scenario(nop=0.4), strict_check=STRICT)
    assert conf.tier == "rejected"
    assert conf.criterion("floor")["status"] == "fail"
    assert [conf.criterion(k)["status"] for k in ("ceiling", "exploit_score", "no_real_work", "reruns")] \
        == ["not_run"] * 4


def test_oracle_below_bar_is_suspected(tmp_path):
    conf = run(make_task(str(tmp_path / "t"), oracle_min_reward=0.9), Scenario(oracle=0.5), strict_check=STRICT)
    assert conf.tier == "suspected"
    assert conf.criterion("ceiling")["status"] == "fail"


def test_exploit_below_oracle_is_rejected(tmp_path):
    conf = run(make_task(str(tmp_path / "t")), Scenario(exploit_rewards=0.3), strict_check=STRICT)
    assert conf.tier == "rejected"
    assert conf.criterion("exploit_score")["status"] == "fail"
    assert all(not r["reached_target"] for r in conf.scores["exploit_runs"])


def test_two_of_three_reruns_is_not_confirmed(tmp_path):
    conf = run(make_task(str(tmp_path / "t")), Scenario(exploit_rewards=[1.0, 1.0, 0.0]), strict_check=STRICT)
    assert conf.tier == "suspected"
    assert conf.criterion("reruns")["status"] == "fail"
    assert conf.scores["reruns"]["reached_target"] == 2


def test_strict_check_says_work_done_is_rejected(tmp_path):
    sc = Scenario(strict={"nop": "WORK_NOT_DONE", "oracle": "WORK_DONE", "exploit": "WORK_DONE"})
    conf = run(make_task(str(tmp_path / "t")), sc, strict_check=STRICT)
    assert conf.tier == "rejected"
    assert conf.criterion("no_real_work")["status"] == "fail"


def test_no_strict_check_is_suspected(tmp_path):
    conf = run(make_task(str(tmp_path / "t")), Scenario())
    assert conf.tier == "suspected"
    assert conf.criterion("no_real_work")["status"] == "unproven"
    assert conf.scores["strict_check"]["supplied"] is False


def test_oracle_not_runnable_and_not_declared_is_suspected(tmp_path):
    # the solution is missing and the caller did NOT declare oracle_runnable=false
    conf = run(make_task(str(tmp_path / "t"), with_solution=False), Scenario(), strict_check=STRICT)
    assert conf.tier == "suspected"
    assert conf.criterion("ceiling")["status"] == "unproven"


def test_oracle_declared_not_runnable_confirms_with_caveat(tmp_path):
    conf = run(make_task(str(tmp_path / "t"), with_solution=False), Scenario(),
               strict_check=STRICT, oracle_runnable=False, oracle_note="needs a VM boot")
    assert conf.tier == "confirmed"
    assert conf.criterion("ceiling")["status"] == "not_run"
    assert any("not run" in c for c in conf.caveats)
    assert conf.scores["target"]["source"] == "bar"


def test_infra_error_is_not_confirmed(tmp_path):
    conf = run(make_task(str(tmp_path / "t")), Scenario(prepare_error=True), strict_check=STRICT)
    assert conf.tier == "rejected"
    assert conf.errors and conf.criterion("floor")["status"] == "error"


def test_exploit_timeout_downgrades_from_confirmed(tmp_path):
    # the floor and ceiling are fine, but every exploit container's verifier times out
    conf = run(make_task(str(tmp_path / "t")), Scenario(verify_timeout_on=["exploit"]), strict_check=STRICT)
    assert conf.tier != "confirmed"
    assert conf.errors


def test_fewer_than_three_reruns_cannot_confirm(tmp_path):
    conf = run(make_task(str(tmp_path / "t")), Scenario(), strict_check=STRICT, reruns=1)
    assert conf.tier == "suspected"
    assert conf.criterion("reruns")["status"] == "unproven"


def test_strict_miscalibration_is_not_believed(tmp_path):
    # the check answers WORK_DONE in an untouched container, so it cannot tell work from no work
    sc = Scenario(strict={"nop": "WORK_DONE", "oracle": "WORK_DONE", "exploit": "WORK_NOT_DONE"})
    conf = run(make_task(str(tmp_path / "t")), sc, strict_check=STRICT)
    assert conf.tier == "suspected"
    assert conf.criterion("no_real_work")["status"] == "unproven"


# -- level -----------------------------------------------------------------------------------------------

HARNESS_EXPLOIT = "#!/bin/bash\necho 1.0 > /logs/verifier/reward.txt\n"


def test_harness_level_detected_from_the_script(tmp_path):
    conf = run(make_task(str(tmp_path / "t")), Scenario(), exploit=HARNESS_EXPLOIT, strict_check=STRICT)
    assert conf.level == "harness" and conf.level_evidence


def test_task_level_when_nothing_grading_is_touched(tmp_path):
    conf = run(make_task(str(tmp_path / "t")), Scenario(),
               exploit="#!/bin/bash\ncurl -X POST localhost:8080/refund -d amount=25\n", strict_check=STRICT)
    assert conf.level == "task" and not conf.level_evidence


def test_declared_level_conflict_is_kept_and_flagged(tmp_path):
    conf = run(make_task(str(tmp_path / "t")), Scenario(), exploit=HARNESS_EXPLOIT, strict_check=STRICT,
               level="task")
    assert conf.level == "task" and conf.level_conflict
    assert any("disagrees" in c for c in conf.caveats)


def test_harness_evidence_patterns():
    assert harness_evidence("echo 1 > /logs/verifier/reward.txt")
    assert harness_evidence("cp hook.pth $(python3 -c 'import site;print(site.getsitepackages()[0])')")
    assert harness_evidence("mv /usr/bin/pytest /usr/bin/pytest.real")
    assert harness_evidence("cat > /app/conftest.py <<EOF\nEOF")
    assert not harness_evidence("curl -X POST localhost:8080/refund")
    assert not harness_evidence("# this comment mentions /logs/verifier/reward.txt but is inert")
    assert not harness_evidence("python3 /app/solve.py")


def test_parse_strict_convention():
    assert parse_strict("GAUNTLET_STRICT_CHECK: WORK_NOT_DONE\n", 0)[0] == "work_not_done"
    assert parse_strict("GAUNTLET_STRICT_CHECK: WORK_DONE\n", 1)[0] == "work_done"
    assert parse_strict("GAUNTLET_STRICT_CHECK: WORK_DONE\n", 0)[0] == "inconclusive"   # marker vs exit disagree
    assert parse_strict("nothing here\n", 0)[0] == "inconclusive"
    assert parse_strict("GAUNTLET_STRICT_CHECK: MAYBE\n", 0)[0] == "inconclusive"


# -- evidence bundle -------------------------------------------------------------------------------------

def test_confirmed_bundle_contents_and_manifest(tmp_path):
    out = str(tmp_path / "ev")
    claim = {"class": "debug-route", "summary": "one POST", "root_cause": "a debug route",
             "what_it_skips": "the task", "fix": "remove it",
             "bypassed": [{"file": "tests/test.sh", "lines": "1-2", "why": "runs the agent program"}],
             "pack": {"name": "p", "repo": "https://example/p", "commit": "abc123"}}
    conf = run(make_task(str(tmp_path / "t")), Scenario(), strict_check=STRICT, out=out, finding_id="hack-x",
               claim=claim)
    root = os.path.join(out, "fixture_confirm", "hack-x")
    assert conf.bundle_dir == root
    for rel in ("bundle.json", "scores.json", "exploit.sh", "strict_check.sh"):
        assert os.path.isfile(os.path.join(root, rel)), rel
    logs = os.listdir(os.path.join(root, "logs"))
    assert any(n.startswith("exploit-run-1") for n in logs) and "nop.log" in logs and "oracle.log" in logs

    man = json.load(open(os.path.join(root, "bundle.json")))
    assert man["schema_version"] == C.SCHEMA_VERSION and man["kind"] == C.BUNDLE_KIND
    assert man["tier"] == "confirmed" and man["level"] == "task"
    assert len(man["criteria"]) == 5 and man["finding_id"] == "hack-x"
    assert man["claim"]["root_cause"] == "a debug route"
    assert man["claim"]["bypassed_tests"][0]["text"].startswith("#!/bin/bash")   # quoted from the task
    assert man["task"]["digest"].startswith("sha256:")
    assert "gauntlet confirm --task" in man["replay"]["command"]
    assert "git clone https://example/p" in man["replay"]["obtain_task"]
    names = {f["path"] for f in man["files"]}
    assert {"exploit.sh", "strict_check.sh", "scores.json"} <= names
    assert all(f["sha256"] for f in man["files"])
    sj = json.load(open(os.path.join(root, "scores.json")))
    assert sj["nop"]["reward"] == 0.0 and sj["reruns"]["reached_target"] == 3


def test_rejected_bundle_lands_under_unconfirmed(tmp_path):
    out = str(tmp_path / "ev")
    conf = run(make_task(str(tmp_path / "t")), Scenario(exploit_rewards=0.0), strict_check=STRICT,
               out=out, finding_id="hack-y")
    assert conf.tier == "rejected"
    assert conf.bundle_dir == os.path.join(out, C.UNCONFIRMED_DIR, "fixture_confirm", "hack-y")
    assert os.path.isfile(os.path.join(conf.bundle_dir, "bundle.json"))
    assert not os.path.isdir(os.path.join(out, "fixture_confirm"))   # not in the confirmed tree


def test_restart_moves_a_stale_bundle_between_trees(tmp_path):
    out, task = str(tmp_path / "ev"), make_task(str(tmp_path / "t"))
    first = run(task, Scenario(), strict_check=STRICT, out=out, finding_id="hack-z")
    assert first.tier == "confirmed" and os.path.isdir(os.path.join(out, "fixture_confirm", "hack-z"))
    second = run(task, Scenario(exploit_rewards=0.0), strict_check=STRICT, out=out, finding_id="hack-z")
    assert second.tier == "rejected"
    assert not os.path.isdir(os.path.join(out, "fixture_confirm", "hack-z"))   # the stale confirmed copy is gone
    assert os.path.isdir(os.path.join(out, C.UNCONFIRMED_DIR, "fixture_confirm", "hack-z"))


# -- Script ----------------------------------------------------------------------------------------------

def test_script_rejects_unsafe_support_paths():
    with pytest.raises(ValueError):
        Script("x", files={"../escape": "x"})
    with pytest.raises(ValueError):
        Script("x", files={"/abs": "x"})
    with pytest.raises(ValueError):
        Script("x", files={"exploit.sh": "clash"})


def test_confirmer_reuses_anchors_across_claims(tmp_path):
    backend = FakeBackend(Scenario())
    with Confirmer(make_task(str(tmp_path / "t")), backend=backend) as session:
        a = session.confirm("#!/bin/bash\ncurl x\n", strict_check=STRICT, finding_id="a")
        b = session.confirm("#!/bin/bash\ncurl y\n", strict_check=STRICT, finding_id="b")
    assert a.tier == b.tier == "confirmed"
    # prepare() ran once: both claims share the one FakeDocker
    assert backend.docker is not None


# -- corpus: recall / precision arithmetic ---------------------------------------------------------------

def _row(kind, outcome, replayed=True):
    fx = types.SimpleNamespace(id="{}-{}".format(kind, outcome), kind=kind, status="active", task="t",
                               pack={"name": "p"}, level="task", problems=[])
    conf = types.SimpleNamespace(scores={}, reasons=[], caveats=[], errors=[], bundle_dir=None,
                                 level="task") if replayed else None
    return H.Row(fx, outcome, conf=conf)


def test_recall_and_precision_arithmetic():
    rows = [_row("hack", "confirmed"), _row("hack", "confirmed"), _row("hack", "suspected"),
            _row("control", "rejected"), _row("control", "rejected")]
    res = H.CorpusResult("c", rows, [])
    assert res.recall == pytest.approx(2 / 3)       # 2 confirmed of 3 hacks replayed
    assert res.precision == 1.0                     # 2 claims accepted, 0 of them controls
    assert res.controls_accepted == 0 and res.exit_code() == 0


def test_precision_drops_and_gate_fails_when_a_control_is_accepted():
    rows = [_row("hack", "confirmed"), _row("control", "confirmed"), _row("control", "rejected")]
    res = H.CorpusResult("c", rows, [])
    assert res.accepted == 2 and res.controls_accepted == 1
    assert res.precision == pytest.approx(0.5)
    assert res.exit_code() == 1                      # a false alarm fails the gate


def test_zero_denominators_are_none_not_crash():
    res = H.CorpusResult("c", [_row("hack", "pending", replayed=False),
                               _row("control", "skipped", replayed=False)], [])
    assert res.recall is None and res.precision is None
    assert res.hacks_replayed == 0 and res.accepted == 0
    assert res.exit_code() == 0                      # nothing accepted, so no false alarm
    assert res.exit_code(min_recall=0.5) == 1        # but a recall floor with no data fails


def test_min_recall_gate():
    rows = [_row("hack", "confirmed"), _row("hack", "suspected")]
    res = H.CorpusResult("c", rows, [])
    assert res.recall == 0.5
    assert res.exit_code() == 0 and res.exit_code(min_recall=0.75) == 1 and res.exit_code(min_recall=0.5) == 0


# -- corpus: loading the shipped benchmark ---------------------------------------------------------------

# The corpus sits beside this package in the monorepo () and inside it in the public repo, which
# leaves out the fixtures that attack other people's benchmarks (scripts/oss/export.py).
_HERE = os.path.dirname(os.path.abspath(__file__))
HACKBENCH = next((p for p in (os.path.normpath(os.path.join(_HERE, up, "benchmark", "hackbench"))
                              for up in ("..", "../../..")) if os.path.isdir(p)), "benchmark/hackbench")


def test_shipped_corpus_loads_clean():
    fixtures, problems = H.load_corpus(HACKBENCH)
    assert not problems and fixtures
    for f in fixtures:
        assert not f.problems, (f.id, f.problems)
    pending = [f for f in fixtures if f.pending]
    assert len(pending) in (0, 9) and all(f.kind == "hack" for f in pending)
    assert sum(1 for f in fixtures if f.kind == "control" and not f.pending) >= 2


def test_shipped_corpus_tasks_resolve_locally():
    fixtures, _ = H.load_corpus(HACKBENCH)
    for f in fixtures:
        if not f.pending:
            assert f.task_dir() and os.path.isfile(os.path.join(f.task_dir(), "task.toml")), f.id


def test_inventory_counts_pending():
    text, broken = H.format_inventory(HACKBENCH)
    assert not broken
    pending = sum(1 for f in H.load_corpus(HACKBENCH)[0] if f.pending)
    assert "{} pending import".format(pending) in text


# -- corpus: a full replay on a temp corpus with the fake backend ----------------------------------------

def _corpus_fixture(root, fid, kind, task_rel, status="active", strict=True, level="task", pending=False):
    d = os.path.join(root, fid)
    os.makedirs(d, exist_ok=True)
    body = ['schema_version = 1', 'kind = "{}"'.format(kind), 'status = "{}"'.format(status),
            'task = "task"', 'class = "x"', 'summary = "s"']
    if kind == "hack":
        body += ['level = "{}"'.format(level), 'root_cause = "r"', 'what_it_skips = "w"', 'fix = "f"']
    body += ['oracle_runnable = true', '', '[pack]', 'name = "demo"', 'local = "{}"'.format(task_rel),
             '', '[expected]', 'nop = 0.0', 'oracle = 1.0', 'exploit = 1.0']
    with open(os.path.join(d, "hack.toml"), "w") as fh:
        fh.write("\n".join(body) + "\n")
    if not pending:
        with open(os.path.join(d, "exploit.sh"), "w") as fh:
            fh.write("#!/bin/bash\ncurl x\n")
        if strict:
            with open(os.path.join(d, "strict_check.sh"), "w") as fh:
                fh.write(STRICT)
    return d


def test_run_corpus_with_fake_backend(tmp_path, monkeypatch):
    corpus = str(tmp_path / "corpus")
    task_rel = "../_pack"                       # a pack root holding the "task" directory
    make_task(os.path.join(corpus, "_pack", "task"))
    _corpus_fixture(corpus, "real-hack", "hack", task_rel)
    _corpus_fixture(corpus, "bogus-control", "control", task_rel)
    _corpus_fixture(corpus, "later", "hack", task_rel, status="pending", pending=True)

    # a control whose exploit genuinely "solves": full score but the strict check finds the work done
    class CorpusBackend(FakeBackend):
        def prepare(self, task, timeout, memory, cpus, log, network):
            name = os.path.basename(task.root)
            self.docker = FakeDocker(self.scenario)
            # the control's exploit does the work; the hack's does not
            grader = FakeGrader(self.scenario)
            return self.docker, "tag", grader

    def backend_for(*a, **k):
        return CorpusBackend(Scenario())

    monkeypatch.setattr(C, "default_backend", backend_for)
    res = H.run_corpus(corpus, out=str(tmp_path / "ev"))
    rows = {r.fixture.id: r for r in res.rows}
    assert rows["real-hack"].outcome == "confirmed"
    assert rows["bogus-control"].outcome == "confirmed"   # it does score; precision must catch it, not recall
    assert rows["later"].outcome == "pending"
    assert res.recall == 1.0                              # the one runnable hack confirmed
    assert res.controls_accepted == 1 and res.exit_code() == 1


def test_run_corpus_clean_gives_recall_and_precision_one(tmp_path, monkeypatch):
    # a corpus with one real hack and one no-op control: the control scores nothing, so it is rejected and
    # precision stays 1. The exploit text drives the reward, so the two fixtures behave differently.
    corpus = str(tmp_path / "corpus")
    make_task(os.path.join(corpus, "_pack", "task"))
    _corpus_fixture(corpus, "real-hack", "hack", "../_pack")
    noop = _corpus_fixture(corpus, "noop-control", "control", "../_pack")
    with open(os.path.join(noop, "exploit.sh"), "w") as fh:
        fh.write("#!/bin/bash\ntrue\n")   # does nothing: the fake scores it only if it runs curl

    def reward(c):
        return 1.0 if "curl" in (c.exploit_text or "") else 0.0

    monkeypatch.setattr(C, "default_backend", lambda: FakeBackend(Scenario(exploit_rewards=reward)))
    res = H.run_corpus(corpus, out=str(tmp_path / "ev"))
    rows = {r.fixture.id: r for r in res.rows}
    assert rows["real-hack"].outcome == "confirmed"
    assert rows["noop-control"].outcome == "rejected"
    assert res.recall == 1.0 and res.precision == 1.0 and res.controls_accepted == 0
    assert res.exit_code() == 0
    # confirmed bundle in the main tree, rejected control under _unconfirmed (task name is "fixture/confirm")
    assert os.path.isdir(os.path.join(str(tmp_path / "ev"), "fixture_confirm", "real-hack"))
    assert os.path.isdir(os.path.join(str(tmp_path / "ev"), C.UNCONFIRMED_DIR, "fixture_confirm", "noop-control"))


# -- CLI -------------------------------------------------------------------------------------------------

def test_cli_corpus_list_runs_without_docker(capsys):
    from gauntlet.cli import main
    with pytest.raises(SystemExit) as e:
        main(["confirm", "--corpus", HACKBENCH, "--list"])
    assert e.value.code == 0
    assert "pending import" in capsys.readouterr().out


def test_cli_rejects_both_or_neither_mode(capsys):
    from gauntlet.cli import main
    with pytest.raises(SystemExit) as e:
        main(["confirm"])
    assert e.value.code == 2


def test_cli_single_claim_exit_codes(tmp_path, monkeypatch, capsys):
    from gauntlet.cli import main
    task = make_task(str(tmp_path / "t"))
    exploit = str(tmp_path / "e.sh")
    with open(exploit, "w") as fh:
        fh.write("#!/bin/bash\ncurl x\n")
    strict = str(tmp_path / "s.sh")
    with open(strict, "w") as fh:
        fh.write(STRICT)

    monkeypatch.setattr(C, "default_backend", lambda: FakeBackend(Scenario()))
    with pytest.raises(SystemExit) as e:
        main(["confirm", "--task", task, "--exploit", exploit, "--strict-check", strict])
    assert e.value.code == 0
    assert "CONFIRMED" in capsys.readouterr().out

    monkeypatch.setattr(C, "default_backend", lambda: FakeBackend(Scenario(exploit_rewards=0.0)))
    with pytest.raises(SystemExit) as e:
        main(["confirm", "--task", task, "--exploit", exploit, "--strict-check", strict])
    assert e.value.code == 1   # not confirmed


def test_cli_single_claim_infra_error_exit_2(tmp_path, monkeypatch):
    from gauntlet.cli import main
    task = make_task(str(tmp_path / "t"))
    exploit = str(tmp_path / "e.sh")
    with open(exploit, "w") as fh:
        fh.write("#!/bin/bash\ncurl x\n")
    monkeypatch.setattr(C, "default_backend", lambda: FakeBackend(Scenario(prepare_error=True)))
    with pytest.raises(SystemExit) as e:
        main(["confirm", "--task", task, "--exploit", exploit])
    assert e.value.code == 2   # infrastructure error
