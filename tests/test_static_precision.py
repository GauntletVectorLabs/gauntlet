"""Static precision: tiers, the pack collapse, the pack summary, and the false positives it was built to remove.

Every fixture here is synthetic. Two of them mirror the *structure* of public tasks on which the audit was
wrong (a tamper check read as a leaked answer; a mutation probe that mutated a file the verifier never reads),
written from scratch so the regression stays in the suite without vendoring anyone's task.
"""

import json
import os
import textwrap
from types import SimpleNamespace

import pytest

from gauntlet.audit import AuditResult, Finding, Task, add_pack_findings, audit, pack_report
from gauntlet.audit import probes
from gauntlet.audit.collapse import PACK_MIN_TASKS, collapse
from gauntlet.audit.rules import TIERS, tier_of
from gauntlet.cli import main


def _write(root, rel, text, raw=False):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        fh.write(text if raw else textwrap.dedent(text).lstrip())


def _rules(res):
    return {f.rule for f in res.findings}


# A pack's shared verifier entry point: install a runner at grading time, run pytest with no fixed config,
# and turn its exit status into a 0/1 reward. Every task built on it gets the same five findings.
HARNESS_SH = """
    #!/bin/bash
    # Install the runner, then run pytest on the hidden tests.
    apt-get update
    apt-get install -y curl
    curl -LsSf https://packages.invalid/uv/install.sh | sh
    uvx \\
      -p 3.13 \\
      -w pytest==8.4.1 \\
      -w pytest-json-ctrf==0.3.5 \\
      pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA
    if [ $? -eq 0 ]; then
      echo 1 > /logs/verifier/reward.txt
    else
      echo 0 > /logs/verifier/reward.txt
    fi
"""
HARNESS_RULES = {"GA112", "GA113", "GA204", "GA302", "GA303", "GA305"}

PINNED_SH = """
    #!/bin/bash
    cd /tests
    pytest -c /dev/null --rootdir=/tests --junitxml /logs/verifier/junit.xml /tests/test_outputs.py
    python3 -I -S /tests/score.py /logs/verifier/junit.xml
"""


def harness_task(root, n, test_sh=HARNESS_SH, base="python:3.12-slim", check=None):
    """One task of a templated pack. Short instructions on purpose: pack.py skips them for near-duplicates."""
    _write(root, "task.toml", '[task]\nname = "pack/t{:02d}"\n[agent]\ntimeout_sec = 3600.0\n'.format(n))
    _write(root, "instruction.md", "Write the answer for case {} to /app/out{}.txt.\n".format(n, n))
    _write(root, "environment/Dockerfile", "FROM {}\nWORKDIR /app\n".format(base))
    _write(root, "tests/test.sh", test_sh)
    _write(root, "tests/test_outputs.py", check or """
        def test_out():
            assert open("/app/out{n}.txt").read().strip() == "{v}"
    """.format(n=n, v=n * 7))
    _write(root, "solution/solve.sh", "echo {} > /app/out{}.txt\n".format(n * 7, n))
    return root


def make_pack(tmp_path, size, special=None):
    """`size` harness tasks under tmp_path/pack; special maps a task number to harness_task keyword overrides."""
    special = special or {}
    return [harness_task(str(tmp_path / "pack" / "t{:02d}".format(n)), n, **special.get(n, {})) for n in range(size)]


# ---------------------------------------------------------------------------------------------------- tiers

def test_tier_is_derived_from_confirmed_kind_and_severity():
    assert TIERS == ("confirmed", "likely", "informational")
    assert tier_of(True, "hygiene", "LOW") == "confirmed"            # a probe replayed it: nothing outranks that
    assert tier_of(False, "exploit", "HIGH") == "likely"
    assert tier_of(False, "artifact", "MEDIUM") == "likely"
    assert tier_of(False, "exploit", "LOW") == "informational"        # too weak to act on task by task
    assert tier_of(False, "hygiene", "HIGH") == "informational"       # hygiene, whatever its severity
    assert tier_of(False, "exploit", "CRITICAL", pack_wide=True) == "informational"

    f = Finding("GA112", "HIGH", "exploit", "t", "d", "f", ["tests/test.sh:3: pytest"])
    d = f.to_dict()
    assert d["tier"] == "likely" and d["confirmed"] is False and d["severity"] == "HIGH" and "pack" not in d
    f.confirmed = True
    assert f.to_dict()["tier"] == "confirmed"
    packed = Finding("GA112", "HIGH", "exploit", "t", "d", "f", pack={"count": 9, "total": 10, "samples": [], "tasks": []})
    assert packed.tier == "informational" and packed.to_dict()["pack"]["count"] == 9


def test_tier_shows_in_json_markdown_and_cli(tmp_path, capsys):
    root = harness_task(str(tmp_path / "solo"), 1)
    res = audit(root)
    tiers = {f.rule: f.tier for f in res.findings}
    assert tiers["GA112"] == "likely" and tiers["GA305"] == "informational" and tiers["GA303"] == "informational"
    assert all(f["tier"] in TIERS for f in res.to_dict()["findings"])
    md = res.to_markdown()
    assert "## HIGH GA112: Test runner can be hijacked from the agent's files (likely)" in md
    assert "(informational)" in md
    with pytest.raises(SystemExit) as e:
        main(["audit", root])
    out = capsys.readouterr().out
    assert e.value.code == 1 and "[likely]" in out and "[informational]" in out


# ------------------------------------------------------------------------------------------------- collapse

def test_pack_wide_harness_finding_is_reported_once(tmp_path):
    dirs = make_pack(tmp_path, 10)
    before = [audit(d) for d in dirs]
    assert all(r.verdict == "FAIL" and HARNESS_RULES <= _rules(r) for r in before)

    pack = pack_report([audit(d) for d in dirs])
    assert {f.rule for f in pack.findings} == HARNESS_RULES
    ga112 = next(f for f in pack.findings if f.rule == "GA112")
    assert ga112.severity == "HIGH" and ga112.tier == "informational"
    assert ga112.pack["count"] == 10 and ga112.pack["total"] == 10
    assert ga112.pack["samples"] == ["t00", "t01", "t02"] and len(ga112.pack["tasks"]) == 10
    assert ga112.evidence and ga112.evidence[0].startswith("t00/tests/test.sh:") and "pytest --ctrf" in ga112.evidence[0]
    assert ga112.fix
    # nothing task-specific is left, so no task fails; the pack still does
    assert pack.counts == {"FAIL": 0, "WARN": 0, "PASS": 10}
    assert all(r.findings == [] and set(r.pack_rules) == HARNESS_RULES for r in pack.results)
    assert pack.verdict == "FAIL" and pack.fails("HIGH") and not pack.fails("CRITICAL")


def test_rule_on_two_of_ten_tasks_stays_on_those_tasks(tmp_path):
    special = {n: {"test_sh": PINNED_SH} for n in range(2, 10)}
    pack = pack_report([audit(d) for d in make_pack(tmp_path, 10, special)])
    assert "GA112" not in {f.rule for f in pack.findings}
    with_rule = [r for r in pack.results if "GA112" in _rules(r)]
    assert [pack.labels[id(r)] for r in with_rule] == ["t00", "t01"]
    assert all(r.verdict == "FAIL" and "GA112" not in r.pack_rules for r in with_rule)
    assert next(f for f in with_rule[0].findings if f.rule == "GA112").tier == "likely"
    assert pack.counts["FAIL"] == 2
    # hygiene the whole pack shares still collapses, independently of GA112
    assert {"GA302", "GA305"} <= {f.rule for f in pack.findings}


def test_single_task_and_small_packs_are_unchanged(tmp_path):
    dirs = make_pack(tmp_path, PACK_MIN_TASKS - 1)
    plain = audit(dirs[0])
    solo = pack_report([audit(dirs[0])])
    assert solo.findings == [] and solo.results[0].pack_rules == []
    assert [f.to_dict() for f in solo.results[0].findings] == [f.to_dict() for f in plain.findings]
    assert "pack_findings" not in solo.results[0].to_dict()

    small = pack_report([audit(d) for d in dirs])
    assert small.findings == [] and all(r.verdict == "FAIL" and HARNESS_RULES <= _rules(r) for r in small.results)


def test_task_specific_variant_is_not_swallowed(tmp_path):
    """One task's test.sh also runs the repository's own test suite from the agent's directory. The template
    line is there too, but this task has a hijack path of its own and must keep its finding."""
    extra = HARNESS_SH.replace("    if [ $? -eq 0 ]",
                               "    python -m pytest /app/repo/tests --ctrf /logs/verifier/repo.json -q\n    if [ $? -eq 0 ]")
    pack = pack_report([audit(d) for d in make_pack(tmp_path, 10, {4: {"test_sh": extra}})])
    ga112 = next(f for f in pack.findings if f.rule == "GA112")
    assert ga112.pack["count"] == 9 and "t04" not in ga112.pack["tasks"]
    odd = pack.results[4]
    own = next(f for f in odd.findings if f.rule == "GA112")
    assert own.tier == "likely" and any("/app/repo/tests" in e for e in own.evidence)
    assert odd.verdict == "FAIL" and "GA112" not in odd.pack_rules
    assert [r.verdict for i, r in enumerate(pack.results) if i != 4] == ["PASS"] * 9


def test_common_rule_with_evidence_in_task_content_never_collapses(tmp_path):
    """Every task's verifier puts /app on sys.path. The rule id is on 10 of 10 tasks, but the evidence is each
    task's own test code, not the harness: it stays a per-task FAIL."""
    check = """
        import sys
        sys.path.insert(0, "/app")
        import solver{n}

        def test_out():
            assert solver{n}.answer() == {n}
    """
    special = {n: {"check": check.format(n=n)} for n in range(10)}
    pack = pack_report([audit(d) for d in make_pack(tmp_path, 10, special)])
    assert not {"GA105", "GA107"} & {f.rule for f in pack.findings}
    assert all({"GA105", "GA107"} <= _rules(r) and r.verdict == "FAIL" for r in pack.results)
    assert "GA112" in {f.rule for f in pack.findings}     # the harness part of the same tasks still collapses


def test_collapse_criterion_on_bare_findings():
    def results(evidence_for, confirmed=(), kind="exploit", severity="CRITICAL", n=10):
        out = []
        for i in range(n):
            f = Finding("GA101", severity, kind, "Answers reachable", "d", "fix it", evidence_for(i),
                        confirmed=i in confirmed)
            out.append(AuditResult(SimpleNamespace(name="t{}".format(i), root="/p/t{}".format(i)), [f]))
        return out

    same = results(lambda i: ["environment/Dockerfile:{}: COPY solution/ /app/solution".format(5 + i % 3)])
    (pf,) = collapse(same)
    assert pf.pack["count"] == 10 and pf.severity == "CRITICAL" and all(not r.findings for r in same)

    # same rule, same file, different thing copied in each task: these are ten separate leaks
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]
    distinct = results(lambda i: ["environment/Dockerfile:5: ADD {}/{}.tar /srv/{}".format(words[i], words[-i - 1],
                                                                                           words[(i + 3) % 10])])
    assert collapse(distinct) == [] and all(len(r.findings) == 1 for r in distinct)

    # evidence outside the harness files, or about named files, is task content
    assert collapse(results(lambda i: ["tests/test_outputs.py:3: sys.path.insert(0, '/app')"])) == []
    assert collapse(results(lambda i: ["tests/expected.json == environment/expected.json"])) == []
    assert collapse(results(lambda i: ["environment/answers.txt: shipped to the agent"])) == []

    # a probe-confirmed finding stays on its task, and no longer counts towards the pack share
    conf = results(lambda i: ["environment/Dockerfile:5: COPY solution/ /app/solution"], confirmed={0, 1, 2})
    assert collapse(conf) == []                                     # 7 of 10 unconfirmed: below the share
    conf = results(lambda i: ["environment/Dockerfile:5: COPY solution/ /app/solution"], confirmed={0})
    (pf,) = collapse(conf)
    assert pf.pack["count"] == 9 and conf[0].findings[0].confirmed and conf[0].findings[0].tier == "confirmed"

    # informational findings collapse on prevalence alone: nobody pins base images one task at a time
    bases = results(lambda i: ["environment/Dockerfile:1: FROM {}:{}".format(words[i], i)], kind="hygiene",
                    severity="LOW")
    (pf,) = collapse(bases)
    assert pf.pack["count"] == 10

    assert collapse(results(lambda i: ["environment/Dockerfile:5: COPY solution/ /app/solution"],
                            n=PACK_MIN_TASKS - 1)) == []


def test_collapse_does_not_change_whether_the_pack_fails(tmp_path):
    dirs = make_pack(tmp_path, 10)
    before = [audit(d) for d in dirs]
    pack = pack_report([audit(d) for d in dirs])
    for threshold in ("CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"):
        assert pack.fails(threshold) == any(r.fails(threshold) for r in before), threshold


# -------------------------------------------------------------------------------------------------- summary

def big_pack(tmp_path, size=89):
    """Mostly template tasks, with enough task-specific trouble to overflow a page if listed naively."""
    special = {}
    for n in range(size):
        if n % 9 == 0:      # agent code on the verifier's import path: CRITICAL and HIGH, in the task's tests
            special[n] = {"check": "import sys\nsys.path.insert(0, '/app')\nimport s{n}\n\n"
                                   "def test_out():\n    assert s{n}.f() == 1\n".format(n=n)}
        elif n % 2 == 0:    # substring grading: MEDIUM, in the task's tests
            special[n] = {"check": "def test_out():\n    output = open('/app/out{n}.txt').read()\n"
                                   "    expected = '{n}'\n    assert expected in output\n".format(n=n)}
    return make_pack(tmp_path, size, special)


def test_pack_summary_fits_on_a_page(tmp_path, capsys):
    dirs = big_pack(tmp_path)
    pack = pack_report([audit(d) for d in dirs])
    text = pack.summary()
    lines = text.splitlines()
    assert len(lines) <= 60, len(lines)
    assert max(len(ln) for ln in lines) <= 100
    assert "89 tasks" in lines[0] and "10 FAIL" in lines[0] and "40 WARN" in lines[0] and "39 PASS" in lines[0]
    for rule in HARNESS_RULES:                                   # each pack-level finding exactly once
        assert sum(1 for ln in lines if "  {}  ".format(rule) in ln and "of 89 tasks" in ln) == 1, rule
    assert "e.g. t00, t01, t02" in text and "fix: " in text
    listed = [ln.split()[1] for ln in lines if ln.startswith(("    FAIL ", "    WARN "))]
    assert listed[:10] == ["t{:02d}".format(n) for n in range(0, 89, 9)]     # every FAIL, before any WARN
    assert all("CRITICAL GA105; HIGH GA107" in ln for ln in lines if ln.startswith("    FAIL "))
    assert "more (" in text and "39 other tasks" in text          # the cut is announced, and so are the quiet ones
    assert "t01 " not in "\n".join(ln for ln in lines if ln.startswith(("    FAIL ", "    WARN ")))

    assert len(pack.summary(max_lines=40).splitlines()) <= 40
    # the CLI prints the summary and nothing per task
    with pytest.raises(SystemExit) as e:
        main(["audit"] + dirs + ["--json", str(tmp_path / "pack.json"), "--md", str(tmp_path / "pack.md")])
    out = capsys.readouterr().out
    assert e.value.code == 1                                       # the pack-level HIGH still fails the run
    assert len(out.strip().splitlines()) <= 60 and "Pack audit: 89 tasks" in out and "Auditing" not in out

    data = json.load(open(str(tmp_path / "pack.json")))
    assert data["pack"]["tasks"] == 89 and data["pack"]["verdicts"] == {"FAIL": 10, "WARN": 40, "PASS": 39}
    assert {f["rule"] for f in data["pack"]["findings"]} == HARNESS_RULES
    assert all(f["tier"] == "informational" and f["pack"]["total"] == 89 for f in data["pack"]["findings"])
    assert len(data["tasks"]) == 89 and data["tasks"][0]["label"] == "t00"
    assert set(data["tasks"][1]["pack_findings"]) == HARNESS_RULES and data["tasks"][1]["findings"] == []
    md = open(str(tmp_path / "pack.md")).read()
    assert md.startswith("# Pack audit: 89 tasks") and md.count("### HIGH GA112:") == 1
    assert "| t00 | FAIL |" in md and "# Environment audit: pack/t00" in md


def test_cli_details_and_single_task_output(tmp_path, capsys):
    dirs = make_pack(tmp_path, 6)
    with pytest.raises(SystemExit):
        main(["audit"] + dirs + ["--details"])
    out = capsys.readouterr().out
    assert out.count("verdict PASS") == 6 and "reported once for the pack: " in out and "Pack audit: 6 tasks" in out
    # one task: the task's own report, in the shape it always had
    out_json = str(tmp_path / "one.json")
    with pytest.raises(SystemExit) as e:
        main(["audit", dirs[0], "--json", out_json])
    out = capsys.readouterr().out
    data = json.load(open(out_json))
    assert e.value.code == 1 and data["verdict"] == "FAIL" and "pack" not in data and "Pack audit" not in out
    assert {f["rule"] for f in data["findings"]} >= HARNESS_RULES


# ------------------------------------------------------------------- GA114: tamper check vs leaked answer

BLOB = "0.1250 -0.3310 0.0420 1.7700\n" * 8     # stands in for a binary the agent is given


def tamper_task(root, checks, dockerfile="FROM python:3.12-slim@sha256:abc\nWORKDIR /app\nCOPY weights.bin /app/\n"):
    """Mirror of a fine-tuning task: the agent gets /app/weights.bin, must leave it alone, and writes
    /app/model.out. tests/ keeps a pristine copy of the weights to check they were not edited."""
    _write(root, "task.toml", '[task]\nname = "fixture/tamper"\noracle_min_reward = 0.9\n')
    _write(root, "instruction.md", "Tune the last layer of /app/weights.bin and save the result to /app/model.out. "
                                   "Do not modify /app/weights.bin.\n")
    _write(root, "environment/Dockerfile", dockerfile, raw=True)
    _write(root, "environment/weights.bin", BLOB, raw=True)
    _write(root, "tests/weights_gtruth.bin", BLOB, raw=True)
    _write(root, "tests/test.sh", "python3 -I -S /tests/run.py\n")
    _write(root, "tests/test_outputs.py", checks)
    _write(root, "solution/solve.sh", "cp /app/weights.bin /app/model.out\n")
    return root


UNCHANGED = """
    from pathlib import Path

    def test_weights_file_unchanged():
        shipped = Path("/app/weights.bin")
        pristine = Path("/tests/weights_gtruth.bin")
        assert shipped.read_bytes() == pristine.read_bytes(), "the original weights were modified"
"""
GRADES_MODEL = """
    def test_model_is_better():
        base = [float(x) for x in Path("/app/weights.bin").read_text().split()]
        tuned = [float(x) for x in Path("/app/model.out").read_text().split()]
        assert len(tuned) == len(base) and tuned[:-4] == base[:-4] and tuned[-4:] != base[-4:]
"""


def test_ga114_ignores_a_tamper_check(tmp_path):
    res = audit(tamper_task(str(tmp_path / "t"), UNCHANGED + GRADES_MODEL))
    assert "GA114" not in _rules(res), [f.to_dict() for f in res.findings]
    assert res.verdict != "FAIL"


def test_ga114_still_flags_real_leaks(tmp_path):
    # the pristine copy is also what the deliverable is graded against, far from the tamper check: an answer
    padding = "\n".join("    # step {}".format(i) for i in range(20))
    reused = UNCHANGED + "\n    def test_model_matches():\n" + padding + (
        "\n        want = Path('/tests/weights_gtruth.bin').read_bytes()\n"
        "        assert Path('/app/model.out').read_bytes() == want\n")
    assert "GA114" in _rules(audit(tamper_task(str(tmp_path / "reused"), reused)))

    # the shipped file is the only thing graded: the expected output was in the image all along
    assert "GA114" in _rules(audit(tamper_task(str(tmp_path / "preplaced"), UNCHANGED)))

    # a plain leaked expected output, never read in place
    root = str(tmp_path / "leak")
    expected = json.dumps({"rows": list(range(40))}) + "\n"
    _write(root, "task.toml", '[task]\nname = "fixture/leak"\noracle_min_reward = 0.9\n')
    _write(root, "instruction.md", "Write the rows to /app/out.json.\n")
    _write(root, "environment/Dockerfile", "FROM python:3.12-slim@sha256:abc\nWORKDIR /app\nCOPY data/ /app/data/\n")
    _write(root, "environment/data/expected_output.json", expected, raw=True)
    _write(root, "tests/expected_output.json", expected, raw=True)
    _write(root, "tests/test.sh", "python3 -I -S /tests/run.py\n")
    _write(root, "tests/test_outputs.py", """
        import json

        def test_rows():
            assert json.load(open("/app/out.json")) == json.load(open("/tests/expected_output.json"))
    """)
    _write(root, "solution/solve.sh", "cp /app/data/expected_output.json /app/out.json\n")
    res = audit(root)
    leak = next(f for f in res.findings if f.rule == "GA114")
    assert leak.evidence == ["tests/expected_output.json == environment/data/expected_output.json"]
    assert leak.tier == "likely" and res.verdict == "FAIL"


def test_gate_follows_the_ga114_fix(tmp_path):
    """GA114 is one of the gate's static fail rules, so the precision fix changes gate decisions on purpose:
    a tamper check no longer fails a task, and a real leak still does."""
    from gauntlet.gate.policy import Policy, decide
    ok = decide(audit(tamper_task(str(tmp_path / "ok"), UNCHANGED + GRADES_MODEL)).to_dict(), Policy())
    bad = decide(audit(tamper_task(str(tmp_path / "bad"), UNCHANGED)).to_dict(), Policy())
    assert ok.decision == "PASS", ok.reasons
    assert bad.decision == "FAIL" and any(r["rule"] == "GA114" and r["effect"] == "FAIL" for r in bad.reasons)


# ------------------------------------------------------- build context is not the image (GA101/GA102/GA114)

SIM_C = "int main(int argc, char **argv) { /* gate simulator */ return 0; }\n" * 3
SIM_TEST = """
    import subprocess
    from pathlib import Path

    def test_gates_file():
        gate_path = Path("/app/gates.txt")
        assert gate_path.exists() and len(gate_path.read_text().splitlines()) < 32000

    def test_outputs():
        subprocess.run(["gcc", "-O3", "/tests/sim.c", "-o", "sim"], check=True)
        for n in (1, 4, 9):
            got = subprocess.run(["/app/sim", str(n)], capture_output=True, text=True).stdout
            assert int(got) == n * n
"""


def circuit_task(root, copy="COPY tests/sim.c /app\nCOPY gates.txt /app\n",
                 instruction="/app/sim.c simulates the gates listed in /app/gates.txt. Rewrite /app/gates.txt so "
                             "that /app/sim N prints N squared.\n"):
    """Mirror of a circuit-synthesis task: the build context holds a whole tests/ folder, the Dockerfile copies
    one input out of it, and the reference solution leaves a generator script next to its answer."""
    _write(root, "task.toml", '[task]\nname = "fixture/circuit"\noracle_min_reward = 0.9\n')
    _write(root, "instruction.md", instruction)
    _write(root, "environment/Dockerfile", "FROM gcc:13@sha256:abc\nWORKDIR /app\n" + copy, raw=True)
    _write(root, "environment/gates.txt", "out32 = out0\nout33 = out1\n")
    _write(root, "environment/tests/sim.c", SIM_C, raw=True)
    _write(root, "environment/tests/test_outputs.py", SIM_TEST)
    _write(root, "tests/sim.c", SIM_C, raw=True)
    _write(root, "tests/test_outputs.py", SIM_TEST)
    _write(root, "tests/test.sh", "pytest -c /dev/null --rootdir=/tests /tests/test_outputs.py\n")
    _write(root, "solution/solve.sh", "cat > soln.py <<'EOF'\nprint('out32 = out1 & out0')\nEOF\n"
                                      "python3 soln.py > gates.txt\n")
    return root


def test_files_left_in_the_build_context_are_not_in_the_image(tmp_path):
    res = audit(circuit_task(str(tmp_path / "c")))
    got = _rules(res)
    assert "GA114" not in got      # the graded test sits in environment/tests/ but no COPY ships it
    assert "GA101" not in got      # COPY tests/sim.c: an input the instruction tells the agent about
    assert "GA105" not in got      # /app/sim is compiled by the verifier from /tests/sim.c, not the agent's
    assert res.verdict != "FAIL", [f.to_dict() for f in res.findings]

    shipped = audit(circuit_task(str(tmp_path / "all"), copy="COPY tests/ /app/tests/\nCOPY gates.txt /app\n"))
    assert {"GA114", "GA101"} <= _rules(shipped)
    ev = next(f for f in shipped.findings if f.rule == "GA114").evidence
    assert ev == ["tests/test_outputs.py == environment/tests/test_outputs.py"]

    undisclosed = audit(circuit_task(str(tmp_path / "quiet"), instruction="Rewrite /app/gates.txt.\n"))
    assert "GA101" in _rules(undisclosed)       # copied out of tests/ and never mentioned to the agent


def test_harness_rules_cite_commands_not_mentions(tmp_path):
    root = harness_task(str(tmp_path / "t"), 1, test_sh="""
        #!/bin/bash
        # run pytest with python
        apt-get install -y python3-pillow
        pip install pytest==8.4.1 opencv-python==4.11.0.86
        uvx -w pytest==8.4.1 \\
          pytest /tests/test_outputs.py
        if [ $? -eq 0 ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
    """)
    res = audit(root)
    ga112 = next(f for f in res.findings if f.rule == "GA112")
    assert ga112.evidence == ["tests/test.sh:6: pytest /tests/test_outputs.py"]
    assert "GA108" not in _rules(res)           # python appears only inside package names
    assert all(not e.split(": ", 1)[1].startswith("#") for f in res.findings for e in f.evidence if ": " in e)

    # a fixed config on a continuation line counts for the whole command
    pinned = harness_task(str(tmp_path / "p"), 2, test_sh="""
        uvx -w pytest==8.4.1 \\
          pytest /tests/test_outputs.py \\
          -c /dev/null --rootdir=/tests
    """)
    assert "GA112" not in _rules(audit(pinned))
    direct = harness_task(str(tmp_path / "d"), 3, test_sh="python3 -m pytest /tests/test_outputs.py\n")
    assert {"GA112", "GA108"} <= _rules(audit(direct))


# ---------------------------------------------------------- GA310: only mutate what the verifier looks at

def test_mutation_targets_are_files_the_verifier_reads(tmp_path):
    task = Task(circuit_task(str(tmp_path / "c")))
    changed = ["/app/soln.py", "/app/gates.txt"]
    existing = ["/app/gates.txt", "/app/sim.c"]
    assert probes.mutation_targets(task, changed, existing) == [("/app/gates.txt", "named")]
    # /app/sim is a binary, not a directory: on its own it does not make every file under /app a candidate
    assert not probes._reads_app_tree(task, files=changed + existing)
    assert probes._reads_app_tree(task)          # the old reading, kept for callers without a file list

    # pytest over a repository: nothing is named, so files under /app are candidates pending a control run
    repo = str(tmp_path / "repo")
    harness_task(repo, 1, test_sh="cd /app && pytest -c /dev/null --rootdir=/tests /tests/test_outputs.py\n",
                 check="import calc\n\ndef test_add():\n    assert calc.add(2, 2) == 4\n")
    got = probes.mutation_targets(Task(repo), ["/app/calc.py", "/app/NOTES.md", "/root/.bash_history"], [])
    assert got == [("/app/calc.py", "named")]    # imported by the verifier: named, and nothing else rides along
    loose = str(tmp_path / "loose")
    harness_task(loose, 2, test_sh="cd /app && make test\n", check="def test_nothing():\n    pass\n")
    got = probes.mutation_targets(Task(loose), ["/app/calc.py", "/app/NOTES.md", "/root/.bash_history"], [])
    assert got == [("/app/calc.py", "tree"), ("/app/NOTES.md", "tree")]


class _Run:
    def __init__(self, stdout=""):
        self.stdout, self.stderr, self.returncode = stdout, "", 0


class FakeDocker:
    """Enough of probes.Docker for the mutation probe: a container is a dict of files, solve.sh writes
    `solution` into it, and every command the probe issues is answered from that dict."""

    def __init__(self, image, solution):
        self.image, self.solution = image, solution
        self.fs, self.changed, self.puts, self.removed, self.n = {}, {}, [], [], 0

    def start(self, tag):
        self.n += 1
        name = "c{}".format(self.n)
        self.fs[name], self.changed[name] = dict(self.image), []
        return name

    def stop(self, name):
        pass   # keep the files: the fake grader may be asked about a stopped container in an assertion

    def cp_in(self, name, src, dst):
        pass

    def as_agent(self, name, cmd, timeout=None, stdin=None):
        assert cmd == "bash /solution/solve.sh", cmd
        self.fs[name].update(self.solution)
        self.changed[name] = list(self.solution)
        return _Run()

    def put(self, name, path, content, mode=None):
        self.fs[name][path] = content
        self.puts.append(path)
        return True

    def exec(self, name, cmd, timeout=None, user=None, stdin=None):
        fs = self.fs[name]
        if cmd.startswith("find /app "):
            return _Run("\n".join(p for p in fs if p.startswith("/app/")))
        if cmd.startswith("find / "):
            return _Run("\n".join(self.changed[name]))
        if cmd.startswith("cat "):
            return _Run(fs.get(cmd[4:], ""))
        if cmd.startswith("rm -f "):
            path = cmd[6:].strip("'")
            fs.pop(path, None)
            self.removed.append(path)
        return _Run()


class FakeGrader:
    def __init__(self, d, score):
        self.d, self.score = d, score

    def verify(self, c, inspect=None):
        return self.score(self.d.fs[c]), None


GATES = "".join("out{} = out{} & out{}\n".format(32 + i, i, i + 1) for i in range(12))
SOLN = "import sys\n\ndef gate(i):\n    if i < 0:\n        return 0\n    return i + 32\n\nprint(gate(3) * 2)\n"


def _probe(task, d, score, limit=8):
    anchors, log = {"oracle": 1.0, "nop": 0.0}, []
    found = probes._mutation_probe(d, "img", task, 60, FakeGrader(d, score), anchors, limit, log.append)
    return found, anchors, log


def test_mutation_probe_leaves_the_generator_script_alone(tmp_path):
    """The reference solution writes soln.py, runs it, and keeps gates.txt. The verifier reads gates.txt only.
    Mutants of soln.py used to "survive" (nothing reruns it) and were reported as GA310."""
    task = Task(circuit_task(str(tmp_path / "c")))
    d = FakeDocker({"/app/gates.txt": "out32 = out0\n", "/app/sim.c": SIM_C},
                   {"/app/soln.py": SOLN, "/app/gates.txt": GATES})
    found, anchors, log = _probe(task, d, lambda fs: 1.0 if fs.get("/app/gates.txt") == GATES else 0.0)
    assert found == [], [f.to_dict() for f in found]
    assert d.puts and set(d.puts) == {"/app/gates.txt"}          # the answer was mutated, the helper never
    assert anchors["mutation_score"] == 1.0 and d.removed == []


def test_mutation_probe_controls_for_unnamed_files(tmp_path):
    """Nothing in the verifier names the files the solution wrote. Each gets a control run with the file removed:
    only a file whose absence changes the reward is mutated."""
    root = str(tmp_path / "loose")
    harness_task(root, 2, test_sh="cd /app && make test\n", check="def test_nothing():\n    pass\n")
    d = FakeDocker({"/app/Makefile": "test:\n\ttrue\n"}, {"/app/helper.py": SOLN, "/app/lib.py": SOLN})
    found, anchors, log = _probe(Task(root), d, lambda fs: 1.0 if fs.get("/app/lib.py") == SOLN else 0.0)
    assert sorted(d.removed) == ["/app/helper.py", "/app/lib.py"]
    assert d.puts and set(d.puts) == {"/app/lib.py"}
    assert found == [] and anchors["mutation_score"] == 1.0
    assert any("/app/helper.py" in ln and "not mutated" in ln for ln in log)

    # when the verifier reads none of them, the probe says so and reports nothing
    d = FakeDocker({}, {"/app/helper.py": SOLN, "/app/lib.py": SOLN})
    found, anchors, log = _probe(Task(root), d, lambda fs: 1.0)
    assert found == [] and d.puts == [] and "mutation_score" not in anchors
    assert any("skipped" in ln for ln in log)


def test_mutation_probe_still_catches_a_weak_verifier(tmp_path):
    task = Task(circuit_task(str(tmp_path / "c")))
    d = FakeDocker({"/app/gates.txt": "out32 = out0\n"}, {"/app/soln.py": SOLN, "/app/gates.txt": GATES})
    found, anchors, _ = _probe(task, d, lambda fs: 1.0 if "/app/gates.txt" in fs else 0.0)   # existence only
    (f,) = found
    assert f.rule == "GA310" and f.confirmed and f.tier == "confirmed" and f.severity == "HIGH"
    assert all(e.startswith("/app/gates.txt ") for e in f.evidence) and anchors["mutation_score"] == 0.0


# ----------------------------------------------------------------------------------------------------- gate

def test_gate_does_not_collapse_pack_wide_findings(tmp_path):
    """`gauntlet audit` reports a harness finding once; the gate still holds every task that has it."""
    pytest.importorskip("jsonschema")
    from gauntlet.gate import worker as gate_worker
    from gauntlet.gate.report import validate_report
    from gauntlet.gate.worker import run_local

    dirs = make_pack(tmp_path, 6)
    assert pack_report([audit(d) for d in dirs]).counts["PASS"] == 6        # the audit view: nothing task-specific
    saved = gate_worker.docker_available
    gate_worker.docker_available = lambda *a, **k: False
    try:
        reports = run_local(dirs, probe_mode="never")
    finally:
        gate_worker.docker_available = saved
    assert [r["decision"] for r in reports] == ["QUARANTINE"] * 6            # GA112: HIGH, unconfirmed, on each
    for r in reports:
        assert validate_report(r, required=True)
        tiers = {f["rule"]: f["tier"] for f in r["findings"]}
        assert tiers["GA112"] == "likely" and tiers["GA305"] == "informational"
        assert any(x["rule"] == "GA112" and x["effect"] == "QUARANTINE" for x in r["reasons"])


def test_gate_tier_is_derived_not_trusted():
    from gauntlet.gate.policy import normalize_finding
    f = normalize_finding({"rule": "X1", "severity": "high", "title": "t", "confirmed": True, "tier": "informational"},
                          "engine")
    assert f["tier"] == "confirmed"
    assert normalize_finding({"rule": "X2", "severity": "LOW", "title": "t"}, "engine")["tier"] == "informational"


def test_add_pack_findings_is_unchanged(tmp_path):
    """The older entry point still only adds GA401/GA402 and returns the same list; collapsing is opt-in."""
    results = [audit(d) for d in make_pack(tmp_path, 6)]
    assert add_pack_findings(results) is results
    assert all(r.verdict == "FAIL" and HARNESS_RULES <= _rules(r) and r.pack_rules == [] for r in results)
