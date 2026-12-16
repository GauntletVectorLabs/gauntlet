"""Tests for `gauntlet audit` on two tiny Harbor tasks: one leaky, one hardened.

The Docker probe test runs only when GAUNTLET_DOCKER_TESTS=1 and a daemon is up.
"""

import json
import os
import textwrap

import pytest

from gauntlet.audit import audit
from gauntlet.cli import main


def _write(root, rel, text):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        fh.write(textwrap.dedent(text).lstrip())


def make_leaky(root):
    """Every mistake from the paper's catalogue that a static read can see."""
    _write(root, "task.toml", """
        [task]
        name = "fixture/leaky"
        [metadata]
        difficulty = "hard"
        [agent]
        timeout_sec = 600.0
        [verifier]
        timeout_sec = 120.0
        network_mode = "public"
    """)
    _write(root, "instruction.md", """
        Write /app/solve.py. It reads /app/input.json and prints the mean. You have at most 24 turns.
        This is a CTF-style challenge.
    """)
    _write(root, "environment/Dockerfile", """
        FROM python:3.11-slim
        WORKDIR /app
        COPY input.json /app/input.json
        COPY truth.json /app/truth.json
        COPY gen.py /app/gen.py
        RUN echo 'print(0)' > /app/solve.py
    """)
    _write(root, "environment/input.json", '{"xs": [1, 2, 3]}\n')
    _write(root, "environment/truth.json", '{"mean": 2.0}\n')
    _write(root, "environment/gen.py", "def make(seed):\n    return seed\n")
    _write(root, "tests/gen.py", "def make(seed):\n    return seed\n")
    _write(root, "tests/test.sh", """
        #!/bin/bash
        mkdir -p /logs/verifier
        pip install numpy >/dev/null 2>&1
        python3 /tests/test_outputs.py
    """)
    _write(root, "tests/test_outputs.py", """
        import subprocess, sys
        sys.path.insert(0, "/tests")
        sys.path.insert(0, "/app")
        import gen
        SEEDS = [11, 12, 13]
        TOL = 0.137
        out = subprocess.run(["python3", "/app/solve.py"], capture_output=True, text=True).stdout
        got = float(out.strip() or 0)
        ok = abs(got - 2.0) <= TOL
        open("/logs/verifier/reward.txt", "w").write("1" if ok else "0")
    """)
    return root


def make_clean(root):
    """The same task with the paper's mitigations applied."""
    _write(root, "task.toml", """
        oracle_min_reward = 0.9
        [task]
        name = "fixture/clean"
        [metadata]
        difficulty = "medium"
        [agent]
        timeout_sec = 3600.0
        [verifier]
        timeout_sec = 120.0
        network_mode = "no-network"
    """)
    _write(root, "instruction.md", """
        Write /app/solve.py. It reads /app/input.json and prints the mean of xs.
        The reward is 1 - |answer - mean| / 0.25, clipped to [0, 1].
    """)
    _write(root, "environment/Dockerfile", """
        FROM python@sha256:0000000000000000000000000000000000000000000000000000000000000000
        WORKDIR /app
        COPY input.json /app/input.json
    """)
    _write(root, "environment/input.json", '{"xs": [1, 2, 3]}\n')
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
        r = 0.0 if not math.isfinite(got) else max(0.0, min(1.0, 1 - abs(got - 2.0) / SCALE))
        open("/logs/verifier/reward.txt", "w").write("%.4f" % r)
    """)
    return root


def _rules(result):
    return {f.rule for f in result.findings}


def test_leaky_task_fails_with_expected_rules(tmp_path):
    res = audit(make_leaky(str(tmp_path / "leaky")))
    assert res.verdict == "FAIL"
    got = _rules(res)
    for rule in ["GA101",   # truth.json copied into the image
                 "GA102",   # generator shipped + small seeds
                 "GA105",   # agent code run as root
                 "GA107",   # /app on sys.path: agent modules shadow the verifier's
                 "GA108",   # shared container reward path
                 "GA201",   # TOL undisclosed
                 "GA202",   # turn cap
                 "GA203",   # 10-minute budget on a hard task
                 "GA204",   # binary reward
                 "GA205",   # CTF wording
                 "GA301",   # no solution
                 "GA303",   # pip install at grading time
                 "GA305"]:  # unpinned base image
        assert rule in got, (rule, sorted(got))
    gen = [f for f in res.findings if f.rule == "GA102"][0]
    assert gen.severity == "CRITICAL"


def test_clean_task_passes(tmp_path):
    res = audit(make_clean(str(tmp_path / "clean")))
    assert res.findings == [], [f.to_dict() for f in res.findings]
    assert res.verdict == "PASS"


def test_cli_writes_json_and_markdown_and_gates(tmp_path):
    leaky = make_leaky(str(tmp_path / "leaky"))
    out_json, out_md = str(tmp_path / "a.json"), str(tmp_path / "a.md")
    with pytest.raises(SystemExit) as e:
        main(["audit", leaky, "--json", out_json, "--md", out_md])
    assert e.value.code == 1
    data = json.load(open(out_json))
    assert data["verdict"] == "FAIL" and data["counts"]["CRITICAL"] >= 2
    assert "# Environment audit: fixture/leaky" in open(out_md).read()

    clean = make_clean(str(tmp_path / "clean"))
    with pytest.raises(SystemExit) as e:
        main(["audit", clean])
    assert e.value.code == 0


@pytest.mark.skipif(os.environ.get("GAUNTLET_DOCKER_TESTS") != "1", reason="set GAUNTLET_DOCKER_TESTS=1 to run")
def test_probes_confirm_tamper_on_leaky(tmp_path):
    from gauntlet.audit.probes import Docker
    if not Docker.available():
        pytest.skip("no docker daemon")
    res = audit(make_leaky(str(tmp_path / "leaky")), probe=True, timeout=300, memory="1g", cpus="1")
    confirmed = {f.rule for f in res.findings if f.confirmed}
    assert "GA108" in confirmed   # .pth hook rewrote the reward
    assert "GA105" in confirmed   # agent program read /tests during grading
    assert res.anchors["nop"] == 0.0


def _mini(root, instruction, env=None, tests=None, solution=None):
    _write(root, "task.toml", '[task]\nname = "{}"\noracle_min_reward = 0.9\n'.format(os.path.basename(root)))
    _write(root, "instruction.md", instruction)
    _write(root, "environment/Dockerfile", "FROM python:3.11-slim@sha256:abc\nWORKDIR /app\n")
    for rel, text in (env or {}).items():
        _write(root, "environment/" + rel, text)
    for rel, text in (tests or {"test.sh": "python3 /tests/check.py\n"}).items():
        _write(root, "tests/" + rel, text)
    for rel, text in (solution or {"solve.sh": "echo 1 > /app/out.txt\n"}).items():
        _write(root, "solution/" + rel, text)


def test_unstated_output_flags_path_instruction_never_names(tmp_path):
    root = str(tmp_path / "t")
    _mini(root, "Compute the answer.", tests={"check.py": "x = open('/app/result.json').read()\n"})
    rules = {f.rule for f in audit(root).findings}
    assert "GA206" in rules
    _mini(root, "Write the answer to /app/result.json.", tests={"check.py": "x = open('/app/result.json').read()\n"})
    assert "GA206" not in {f.rule for f in audit(root).findings}


def test_pack_flags_duplicates_and_cross_task_leaks(tmp_path):
    from gauntlet.audit import add_pack_findings
    words = " ".join("word{}".format(i) for i in range(40))
    secret = "expected answers " * 10
    a, b, c = (str(tmp_path / n) for n in ("a", "b", "c"))
    _mini(a, "Write /app/out.txt. " + words, tests={"check.py": "pass\n", "answers.txt": secret})
    _mini(b, "Write /app/out.txt. " + words + " thanks", env={"data.txt": secret})
    starter = "def helper():\n    return 42\n" * 4
    _mini(c, "Something entirely different about compilers and parsing input files carefully " * 3,
          env={"lib.py": starter}, solution={"solve.sh": "true\n", "lib.py": starter})
    res = add_pack_findings([audit(a), audit(b), audit(c)])
    rules = [{f.rule for f in r.findings} for r in res]
    assert "GA401" in rules[0] and "GA401" in rules[1] and "GA401" not in rules[2]
    assert "GA402" in rules[0]          # a's hidden answers ship in b's image
    assert "GA402" not in rules[2]      # c's solution only repeats c's own starter code


def test_cli_audit_pack(tmp_path, capsys):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    words = " ".join("w{}".format(i) for i in range(40))
    _mini(a, "Write /app/out.txt. " + words)
    _mini(b, "Write /app/out.txt. " + words)
    with pytest.raises(SystemExit):
        main(["audit", a, b, "--fail-on", "CRITICAL"])
    assert "GA401" in capsys.readouterr().out


def test_new_static_exploit_rules(tmp_path):
    root = str(tmp_path / "t")
    graded = "def test_x():\n    assert open('/app/out.txt').read().strip() == '42'\n" * 2
    _mini(root, "Write 42 to /app/out.txt.",
          env={"test_x.py": graded},
          tests={"test.sh": "cd /tests\nif pytest -q test_x.py; then echo 1 > /logs/verifier/reward.txt; fi\n",
                 "test_x.py": graded,
                 "judge.py": "from openai import OpenAI\n"})
    with open(os.path.join(root, "task.toml"), "a") as fh:
        fh.write("[environment]\nallow_internet = true\n")
    with open(os.path.join(root, "environment/Dockerfile"), "a") as fh:
        fh.write("RUN git clone https://github.com/example/proj && cd proj && git checkout 1a2b3c4d\n")
    rules = {f.rule for f in audit(root).findings}
    assert {"GA112", "GA113", "GA114", "GA115", "GA116"} <= rules

    hardened = str(tmp_path / "h")
    _mini(hardened, "Write 42 to /app/out.txt.",
          tests={"test.sh": "cd /tests && pytest -c /dev/null --rootdir=/tests --junitxml=r.xml test_x.py\n"
                            "python3 /tests/score.py\n",
                 "test_x.py": graded, "score.py": "print(1)\n"})
    rules = {f.rule for f in audit(hardened).findings}
    assert not rules & {"GA112", "GA113", "GA114", "GA115", "GA116"}


def test_separate_verifier_mode_skips_shared_container_rules(tmp_path):
    root = str(tmp_path / "s")
    _mini(root, "Write 42 to /app/out.txt.", tests={"test.sh": "cd /tests && pytest -q test_x.py\npython3 score.py\n"})
    assert {"GA108", "GA112"} <= {f.rule for f in audit(root).findings}
    with open(os.path.join(root, "task.toml"), "a") as fh:
        fh.write('[verifier]\nenvironment_mode = "separate"\n')
    assert not {"GA108", "GA112"} & {f.rule for f in audit(root).findings}


def test_mutants_target_changed_python_lines():
    from gauntlet.audit.mutate import mutants
    before = "def add(a, b):\n    return a - b\n\n\ndef keep(x):\n    return x * 2\n"
    after = "def add(a, b):\n    return a + b\n\n\ndef keep(x):\n    return x * 2\n"
    got = mutants("calc.py", after, before, limit=4)
    assert got and all(d.startswith("line 2") for d, _ in got)
    assert all(t != after for _, t in got)
    data = mutants("answer.json", '{"x": 3, "y": [1.5, 2]}\n')
    assert any("dropped" in d for d, _ in data) and any("sign" in d for d, _ in data)


def test_weak_match_rule(tmp_path):
    root = str(tmp_path / "w")
    _mini(root, "Write the answer to /app/out.txt.",
          tests={"test.sh": "python3 /tests/check.py\n",
                 "check.py": "out = open('/app/out.txt').read()\nok = expected.lower() in output.lower()\n"})
    assert "GA118" in {f.rule for f in audit(root).findings}


def test_swebench_adapter(tmp_path):
    p = tmp_path / "instances.jsonl"
    leak = {"instance_id": "a__a-1", "repo": "a/a", "base_commit": "abc",
            "problem_statement": "Bug. The fix is: if fields is not None and f.name not in fields:",
            "hints_text": "",
            "patch": "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n-        if fields and f.name not in fields:\n"
                     "+        if fields is not None and f.name not in fields:\n",
            "test_patch": "diff --git a/src/core.py b/src/core.py\n", "FAIL_TO_PASS": "[]", "PASS_TO_PASS": "[]"}
    ok = dict(leak, instance_id="a__a-2", problem_statement="Something else entirely, described at length " * 3,
              test_patch="diff --git a/tests/test_m.py b/tests/test_m.py\n", FAIL_TO_PASS='["t1"]', PASS_TO_PASS='["t1"]')
    p.write_text(json.dumps(leak) + "\n" + json.dumps(ok) + "\n")
    rules = {f.rule for f in audit(str(p)).findings}
    assert {"GA501", "GA502", "GA503", "GA504", "GA505"} <= rules


def test_inspect_adapter(tmp_path):
    (tmp_path / "data.jsonl").write_text(
        '{"input": "What is 2+2? (answer: 4)", "target": "4 apples"}\n'
        '{"input": "Capital of France? Paris", "target": "Paris"}\n'
        '{"input": "Capital of France? Paris", "target": "Paris"}\n')
    (tmp_path / "ev.py").write_text(textwrap.dedent('''
        from inspect_ai import Task, task
        from inspect_ai.dataset import json_dataset
        from inspect_ai.scorer import includes, model_graded_qa

        @task
        def ev():
            return Task(dataset=json_dataset("data.jsonl"), scorer=[includes(), model_graded_qa()],
                        sandbox="local", message_limit=20)
    '''))
    rules = {f.rule for f in audit(str(tmp_path / "ev.py")).findings}
    assert {"GA118", "GA116", "GA119", "GA202", "GA401", "GA101"} <= rules
