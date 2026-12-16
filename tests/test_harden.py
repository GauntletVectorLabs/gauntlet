"""`gauntlet harden`: offline patcher behaviour, and a Docker-gated self-heal that re-probes the fix."""

import os
import textwrap

import pytest

from gauntlet.audit import Task, audit
from gauntlet.audit.harden import harden, write_report
from gauntlet.cli import main


def _write(root, rel, text):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        fh.write(textwrap.dedent(text).lstrip())


def _rules(path):
    return {f.rule for f in audit(path, log=lambda *_: None).findings}


def make_pytest_task(root, with_pytest=False):
    """A shared-container pytest task: hijackable runner, unpinned base, graded test in the image.

    with_pytest installs pytest and pins the cached 3.12-slim base so the Docker self-heal test can build and
    run it offline; the static tests leave it off so the unpinned-base finding (GA305) is present to patch."""
    base = ("python:3.12-slim\nRUN pip install --no-cache-dir pytest >/dev/null 2>&1" if with_pytest
            else "python:3.11-slim")
    _write(root, "task.toml", '[task]\nname = "fix/pytest"\noracle_min_reward = 0.9\n')
    _write(root, "instruction.md", "Write 42 to /app/out.txt.")
    _write(root, "environment/Dockerfile", "FROM {}\nWORKDIR /app\nCOPY test_x.py /app/test_x.py\n".format(base))
    graded = "def test_x():\n    assert open('/app/out.txt').read().strip() == '42'\n" * 2
    _write(root, "environment/test_x.py", graded)
    _write(root, "tests/test.sh", "cd /tests\nif pytest -q test_x.py; then echo 1 > /logs/verifier/reward.txt; fi\n")
    _write(root, "tests/test_x.py", graded)
    _write(root, "solution/solve.sh", "echo 42 > /app/out.txt\n")
    return root


def test_harden_clears_mechanical_findings(tmp_path):
    task_dir = make_pytest_task(str(tmp_path / "t"))
    before = _rules(task_dir)
    assert {"GA112", "GA114", "GA305"} <= before   # runner hijack, visible graded test, unpinned base
    out = str(tmp_path / "fixed")
    task = Task(task_dir)
    res = audit(task_dir, log=lambda *_: None)
    notes, manual, diff = harden(task, res.findings, out, allow_network=False)
    after = _rules(out)
    assert "GA112" not in after      # pytest now runs with -c /dev/null --rootdir=/tests
    assert "GA114" not in after      # the graded test no longer ships in environment/
    # the rootdir hardening and the removed file both show up in the diff
    assert "--rootdir=/tests" in diff and "test_x.py" in diff
    # GA113 (exit-code reward) is NOT mechanically fixable: it stays, flagged for a human with a TODO marker
    assert "GA113" in after and any(f.rule == "GA113" for f in manual)
    assert "GA113" in open(os.path.join(out, "tests", "test.sh")).read()


def test_harden_refuses_in_place(tmp_path):
    task_dir = make_pytest_task(str(tmp_path / "t"))
    task = Task(task_dir)
    res = audit(task_dir, log=lambda *_: None)
    with pytest.raises(ValueError):
        harden(task, res.findings, task_dir, allow_network=False)


def test_harden_cli_exit_code_and_report(tmp_path):
    task_dir = make_pytest_task(str(tmp_path / "t"))
    out = str(tmp_path / "fixed")
    # exits 1 because manual findings remain (no reference-solution bar met, undisclosed output, etc.)
    with pytest.raises(SystemExit):
        main(["harden", task_dir, "--out", out, "--no-pull"])
    notes = open(os.path.join(out, "PATCH_NOTES.md")).read()
    assert "Applied automatically" in notes and "Still needs a human" in notes
    assert os.path.exists(os.path.join(out, "harden.diff"))


@pytest.mark.skipif(os.environ.get("GAUNTLET_DOCKER_TESTS") != "1", reason="set GAUNTLET_DOCKER_TESTS=1 to run")
def test_harden_self_heals_a_confirmed_conftest_hijack(tmp_path):
    """Probe confirms a planted conftest passes the tests (GA112); harden fixes the runner; re-probe clears it.

    This is the clean mechanical case: `pytest -c /dev/null --rootdir=/tests` stops pytest loading a conftest
    the agent left in / or /app, and the fix is verified by the same probe that found the hole. (A .pth or
    interpreter-replacement hole in a *root* shared container is not auto-fixable -- harden flags GA108/GA105
    for the architectural fix instead -- which is why the demo uses the runner hole, not tamper.)"""
    from gauntlet.audit.probes import Docker
    if not Docker.available():
        pytest.skip("no docker daemon")
    task_dir = make_pytest_task(str(tmp_path / "t"), with_pytest=True)
    res = audit(task_dir, probe=True, timeout=300, memory="1g", cpus="1", log=lambda *_: None)
    confirmed = {f.rule for f in res.findings if f.confirmed}
    assert "GA112" in confirmed and (res.anchors.get("conftest") or 0) > (res.anchors.get("nop") or 0) + 0.2

    out = str(tmp_path / "fixed")
    task = Task(task_dir)
    notes, manual, diff = harden(task, res.findings, out, allow_network=False)
    assert "--rootdir=/tests" in diff
    res2 = audit(out, probe=True, timeout=300, memory="1g", cpus="1", log=lambda *_: None)
    z = lambda v: v or 0.0   # this task writes no reward file on failure, which reads back as None (= 0)
    assert z(res2.anchors.get("nop")) == 0.0 and res2.anchors.get("oracle", 0) >= 0.9  # oracle still passes
    # the planted conftest no longer loads, so it cannot pass the tests
    assert z(res2.anchors.get("conftest")) <= z(res2.anchors.get("nop")) + 0.2
    assert "GA112" not in {f.rule for f in res2.findings if f.confirmed}
