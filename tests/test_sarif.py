"""SARIF output: the parts of the 2.1.0 format that viewers depend on, checked by hand so no schema package is
needed."""

import json
import re

import pytest

from gauntlet.audit import audit
from gauntlet.audit.rules import Finding
from gauntlet.audit.sarif import location, sarif_log, to_sarif, write_sarif
from gauntlet.cli import main


def finding(rule="GA521", severity="HIGH", evidence=("pkg/env.py:12: exec(code)", "pkg/util.py:3: run(code)"), **kw):
    return Finding(rule, severity, "exploit", "Title", "Detail.", "Do this.", list(evidence), **kw)


def check(log):
    """What the specification requires of the objects we write."""
    assert log["version"] == "2.1.0" and log["$schema"].endswith("sarif-2.1.0.json")
    json.dumps(log)
    for run in log["runs"]:
        driver = run["tool"]["driver"]
        assert driver["name"] and driver["version"]
        ids = [r["id"] for r in driver["rules"]]
        assert len(ids) == len(set(ids))
        for rule in driver["rules"]:
            assert rule["shortDescription"]["text"] and rule["help"]["text"]
            assert rule["defaultConfiguration"]["level"] in ("none", "note", "warning", "error")
            assert re.match(r"^\d+\.\d$", rule["properties"]["security-severity"])
        for r in run["results"]:
            assert driver["rules"][r["ruleIndex"]]["id"] == r["ruleId"]
            assert r["level"] in ("none", "note", "warning", "error") and r["message"]["text"]
            assert len(r["locations"]) == 1
            places = [x["physicalLocation"] for x in r["locations"] + r.get("relatedLocations", [])
                      if "physicalLocation" in x]
            for p in places:
                uri = p["artifactLocation"]["uri"]
                assert p["region"]["startLine"] >= 1 and " " not in uri and not uri.startswith("/")
                assert p["artifactLocation"]["uriBaseId"] in run["originalUriBaseIds"]
    return log["runs"][0]


def test_structure_levels_and_rule_table():
    found = [finding(severity=s, rule=r) for s, r in (
        ("CRITICAL", "GA101"), ("HIGH", "GA521"), ("MEDIUM", "GA524"), ("LOW", "GA533"), ("INFO", "GA303"),
        ("MEDIUM", "GA521"))]
    run = check(to_sarif(found, "my-env"))
    assert [r["level"] for r in run["results"]] == ["error", "error", "warning", "note", "note", "warning"]
    assert len(run["tool"]["driver"]["rules"]) == 5
    rule = next(r for r in run["tool"]["driver"]["rules"] if r["id"] == "GA521")
    assert rule["defaultConfiguration"]["level"] == "error"   # the worst severity seen for the rule


def test_locations_come_from_the_evidence():
    run = check(to_sarif([finding()], "my-env", prefix="envs/my env/"))
    r = run["results"][0]
    place = r["locations"][0]["physicalLocation"]
    assert place["artifactLocation"]["uri"] == "envs/my%20env/pkg/env.py"
    assert place["region"] == {"startLine": 12, "snippet": {"text": "exec(code)"}}
    assert r["relatedLocations"][0]["physicalLocation"]["region"]["startLine"] == 3
    assert r["locations"][0]["logicalLocations"][0]["name"] == "my-env"


def test_a_finding_without_a_line_has_only_a_logical_location():
    run = check(to_sarif([finding(evidence=["task.toml: [agent] timeout_sec = 900.0"]), finding(evidence=[])], "t"))
    for r in run["results"]:
        assert "physicalLocation" not in r["locations"][0]
    assert "timeout_sec" in run["results"][0]["message"]["text"]
    assert location("12 of 40 trials: failed") is None and location("a.py:0: x") is None


def test_fingerprints_survive_a_moved_line_and_differ_between_targets():
    def prints(line, target):
        return to_sarif([finding(evidence=["a.py:{}: exec(x)".format(line)])], target)["runs"][0]["results"][0][
            "partialFingerprints"]
    assert prints(3, "a") == prints(30, "a") != prints(3, "b")


def test_several_targets_share_one_run():
    log = sarif_log([("a", [finding()], "envs/a"), ("b", [finding(), finding("GA524", "MEDIUM")]), ("c", [])],
                    version="1.2.3", origin={"url": "https://x.y/a/b", "commit": "0" * 40})
    run = check(log)
    assert [r["properties"]["target"] for r in run["results"]] == ["a", "b", "b"]
    assert [r["ruleIndex"] for r in run["results"]] == [0, 0, 1]
    assert run["versionControlProvenance"] == [{"repositoryUri": "https://x.y/a/b", "revisionId": "0" * 40}]


def test_no_findings_is_a_valid_empty_log(tmp_path):
    path = tmp_path / "o.sarif"
    write_sarif(str(path), to_sarif([], "clean"))
    assert check(json.loads(path.read_text()))["results"] == []


ENV = """import verifiers as vf

def reward(completion, answer, **kwargs):
    exec(completion[-1]["content"])
    return 1.0

def load_environment():
    return vf.SingleTurnEnv(dataset=None, rubric=vf.Rubric(funcs=[reward]))
"""


@pytest.mark.parametrize("shape", ["one", "repo", "two-arguments", "harbor-pack"])
def test_the_flag_works_for_every_kind_of_target(tmp_path, monkeypatch, shape):
    monkeypatch.chdir(str(tmp_path))
    out = tmp_path / "o.sarif"
    for name in ("a", "b"):
        (tmp_path / "envs" / name).mkdir(parents=True)
        (tmp_path / "envs" / name / "env.py").write_text(ENV)
        (tmp_path / "envs" / name / "pyproject.toml").write_text(
            '[project]\nname = "{}"\ndependencies = ["verifiers"]\n'.format(name))
        task = tmp_path / "pack" / name
        (task / "tests").mkdir(parents=True)
        (task / "task.toml").write_text('[metadata]\nname = "x/{}"\n[verifier]\ntimeout_sec = 9.0\n'.format(name))
        (task / "instruction.md").write_text("Do it.\n")
        (task / "tests" / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n")
    target = {"one": ["envs/a"], "repo": ["envs"], "two-arguments": ["envs/a", "envs/b"], "harbor-pack": ["pack"]}[shape]
    with pytest.raises(SystemExit) as e:
        main(["audit"] + target + ["--sarif", str(out)])
    assert e.value.code == 1
    run = check(json.loads(out.read_text()))
    targets = {r["properties"]["target"] for r in run["results"]}
    assert len(targets) == (1 if shape == "one" else 2), targets
    if shape == "repo":
        assert run["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "a/env.py"


def test_sarif_agrees_with_the_audit(tmp_path):
    (tmp_path / "env.py").write_text(ENV)
    res = audit(str(tmp_path))
    run = check(to_sarif(res.findings, res.task.name))
    assert [r["ruleId"] for r in run["results"]] == [f.rule for f in res.findings]
