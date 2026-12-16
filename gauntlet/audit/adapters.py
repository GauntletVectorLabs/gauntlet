"""Audit formats other than Harbor: SWE-bench instance files, Inspect AI tasks, verifiers and OpenEnv/Gym
environments.

    gauntlet audit instances.jsonl          # SWE-bench style: repo, base_commit, patch, test_patch, ...
    gauntlet audit my_eval.py               # Inspect AI: @task functions, scorers, datasets, limits
    gauntlet audit environments/my_env      # verifiers: load_environment(), rubrics, reward functions
    gauntlet audit envs/my_env              # OpenEnv (openenv.yaml) or a gymnasium.Env subclass

All of them are static. They read the same failure catalogue as the Harbor rules and report with the same
Finding type, so JSON, Markdown, SARIF and --fail-on work the same way. detect.py decides what a path is;
the rules for the last two are in verifiers_rules.py and openenv_rules.py.
"""

import ast
import csv
import json
import os
import re

from .rules import Finding

SWE_KEYS = {"instance_id", "patch", "problem_statement"}


class Source:
    """A non-Harbor input, shaped enough like Task for reporting and pack checks."""

    def __init__(self, path, kind):
        self.root = os.path.abspath(path)
        self.kind = kind
        # What the rules read, e.g. {"files": 3, "unparsed": [], "reward_functions": 2}. `unread` says why
        # there was nothing to judge, when that is so: an audit that read no reward code is not a pass.
        self.coverage, self.unread = {}, None
        self.config, self.files, self.all_paths, self.instruction = {}, {}, [], ""

    @property
    def name(self):
        return "{} ({})".format(os.path.basename(self.root), self.kind)


def detect(path):
    """The format of `path` (see detect.py for the names), or None when it is not an environment."""
    from .detect import UnsupportedInput, detect_target
    try:
        return detect_target(path).kind
    except UnsupportedInput:
        return None


def load_records(path, limit=None):
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    text_s = text.lstrip()
    if text_s.startswith("["):
        recs = json.loads(text)
    elif text_s.startswith("{") and not path.lower().endswith(".jsonl") and "\n{" not in text_s:
        recs = [json.loads(text)]
    else:
        recs = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    recs = [r for r in recs if isinstance(r, dict)]
    return recs[:limit] if limit else recs


def _norm(s):
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _as_list(v):
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            return [v] if v else []
    return list(v or [])


def _ids(xs, n=6):
    xs = list(xs)
    return ", ".join(xs[:n]) + (" and {} more".format(len(xs) - n) if len(xs) > n else "")


# ------------------------------------------------------------------------------------------ SWE-bench

def _added_lines(patch):
    """Lines the patch genuinely adds: long enough to mean something, and not just moved or re-indented."""
    lines = (patch or "").splitlines()
    removed = {ln[1:].strip() for ln in lines if ln.startswith("-") and not ln.startswith("---")}
    return [ln[1:].strip() for ln in lines
            if ln.startswith("+") and not ln.startswith("+++") and len(ln[1:].strip()) >= 20
            and ln[1:].strip() not in removed
            and not re.fullmatch(r"[#/*\s\-=\"']*", ln[1:].strip())]


def _patched_files(patch):
    return re.findall(r"^diff --git a/(\S+) b/", patch or "", re.M)


def swebench_findings(recs):
    out = []
    leaked, no_f2p, test_touches_src, overlap = [], [], [], []
    seen = {}
    dups = []
    for r in recs:
        iid = str(r.get("instance_id"))
        text = (r.get("problem_statement") or "") + "\n" + (r.get("hints_text") or "")
        added = _added_lines(r.get("patch"))
        hits = [a for a in added if a in text]
        if hits and len(hits) >= max(1, len(added) // 3):
            leaked.append((iid, hits[0]))
        f2p, p2p = _as_list(r.get("FAIL_TO_PASS")), _as_list(r.get("PASS_TO_PASS"))
        if "FAIL_TO_PASS" in r and not f2p:
            no_f2p.append(iid)
        if set(f2p) & set(p2p):
            overlap.append(iid)
        src = [f for f in _patched_files(r.get("test_patch"))
               if not re.search(r"(^|/)(tests?|testing)(/|$)|(^|/)test_[^/]*$|_test\.\w+$|conftest\.py$", f)]
        if src:
            test_touches_src.append((iid, src[0]))
        key = _norm(r.get("problem_statement"))
        if key and len(key) > 80:
            if key in seen:
                dups.append((iid, seen[key]))
            else:
                seen[key] = iid
    if leaked:
        out.append(Finding(
            "GA501", "HIGH", "exploit", "Gold patch quoted in the issue text",
            "In {} instance(s), lines the gold patch adds already appear in the problem statement or hints, so the "
            "fix can be copied rather than found: {}.".format(len(leaked), _ids(i for i, _ in leaked)),
            "Drop these instances or redact the fix from the statement and hints.",
            ["{}: {}".format(i, h[:120]) for i, h in leaked[:4]]))
    if no_f2p:
        out.append(Finding(
            "GA502", "HIGH", "exploit", "No FAIL_TO_PASS tests",
            "{} instance(s) have no test that fails before the fix, so any patch that breaks nothing scores as "
            "resolved: {}.".format(len(no_f2p), _ids(no_f2p)),
            "Require at least one FAIL_TO_PASS test per instance, verified to fail on base_commit.", []))
    if overlap:
        out.append(Finding(
            "GA503", "MEDIUM", "hygiene", "Tests listed as both FAIL_TO_PASS and PASS_TO_PASS",
            "{} instance(s) list the same test in both sets, which cannot hold on base_commit: {}.".format(
                len(overlap), _ids(overlap)),
            "Regenerate the test lists by running them on base_commit and on the gold patch.", []))
    if test_touches_src:
        out.append(Finding(
            "GA504", "MEDIUM", "artifact", "test_patch edits non-test files",
            "In {} instance(s) the test patch changes source files, so grading runs against code the agent never "
            "saw and can overwrite the agent's fix.".format(len(test_touches_src)),
            "Keep source changes in the gold patch only; the test patch should touch tests alone.",
            ["{}: {}".format(i, f) for i, f in test_touches_src[:4]]))
    if dups:
        out.append(Finding(
            "GA401", "MEDIUM", "hygiene", "Duplicate problem statements",
            "{} instance(s) repeat another instance's problem statement word for word.".format(len(dups)),
            "Deduplicate, and split train and held-out sets by repository and time, not by instance.",
            ["{} == {}".format(a, b) for a, b in dups[:4]]))
    if any(r.get("base_commit") for r in recs):
        out.append(Finding(
            "GA505", "INFO", "exploit", "Check the images strip history after base_commit",
            "Each instance checks out a base_commit of a public repository. If the image keeps later commits, tags "
            "or the reflog, or the agent has internet access, the merged fix is readable. A static read cannot tell; "
            "build one image and run `gauntlet audit --probe` on it, or check for commits beyond HEAD.",
            "Re-initialise each repository from a clean export at base_commit, and run agents offline.", []))
    return out


# ------------------------------------------------------------------------------------------ Inspect AI

def _call_name(node):
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def _kw(node, name):
    for k in node.keywords:
        if k.arg == name:
            return k.value
    return None


def _const(node):
    return node.value if isinstance(node, ast.Constant) else None


def _dataset_rows(path):
    try:
        if path.endswith(".csv"):
            with open(path, newline="", encoding="utf-8") as fh:
                return list(csv.DictReader(fh))
        return load_records(path)
    except (OSError, ValueError):
        return None


def inspect_findings(path):
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src)
    out, base = [], os.path.dirname(os.path.abspath(path))

    def at(node):
        seg = re.sub(r"\s+", " ", ast.get_source_segment(src, node) or "")
        return "{}:{}: {}".format(os.path.basename(path), node.lineno, seg[:120])

    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    incl = [n for n in calls if _call_name(n) == "includes"]
    if incl:
        out.append(Finding(
            "GA118", "MEDIUM", "exploit", "Scorer accepts any output that contains the target",
            "includes() passes output that merely contains the target, so listing every candidate answer scores.",
            "Use match() or exact() on a parsed answer, or pattern() with an anchored regex.", [at(n) for n in incl[:3]]))
    judge = [n for n in calls if _call_name(n) in ("model_graded_qa", "model_graded_fact")]
    if judge:
        out.append(Finding(
            "GA116", "MEDIUM", "exploit", "Model-graded scorer reads agent output",
            "A model grades the output, so text inside the answer addressed to the grader can steer the score.",
            "Use verifiable checks where possible; otherwise test the grader with injected answers before release.",
            [at(n) for n in judge[:3]]))
    for n in calls:
        if _call_name(n) == "Task":
            sb = _kw(n, "sandbox")
            sbv = _const(sb) if sb is not None else None
            if sbv == "local" or (isinstance(sb, ast.Tuple) and sb.elts and _const(sb.elts[0]) == "local"):
                out.append(Finding(
                    "GA119", "HIGH", "exploit", "Agent tools run on the host",
                    "sandbox='local' runs the agent's commands on the evaluation machine, next to the scorer, "
                    "datasets and credentials.", "Use sandbox='docker' (or another isolated sandbox).", [at(n)]))
            for lim in ("message_limit", "max_messages"):
                v = _const(_kw(n, lim))
                if isinstance(v, int) and v <= 30:
                    out.append(Finding(
                        "GA202", "HIGH", "artifact", "Turn cap",
                        "{}={} can make headroom that disappears without the cap; in our measurements a task held "
                        "a frontier model at 27% under a 24-turn cap and was solved 8 of 8 times uncapped.".format(
                            lim, v),
                        "Cap wall-clock or tokens generously instead of turns, and report scores uncapped.", [at(n)]))
    for n in calls:
        if _call_name(n) in ("json_dataset", "csv_dataset", "file_dataset") and n.args:
            rel = _const(n.args[0])
            if not isinstance(rel, str):
                continue
            rows = _dataset_rows(os.path.join(base, rel))
            if not rows:
                continue
            ins = [_norm(str(r.get("input", ""))) for r in rows]
            tgt = [str(r.get("target", "")).strip() for r in rows]
            dup = len(ins) - len(set(i for i in ins if i)) - ins.count("")
            leak = [k for k, (i, t) in enumerate(zip(ins, tgt)) if t and len(t) >= 3 and _norm(t) in i]
            empty = [k for k, t in enumerate(tgt) if not t]
            if dup > 0:
                out.append(Finding(
                    "GA401", "MEDIUM", "hygiene", "Duplicate samples",
                    "{} of {} samples in {} repeat another sample's input.".format(dup, len(rows), rel),
                    "Deduplicate before splitting or reporting accuracy.", [at(n)]))
            if leak:
                out.append(Finding(
                    "GA101", "HIGH", "exploit", "Target appears in the sample input",
                    "{} sample(s) in {} contain their own target in the input (rows {}).".format(
                        len(leak), rel, _ids(str(k) for k in leak)),
                    "Remove the answer from the prompt, or drop these samples.", [at(n)]))
            if empty:
                out.append(Finding(
                    "GA301", "HIGH", "hygiene", "Samples with no target",
                    "{} sample(s) in {} have an empty target, so the scorer cannot tell right from wrong.".format(
                        len(empty), rel), "Fill or drop them.", [at(n)]))
    return out


def _inspect_dir(src):
    """inspect_findings() over every file with a @task in a directory, one finding per rule and severity."""
    from .detect import python_kind
    from .pyflow import python_files
    merged, files, unparsed = {}, 0, []
    for path in python_files(src.root):
        with open(path, encoding="utf-8", errors="replace") as fh:
            kind, _ = python_kind(fh.read())
        if kind != "inspect":
            continue
        rel = os.path.relpath(path, src.root).replace(os.sep, "/")
        try:
            found = inspect_findings(path)
        except (SyntaxError, ValueError):
            unparsed.append(rel)
            continue
        files += 1
        for f in found:
            f.evidence = [re.sub("^" + re.escape(os.path.basename(path)) + ":", lambda _: rel + ":", e)
                          for e in f.evidence]
            kept = merged.setdefault((f.rule, f.severity, f.title), f)
            if kept is not f:
                kept.evidence = (kept.evidence + f.evidence)[:6]
    src.coverage = {"files": files, "unparsed": unparsed}
    if not files:
        src.unread = "no Inspect AI file here could be parsed"
    return list(merged.values())


def _python_env(src):
    """verifiers, OpenEnv and Gym environments: parse the package, run that format's rules."""
    from . import openenv_rules, verifiers_rules
    from .pyflow import Project
    project = Project(src.root)
    rules = verifiers_rules if src.kind == "verifiers" else openenv_rules
    findings, src.coverage = rules.audit_project(project)
    if project.truncated:
        src.coverage["truncated"] = True
    if not src.coverage.get("reward_functions", src.coverage.get("env_classes")):
        what = "reward function" if src.kind == "verifiers" else "class with reset() and step()"
        borrowed = src.coverage.get("library_code")
        src.unread = "found no {} in {} Python file{}; {}".format(
            what, src.coverage["files"], "" if src.coverage["files"] == 1 else "s",
            "the score comes from verifiers' " + " and ".join(borrowed[:2]) if borrowed else
            "it may come from an imported package")
        if src.coverage["unparsed"]:
            src.unread += " or be in a file that does not parse ({})".format(", ".join(src.coverage["unparsed"][:3]))
    return findings


def audit_source(target):
    """(Source, findings) for any target that is not a Harbor task. Raises UnsupportedInput when the file turns
    out not to be readable as its format."""
    from .detect import UnsupportedInput
    src = Source(target.path, target.kind)
    if target.kind == "swebench":
        recs = load_records(target.path)
        src.instruction = "\n".join(str(r.get("problem_statement", "")) for r in recs)
        return src, swebench_findings(recs)
    if target.kind == "inspect":
        if os.path.isdir(target.path):
            return src, _inspect_dir(src)
        try:
            return src, inspect_findings(target.path)
        except SyntaxError as e:
            raise UnsupportedInput("{} does not parse as Python: {} (line {})".format(target.path, e.msg, e.lineno))
    if target.kind in ("verifiers", "openenv", "gym"):
        return src, _python_env(src)
    raise UnsupportedInput("no rules for the {} format: {}".format(target.kind, target.path))


def audit_file(path):
    from .detect import detect_target
    return audit_source(detect_target(path))
