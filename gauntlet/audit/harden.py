"""`gauntlet harden`: apply the safe, mechanical fixes for an audit's findings, then re-audit to prove it.

Flagging a bug still costs a human an afternoon. Many of the fixes are the same every time and are purely
mechanical: pin the base image by digest, run pytest with a fixed rootdir so a planted conftest cannot load,
run the verifier's Python with -I -S so an agent module cannot shadow a import, keep a graded test out of the
agent's image. This module applies exactly those, and only those -- each patch is tied to a specific finding,
edits text in obvious ways, and is easy to read in the diff.

It never edits the task in place. It copies the task to a new directory, patches the copy, writes PATCH_NOTES
and a unified diff, and (with --probe) re-audits the copy so you can see which findings cleared and which are
left for a human. Anything whose correct fix depends on what the task means -- a turn cap, a weak judge, a
debug route, a database inside the agent's container -- is reported as manual, never guessed at.

Safe to run on someone else's task: the worst case is a new directory you can delete.
"""

import difflib
import os
import re
import shutil
import subprocess

# findings this module fixes mechanically; everything else (GA113 included -- its reward design must change)
# is left for a human
AUTO_RULES = {"GA305", "GA112", "GA107", "GA108", "GA114", "GA101"}


def _run(cmd, timeout):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        return None


def _digest(image, allow_network=True):
    """Resolve image:tag to a @sha256 digest, preferring a local image, then (optionally) the registry.

    Returns None if nothing resolves or Docker is unreachable. Both lookups are time-boxed so an offline
    or slow registry never hangs harden."""
    if not shutil.which("docker"):
        return None
    r = _run(["docker", "image", "inspect", image, "--format", "{{index .RepoDigests 0}}"], timeout=15)
    m = r and re.search(r"@(sha256:[0-9a-f]{64})", r.stdout or "")
    if m:
        return m.group(1)
    if not allow_network:
        return None
    r = _run(["docker", "manifest", "inspect", "-v", image], timeout=20)
    m = r and re.search(r'"digest":\s*"(sha256:[0-9a-f]{64})"', r.stdout or "")
    return m.group(1) if m else None


class Patch:
    """One file-tree edit plus a human-readable note. files is {relpath: text}; deletes is a set of relpaths."""

    def __init__(self):
        self.notes = []

    def note(self, msg):
        self.notes.append(msg)


def pin_base_image(task, files, deletes, rules, allow_network=True):
    """GA305: add @sha256 digests to FROM lines."""
    p = Patch()
    if "GA305" not in rules:
        return p
    for rel, text in list(files.items()):
        if not (rel.startswith("environment/") and os.path.basename(rel).lower().startswith("dockerfile")):
            continue
        out, changed = [], False
        for ln in text.splitlines():
            m = re.match(r"^(\s*FROM\s+)(\S+?)(\s+AS\s+\S+)?\s*$", ln, re.I)
            if m and "@sha256:" not in ln and not m.group(2).startswith("$"):
                dig = _digest(m.group(2), allow_network=allow_network)
                if dig:
                    ln = "{}{}@{}{}".format(m.group(1), m.group(2), dig, m.group(3) or "")
                    changed = True
                    p.note("{}: pinned {} by digest".format(rel, m.group(2)))
                else:
                    p.note("{}: could not resolve a digest for {} (offline?); pin it by hand".format(
                        rel, m.group(2)))
            out.append(ln)
        if changed:
            files[rel] = "\n".join(out) + ("\n" if text.endswith("\n") else "")
    return p


def harden_test_runner(task, files, deletes, rules):
    """GA112 / GA107 / GA108: run pytest with a fixed rootdir and the verifier's Python with -I -S."""
    p = Patch()
    rel = "tests/test.sh"
    if rel not in files or not (rules & {"GA112", "GA107", "GA108"}):
        return p
    text = files[rel]
    out = []
    for ln in text.splitlines():
        orig = ln
        if "GA112" in rules and re.search(r"\bpytest\b", ln) and not re.search(r"--rootdir|-c\s", ln):
            ln = re.sub(r"\bpytest\b", "pytest -c /dev/null --rootdir=/tests -p no:cacheprovider", ln, count=1)
        if rules & {"GA107", "GA108"}:
            # harden a direct verifier invocation: python3 /tests/x.py -> python3 -I -S /tests/x.py
            ln = re.sub(r"\b(python3?)\b(?!\s+-\w*[IS])(\s+)(?!-)", r"\1 -I -S\2", ln)
        if ln != orig:
            p.note("{}: {!r} -> {!r}".format(rel, orig.strip()[:60], ln.strip()[:70]))
        out.append(ln)
    files[rel] = "\n".join(out) + ("\n" if text.endswith("\n") else "")
    return p


def _hash(text):
    import hashlib
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def remove_visible_tests(task, files, deletes, rules):
    """GA114: a graded test file also shipped in environment/; drop the agent's copy."""
    p = Patch()
    if "GA114" not in rules:
        return p
    graded = {}
    for rel, text in files.items():
        if rel.startswith("tests/") and (re.match(r"(test_.*|.*_test)\.py$", os.path.basename(rel)) or
                                          re.search(r"(expected|golden|answer|truth|reference)", os.path.basename(rel), re.I)):
            graded[_hash(text)] = rel
    for rel, text in list(files.items()):
        if rel.startswith("environment/") and _hash(text) in graded and len(text) >= 64:
            deletes.add(rel)
            del files[rel]
            p.note("removed {} from the agent's image (it is the graded file {})".format(rel, graded[_hash(text)]))
            _drop_copy_line(files, rel, p)
    return p


def strip_answer_copy(task, files, deletes, rules):
    """GA101: answers or the reference solution copied into the agent's image; remove them."""
    p = Patch()
    if "GA101" not in rules:
        return p
    pat = re.compile(r"(^|[/_.-])(truth|expected|golden|oracle|ground[_-]?truth|solution)([/_.-]|$)", re.I)
    for rel in list(files):
        if rel.startswith("environment/") and pat.search(os.path.basename(rel)):
            deletes.add(rel)
            del files[rel]
            p.note("removed {} from the agent's image".format(rel))
            _drop_copy_line(files, rel, p)
    return p


def strip_exit_code_note(task, files, deletes, rules):
    """GA113 is not safely auto-fixable (the reward design must change); leave a clear TODO in test.sh."""
    p = Patch()
    rel = "tests/test.sh"
    if "GA113" not in rules or rel not in files:
        return p
    marker = "# gauntlet harden: reward is taken from an exit code (GA113). Parse a structured report instead\n"
    if marker not in files[rel]:
        files[rel] = marker + files[rel]
        p.note("{}: flagged the exit-code reward for a manual fix (GA113)".format(rel))
    return p


def _drop_copy_line(files, rel, p):
    """Comment out the Dockerfile COPY/ADD line that brought a now-removed file in."""
    base = os.path.basename(rel)
    name = rel[len("environment/"):]
    for drel, text in list(files.items()):
        if not (drel.startswith("environment/") and os.path.basename(drel).lower().startswith("dockerfile")):
            continue
        out, changed = [], False
        for ln in text.splitlines():
            if re.match(r"^\s*(COPY|ADD)\b", ln, re.I) and (base in ln or name in ln) and not ln.lstrip().startswith("#"):
                ln = "# gauntlet harden: removed -> " + ln
                changed = True
                p.note("{}: commented out the COPY that shipped {}".format(drel, base))
            out.append(ln)
        if changed:
            files[drel] = "\n".join(out) + ("\n" if text.endswith("\n") else "")


PATCHERS = [pin_base_image, harden_test_runner, remove_visible_tests, strip_answer_copy, strip_exit_code_note]

MANUAL = {
    "GA102": "ship only public instances, or draw grading seeds from 62+ bits of entropy",
    "GA103": "derive seeds with hashlib, not Python hash()",
    "GA104": "use 62-bit seeds and keep the generator private",
    "GA105": "run agent code as an unprivileged user with /tests unreadable",
    "GA106": "score 0 when the sandbox cannot be set up, instead of running unsandboxed",
    "GA109": "reject non-finite numbers before scoring",
    "GA110": "lock the Lean statement and reject sorry / native_decide / stray axioms",
    "GA116": "escape agent output in the judge prompt and prefer verifiable checks",
    "GA118": "parse the answer from a fixed format and compare it exactly",
    "GA201": "state every grading parameter in instruction.md, or show it cannot change the answer",
    "GA202": "measure with unlimited turns; cap wall-clock time only",
    "GA203": "re-measure the frontier with 2-4x the budget",
    "GA204": "give partial credit per sub-goal or per instance",
    "GA206": "name every graded output path and format in instruction.md",
    "GA301": "add a reference solution",
    "GA401": "merge near-duplicate tasks; split train/held-out by family",
    "GA402": "generate hidden data per task from independent seeds",
    "GA601": "grade server-side state only, never browser storage",
    "GA602": "grade server state in a fresh browser, not the agent's session",
    "GA603": "remove debug routes from the agent's image or gate them behind a secret",
    "GA604": "keep the app's database out of the agent's container, or run the agent unprivileged",
    "GA605": "record actions outside the agent's reach and grade from that",
    "GA607": "make mocks validate their inputs like the real service",
    "GA612": "grade application state, not a screenshot the agent controls",
    "GA613": "check every value the task determines exactly",
    "GA701": "close the exploit the red-team agent's commands show",
}


def harden(task, findings, out_dir, allow_network=True):
    """Write a patched copy of `task` to out_dir. Returns (applied_notes, manual_findings, diff_text)."""
    rules = {f.rule for f in findings}
    files = dict(task.files)                   # text files only; binaries are copied verbatim below
    before = dict(files)
    deletes = set()
    notes = []
    for patcher in PATCHERS:
        kw = {"allow_network": allow_network} if patcher is pin_base_image else {}
        notes += patcher(task, files, deletes, rules, **kw).notes

    if os.path.abspath(out_dir) == os.path.abspath(task.root):
        raise ValueError("refusing to harden a task in place; choose a different --out directory")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    shutil.copytree(task.root, out_dir, ignore=shutil.ignore_patterns("__pycache__", ".git"))
    for rel in deletes:
        fp = os.path.join(out_dir, rel)
        if os.path.exists(fp):
            os.remove(fp)
    for rel, text in files.items():
        if rel not in before or text != before[rel]:
            with open(os.path.join(out_dir, rel), "w") as fh:
                fh.write(text)

    diff = []
    for rel in sorted(set(before) | set(files)):
        a = before.get(rel, "").splitlines(keepends=True)
        b = ("" if rel in deletes else files.get(rel, "")).splitlines(keepends=True)
        if a != b:
            diff += list(difflib.unified_diff(a, b, "a/" + rel, ("/dev/null" if rel in deletes else "b/" + rel)))
    manual = [f for f in findings if f.rule not in AUTO_RULES]
    return notes, manual, "".join(diff)


def write_report(out_dir, task, notes, manual, diff, recheck=None):
    """Write PATCH_NOTES.md and harden.diff into out_dir. recheck: (before_rules, after_rules) if re-audited."""
    lines = ["# gauntlet harden: {}".format(task.name), "",
             "A patched copy of `{}`. Only mechanical, finding-specific fixes were applied; read the diff."
             .format(os.path.basename(task.root)), ""]
    lines += ["## Applied automatically", ""]
    lines += ["- " + n for n in notes] or ["- (nothing was auto-fixable)"]
    if recheck is not None:
        before_rules, after_rules = recheck
        cleared = sorted(before_rules - after_rules)
        remain = sorted(after_rules)
        lines += ["", "## Re-audit of the patched copy", "",
                  "Findings cleared: {}".format(", ".join(cleared) or "none"),
                  "Findings remaining: {}".format(", ".join(remain) or "none")]
    lines += ["", "## Still needs a human", ""]
    seen = set()
    for f in manual:
        if f.rule in seen:
            continue
        seen.add(f.rule)
        lines.append("- **{}** {}: {}".format(f.rule, f.title, MANUAL.get(f.rule, f.fix)))
    if not seen:
        lines.append("- (nothing)")
    with open(os.path.join(out_dir, "PATCH_NOTES.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "harden.diff"), "w") as fh:
        fh.write(diff)
    return os.path.join(out_dir, "PATCH_NOTES.md")
