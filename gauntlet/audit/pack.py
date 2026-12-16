"""Pack-level checks: problems that only show up when you look at many tasks together.

A pack is every task passed to one `gauntlet audit` call. Two checks:

  GA401  near-duplicate tasks: instructions that are almost the same text, so a "held-out" split
         or a task count overstates how much distinct signal the pack carries
  GA402  cross-task leakage: a file one task keeps hidden (tests/ or solution/) ships, byte for
         byte, in another task's agent-visible environment/, so training on one task can teach the
         answers of another

Both are cheap: shingle sets over instruction text, and SHA-256 over files.
"""

import hashlib
import os
import re

from .rules import Finding

MIN_WORDS = 25        # shorter instructions are templates by design; skip them
DUP_JACCARD = 0.85
MIN_LEAK_BYTES = 64   # tiny files (empty __init__.py, "0\n") collide by accident
CODE_BOILERPLATE = {"test.sh", "solve.sh", "__init__.py", "requirements.txt", ".gitignore"}


def _shingles(text, k=5):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(words[i:i + k]) for i in range(max(0, len(words) - k + 1))}, len(words)


def _hashes(task, prefixes, skip_tools=False):
    out = {}
    for rel in task.all_paths:
        if not rel.startswith(prefixes) or os.path.basename(rel) in CODE_BOILERPLATE:
            continue
        full = os.path.join(task.root, rel)
        try:
            if os.path.getsize(full) < MIN_LEAK_BYTES:
                continue
            with open(full, "rb") as fh:
                data = fh.read()
        except OSError:
            continue
        # A compiled runner or helper binary in tests/ is tooling, not grading data.
        if skip_tools and (data[:4] == b"\x7fELF" or (os.access(full, os.X_OK) and "." not in os.path.basename(rel))):
            continue
        out.setdefault(hashlib.sha256(data).hexdigest(), []).append(rel)
    return out


def _labels(tasks):
    roots = [t.root for t in tasks]
    base = os.path.commonpath(roots) if len(roots) > 1 else os.path.dirname(roots[0])
    return {t.root: os.path.relpath(t.root, base) for t in tasks}


def pack_findings(tasks):
    """Return {task.root: [Finding, ...]} for every task involved in a pack-level problem."""
    found = {t.root: [] for t in tasks}
    if len(tasks) < 2:
        return found
    label = _labels(tasks)

    sh = [_shingles(t.instruction) for t in tasks]
    for i in range(len(tasks)):
        for j in range(i + 1, len(tasks)):
            (a, na), (b, nb) = sh[i], sh[j]
            if na < MIN_WORDS or nb < MIN_WORDS or not a or not b:
                continue
            jac = len(a & b) / len(a | b)
            if jac >= DUP_JACCARD:
                for x, y in ((i, j), (j, i)):
                    found[tasks[x].root].append(Finding(
                        "GA401", "MEDIUM", "hygiene", "Near-duplicate task in the same pack",
                        "This instruction overlaps {:.0%} with {}. Near-copies inflate the task count, and if one "
                        "lands in training and the other in a held-out split, the split leaks.".format(
                            jac, label[tasks[y].root]),
                        "Merge or rewrite near-duplicates, and split train and held-out by task family, not by "
                        "task.", ["instruction.md ~ {}/instruction.md (Jaccard {:.2f})".format(
                            label[tasks[y].root], jac)]))

    visible = [_hashes(t, ("environment/",)) for t in tasks]
    # Hidden = kept from the agent in its own task. A solution file that equals the task's own starter
    # code is not secret, so drop it.
    hidden = []
    for t, vis in zip(tasks, visible):
        h = _hashes(t, ("tests/", "solution/"), skip_tools=True)
        hidden.append({k: v for k, v in h.items() if k not in vis})
    for i, t in enumerate(tasks):
        for j, u in enumerate(tasks):
            if i == j:
                continue
            shared = [(h, hidden[i][h], visible[j][h]) for h in hidden[i] if h in visible[j]]
            if not shared:
                continue
            ev = ["{}/{} == {}/{}".format(label[t.root], hp[0], label[u.root], vp[0])
                  for _, hp, vp in shared[:3]]
            msg = ("Files this task keeps from its agent (reference solution or grading data) ship byte for byte "
                   "in {}'s agent image. A model trained on that task has seen this task's answers.".format(
                       label[u.root]))
            fix = "Generate hidden data per task from independent seeds, and never reuse a hidden file as an input."
            found[t.root].append(Finding("GA402", "HIGH", "exploit", "Hidden data visible in another task",
                                         msg, fix, ev))
    return found
