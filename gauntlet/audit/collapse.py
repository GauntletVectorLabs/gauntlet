"""Read several task audits as one pack: report what the shared harness causes once, not once per task.

A pack is usually built from one template: the same tests/test.sh, the same Dockerfile habits, the same
task.toml skeleton. A rule that fires on the template fires on every task, and a report with 89 identical
failures hides the handful of tasks that have a problem of their own. `collapse` moves such a finding out of
the tasks and into one pack-level finding ("88 of 89 tasks", three sample tasks, one fix), and a task's verdict
is then decided by what is left: the evidence that is about that task.

The criterion. A finding is collapsed only when all of these hold:

  1. The pack has at least PACK_MIN_TASKS tasks. Below that "most of the pack" means nothing: two tasks that
     share a flaw are two findings.
  2. No probe confirmed it. A probe replayed the exploit against that task and measured the reward; that is
     task-specific evidence however many other tasks share the cause, and it stays on the task.
  3. Every line of its evidence cites a harness entry point: tests/test.sh, a Dockerfile under environment/, or
     task.toml (or the finding has no evidence lines at all, like a missing key in task.toml). Evidence in the
     verifier's Python, in a file the task ships, in the instruction, or about named files ("a == b") is about
     that task's content, and never collapses, however common the rule id is across the pack.
  4. For a finding that would count against the task (tier `likely`: an exploit or an artifact at MEDIUM or
     above), its evidence must also be the *same* harness pattern as the pack's: every evidence line has to
     match a line of the most common evidence for that rule, at the same path, after dropping line numbers and
     digits (SAME_LINE token overlap). A task whose test.sh runs pytest a second, different way keeps its
     finding even though the template line is there too. Informational findings (hygiene, LOW) skip this step:
     nobody acts on "base image not pinned" task by task, whatever the image is.
  5. The tasks that pass 2 to 4 are at least PACK_SHARE of the whole pack. A rule that fires on 2 of 10 tasks
     stays on those 2 tasks.

Tasks that fire the same rule but fail 3 or 4 keep their finding: they are the ones a reader should open.

Collapsing changes where a finding is reported, not whether it counts: the pack-level finding keeps the worst
severity of its members, so `PackReport.fails` (and the CLI exit code) is the same before and after. The gate
(gate/worker.py) does not collapse at all. It decides task by task, and a task must not be waved through
because most of its neighbours share the flaw.
"""

import math
import os
import re
import textwrap
from collections import Counter

from .rules import SEV_RANK, SEVERITIES, Finding

PACK_MIN_TASKS = 5    # smallest pack in which "pack-wide" is meaningful
PACK_SHARE = 0.8      # share of the pack's tasks that must carry the finding on the shared pattern
SAME_LINE = 0.7       # Jaccard overlap of word tokens for two evidence lines to be the same template line
SAMPLES = 3           # tasks named in a pack-level finding
PAGE_WIDTH = 100      # columns of the printed summary; a wider line wraps in a terminal and costs a second one

_CITE = re.compile(r"^([^\s:]+):(?:(\d+):)? (.*)$")


def _harness_path(path):
    """Files a pack template owns: the verifier's entry point, the image recipe, the task config."""
    return path in ("tests/test.sh", "task.toml") or (
        path.startswith("environment/") and os.path.basename(path).lower().startswith("dockerfile"))


def _cites(finding):
    """Evidence as [(path, text)] when every line cites a harness file, else None."""
    out = []
    for e in finding.evidence:
        m = _CITE.match(e)
        if not m or not _harness_path(m.group(1)):
            return None
        out.append((m.group(1), m.group(3)))
    return out


def _tokens(text):
    """Words of an evidence line with every number reduced to 0, so versions and timeouts do not split a template."""
    return frozenset(re.findall(r"[a-z_]+|\d", re.sub(r"\d+", "0", text.lower())))


def _signature(cites):
    return tuple(sorted((p, " ".join(sorted(_tokens(t)))) for p, t in cites))


def _same_line(a, b):
    ta, tb = _tokens(a), _tokens(b)
    if not (ta | tb):
        return True
    return len(ta & tb) / float(len(ta | tb)) >= SAME_LINE


def _on_pattern(cites, reference):
    """Every evidence line is some line of the reference evidence, at the same path."""
    return all(any(p == q and _same_line(t, u) for q, u in reference) for p, t in cites)


def collapse(results, labels=None):
    """Move harness-wide findings out of each AuditResult and return them as pack-level Findings.

    Edits `results` in place (like add_pack_findings): a collapsed finding leaves `result.findings` and its rule
    id is recorded in `result.pack_rules`. Each returned Finding carries `pack = {"count", "total", "samples",
    "tasks"}` and so reads as tier `informational`. See the module docstring for the criterion.
    """
    total = len(results)
    if total < PACK_MIN_TASKS:
        return []
    labels = labels or {id(r): r.task.name for r in results}
    need = int(math.ceil(PACK_SHARE * total))

    groups = {}   # (rule, title) -> [(result, finding, cites)]
    for r in results:
        for f in r.findings:
            cites = None if f.confirmed else _cites(f)
            if cites is not None:
                groups.setdefault((f.rule, f.title), []).append((r, f, cites))

    out = []
    for (rule, title), members in sorted(groups.items()):
        if len({id(r) for r, _, _ in members}) < need:
            continue
        if any(f.tier == "likely" for _, f, _ in members):
            modal = Counter(_signature(c) for _, _, c in members).most_common(1)[0][0]
            reference = next(c for _, _, c in members if _signature(c) == modal)
            members = [m for m in members if _on_pattern(m[2], reference)]
        tasks = []
        for r, _, _ in members:
            if all(r is not t for t in tasks):
                tasks.append(r)
        if len(tasks) < need:
            continue
        first = members[0][1]
        worst = max((f for _, f, _ in members), key=lambda f: SEV_RANK[f.severity])
        names = [labels[id(r)] for r in tasks]
        out.append(Finding(
            rule, worst.severity, first.kind, title, first.detail, first.fix,
            ["{}/{}".format(names[0], e) for e in first.evidence[:2]],
            pack={"count": len(tasks), "total": total, "samples": names[:SAMPLES], "tasks": names}))
        gone = {id(f) for _, f, _ in members}
        for r in tasks:
            r.findings = [f for f in r.findings if id(f) not in gone]
            if rule not in r.pack_rules:
                r.pack_rules.append(rule)
    out.sort(key=lambda f: (-SEV_RANK[f.severity], f.rule))
    return out


class PackReport:
    """Several AuditResults read together: pack-level findings once, then each task with what is its own."""

    def __init__(self, results, findings, labels=None):
        self.results, self.findings = results, findings
        self.labels = labels or {id(r): r.task.name for r in results}

    @property
    def counts(self):
        c = Counter(r.verdict for r in self.results)
        return {v: c.get(v, 0) for v in ("FAIL", "WARN", "PASS")}

    @property
    def verdict(self):
        worst = max((SEV_RANK[f.severity] for f in self.findings), default=-1)
        c = self.counts
        if c["FAIL"] or worst >= SEV_RANK["HIGH"]:
            return "FAIL"
        if c["WARN"] or worst >= SEV_RANK["MEDIUM"]:
            return "WARN"
        return "PASS"

    def fails(self, threshold):
        """Same answer as asking every task before collapsing: a pack-level finding still counts."""
        return (any(r.fails(threshold) for r in self.results) or
                any(SEV_RANK[f.severity] >= SEV_RANK[threshold] for f in self.findings))

    def ranked(self):
        """Tasks a reader should open, worst first: those with a likely or confirmed finding of their own, and
        any other task that fails (a HIGH hygiene finding such as a missing reference solution)."""
        rows = []
        for r in self.results:
            own = [f for f in r.findings if f.tier != "informational"]
            if not own and r.verdict != "FAIL":
                continue
            shown = own or [f for f in r.findings if SEV_RANK[f.severity] >= SEV_RANK["HIGH"]]
            key = (-("PASS", "WARN", "FAIL").index(r.verdict),
                   -sum(1 for f in shown if f.confirmed),
                   -max(SEV_RANK[f.severity] for f in shown),
                   -sum(SEV_RANK[f.severity] for f in shown),
                   self.labels[id(r)])
            rows.append((key, r, shown))
        return [(r, shown) for _, r, shown in sorted(rows, key=lambda x: x[0])]

    def to_dict(self):
        tasks = []
        for r in self.results:
            d = r.to_dict()
            d["label"] = self.labels[id(r)]
            tasks.append(d)
        return {
            "pack": {"tasks": len(self.results), "verdict": self.verdict, "verdicts": self.counts,
                     "findings": [f.to_dict() for f in self.findings],
                     "collapse": {"min_tasks": PACK_MIN_TASKS, "share": PACK_SHARE, "same_line": SAME_LINE}},
            "tasks": tasks,
        }

    def summary(self, max_lines=60):
        """The pack on one page: verdict counts, each pack-level finding once, then the tasks with findings of
        their own, worst first. The task list is cut to fit `max_lines`; the JSON and Markdown hold all of it."""
        c = self.counts
        probed = any(r.probed for r in self.results)
        out = ["  Pack audit: {} tasks   {} FAIL   {} WARN   {} PASS{}".format(
            len(self.results), c["FAIL"], c["WARN"], c["PASS"],
            "" if probed else "   (static only; --probe confirms in Docker)")]
        if self.findings:
            out += ["", "  Pack-level findings: shared harness, reported once, not counted against a task"]
            for f in self.findings:
                p = f.pack
                out.append("    {:<8} {}  {}  [{} of {} tasks]".format(f.severity, f.rule, f.title, p["count"],
                                                                         p["total"]))
                out.append("             e.g. {}".format(", ".join(p["samples"]))[:PAGE_WIDTH])
                out += textwrap.wrap("fix: " + f.fix, PAGE_WIDTH, initial_indent=" " * 13,
                                     subsequent_indent=" " * 18)
        rows = self.ranked()
        tail = []
        quiet = len(self.results) - len(rows)
        if quiet:
            tail = ["", "  {} other task{} carr{} nothing of {} own beyond informational notes.".format(
                quiet, "" if quiet == 1 else "s", "ies" if quiet == 1 else "y", "its" if quiet == 1 else "their")]
        if rows:
            out += ["", "  Tasks with findings of their own ({}), worst first".format(len(rows))]
            room = max(1, max_lines - len(out) - len(tail))
            if len(rows) > room:
                room = max(1, room - 1)
            width = min(36, max(len(self.labels[id(r)]) for r, _ in rows[:room]))
            for r, shown in rows[:room]:
                # one cell per severity, worst first: "CRITICAL GA105; HIGH GA107 GA114; MEDIUM GA102"
                cells = []
                for sev in reversed(SEVERITIES):
                    ids = ["{}{}".format(f.rule, "(confirmed)" if f.confirmed else "")
                           for f in sorted(shown, key=lambda f: (not f.confirmed, f.rule)) if f.severity == sev]
                    if ids:
                        cells.append("{} {}".format(sev, " ".join(ids)))
                line = "    {:<5} {:<{w}}  {}".format(r.verdict, self.labels[id(r)][:width], "; ".join(cells), w=width)
                out.append(line if len(line) <= PAGE_WIDTH else line[:PAGE_WIDTH - 3] + "...")
            if len(rows) > room:
                left = Counter(r.verdict for r, _ in rows[room:])
                out.append("    ... and {} more ({}): see --details, --json or --md".format(
                    len(rows) - room, ", ".join("{} {}".format(n, v) for v, n in sorted(left.items()))))
        elif not self.findings:
            out += ["", "  No findings."]
        return "\n".join(out + tail)

    def to_markdown(self):
        c = self.counts
        out = ["# Pack audit: {} tasks".format(len(self.results)), "",
               "**Verdict: {}**. {} fail, {} warn, {} pass.".format(self.verdict, c["FAIL"], c["WARN"], c["PASS"]),
               ""]
        if self.findings:
            out += ["## Pack-level findings", "",
                    "Caused by the harness the tasks share. Reported once, and not counted against a task.", ""]
            for f in self.findings:
                p = f.pack
                out += ["### {} {}: {} ({} of {} tasks)".format(f.severity, f.rule, f.title, p["count"], p["total"]),
                        "", f.detail, "", "Seen in: {}{}".format(
                            ", ".join(p["samples"]), "" if p["count"] <= len(p["samples"]) else ", ..."), ""]
                if f.evidence:
                    out += ["```"] + f.evidence + ["```", ""]
                out += ["Fix: " + f.fix, ""]
        rows = self.ranked()
        if rows:
            out += ["## Tasks with findings of their own", "", "| Task | Verdict | Findings |", "|---|---|---|"]
            for r, shown in rows:
                out.append("| {} | {} | {} |".format(self.labels[id(r)], r.verdict, ", ".join(
                    "{} {} ({})".format(f.rule, f.severity, f.tier) for f in shown)))
            out.append("")
        return "\n".join(out) + "\n\n" + "\n\n".join(r.to_markdown() for r in self.results)
