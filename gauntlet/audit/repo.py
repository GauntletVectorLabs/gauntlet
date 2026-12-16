"""Audit a directory that holds several environments, and say in one table which ones need a look.

A Harbor pack has its own runner (batch.py) with stored results, resuming and Docker probes. This module is
for everything else: a collection of verifiers environments, the envs/ folder of an OpenEnv checkout, or a
repository that mixes formats. Each environment is audited on its own, statically, and keeps its own verdict.
An environment that cannot be read is reported as ERROR and never stops the others.

Harbor tasks found next to other formats are read together as a pack (audit.pack_report), so a flaw in the
test.sh they share is listed once here as well.
"""

import os
import textwrap

from . import audit, pack_report
from .detect import members
from .rules import SEV_RANK, SEVERITIES

SHOW_ALL = 25     # up to this many environments, the table lists every one; above it, only those with findings
ORDER = ("FAIL", "WARN", "ERROR", "INCONCLUSIVE", "PASS")


class Entry:
    """One environment of the repository: its path below the root and its AuditResult, or why there is none."""

    def __init__(self, target, label, result=None, error=None):
        self.target, self.label, self.result, self.error = target, label, result, error

    @property
    def verdict(self):
        return self.result.verdict if self.result is not None else "ERROR"

    def to_dict(self, origin=None):
        """`origin`: the files were in a temporary checkout, so give the path inside the repository."""
        if self.result is None:
            out = {"task": self.label, "path": self.target.path, "format": self.target.kind, "verdict": "ERROR",
                   "error": self.error, "findings": []}
        else:
            out = dict(self.result.to_dict(), environment=self.label, format=self.target.kind)
        return dict(out, path="/".join(p for p in (origin.get("directory"), self.label) if p)) if origin else out


class RepoReport:
    def __init__(self, root, entries, shared=None, origin=None):
        self.root, self.entries, self.shared, self.origin = root, entries, shared or [], origin

    @property
    def results(self):
        return [e.result for e in self.entries if e.result is not None]

    def count(self, verdict):
        return sum(1 for e in self.entries if e.verdict == verdict)

    def fails(self, threshold):
        return any(r.fails(threshold) for r in self.results) or any(
            SEV_RANK[f.severity] >= SEV_RANK[threshold] for f in self.shared)

    def exit_code(self, threshold):
        """1 for a finding at the threshold; else 2 when an environment could not be audited, or none could be
        judged; else 0."""
        if self.fails(threshold):
            return 1
        judged = [e for e in self.entries if e.verdict not in ("ERROR", "INCONCLUSIVE")]
        return 2 if self.count("ERROR") or not judged else 0

    def by_rule(self):
        """{rule: {"severity", "title", "environments"}}, worst severity first."""
        out = {}
        for e in self.entries:
            for f in e.result.findings if e.result is not None else []:
                row = out.setdefault(f.rule, {"severity": f.severity, "title": f.title, "environments": []})
                if e.label not in row["environments"]:
                    row["environments"].append(e.label)
        return dict(sorted(out.items(), key=lambda kv: (-SEV_RANK[kv[1]["severity"]], -len(kv[1]["environments"]),
                                                        kv[0])))

    def ranked(self):
        def key(e):
            n = [-e.result.count(s) for s in reversed(SEVERITIES)] if e.result is not None else [0] * len(SEVERITIES)
            return [ORDER.index(e.verdict)] + n + [e.label]
        return sorted(self.entries, key=key)

    def to_dict(self):
        formats = {}
        for e in self.entries:
            formats[e.target.kind] = formats.get(e.target.kind, 0) + 1
        return {"repo": {"name": os.path.basename(self.root),
                         "path": (self.origin.get("directory") or ".") if self.origin else self.root,
                         "origin": self.origin,
                         "environments": len(self.entries), "formats": formats,
                         "verdicts": {v: self.count(v) for v in ORDER},
                         "rules": self.by_rule(), "shared_findings": [f.to_dict() for f in self.shared]},
                "tasks": [e.to_dict(self.origin) for e in self.entries]}

    def _rows(self):
        """(rows to print, how many were left out)."""
        ranked = self.ranked()
        if len(ranked) <= SHOW_ALL:
            return ranked, 0
        shown = [e for e in ranked if e.verdict in ("FAIL", "WARN", "ERROR", "INCONCLUSIVE")]
        return shown, len(ranked) - len(shown)

    def _note(self, entry):
        if entry.result is None:
            return entry.error
        if entry.result.findings:
            top, more = entry.result.findings[0], len(entry.result.findings) - 1
            return "{} {}{}".format(top.rule, top.title, " (+{} more)".format(more) if more else "")
        return entry.result.unread or ""

    def verdict_line(self):
        return ", ".join("{} {}".format(self.count(v), v) for v in ORDER if self.count(v))

    def summary(self):
        kinds = self.to_dict()["repo"]["formats"]
        rows, hidden = self._rows()
        wide = min(44, max([11] + [len(e.label) for e in rows]))
        out = ["  {}: {} environments ({})".format(
            os.path.basename(self.root), len(self.entries),
            ", ".join("{} {}".format(n, k) for k, n in sorted(kinds.items()))), "",
            "  {:<13} {:<10}{:>5}{:>5}{:>5}  {:<{w}}  {}".format("verdict", "format", "high", "med", "low",
                                                                   "environment", "first finding", w=wide)]
        for e in rows:
            n = e.result.count if e.result is not None else (lambda _: 0)
            out.append("  {:<13} {:<10}{:>5}{:>5}{:>5}  {:<{w}}  {}".format(
                e.verdict, e.target.kind, n("CRITICAL") + n("HIGH"), n("MEDIUM"), n("LOW"), e.label,
                textwrap.shorten(self._note(e) or "", 78, placeholder=" ..."), w=wide).rstrip())
        if hidden:
            low = sum(1 for e in self.entries if e.verdict == "PASS" and e.result.findings)
            out.append("\n  {} more had nothing at MEDIUM or above ({} of them with LOW or INFO notes); --details or "
                       "--json lists them.".format(hidden, low))
        rules = self.by_rule()
        if rules:
            out += ["", "  {:<9}{:<8}{:>5}  {}".format("severity", "rule", "envs", "finding")]
            out += ["  {:<9}{:<8}{:>5}  {}".format(v["severity"], r, len(v["environments"]), v["title"])
                    for r, v in rules.items()]
        for f in self.shared:
            out.append("  shared by {} of {} Harbor tasks: {} {} {}".format(
                f.pack["count"], f.pack["total"], f.severity, f.rule, f.title))
        out += ["", "  {}  (static rules only, nothing was run)".format(self.verdict_line())]
        return "\n".join(out)

    def to_markdown(self):
        rows, hidden = self._rows()
        out = ["# Environment audit: {}".format(os.path.basename(self.root)), "",
               "{} environments: {}. Static rules only, nothing was run.".format(
                   len(self.entries), self.verdict_line())]
        if self.origin:
            out += ["", "Source: {} at commit `{}`.".format(self.origin["url"], self.origin["commit"])]
        out += ["", "| verdict | format | high | medium | low | environment | first finding |",
                "|---|---|---|---|---|---|---|"]
        for e in rows:
            n = e.result.count if e.result is not None else (lambda _: 0)
            out.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                e.verdict, e.target.kind, n("CRITICAL") + n("HIGH"), n("MEDIUM"), n("LOW"), e.label,
                (self._note(e) or "").replace("|", "\\|")))
        if hidden:
            out += ["", "{} more had nothing at MEDIUM or above.".format(hidden)]
        for e in self.ranked():
            if e.result is not None and e.result.findings:
                body = e.result.to_markdown().splitlines()
                out += ["", "## " + e.label, ""] + [("#" + ln if ln.startswith("##") else ln) for ln in body[2:]]
        return "\n".join(out).rstrip() + "\n"


def audit_targets(root, targets, origin=None):
    """Audit each target and collect a RepoReport. `root` is what the labels are relative to."""
    root = os.path.abspath(root)
    entries = []
    for t in targets:
        label = os.path.relpath(t.path, root).replace(os.sep, "/")
        try:
            entries.append(Entry(t, label, audit(t)))
        except (OSError, ValueError, SyntaxError, RecursionError, RuntimeError) as e:
            entries.append(Entry(t, label, error="{}: {}".format(type(e).__name__, str(e).splitlines()[0][:200])))
    harbor = [e.result for e in entries if e.target.kind == "harbor" and e.result is not None]
    shared = pack_report(harbor).findings if len(harbor) > 1 else []
    return RepoReport(root, entries, shared, origin)


def audit_repo(path, origin=None):
    """RepoReport for every environment below `path`."""
    from .detect import Target
    return audit_targets(path, members(Target("repo", path)), origin)
