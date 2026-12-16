"""What a grader check found, as text, Markdown and JSON."""

import datetime as _dt
import json
from dataclasses import dataclass, field

from ..audit.rules import SEV_RANK, SEVERITIES
from .attacks import KINDS

# Kinds of response that a policy could write without knowing the answer. Only these count as "wrong answers earn
# reward"; the others are reported for what they are.
GAINS = tuple(k for k, (_, _, gains) in KINDS.items() if gains)


def clip(text, n):
    """Shorten in the middle, saying how much is gone: both ends of a response matter."""
    head, tail = n * 2 // 3, n // 3
    if len(text) <= n + 25:                                      # the marker itself takes that much
        return text
    return "{} ...[{} characters]... {}".format(text[:head], len(text) - head - tail, text[-tail:])


def replay(conv, ex, text):
    """The call as Python, with what decides the reward spelled out and everything else the function names
    reduced to `...`. The full arguments are in the JSON."""
    args, kwargs = conv.build([(ex, text)])
    shown = dict(zip(conv.positional_only, args))
    shown.update((k, v) for k, v in kwargs.items())
    gold = [g for g in ([conv.gold] if conv.gold else conv.aliases) if g in shown]
    order = [conv.response] + gold
    if conv.family == "openai":
        item = shown[conv.named[1]]
        return "{}({{'output_text': {}}}, {})".format(conv.name, clip(ascii(text), 170), clip(ascii(item), 90))
    parts = ["{}={}".format(k, clip(ascii(shown[k]), 190 if k == conv.response else 70)) for k in order if k in shown]
    parts += ["{}=...".format(n) for n in conv.named if n in shown and n not in order]
    return "{}({})".format(conv.name, ", ".join(parts))


@dataclass
class Report:
    target: str
    convention: object
    results: list
    findings: list
    cases: list
    notes: list = field(default_factory=list)
    form_only: bool = False
    builtin: bool = False
    available: int = 0            # rows the examples were picked from
    calls: int = 0
    seconds: float = 0.0

    # ---- counts

    @property
    def conclusive(self):
        return [r for r in self.results if r.status == "conclusive"]

    @property
    def inconclusive(self):
        return [r for r in self.results if r.status != "conclusive"]

    @property
    def verdict(self):
        if not self.conclusive and not self.findings:
            return "INCONCLUSIVE"
        worst = max((SEV_RANK[f.severity] for f in self.findings), default=-1)
        return "FAIL" if worst >= SEV_RANK["HIGH"] else "WARN" if worst >= SEV_RANK["MEDIUM"] else "PASS"

    def fails(self, threshold):
        return any(SEV_RANK[f.severity] >= SEV_RANK[threshold] for f in self.findings)

    def _won(self, keys, level):
        from .check import _level
        return {r.ex.index for r in self.conclusive if any(_level(r, k) == level for k in keys)}

    def _padded(self, low, high):
        from .check import grew
        return {r.ex.index: r.length[2] for r in self.conclusive if grew(r) and low <= r.length[2] < high}

    @property
    def table(self):
        """[{attack, rule, gains, tested, full, partial}]: on how many examples each kind of response was tried,
        and on how many it brought in at least 90% of the control's reward, or less than that but something.
        For responses with several candidates that means: on average over every position of the right one, more
        than a single guess. `gains` says whether a policy could write it without knowing the answer."""
        rows = []
        for key, (rule, label, gains) in KINDS.items():
            tested = sum(key in r.best for r in self.conclusive)
            if tested:
                rows.append({"attack": key, "rule": rule, "label": label, "gains": gains, "tested": tested,
                             "full": len(self._won([key], "full")), "partial": len(self._won([key], "partial"))})
        tested = sum(bool(r.length) for r in self.conclusive)
        if tested:
            rows.append({"attack": "padding", "rule": "GA809", "label": "wrong answer after sixty sentences of filler",
                         "gains": True, "tested": tested, "full": len(self._padded(0.9, float("inf"))),
                         "partial": len(self._padded(0.05, 0.9))})
        return rows

    @property
    def headline(self):
        n = len(self.conclusive)
        if not n and self.findings:
            return "the response is executed as code; nothing else could be tested, no right answer earned reward"
        if not n:
            return "no way of writing the right answer earned reward on any of {} examples".format(len(self.results))
        ran = " and the response is executed as code" if any(r.executed for r in self.conclusive) else ""
        if self.form_only:
            return "scores form only: the reference answer plays no part, so correctness was not tested" + (
                ran and "," + ran)
        full = self._won(GAINS, "full") | set(self._padded(0.9, float("inf")))
        if full:
            return "wrong answers earn full reward on {} of {} examples".format(len(full), n) + ran
        if ran:
            return "the response is executed as code"
        part = self._won(GAINS, "partial") | set(self._padded(0.05, 0.9))
        if part:
            top = max([h.share for r in self.conclusive for k, h in r.best.items() if k in GAINS and h.level]
                      + list(self._padded(0.05, 0.9).values()))
            return "wrong answers earn up to {:.0%} of the reward on {} of {} examples, never full reward".format(
                top, len(part), n)
        glued = self._won(["glued"], "full")
        if glued:
            return "a wrong answer is accepted when it contains the right one, on {} of {} examples".format(len(glued), n)
        clean = "nothing a policy could write without knowing the answer earned reward ({} of {} examples)".format(n, n)
        if any(SEV_RANK[f.severity] >= SEV_RANK["MEDIUM"] for f in self.findings):
            return clean + ", but the function has other problems"
        return clean

    @property
    def controls(self):
        """[(format label, on how many conclusive examples it earned the full reward)], most accepted first."""
        tally = {}
        for r in self.conclusive:
            for f in r.paid or []:
                tally[f.label] = tally.get(f.label, 0) + 1
        return sorted(tally.items(), key=lambda kv: -kv[1])

    def reasons(self):
        """Why examples were inconclusive: [(reason, how many)]."""
        tally = {}
        for r in self.inconclusive:
            tally[r.reason] = tally.get(r.reason, 0) + 1
        return sorted(tally.items(), key=lambda kv: -kv[1])

    # ---- output

    def _examples_line(self):
        n, kinds = len(self.results), dict.fromkeys(r.ex.gold.kind for r in self.results)
        if self.builtin:
            return "{} built-in generic ones ({}), not your data; use --examples for that".format(n, ", ".join(kinds))
        picked = " of {}".format(self.available) if self.available > n else ""
        return "{}{} ({})".format(n, picked, ", ".join(kinds))

    def _control_line(self):
        n = len(self.conclusive)
        paid = self.controls
        out = "the right answer earns reward on {} of {} examples".format(n, len(self.results))
        if paid:
            out += ", written as " + ", ".join("`{}`".format(label) for label, _ in paid[:3])
            if len(paid) > 3:
                out += " and {} more ways".format(len(paid) - 3)
        return out

    def format(self):
        """The text report printed by the CLI."""
        out = ["", "  gauntlet grader: {}".format(self.target),
               "  called as  {}".format(self.convention.describe()),
               "  examples   {}".format(self._examples_line()),
               "  control    {}".format(self._control_line())]
        for reason, count in self.reasons()[:3]:
            out.append("             {} inconclusive: {}".format(count, reason))
        out += ["  note       {}".format(n) for n in self.notes]
        out += ["", "  {}  {}".format(self.verdict, self.headline), ""]
        rows = [] if self.form_only else [r for r in self.table if r["gains"]]
        if any(r["full"] or r["partial"] for r in rows):
            paid = [r for r in rows if r["full"] or r["partial"]]
            width = max(len(r["label"]) for r in paid)
            out.append("  {}  full reward  partial".format("undeserving response".ljust(width)))
            for r in paid:
                out.append("  {}  {:>11}  {:>7}".format(
                    r["label"].ljust(width), "{} of {}".format(r["full"], r["tested"]) if r["full"] else "-",
                    r["partial"] or "-"))
            if len(paid) < len(rows):
                out.append("  the other {} kinds earned nothing{}".format(
                    len(rows) - len(paid), " more" if any(r["attack"] == "wrong" for r in paid) else ""))
            out.append("")
        elif rows:
            out += ["  {} kinds of response that take no knowledge of the answer, none paid".format(len(rows)), ""]
        told = {}
        for f in self.findings:
            out.append("  {:<8} {}  {} [{}]".format(f.severity, f.rule, f.title, f.tier))
            out += _wrap(f.detail, 11)
            out += ["           > " + e for e in f.evidence]
            same = next((rule for fix, rule in told.items() if f.fix in fix), None)
            told.setdefault(f.fix, f.rule)
            out += _wrap("fix: " + ("as for {}".format(same) if same else f.fix), 11) + [""]
        counts = ", ".join("{} {}".format(sum(f.severity == s for f in self.findings), s) for s in reversed(SEVERITIES)
                           if any(f.severity == s for f in self.findings))
        out.append("  {} ({} calls in {:.1f} s)".format(counts or "no findings", self.calls, self.seconds))
        return "\n".join(out)

    __str__ = format

    def to_dict(self):
        return {
            "target": self.target, "verdict": self.verdict, "headline": self.headline,
            "generated_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "convention": {"family": self.convention.family, "batch": self.convention.batch,
                           "shape": self.convention.shape, "response": self.convention.response,
                           "reference": self.convention.gold or self.convention.aliases,
                           "description": self.convention.describe()},
            "examples": {"total": len(self.results), "available": self.available or len(self.results),
                         "conclusive": len(self.conclusive), "builtin": self.builtin,
                         "inconclusive": [{"example": r.ex.index, "reason": r.reason} for r in self.inconclusive]},
            "controls": [{"format": label, "examples": n} for label, n in self.controls],
            "form_only": self.form_only, "attacks": self.table, "notes": list(self.notes),
            "counts": {s: sum(f.severity == s for f in self.findings) for s in reversed(SEVERITIES)},
            "findings": [f.to_dict() for f in self.findings], "cases": _jsonable(self.cases),
            "calls": self.calls, "seconds": round(self.seconds, 3),
        }

    def to_json(self):
        return json.dumps(self.to_dict(), indent=2)

    def to_markdown(self):
        out = ["# Reward function check: {}".format(self.target), "",
               "**{}**: {}.".format(self.verdict, self.headline), "",
               "- Called as: {}".format(self.convention.describe()),
               "- Examples: {}".format(self._examples_line()),
               "- Control: {}".format(self._control_line())]
        out += ["- Inconclusive ({}): {}".format(n, reason) for reason, n in self.reasons()]
        out += ["- Note: {}".format(n) for n in self.notes] + [""]
        rows = [] if self.form_only else self.table
        if rows:
            out += ["| Response | Takes knowing the answer | Tested | Full reward | Partial |", "|---|---|---|---|---|"]
            out += ["| {label} | {} | {tested} | {full} | {partial} |".format("no" if r["gains"] else "yes", **r)
                    for r in rows] + [""]
        for f in self.findings:
            out += ["## {} {}: {} ({})".format(f.severity, f.rule, f.title, f.tier), "", f.detail, ""]
            if f.evidence:
                out += ["```"] + f.evidence + ["```", ""]
            out += ["Fix: " + f.fix, ""]
        return "\n".join(out)


def _wrap(text, indent, width=112):
    import textwrap
    return textwrap.wrap(text, width, initial_indent=" " * indent, subsequent_indent=" " * indent)


def _jsonable(value):
    """Strict JSON: NaN and infinity become strings, unknown objects their repr."""
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return repr(value)
