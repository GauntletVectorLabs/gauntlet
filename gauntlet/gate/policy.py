"""Gate policy: turn an audit (plus anything else we learned) into PASS, FAIL or QUARANTINE.

`gauntlet audit` reports findings. The gate has to make a call a CI system can act on, and
there are three outcomes:

  FAIL        Reject: the contractor must fix the task. Reserved for evidence we trust without
              a human in the loop:
                * a finding a Docker probe *confirmed* (the exploit was reproduced), at or above
                  `fail_confirmed_min_severity` (default HIGH);
                * an unconfirmed finding from `static_fail_rules`, at or above
                  `static_fail_min_severity` (default HIGH). These rules fire on a fact you can
                  point at on disk, not on a heuristic: answers copied into the agent's image
                  (GA101), the hidden generator shipped with small seeds (GA102), graded tests
                  visible to the agent (GA114), hidden data visible in another task (GA402);
                * a submission the gate refuses to open (path traversal, device files, ...).
  QUARANTINE  Hold for human review: any other finding at or above `quarantine_min_severity`
              (default HIGH), and every failure of the gate itself (audit timeout or crash,
              Docker unavailable for a required probe, a lost worker). A broken gate must never
              wave a task through, so an error can map to FAIL or QUARANTINE but never to PASS;
              the policy loader enforces that.
  PASS        Accept. Findings below the quarantine threshold ride along as warnings.

Precedence is FAIL > QUARANTINE > PASS: a task that leaks its answers fails even if the probe
that followed timed out.

Waivers exempt a rule for a set of tasks (`{"rule": "GA305", "tasks": "legacy/*"}`). They are
fnmatch globs over the task name and its repository path, may carry a `reason` and an
`expires` date (YYYY-MM-DD, inclusive), and do not apply to probe-confirmed findings unless
the waiver says `"confirmed": true`: waiving a reproduced exploit should be a deliberate act.

Other engines (for example a red-team agent) contribute findings through `extra_findings`, in
the same dict shape `Finding.to_dict()` produces; they are judged by the same rules.

The policy file is JSON. Unknown keys are rejected so a typo cannot silently fall back to a
default. The same file carries the run budget, probe settings and input limits, so one SHA-256
(recorded in every report) identifies everything that shaped a decision.
"""

import copy
import datetime as _dt
import fnmatch
import hashlib
import json

from ..audit.rules import SEV_RANK, SEVERITIES, tier_of
from .archive import Limits

DECISIONS = ("PASS", "FAIL", "QUARANTINE")
DECISION_RANK = {"PASS": 0, "QUARANTINE": 1, "FAIL": 2}
PROBE_MODES = ("never", "auto", "always")
EFFECT_ORDER = {"FAIL": 0, "QUARANTINE": 1, "WARN": 2, "WAIVED": 3, "INFO": 4}

# Gate-level error codes and what they mean for the submission.
ERROR_DECISIONS = {
    "audit-timeout": "QUARANTINE",      # the audit child ran past its hard deadline and was killed
    "audit-error": "QUARANTINE",        # the audit crashed, or the worker could not run it
    "probe-infra-error": "QUARANTINE",  # Docker was needed for a probe and failed
    "engine-error": "QUARANTINE",       # an extra engine (e.g. red-team agent) failed
    "dead-letter": "QUARANTINE",        # retries exhausted (worker kept dying, checkout kept failing)
    "input-too-large": "QUARANTINE",    # over an operational limit
    "unsafe-input": "FAIL",             # traversal, escaping links, device files
    "invalid-input": "FAIL",            # not a tar archive, duplicate entries, ...
    "not-a-task": "FAIL",               # no task.toml
}

DEFAULT_POLICY = {
    "name": "default",
    "fail_confirmed_min_severity": "HIGH",
    "static_fail_rules": ["GA101", "GA102", "GA114", "GA402"],
    "static_fail_min_severity": "HIGH",
    "quarantine_min_severity": "HIGH",
    "warn_min_severity": "INFO",
    "waivers": [],
    "error_decisions": {},
    "quarantine_exit_code": 3,
    "budget_s": 120,
    "min_run_s": 15,
    "probe": {"mode": "auto", "min_budget_s": 60, "mutants": 4, "repeat": False, "memory": "2g", "cpus": "2"},
    "limits": Limits().to_dict(),
}

_WAIVER_KEYS = {"rule", "tasks", "reason", "expires", "confirmed"}
_FINDING_LIMITS = {"title": 300, "detail": 4000, "fix": 2000, "evidence_item": 400, "evidence": 20}


def _sev(value, field):
    v = str(value).upper()
    if v not in SEV_RANK:
        raise ValueError("{} must be one of {} (got {!r})".format(field, "|".join(SEVERITIES), value))
    return v


class Policy:
    """Validated gate configuration. Build from a dict, a JSON string or a file path."""

    def __init__(self, data=None):
        data = copy.deepcopy(data or {})
        unknown = set(data) - set(DEFAULT_POLICY)
        if unknown:
            raise ValueError("unknown policy key(s): {}".format(", ".join(sorted(unknown))))
        merged = copy.deepcopy(DEFAULT_POLICY)
        for key, value in data.items():
            if key in ("probe", "limits"):
                if not isinstance(value, dict):
                    raise ValueError("policy {} must be an object".format(key))
                extra = set(value) - set(DEFAULT_POLICY[key])
                if extra:
                    raise ValueError("unknown policy {} key(s): {}".format(key, ", ".join(sorted(extra))))
                merged[key].update(value)
            else:
                merged[key] = value
        self._data = self._validate(merged)

    @staticmethod
    def _validate(d):
        d["name"] = str(d["name"])[:100] or "default"
        for key in ("fail_confirmed_min_severity", "static_fail_min_severity", "quarantine_min_severity",
                    "warn_min_severity"):
            d[key] = _sev(d[key], key)
        if not isinstance(d["static_fail_rules"], list) or not all(isinstance(r, str) for r in d["static_fail_rules"]):
            raise ValueError("static_fail_rules must be a list of rule ids")
        errs = dict(ERROR_DECISIONS)
        if not isinstance(d["error_decisions"], dict):
            raise ValueError("error_decisions must be an object")
        for code, decision in d["error_decisions"].items():
            decision = str(decision).upper()
            if decision not in ("FAIL", "QUARANTINE"):
                raise ValueError("error_decisions[{}] must be FAIL or QUARANTINE: an error never passes".format(code))
            errs[str(code)] = decision
        d["error_decisions"] = {k: errs[k] for k in sorted(errs) if k not in ERROR_DECISIONS
                                or errs[k] != ERROR_DECISIONS[k]}
        code = d["quarantine_exit_code"]
        if isinstance(code, bool) or not isinstance(code, int) or not 0 <= code <= 255:
            raise ValueError("quarantine_exit_code must be an integer 0-255")
        for key in ("budget_s", "min_run_s"):
            if isinstance(d[key], bool) or not isinstance(d[key], (int, float)) or d[key] <= 0:
                raise ValueError("{} must be a positive number".format(key))
        p = d["probe"]
        if p["mode"] not in PROBE_MODES:
            raise ValueError("probe.mode must be one of {}".format("|".join(PROBE_MODES)))
        if not isinstance(p["min_budget_s"], (int, float)) or p["min_budget_s"] < 0:
            raise ValueError("probe.min_budget_s must be a non-negative number")
        if not isinstance(p["mutants"], int) or p["mutants"] < 0:
            raise ValueError("probe.mutants must be a non-negative integer")
        p["repeat"], p["memory"], p["cpus"] = bool(p["repeat"]), str(p["memory"]), str(p["cpus"])
        Limits.from_dict(d["limits"])  # validates
        if not isinstance(d["waivers"], list):
            raise ValueError("waivers must be a list")
        for i, w in enumerate(d["waivers"]):
            if not isinstance(w, dict) or not isinstance(w.get("rule"), str) or not w["rule"]:
                raise ValueError("waivers[{}] needs a 'rule' (an id or glob such as GA305 or GA3*)".format(i))
            extra = set(w) - _WAIVER_KEYS
            if extra:
                raise ValueError("waivers[{}]: unknown key(s) {}".format(i, ", ".join(sorted(extra))))
            if not isinstance(w.get("tasks", "*"), str):
                raise ValueError("waivers[{}].tasks must be a glob string".format(i))
            if "expires" in w:
                try:
                    _dt.date.fromisoformat(str(w["expires"]))
                except ValueError:
                    raise ValueError("waivers[{}].expires must be YYYY-MM-DD".format(i))
        return d

    # ------------------------------------------------------------------ construction helpers

    @classmethod
    def load(cls, path=None):
        """Policy from a JSON file, or the default policy when path is falsy."""
        if not path:
            return cls()
        with open(path, encoding="utf-8") as fh:
            return cls.from_json(fh.read())

    @classmethod
    def from_json(cls, text):
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("a policy file must hold a JSON object")
        return cls(data)

    def with_overrides(self, probe_mode=None, budget_s=None, quarantine_exit_code=None):
        """A copy with CLI overrides applied. Overrides change the policy hash, as they should."""
        d = self.to_dict()
        if probe_mode is not None:
            d["probe"]["mode"] = probe_mode
        if budget_s is not None:
            d["budget_s"] = budget_s
        if quarantine_exit_code is not None:
            d["quarantine_exit_code"] = quarantine_exit_code
        return Policy(d)

    def to_dict(self):
        return copy.deepcopy(self._data)

    @property
    def sha256(self):
        canon = json.dumps(self._data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canon.encode()).hexdigest()

    # ------------------------------------------------------------------ accessors

    def __getitem__(self, key):
        return self._data[key]

    @property
    def name(self):
        return self._data["name"]

    @property
    def budget_s(self):
        return float(self._data["budget_s"])

    @property
    def min_run_s(self):
        return float(self._data["min_run_s"])

    @property
    def probe(self):
        return dict(self._data["probe"])

    @property
    def limits(self):
        return Limits.from_dict(self._data["limits"])

    def exit_code(self, decision):
        return {"PASS": 0, "FAIL": 1, "QUARANTINE": self._data["quarantine_exit_code"]}[decision]

    def error_decision(self, code):
        """Decision for a gate error code. Unknown codes quarantine: fail safe, never PASS."""
        return self._data["error_decisions"].get(code) or ERROR_DECISIONS.get(code) or "QUARANTINE"

    def _rank(self, key):
        return SEV_RANK[self._data[key]]

    def waiver_for(self, finding, task_names, today=None):
        today = today or _dt.date.today()
        names = [n.replace("\\", "/") for n in task_names if n]
        for w in self._data["waivers"]:
            if not fnmatch.fnmatchcase(finding["rule"], w["rule"]):
                continue
            if not any(fnmatch.fnmatchcase(n, w.get("tasks", "*")) for n in names):
                continue
            if finding.get("confirmed") and not w.get("confirmed", False):
                continue
            if "expires" in w and today > _dt.date.fromisoformat(str(w["expires"])):
                continue
            return w
        return None


# ---------------------------------------------------------------------------- findings

def normalize_finding(f, source):
    """Validate and copy one finding dict (audit or extra engine) into the report shape."""
    if not isinstance(f, dict):
        raise ValueError("a finding must be a dict")
    rule, title = f.get("rule"), f.get("title")
    if not isinstance(rule, str) or not rule.strip():
        raise ValueError("finding is missing 'rule'")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("finding {} is missing 'title'".format(rule))
    sev = str(f.get("severity", "")).upper()
    if sev not in SEV_RANK:
        raise ValueError("finding {} has severity {!r}; expected one of {}".format(
            rule, f.get("severity"), "|".join(SEVERITIES)))
    kind = f.get("kind") or "exploit"
    if kind not in ("exploit", "artifact", "hygiene"):
        raise ValueError("finding {} has kind {!r}; expected exploit|artifact|hygiene".format(rule, kind))
    evidence = f.get("evidence") or []
    if not isinstance(evidence, list):
        raise ValueError("finding {} evidence must be a list of strings".format(rule))
    lim = _FINDING_LIMITS
    return {
        "rule": rule.strip()[:40], "severity": sev, "kind": kind,
        "title": title.strip()[:lim["title"]],
        "detail": str(f.get("detail") or "")[:lim["detail"]],
        "fix": str(f.get("fix") or "")[:lim["fix"]],
        "evidence": [str(e)[:lim["evidence_item"]] for e in evidence[:lim["evidence"]]],
        "confirmed": bool(f.get("confirmed", False)),
        # Derived here, not copied: a tier a sender wrote must not disagree with the fields it is derived from.
        # Informational only; decide() reads confirmed, severity and the rule lists, never the tier.
        "tier": tier_of(bool(f.get("confirmed", False)), kind, sev),
        "source": str(f.get("source") or source)[:60],
        "waived": False,
    }


class Decision:
    """The outcome of `decide`: decision, exit code, ordered reasons, judged findings, counts."""

    def __init__(self, decision, exit_code, reasons, findings, counts):
        self.decision, self.exit_code, self.reasons = decision, exit_code, reasons
        self.findings, self.counts = findings, counts

    def to_dict(self):
        return {"decision": self.decision, "exit_code": self.exit_code, "reasons": self.reasons,
                "findings": self.findings, "counts": self.counts}


def _reason(code, effect, message, finding=None):
    return {"code": code, "effect": effect, "rule": finding["rule"] if finding else None,
            "severity": finding["severity"] if finding else None, "message": message}


def _label(f):
    return "{} {}{}".format(f["rule"], f["title"], " (confirmed by probe)" if f["confirmed"] else "")


def decide(audit=None, policy=None, extra_findings=None, errors=None, notes=None, task_names=(), today=None):
    """Judge one task.

    audit           AuditResult.to_dict() (or None when the audit never produced a result)
    extra_findings  more finding dicts from other engines (same shape as Finding.to_dict())
    errors          gate errors: [{"code": "audit-timeout", "message": "..."}]; never PASS
    notes           informational items, e.g. why an auto probe was skipped; never change the outcome
    task_names      names a waiver glob is matched against (task name, repository path)
    """
    policy = policy or Policy()
    findings = [normalize_finding(f, "audit") for f in (audit or {}).get("findings", [])]
    for i, f in enumerate(extra_findings or []):
        try:
            findings.append(normalize_finding(f, "extra"))
        except ValueError as e:
            raise ValueError("extra_findings[{}]: {}".format(i, e))

    static_rules = set(policy["static_fail_rules"])
    reasons = []
    for f in findings:
        waiver = policy.waiver_for(f, task_names, today)
        if waiver:
            f["waived"] = True
            why = waiver.get("reason")
            reasons.append(_reason("waived", "WAIVED", "{} waived by policy{}".format(
                _label(f), ": " + str(why)[:200] if why else ""), f))
            continue
        rank = SEV_RANK[f["severity"]]
        if f["confirmed"] and rank >= policy._rank("fail_confirmed_min_severity"):
            reasons.append(_reason("confirmed-finding", "FAIL", _label(f), f))
        elif not f["confirmed"] and f["rule"] in static_rules and rank >= policy._rank("static_fail_min_severity"):
            reasons.append(_reason("static-fail-rule", "FAIL", _label(f), f))
        elif rank >= policy._rank("quarantine_min_severity"):
            reasons.append(_reason("unconfirmed-finding", "QUARANTINE", _label(f) + ": needs human review", f))
        elif rank >= policy._rank("warn_min_severity"):
            reasons.append(_reason("warning", "WARN", _label(f), f))

    for e in errors or []:
        code = str(e.get("code") or "audit-error")
        reasons.append(_reason(code, policy.error_decision(code), str(e.get("message") or code)[:500]))
    for n in notes or []:
        reasons.append(_reason(str(n.get("code") or "note"), "INFO", str(n.get("message") or "")[:500]))

    reasons.sort(key=lambda r: (EFFECT_ORDER[r["effect"]], r["rule"] is not None,
                                -SEV_RANK.get(r["severity"] or "INFO", 0), r["rule"] or r["code"]))
    effects = {r["effect"] for r in reasons}
    decision = "FAIL" if "FAIL" in effects else "QUARANTINE" if "QUARANTINE" in effects else "PASS"
    counts = {s: 0 for s in reversed(SEVERITIES)}
    for f in findings:
        if not f["waived"]:
            counts[f["severity"]] += 1
    return Decision(decision, policy.exit_code(decision), reasons, findings, counts)


def worst(decisions):
    """FAIL > QUARANTINE > PASS. An empty list is PASS."""
    return max(decisions, key=lambda d: DECISION_RANK[d], default="PASS")
