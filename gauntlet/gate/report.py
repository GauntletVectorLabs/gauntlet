"""The gate's standardized report, schema id `gauntlet.gate/v1`.

One report per task per run. It is what CI reads (decision, exit_code), what a reviewer reads
(reasons, findings with evidence), and what an auditor needs later (which policy, which engine
version, how long it took, which exact bytes were judged):

    schema      "gauntlet.gate/v1"
    job_id      unique id of this run
    created_at  UTC timestamp, ISO 8601
    task        name, digest ("sha256:..." of the uploaded tarball, or a deterministic tree hash
                for directories and checkouts; digest_kind says which), source {repo, ref, sha,
                pr, path}
    decision    PASS | FAIL | QUARANTINE, and exit_code (0 / 1 / policy quarantine code)
    reasons     ordered: why the decision is what it is (see policy.decide)
    audit       verdict of the underlying `gauntlet audit`, whether probes ran, whether the
                result is partial (static stage finished, probe stage was cut off)
    counts      findings per severity, after waivers
    findings    every finding, with source (audit / pack / engine name) and waived flag
    anchors     probe measurements (nop / oracle / ...); empty for static runs
    timings     queued_ms, run_ms, total_ms
    sla         budget_s and whether total time stayed within it
    policy      name and SHA-256 of the effective policy
    engine      gauntlet version, Python version, requested probe mode

The JSON Schema ships next to this module (schema/gate-report.v1.json). Validation is
optional at runtime: `validate_report` uses the `jsonschema` package when it is installed.
"""

import datetime as _dt
import json
import math
import os
import platform
import uuid

SCHEMA_ID = "gauntlet.gate/v1"
SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema", "gate-report.v1.json")
MARKER = "<!-- gauntlet-gate -->"


def new_job_id():
    return uuid.uuid4().hex


def utc_iso(ts=None):
    t = _dt.datetime.fromtimestamp(ts, _dt.timezone.utc) if ts is not None else _dt.datetime.now(_dt.timezone.utc)
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + "{:03d}Z".format(t.microsecond // 1000)


def _finite(value):
    """JSON has no NaN or infinity; anchors from a broken verifier can contain them."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def _source(source):
    s = dict(source or {})
    pr = s.get("pr")
    return {"repo": s.get("repo") or None, "ref": s.get("ref") or None, "sha": s.get("sha") or None,
            "pr": int(pr) if pr not in (None, "") else None, "path": s.get("path") or None}


def build_report(job_id, decision, policy, audit=None, task_name=None, digest=None, digest_kind=None,
                 source=None, timings=None, probe_mode=None, probed=False, partial=False, created_at=None):
    """Assemble a gauntlet.gate/v1 report.

    decision  a policy.Decision; policy  the policy.Policy that produced it
    timings   {"queued_ms", "run_ms", "total_ms"} (ints)
    """
    from .. import __version__

    timings = {k: int(max(0, (timings or {}).get(k, 0))) for k in ("queued_ms", "run_ms", "total_ms")}
    budget = policy.budget_s
    return {
        "schema": SCHEMA_ID,
        "job_id": job_id,
        "created_at": created_at or utc_iso(),
        "task": {
            "name": str(task_name or (audit or {}).get("task") or "task")[:200],
            "digest": digest,
            "digest_kind": digest_kind,
            "source": _source(source),
        },
        "decision": decision.decision,
        "exit_code": decision.exit_code,
        "reasons": decision.reasons,
        "audit": {
            "verdict": (audit or {}).get("verdict"),
            "probed": bool(probed),
            "partial": bool(partial),
            "generated_at": (audit or {}).get("generated_at"),
        },
        "counts": decision.counts,
        "findings": decision.findings,
        "anchors": _finite((audit or {}).get("anchors") or {}),
        "timings": timings,
        "sla": {"budget_s": budget, "met": timings["total_ms"] <= budget * 1000},
        "policy": {"name": policy.name, "sha256": policy.sha256},
        "engine": {"gauntlet_version": __version__, "python": platform.python_version(),
                   "probe_mode": probe_mode or policy.probe["mode"]},
    }


def load_schema():
    with open(SCHEMA_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def validate_report(report, required=False):
    """Validate against the JSON Schema. Returns True if validated, False if jsonschema is not
    installed (and required is False). Raises ValueError with every violation otherwise."""
    try:
        import jsonschema
    except ImportError:
        if required:
            raise RuntimeError("report validation needs the jsonschema package")
        return False
    validator = jsonschema.Draft202012Validator(load_schema())
    errors = sorted(validator.iter_errors(report), key=lambda e: list(e.absolute_path))
    if errors:
        raise ValueError("; ".join("{}: {}".format("/".join(map(str, e.absolute_path)) or "<root>", e.message)
                                   for e in errors[:10]))
    return True


# ---------------------------------------------------------------------------- Markdown

def _code(text, limit=80):
    """Untrusted text (task names, paths) inside a code span: no markup, no @mentions."""
    t = " ".join(str(text or "").replace("`", "'").split())
    return "`{}`".format(t[:limit] + ("..." if len(t) > limit else ""))


def _html(text, limit=80):
    """Untrusted text inside raw HTML (the <summary> line)."""
    import html

    t = " ".join(str(text or "").split())
    t = t[:limit] + ("..." if len(t) > limit else "")
    return html.escape(t).replace("@", "@\u200b")


def _plain(text, limit=160):
    t = " ".join(str(text or "").split())
    for ch in "<>|[]`*_":
        t = t.replace(ch, "\\" + ch)
    t = t.replace("@", "@​")
    return t[:limit] + ("..." if len(t) > limit else "")


def summary_line(report):
    """One-line reason for a decision, for commit statuses and tables."""
    top = next((r for r in report.get("reasons", []) if r["effect"] in ("FAIL", "QUARANTINE")), None)
    if top:
        return top["message"]
    warns = sum(1 for r in report.get("reasons", []) if r["effect"] == "WARN")
    return "no blocking findings" + (" ({} warning{})".format(warns, "" if warns == 1 else "s") if warns else "")


def format_markdown(reports, title="Gauntlet gate"):
    """A PR comment / step summary for a list of reports. Starts with a hidden marker so a CI job
    can find and update its previous comment."""
    from .policy import worst

    decisions = [r.get("decision", "QUARANTINE") for r in reports]
    overall = worst(decisions) if reports else "PASS"
    lines = [MARKER, "### {}: {}".format(title, overall), ""]
    if not reports:
        lines.append("No task directories changed.")
        return "\n".join(lines) + "\n"
    tally = ", ".join("{} {}".format(decisions.count(d), d.lower()) for d in ("PASS", "FAIL", "QUARANTINE")
                      if decisions.count(d))
    lines += ["{} task(s): {}.".format(len(reports), tally), "",
              "| Task | Decision | Why | Findings |", "|---|---|---|---|"]
    order = {"FAIL": 0, "QUARANTINE": 1, "PASS": 2}
    for r in sorted(reports, key=lambda r: (order.get(r.get("decision"), 3), r["task"]["source"].get("path")
                                            or r["task"]["name"])):
        name = r["task"]["source"].get("path") or r["task"]["name"]
        counts = ", ".join("{} {}".format(n, s.lower()) for s, n in r.get("counts", {}).items() if n) or "none"
        lines.append("| {} | **{}** | {} | {} |".format(_code(name), r["decision"], _plain(summary_line(r)), counts))
    for r in reports:
        blocking = [x for x in r.get("reasons", []) if x["effect"] in ("FAIL", "QUARANTINE", "WARN")]
        if not blocking:
            continue
        name = r["task"]["source"].get("path") or r["task"]["name"]
        lines += ["", "<details><summary>{} {}: {} reason(s)</summary>".format(
            r["decision"], _html(name), len(blocking)), ""]
        for x in blocking[:25]:
            sev = " {}".format(x["severity"]) if x.get("severity") else ""
            lines.append("- **{}**{} `{}`: {}".format(x["effect"], sev, x["code"], _plain(x["message"], 300)))
        if len(blocking) > 25:
            lines.append("- ... and {} more (see the JSON report)".format(len(blocking) - 25))
        lines += ["", "</details>"]
    quarantined = decisions.count("QUARANTINE")
    if quarantined:
        lines += ["", "QUARANTINE means the gate could not decide on its own: a person should review "
                      "the reasons above before the task is accepted."]
    return "\n".join(lines) + "\n"
