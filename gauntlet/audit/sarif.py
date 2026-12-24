"""Findings as SARIF 2.1.0, the format code hosts and editors read for static analysis results.

    from gauntlet.audit.sarif import to_sarif
    log = to_sarif(findings, "my-env")            # one target
    log = sarif_log([("env-a", a), ("env-b", b)])  # several, in one run

One SARIF result per finding. Its first evidence line that names a file becomes the location and the others
become related locations, so a viewer opens the source line the rule is talking about. A finding about
something that is missing has no line to point at, and gets the target itself as a logical location only.

`prefix` is put in front of evidence paths, which are relative to the environment: pass its path inside the
repository when the log is uploaded for the whole repository.
"""

import hashlib
import json
import re
from urllib.parse import quote

from .rules import SEV_RANK

SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
LEVEL = {"CRITICAL": "error", "HIGH": "error", "MEDIUM": "warning", "LOW": "note", "INFO": "note"}
# GitHub sorts code scanning alerts by this number (over 9 critical, 7 high, 4 medium).
SCORE = {"CRITICAL": "9.5", "HIGH": "8.0", "MEDIUM": "5.5", "LOW": "2.0", "INFO": "0.0"}
_CITE = re.compile(r"^(?P<path>[^\s:][^:\n]*?\.?[\w-]+):(?P<line>\d+):\s?(?P<text>.*)$", re.S)


def location(evidence, prefix=""):
    """(physicalLocation dict, source text) for a `path:line: text` evidence line, else None."""
    m = _CITE.match(evidence)
    if not m or int(m.group("line")) < 1:
        return None
    path = m.group("path").strip().lstrip("/")
    uri = quote("/".join(p for p in (prefix.strip("/"), path) if p), safe="/._-~+")
    region = {"startLine": int(m.group("line"))}
    if m.group("text").strip():
        region["snippet"] = {"text": m.group("text").strip()}
    return {"artifactLocation": {"uri": uri, "uriBaseId": "SRCROOT"}, "region": region}


def _result(finding, target, prefix, index):
    places = [p for p in (location(e, prefix) for e in finding.evidence) if p]
    text = finding.detail + ("" if places or not finding.evidence else "\n\n" + "\n".join(finding.evidence[:5]))
    where = {"logicalLocations": [{"name": target, "kind": "module"}]}
    if places:
        where = dict(where, physicalLocation=places[0])
    anchor = places[0]["artifactLocation"]["uri"] + places[0]["region"].get("snippet", {}).get("text", "") \
        if places else ""
    out = {
        "ruleId": finding.rule, "ruleIndex": index, "level": LEVEL.get(finding.severity, "warning"),
        "message": {"text": "{}: {}\n\nFix: {}".format(finding.title, text, finding.fix)},
        "locations": [where],
        # Line numbers are left out, so an alert survives an edit above it.
        "partialFingerprints": {"gauntlet/v1": hashlib.sha256("\0".join(
            (finding.rule, target, anchor)).encode("utf-8")).hexdigest()[:32]},
        "properties": {"severity": finding.severity, "kind": finding.kind, "tier": finding.tier, "target": target,
                       "confirmed": finding.confirmed},
    }
    if places[1:]:
        out["relatedLocations"] = [{"id": i, "physicalLocation": p} for i, p in enumerate(places[1:], 1)]
    return out


def sarif_log(groups, version=None, origin=None):
    """A SARIF log for [(target name, findings) or (target name, findings, prefix), ...] as one run."""
    if version is None:
        from .. import __version__ as version
    rules, order, results = {}, [], []
    for group in groups:
        target, findings, prefix = (tuple(group) + ("",))[:3]
        for f in findings:
            if f.rule not in rules:
                order.append(f.rule)
                rules[f.rule] = f
            elif SEV_RANK.get(f.severity, 0) > SEV_RANK.get(rules[f.rule].severity, 0):
                rules[f.rule] = f
            results.append(_result(f, target, prefix, order.index(f.rule)))
    run = {
        "tool": {"driver": {
            "name": "gauntlet audit", "version": version, "semanticVersion": version,
            "informationUri": "https://github.com/GauntletVectorLabs/gauntlet",
            "rules": [{
                "id": r, "shortDescription": {"text": rules[r].title}, "help": {"text": rules[r].fix},
                "defaultConfiguration": {"level": LEVEL.get(rules[r].severity, "warning")},
                "properties": {"security-severity": SCORE.get(rules[r].severity, "5.5"),
                               "tags": ["security", "rl-environment", rules[r].kind]},
            } for r in order]}},
        "originalUriBaseIds": {"SRCROOT": {"description": {"text": "The audited environment or repository"}}},
        "columnKind": "unicodeCodePoints",
        "results": results,
    }
    if origin and origin.get("commit"):
        run["versionControlProvenance"] = [{"repositoryUri": origin["url"], "revisionId": origin["commit"]}]
    return {"$schema": SCHEMA, "version": "2.1.0", "runs": [run]}


def to_sarif(findings, target, prefix="", version=None, origin=None):
    """The SARIF log (a dict) for one target's findings."""
    return sarif_log([(target, findings, prefix)], version=version, origin=origin)


def write_sarif(path, log):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=2)
        fh.write("\n")
