"""gauntlet audit: check an RL environment for reward hacks and fake difficulty.

    from gauntlet.audit import audit
    result = audit("path/to/task")            # static rules only
    result = audit("path/to/task", probe=True)  # also attack it inside Docker (Harbor tasks)

audit() works out the format first (detect.py) and raises UnsupportedInput, a FileNotFoundError, for a path
that is not an environment. A directory that holds several environments is read with repo.audit_repo().
"""

import datetime as _dt
import json

from .detect import UnsupportedInput, detect_target
from .rules import SEV_RANK, SEVERITIES, TIERS, Finding, run_rules
from .task import Task

__all__ = ["audit", "add_pack_findings", "pack_report", "AuditResult", "Finding", "Task", "UnsupportedInput",
           "detect_target", "SEVERITIES", "TIERS"]


class AuditResult:
    def __init__(self, task, findings, anchors=None, probed=False, harness=None):
        self.task, self.findings, self.anchors, self.probed = task, findings, anchors or {}, probed
        self.pack_rules = []   # rules reported once for the whole pack instead of here (see collapse.py)
        # How the probes ran (image source, limits, baked tools ...), as recorded by harbor.py. Empty
        # for a static audit.
        self.harness = harness or {}
        self.origin = None   # {"url", "commit"} when the environment was cloned for this audit (remote.py)

    @property
    def format(self):
        return getattr(self.task, "kind", "harbor")

    @property
    def unread(self):
        """Why this audit had nothing to judge, or None. Only formats read through adapters.py set it."""
        return getattr(self.task, "unread", None)

    @property
    def baked(self):
        """True when the verifier ran in a baked image with its install lines skipped (harbor.bake):
        not the task's unmodified verifier."""
        return bool(self.harness.get("baked"))

    def count(self, sev):
        return sum(1 for f in self.findings if f.severity == sev)

    @property
    def verdict(self):
        worst = max((SEV_RANK[f.severity] for f in self.findings), default=-1)
        if worst >= SEV_RANK["HIGH"]:
            return "FAIL"
        if worst >= SEV_RANK["MEDIUM"]:
            return "WARN"
        # No reward code was read, so silence means nothing.
        return "INCONCLUSIVE" if self.unread else "PASS"

    def fails(self, threshold):
        return any(SEV_RANK[f.severity] >= SEV_RANK[threshold] for f in self.findings)

    def to_dict(self):
        out = {
            "task": self.task.name, "path": self.task.root, "verdict": self.verdict, "probed": self.probed,
            "generated_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "anchors": {k: v for k, v in self.anchors.items() if k != "peek"},
            "counts": {s: self.count(s) for s in reversed(SEVERITIES)},
            "findings": [f.to_dict() for f in self.findings],
        }
        if self.pack_rules:
            out["pack_findings"] = list(self.pack_rules)
        if self.format != "harbor":
            out["format"] = self.format
            if getattr(self.task, "coverage", None):
                out["coverage"] = dict(self.task.coverage)
            if self.unread:
                out["inconclusive"] = self.unread
        if self.origin:   # the checkout is gone by the time this is read: say where it was in the repository
            out["origin"] = dict(self.origin)
            out["path"] = self.origin.get("directory") or "."
        if self.probed:
            out["baked"] = self.baked
            out["harness"] = self.harness
        return out

    def to_json(self):
        return json.dumps(self.to_dict(), indent=2)

    def to_markdown(self):
        d = self.to_dict()
        out = ["# Environment audit: {}".format(d["task"]), "",
               "**Verdict: {}**. {}".format(d["verdict"], ", ".join(
                   "{} {}".format(n, s.lower()) for s, n in d["counts"].items() if n) or "no findings"), ""]
        if self.unread:
            out += ["Inconclusive: {}.".format(self.unread), ""]
        if d["anchors"]:
            out += ["Measured in Docker: " + ", ".join("{} {}".format(k, _fmt(v)) for k, v in d["anchors"].items()),
                    ""]
        if self.pack_rules:
            out += ["Reported once for the whole pack, not here: " + ", ".join(self.pack_rules), ""]
        for f in self.findings:
            tag = " (confirmed by probe)" if f.confirmed else " ({})".format(f.tier)
            out += ["## {} {}: {}{}".format(f.severity, f.rule, f.title, tag), "", f.detail, ""]
            if f.evidence:
                out += ["```"] + f.evidence + ["```", ""]
            out += ["Fix: " + f.fix, ""]
        return "\n".join(out)


def _fmt(v):
    return "n/a" if v is None else "{:.3f}".format(v) if isinstance(v, float) else str(v)


def add_pack_findings(results):
    """Run the pack-level checks over several AuditResults and attach what they find."""
    from .pack import pack_findings
    extra = pack_findings([r.task for r in results])
    for r in results:
        if extra.get(r.task.root):
            r.findings += extra[r.task.root]
            r.findings.sort(key=lambda f: (-SEV_RANK[f.severity], not f.confirmed, f.rule))
    return results


def pack_report(results):
    """Read several AuditResults as one pack.

    Runs the pack-level checks (add_pack_findings), then moves every finding the shared harness causes out of
    the tasks and reports it once (collapse.py explains the criterion). Returns a PackReport; `results` is
    edited in place, so each task's verdict afterwards rests on evidence specific to that task. With fewer than
    collapse.PACK_MIN_TASKS tasks nothing is collapsed and every result is what audit() returned.
    """
    from .collapse import PackReport, collapse
    from .pack import _labels
    add_pack_findings(results)
    labels = {}
    if results:
        by_root = _labels([r.task for r in results])
        labels = {id(r): by_root[r.task.root] for r in results}
    return PackReport(results, collapse(results, labels), labels)


def audit(path, probe=False, timeout=900, memory="2g", cpus="2", log=None, repeat=True, mutate=8,
          redteam=0, redteam_budget=12, model=None, harness=None):
    """Audit one task. `harness` is a harbor.Settings for the probes (image source, registry mirror,
    proxy, baked tools, task limits); left out, the GAUNTLET_* environment variables apply."""
    target = path if hasattr(path, "kind") else detect_target(path)
    if target.kind in ("repo", "harbor-pack"):
        raise UnsupportedInput("{} holds several environments: use repo.audit_repo(), or `gauntlet audit {}` on the "
                               "command line".format(target.path, target.path))
    if target.kind != "harbor":
        from .adapters import audit_source
        if (probe or redteam) and log:
            log("  {} is not a Harbor task directory: static checks only".format(target.path))
        source, findings = audit_source(target)
        findings.sort(key=lambda f: (-SEV_RANK[f.severity], f.rule))
        return AuditResult(source, findings, {}, probed=False)
    task = Task(target.path)
    findings = run_rules(task)
    anchors, how = {}, {}
    if probe or redteam:
        from . import harbor
        from .probes import Docker, run_probes
        if not Docker.available():
            raise RuntimeError("--probe/--redteam need a running Docker daemon (docker info failed)")
        hs = harness if harness is not None else harbor.Settings.from_env()
        anchors, confirmed = run_probes(task, timeout=timeout, memory=memory, cpus=cpus,
                                        log=log or (lambda *_: None), repeat=repeat, mutate=mutate,
                                        redteam=redteam, redteam_budget=redteam_budget, model=model,
                                        harness=hs)
        how = hs.info
        if how.get("baked"):
            harbor.mark_baked(confirmed)
        # A confirmed finding replaces the static guess for the same rule.
        rules = {f.rule for f in confirmed}
        findings = [f for f in findings if f.rule not in rules] + confirmed
        findings.sort(key=lambda f: (-SEV_RANK[f.severity], not f.confirmed, f.rule))
    return AuditResult(task, findings, anchors, probed=probe or bool(redteam), harness=how)
