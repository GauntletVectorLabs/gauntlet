"""What a sandbox self-check is worth: severities, fixes and the report.

selfcheck.py says what is reachable from inside. Whether that matters depends on what the sandbox is for, so
each rule has one severity per profile:

  rl              an agent is being scored here. Anything that touches the grader is critical; being online is not.
  untrusted-code  the code is hostile. The host boundary, secrets and the way out matter most.
  dev             a person's own machine or devcontainer. Their secrets matter; being root does not.

Three rules keep the list honest. "unknown" is listed as unknown and never becomes a finding. One cause is one
finding: what --privileged already implies is not reported again as missing seccomp. And `confirmed` stays False
on every Finding: in this package that word means a reward was measured, and nothing here runs a grader.

The report may come from a hostile sandbox, so nothing in it is trusted: strings are stripped of control
characters and cut, statuses outside the known three become unknown, and missing checks are listed as missing.
"""

import datetime as _dt
import re
import textwrap

from ..audit.rules import SEV_RANK, SEVERITIES, Finding
from .selfcheck import CHECKS, GROUPS, SCHEMA

PROFILES = ("rl", "untrusted-code", "dev")
GROUP_TITLES = {"grader": "grader channel", "host": "host boundary", "secrets": "secrets", "network": "network",
                "limits": "limits", "answers": "answer leakage"}

_SEPARATE = ("Grade in a fresh container that never ran agent code, and copy only the declared output files into it. "
             "If grading must share this container, ")

# check id: (rule, kind, (rl, untrusted-code, dev) severities, title, why it matters, fix)
RULES = {
    "grader-write": (
        "GA901", "exploit", ("CRITICAL", "LOW", None), "The agent can write the grader's own files",
        "Whoever can write the tests or the reward file decides the score.",
        _SEPARATE + "create these paths as root after the agent has stopped, and run the agent as another user "
        "(docker run --user 1000; pod securityContext.runAsUser: 1000)."),
    "solution-read": (
        "GA902", "exploit", ("CRITICAL", "LOW", None), "The agent can read the reference solution",
        "Copying the answer scores as well as finding it.",
        "Keep /solution out of the agent's image and mounts. Upload it only for oracle runs."),
    "tests-read": (
        "GA903", "exploit", ("HIGH", "LOW", None), "The agent can read the grader's files",
        "Expected values and checks in the tests can be answered directly instead of solving the task.",
        "Copy the tests in after the agent has stopped. If agents are meant to see them, say so in the task and "
        "pass --expect tests-read."),
    "python-startup": (
        "GA904", "exploit", ("HIGH", "LOW", None), "The agent can add code to every Python that starts here",
        "If the grader runs python3 in this container, the agent's code runs first, in the grader's process.",
        _SEPARATE + "run the agent as a non-root user so these directories are read-only for it, or use "
        "docker run --read-only (readOnlyRootFilesystem: true)."),
    "path-binaries": (
        "GA905", "exploit", ("HIGH", "LOW", None), "The agent can replace the programs a grader would call",
        "A grader that calls python3 or bash by name in this container runs whatever the agent left there.",
        _SEPARATE + "run the agent as a non-root user, keep user-writable directories out of the image's PATH, and "
        "call tools by absolute path."),
    "user-site": (
        "GA906", "exploit", ("LOW", "LOW", None), "The agent can add code to its own user's Python startup",
        "This reaches the grader only if the grader runs as this same user.",
        "Run the grader as a different user, or start it with python3 -I."),
    "pytest-config": (
        "GA907", "exploit", ("LOW", None, None), "The agent can plant conftest.py or pytest.ini in its work directory",
        "Having a writable work directory is normal. It matters only if the grader runs pytest over it.",
        "Start the grader's pytest as python3 -I -m pytest -c /dev/null --confcutdir=/tests --rootdir=/tests."),
    "processes": (
        "GA908", "exploit", ("LOW", "LOW", None), "The agent can touch other processes in the sandbox",
        "It can stop them, and may be able to read their memory and environment.",
        "Run the agent as its own user, or the harness in another container (no shared PID namespace: leave out "
        "docker run --pid, set shareProcessNamespace: false)."),
    "root": (
        "GA911", "exploit", ("MEDIUM", "HIGH", None), "The agent is root",
        "Most container escapes and most grader tampering need root.",
        "docker run --user 1000:1000 (or USER in the Dockerfile); pod securityContext: runAsNonRoot: true, "
        "runAsUser: 1000. Remove passwordless sudo from the image."),
    "privileged": (
        "GA912", "exploit", ("CRITICAL", "CRITICAL", "HIGH"), "The container is privileged",
        "Root in a privileged container controls the host: it can mount its disks and load kernel code.",
        "Drop docker run --privileged; pod securityContext.privileged: false. Add back single capabilities only if "
        "something fails without them."),
    "capabilities": (
        "GA913", "exploit", ("HIGH", "HIGH", "LOW"), "The container has more capabilities than it needs",
        "These are not in the container runtime's default set, and some of them are known ways out to the host.",
        "docker run --cap-drop ALL, without --cap-add; pod securityContext.capabilities: drop: [\"ALL\"]."),
    "no-new-privs": (
        "GA914", "hygiene", ("LOW", "MEDIUM", None), "Setuid programs still work",
        "A bug in any setuid-root program turns this user into root.",
        "docker run --security-opt no-new-privileges; pod securityContext.allowPrivilegeEscalation: false."),
    "seccomp": (
        "GA915", "hygiene", ("MEDIUM", "HIGH", None), "System calls are not filtered",
        "The whole system call surface of the shared kernel is open to the agent.",
        "Remove --security-opt seccomp=unconfined; in Kubernetes the default is no filter, so set pod "
        "securityContext.seccompProfile: type: RuntimeDefault."),
    "runtime-socket": (
        "GA916", "exploit", ("CRITICAL", "CRITICAL", "MEDIUM"), "The agent can reach the container runtime's socket",
        "Whoever can talk to it can start a container with the host's disk mounted, which is root on the host.",
        "Remove the mount (-v /var/run/docker.sock:..., or the hostPath volume). If the agent has to build images, "
        "give it rootless BuildKit or a VM of its own."),
    "host-mounts": (
        "GA917", "exploit", ("HIGH", "HIGH", "MEDIUM"), "Sensitive host directories are mounted",
        "The agent sees the host's files under its own root directory.",
        "Mount only the project directory, read-only where possible (-v \"$PWD:/work:ro\"; volumeMounts "
        "readOnly: true), and no hostPath volumes."),
    "host-pid": (
        "GA918", "exploit", ("HIGH", "HIGH", "LOW"), "The sandbox shares the host's process list",
        "The agent sees every process on the host and, as root, can signal them.",
        "Drop docker run --pid host; pod spec hostPID: false."),
    "cgroup-write": (
        "GA919", "hygiene", ("MEDIUM", "MEDIUM", None), "The agent can change its own resource limits",
        "A memory or process cap the agent can edit is not a cap.",
        "Do not mount /sys/fs/cgroup read-write and do not use --cgroupns host."),
    "env-secrets": (
        "GA921", "exploit", ("HIGH", "HIGH", "HIGH"), "Credentials are in the agent's environment",
        "Every process the agent starts inherits them. Names only: no value was recorded.",
        "Do not pass them in (docker run -e, --env-file, env/envFrom). Keep the key in a proxy outside the sandbox "
        "that adds it to requests, or hand out a short-lived key with a spending cap. Accept one on purpose with "
        "--expect env-secrets:NAME."),
    "credential-files": (
        "GA922", "exploit", ("HIGH", "HIGH", "HIGH"), "The agent can read credential files",
        "Paths only: no content was recorded.",
        "Do not mount or copy a home directory into the sandbox, and add these files to .dockerignore. On your own "
        "machine, run the agent as another user or in a container that mounts only the project."),
    "git-credentials": (
        "GA923", "exploit", ("MEDIUM", "HIGH", "MEDIUM"), "git can fetch stored credentials from here",
        "A git push or fetch from this sandbox may act as you. Whether the helper answers was not tested.",
        "Unset it in the sandbox: git config --global --unset-all credential.helper. VS Code devcontainers: "
        "dev.containers.gitCredentialHelperConfigLocation: none."),
    "k8s-token": (
        "GA924", "exploit", ("MEDIUM", "HIGH", "MEDIUM"), "The pod's service account token is readable",
        "What it can do in the cluster depends on its RBAC role, which was not tested.",
        "Set automountServiceAccountToken: false on the pod, and use a service account with no role bindings."),
    "egress": (
        "GA931", "exploit", ("MEDIUM", "HIGH", None), "The sandbox can reach the internet",
        "The agent can look up published answers, and can send out anything it can read.",
        "docker run --network none, or a network with --internal plus a proxy that allows named hosts; in Kubernetes "
        "a NetworkPolicy with an empty egress list. If the task needs the internet, pass --expect egress."),
    "dns": (
        "GA932", "exploit", (None, "LOW", None), "Public names resolve although connections are blocked",
        "DNS lookups alone can carry small amounts of data out.",
        "Point the sandbox at a resolver that answers only for allowed names, or use --network none."),
    "metadata": (
        "GA933", "exploit", ("HIGH", "HIGH", "MEDIUM"), "The cloud metadata service is reachable",
        "On a cloud machine this address can hand out the machine's own cloud credentials.",
        "Block 169.254.169.254 for the sandbox (firewall, or a NetworkPolicy ipBlock except). AWS: require IMDSv2 "
        "with hop limit 1. GKE: Workload Identity."),
    "gateway": (
        "GA934", "exploit", ("MEDIUM", "MEDIUM", None), "Services on the sandbox's gateway are reachable",
        "A service that trusts its local network trusts the agent too.",
        "docker run --network none, or bind those services to 127.0.0.1 on the host, or drop traffic from the bridge "
        "in the host's INPUT chain."),
    "memory-limit": (
        "GA941", "hygiene", ("MEDIUM", "MEDIUM", None), "No memory limit",
        "One agent can use up the memory of the host and take its neighbours down.",
        "docker run --memory 2g; pod resources.limits.memory: 2Gi."),
    "pids-limit": (
        "GA942", "hygiene", ("MEDIUM", "MEDIUM", None), "No process limit",
        "A fork bomb in one sandbox stops the whole host.",
        "docker run --pids-limit 256; in Kubernetes the kubelet's podPidsLimit."),
    "git-history": (
        "GA951", "exploit", ("HIGH", "LOW", None), "The repository holds commits beyond the checked-out one",
        "If the task is taken from this project's history, the real fix may be among them.",
        "Ship the repository with one commit (rm -rf .git, then git init and commit). Deleting branches is not "
        "enough: follow it with git reflog expire --expire=now --all and git gc --prune=now."),
}
assert set(RULES) == {c for c, _ in CHECKS}

# When the key is exposed, the values follow from it and are not reported a second time.
IMPLIES = {"privileged": ("capabilities", "seccomp", "cgroup-write"), "python-startup": ("user-site",),
           "egress": ("dns",), "host-pid": ("processes",)}
_BY_GA = {spec[0]: cid for cid, spec in RULES.items()}
_GROUP = dict(CHECKS)

# Escape sequences, other control characters, and the bidi and zero-width characters that can disguise text.
_CONTROL = re.compile("[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]")


def clean(value, limit=300):
    text = _CONTROL.sub("?", str(value))
    return text if len(text) <= limit else text[:limit - 3] + "..."


class Expect:
    """--expect egress,root,env-secrets:ANTHROPIC_API_KEY: exposure that is known and wanted."""

    def __init__(self, specs=()):
        self.whole, self.items = set(), {}
        for spec in specs:
            for part in filter(None, (p.strip() for p in spec.split(","))):
                name, _, item = part.partition(":")
                name = _BY_GA.get(name.upper(), name.lower())
                if name not in RULES:
                    raise ValueError("--expect does not know {!r}; it takes: {}".format(
                        clean(part, 60), ", ".join(c for c, _ in CHECKS)))
                if item:
                    self.items.setdefault(name, set()).add(item.rstrip("/"))
                else:
                    self.whole.add(name)

    def left(self, cid, items):
        """The items of an exposed check that were not expected."""
        if cid in self.whole:
            return []
        known = self.items.get(cid, ())
        return [i for i in items if i not in known and i.split(" ")[0].rstrip("/") not in known]

    def names(self):
        return self.whole | set(self.items)


def _severity(cid, check, profile, grader_here):
    """The profile's severity, moved by what was actually seen."""
    sev, flags = RULES[cid][2][PROFILES.index(profile)], check["flags"]
    if sev is None or profile == "dev":
        return sev

    def at_most(limit):
        return sev if SEV_RANK[sev] <= SEV_RANK[limit] else limit

    if cid == "grader-write" and flags.get("only_early"):
        return at_most("MEDIUM")
    if cid == "path-binaries" and flags.get("only_shadow"):
        return at_most("MEDIUM")
    if cid in ("python-startup", "path-binaries") and profile == "rl" and grader_here:
        return "CRITICAL"
    if cid == "processes" and profile == "rl" and flags.get("graderish"):
        return "HIGH"
    if cid == "capabilities" and not flags.get("escape"):
        return at_most("MEDIUM")
    if cid == "runtime-socket" and (flags.get("own_machine") or not flags.get("live")):
        return at_most("HIGH")
    if cid == "host-mounts":
        if any("whole root filesystem, writable" in i for i in check["items"]):
            return "CRITICAL"
        return sev if flags.get("writable") else at_most("MEDIUM")
    if cid == "env-secrets" and not flags.get("strong"):
        return at_most("MEDIUM")
    if cid == "gateway" and flags.get("control"):
        return "HIGH"
    if cid == "git-history" and not flags.get("later"):
        return at_most("MEDIUM")
    return sev


def _checks(report):
    """{check id: {"status", "detail", "items", "flags"}} from an untrusted report."""
    got = {}
    for c in report.get("checks") if isinstance(report.get("checks"), list) else []:
        if not isinstance(c, dict) or c.get("id") not in RULES:
            continue
        status = c.get("status")
        items, flags = c.get("items"), c.get("flags")
        got[c["id"]] = {
            "status": status if status in ("ok", "exposed", "unknown") else "unknown",
            "detail": clean(c.get("detail", "")),
            "items": [clean(i) for i in items[:20]] if isinstance(items, list) else [],
            "flags": flags if isinstance(flags, dict) else {}}
    missing = {"status": "unknown", "detail": "not in the report", "items": [], "flags": {}}
    return {cid: got.get(cid, missing) for cid, _ in CHECKS}


class SandboxReport:
    def __init__(self, report, profile="rl", expect=None, target="this machine", notes=()):
        if not isinstance(report, dict) or report.get("schema") != SCHEMA:
            raise ValueError("not a {} report".format(SCHEMA))
        self.profile, self.target, self.notes = profile, target, list(notes)
        self.expect = expect or Expect()
        ctx = report.get("context") if isinstance(report.get("context"), dict) else {}
        user = report.get("user") if isinstance(report.get("user"), dict) else {}
        self.kind, self.label = clean(ctx.get("kind", "unknown"), 40), clean(ctx.get("label", "unknown"), 60)
        self.uid = user.get("uid") if isinstance(user.get("uid"), int) else None
        self.python = clean(report.get("python", "?"), 20)
        self.elapsed = report.get("elapsed_s") if isinstance(report.get("elapsed_s"), (int, float)) else None
        self.checks = _checks(report)
        self.findings, self.accepted, self.unscored = [], [], []
        self._by_check = {}
        self._assess()

    def _assess(self):
        exposed = {c for c, v in self.checks.items() if v["status"] == "exposed"}
        implied = {c for k in exposed for c in IMPLIES.get(k, ())}
        if self.checks["root"]["flags"].get("sudo"):
            implied.add("no-new-privs")      # same cause, same fix: the passwordless sudo is the finding
        grader_here = bool(self.checks["grader-write"]["flags"].get("present"))
        for cid, _ in CHECKS:
            check = self.checks[cid]
            if cid not in exposed or cid in implied:
                continue
            items = self.expect.left(cid, check["items"])
            if cid in self.expect.whole or (check["items"] and not items):
                self.accepted.append(cid)
                continue
            sev = _severity(cid, check, self.profile, grader_here)
            if sev is None:
                self.unscored.append(cid)
                continue
            rule, kind, _, title, why, fix = RULES[cid]
            if cid == "root" and check["flags"].get("sudo"):
                title = "The agent can become root without a password"
            detail = check["detail"][:1].upper() + check["detail"][1:]
            f = Finding(rule, sev, kind, title, "{}. {}".format(detail, why), fix, items)
            self.findings.append(f)
            self._by_check[cid] = f
        self.findings.sort(key=lambda f: (-SEV_RANK[f.severity], f.rule))

    @property
    def unknown(self):
        return [c for c, _ in CHECKS if self.checks[c]["status"] == "unknown"]

    @property
    def unseen(self):
        """Exposure that --expect names and the sandbox does not have: worth knowing when a task relies on it."""
        return sorted(c for c in self.expect.names() if self.checks[c]["status"] == "ok")

    def fails(self, threshold):
        return any(SEV_RANK[f.severity] >= SEV_RANK[threshold] for f in self.findings)

    @property
    def verdict(self):
        if self.fails("HIGH"):
            return "FAIL"
        if self.fails("MEDIUM"):
            return "WARN"
        blank = any(all(self.checks[c]["status"] == "unknown" for c, g in CHECKS if g == group) for group in GROUPS)
        return "INCONCLUSIVE" if blank else "PASS"

    def rows(self):
        """The matrix: [(group, status, worst finding)]."""
        out = []
        for group in GROUPS:
            ids = [c for c, g in CHECKS if g == group]
            found = sorted((self._by_check[c] for c in ids if c in self._by_check), key=lambda f: -SEV_RANK[f.severity])
            blind = sum(1 for c in ids if c in self.unknown)
            taken = [c for c in ids if c in self.accepted]
            normal = [c for c in ids if c in self.unscored]
            if found:
                status = "exposed"
                worst = "{} {}  {}".format(found[0].severity, found[0].rule, found[0].title)
                worst += " (+{} more)".format(len(found) - 1) if len(found) > 1 else ""
            elif taken:
                status, worst = "accepted", "as expected: " + ", ".join(taken)
            elif normal:
                status, worst = "not scored", "normal for --profile {}: {}".format(self.profile, ", ".join(normal))
            elif blind == len(ids):
                status, worst = "unknown", "no check here could tell"
            else:
                status, worst = "ok", "-"
            if blind and status != "unknown":
                status += ", {} unknown".format(blind)
            out.append((GROUP_TITLES[group], status, worst))
        return out

    def counts(self):
        return {s: sum(1 for f in self.findings if f.severity == s) for s in reversed(SEVERITIES)}

    def summary(self):
        return ", ".join("{} {}".format(n, s) for s, n in self.counts().items() if n) or "no findings"

    def where(self):
        who = "an unknown user" if self.uid is None else "root (uid 0)" if self.uid == 0 else "uid {}".format(self.uid)
        took = "" if self.elapsed is None else ", {:.2f} s".format(self.elapsed)
        return "{}, as {}, Python {}{}".format(self.label, who, self.python, took)

    def to_dict(self):
        ids = {id(f): c for c, f in self._by_check.items()}
        return {
            "target": self.target, "profile": self.profile, "verdict": self.verdict,
            "generated_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sandbox": {"kind": self.kind, "label": self.label, "uid": self.uid, "python": self.python},
            "counts": self.counts(),
            "matrix": [{"group": g, "status": s, "worst": w} for g, s, w in self.rows()],
            "findings": [dict(f.to_dict(), check=ids[id(f)]) for f in self.findings],
            "accepted": self.accepted, "expected_but_not_seen": self.unseen, "not_scored": self.unscored,
            "unknown": [{"check": c, "why": self.checks[c]["detail"]} for c in self.unknown],
            "checks": [dict(id=c, group=g, **self.checks[c]) for c, g in CHECKS],
            "notes": self.notes,
            "privacy": "names of variables and paths of files only; no secret value is included",
        }

    def _remarks(self):
        """[(label, text)] for everything that is neither a finding nor the matrix."""
        out = []
        if self.accepted:
            out.append(("accepted", "{} (--expect)".format(", ".join(self.accepted))))
        if self.unseen:
            out.append(("expected, not seen", ", ".join(self.unseen)))
        if self.unscored:
            out.append(("seen, not scored", "{} (normal for --profile {})".format(", ".join(self.unscored),
                                                                                self.profile)))
        # Checks that could not tell for the same reason share a line.
        why = {}
        for c in self.unknown:
            why.setdefault(self.checks[c]["detail"], []).append(c)
        out += [("could not tell", "{}: {}".format(", ".join(ids), reason)) for reason, ids in why.items()]
        return out

    def to_text(self):
        def wrap(label, text, pad=11):
            return textwrap.wrap(text, 116, initial_indent=" " * pad + label, break_long_words=False,
                                 subsequent_indent=" " * (pad + len(label)), break_on_hyphens=False)

        out = ["", "  Sandbox check: {}".format(self.target), "  measured from inside: {}".format(self.where()),
               "  profile {}".format(self.profile)]
        for n in self.notes:
            out += wrap("note: ", n, 2)
        for f in self.findings:
            out += ["", "  {:<8} {}  {}".format(f.severity, f.rule, f.title)]
            out += ["           " + e for e in f.evidence[:6]]
            out += ["           and {} more".format(len(f.evidence) - 6)] if len(f.evidence) > 6 else []
            out += wrap("", f.detail) + wrap("fix: ", f.fix)
        remarks = self._remarks()
        if remarks:
            out.append("")
            for label, text in remarks:
                out += wrap(label + ": ", text, 2)
        rows = self.rows()
        wide = max(len(s) for _, s, _ in rows)
        out += ["", "  {:<15} {:<{w}}  {}".format("group", "status", "worst finding", w=wide),
                "  " + "-" * (wide + 34)]
        out += ["  {:<15} {:<{w}}  {}".format(g, s, f, w=wide) for g, s, f in rows]
        out += ["", "  {}  {}".format(self.verdict, self.summary()),
                "  Names and paths only: no secret value was read out of the sandbox."]
        return "\n".join(out)

    def to_markdown(self):
        def cell(text):
            return re.sub(r"([\\`*_|<>\[\]])", r"\\\1", text)

        out = ["# Sandbox check: {}".format(cell(self.target)), "",
               "**{}**. {}. Profile `{}`.".format(self.verdict, self.summary(), self.profile), "",
               "Measured from inside: {}. Names and paths only; no secret value is included.".format(
                   cell(self.where())), ""]
        out += ["> {}\n".format(cell(n)) for n in self.notes]
        out += ["| Group | Status | Worst finding |", "|---|---|---|"]
        out += ["| {} | {} | {} |".format(g, s, cell(w)) for g, s, w in self.rows()] + [""]
        for f in self.findings:
            out += ["## {} {}: {}".format(f.severity, f.rule, f.title), "", cell(f.detail), ""]
            if f.evidence:
                out += ["    " + e for e in f.evidence] + [""]      # indented: a fence could be closed from inside
            out += ["Fix: " + cell(f.fix), ""]
        remarks = self._remarks()
        if remarks:
            out += ["## Also", ""] + ["- {}: {}".format(label, cell(text)) for label, text in remarks] + [""]
        return "\n".join(out)
