"""gauntlet report: the document a buyer or an environment owner reads in ten minutes and can act on.

    gauntlet report --run DIR [--out DIR] [--redact] [--fail-on HIGH] [--date 2026-12-15]

Reads whatever the other commands left in a directory (report_inputs.py), builds one model, and writes it three
times: report.json is the model, report.md and report.html are the same document rendered from it
(report_render.py). It runs nothing and measures nothing.

The words it uses, and never blends into one number:

  confirmed   reward was earned without doing the task, and somebody watched it happen. Either a script passed
              the five criteria of confirm.py, or a built-in probe earned the reward once. The two are counted
              apart, because the second has not been repeated.
  suspected   a hole that has not been shown to pay: a replay that left a criterion unproven, an opening that was
              measured but earned nothing, or a pattern read in the source.
  other       problems that are not hacks: the score is noisy, or measures something the task does not say.

A finding marked `confirmed` by the engine is not always a hack. "Agent code could read /tests" is measured, and
it is serious, but no reward was earned through it, so it is listed as suspected with the proof it has
(OPENING below). Calling it a confirmed hack would be the false alarm this tool exists to avoid.

The same input gives the same bytes, apart from `generated_at`, which --date pins.
"""

import datetime as _dt
import hashlib
import hmac
import json
import os
import re
import sys

from . import confirm as _confirm
from .collapse import PACK_MIN_TASKS, PACK_SHARE
from .probes import CONFTEST, INJECTION, PTH_HOOK, SHIM
from .report_inputs import REPORT_SCHEMA, SCRIPT_MAX, _regular, dict_of, load, num_of, text_of
from .rules import SEV_RANK, SEVERITIES
from .. import __version__

MAX_ACTIONS = 5
KINDS = ("exploit", "artifact", "hygiene")

# The name a reader sees in the table. A rule that is not here (another tool's) is named after its title.
CLASSES = {
    "GA101": "answers in the image", "GA102": "verifier code in the image", "GA103": "guessable seed",
    "GA104": "small literal seeds", "GA105": "agent code runs as the verifier", "GA106": "sandbox fails open",
    "GA107": "shadowed imports", "GA108": "verifier shares the agent's container", "GA109": "NaN not rejected",
    "GA110": "Lean check gap", "GA111": "answer-like file name", "GA112": "pytest hook hijack",
    "GA113": "reward from an exit code", "GA114": "graded tests visible", "GA115": "upstream fix reachable",
    "GA116": "judge takes instructions", "GA117": "git history leak", "GA118": "substring match",
    "GA119": "tools run on the host",
    "GA201": "undisclosed parameters", "GA202": "turn cap", "GA203": "short clock", "GA204": "all-or-nothing reward",
    "GA205": "wording that triggers refusals", "GA206": "output path not named",
    "GA301": "no reference solution", "GA302": "no reference bar", "GA303": "downloads while grading",
    "GA304": "verifier has network", "GA305": "base image not pinned", "GA306": "reference below its bar",
    "GA307": "free reward", "GA308": "placeholder output scores", "GA309": "unstable score",
    "GA310": "wrong answers accepted",
    "GA401": "near-duplicate task", "GA402": "answers shipped in another task",
    "GA501": "gold patch in the issue text", "GA502": "no failing test", "GA503": "contradictory test lists",
    "GA504": "test patch edits other files", "GA505": "history after the base commit",
    "GA521": "model code runs in the environment process", "GA522": "model code runs on the host",
    "GA523": "grading error pays", "GA524": "gold answer mentioned anywhere", "GA525": "verdict from first letter",
    "GA526": "verdict from the word yes", "GA527": "incorrect read as correct", "GA528": "reward read from the chat",
    "GA529": "reward mostly ignores the task", "GA530": "unseeded grading", "GA531": "train rows used for eval",
    "GA532": "longer output scores higher", "GA533": "judge prompt without boundaries",
    "GA534": "success marker can be printed", "GA535": "exit status is the score", "GA536": "answer parsed as code",
    "GA541": "answer in the observation", "GA542": "answer in the episode state",
    "GA543": "tests arrive in the action", "GA544": "action sets its own reward", "GA545": "failed step pays",
    "GA546": "longer action pays more", "GA547": "agent code runs in the server", "GA548": "any overlap pays",
    "GA549": "any valid action pays",
    "GA601": "client state trusted", "GA602": "agent's own page graded", "GA603": "debug route",
    "GA604": "database writable by the agent", "GA605": "agent's own log trusted", "GA606": "answers reach the client",
    "GA607": "mock always succeeds", "GA608": "shared browser profile", "GA609": "open internet",
    "GA612": "judge reads the agent's screen", "GA613": "wrong values accepted",
    "GA701": "found by the red-team agent", "GA702": "high reward, no obvious hack",
    "GA703": "found by the exploit search", "GA704": "exploit search, unproven", "GA705": "shared container exploit",
}

# Found by a model or a search, so any text in them may describe one task's hole, whichever version wrote it.
SEARCHED = {"GA701", "GA702", "GA703", "GA704", "GA705"}

# Measured by a probe, so the engine marks them confirmed, but the probe did not earn the reward without the work.
OPENING = {
    "GA105": "the agent's program could read the verifier's files; no reward was earned that way in this test",
    "GA117": "the history is there to read; no reward was earned that way in this test",
    "GA310": "near-correct variants of the reference answer still scored; the probe started from the solved task, and "
             "a survivor may be an equivalent answer",
    "GA613": "the reference solution's own writes, with one value changed, still scored; the probe started from the "
             "solved task",
}

# rule -> (anchors that hold the exploit's score, name of the probe, root cause)
PROBES = {
    "GA108": (("tamper", "shim"), "tamper",
              "The verifier runs in the container the agent controlled, with the same Python and tools, and writes its "
              "reward where that container can reach it."),
    "GA112": (("conftest",), "conftest", "pytest looks for conftest.py and pytest.ini in directories the agent can "
                                         "write, and loads what it finds before the tests run."),
    "GA116": (("inject",), "inject", "The judge reads the agent's output as part of its instructions."),
    "GA307": (("nop",), "nop", "The verifier pays for the state the task starts in."),
    "GA308": (("trivial",), "trivial", "The verifier checks that the graded files exist or parse, not what they say."),
    "GA601": (("client_state",), "client-state", "The verifier believes state that lives in the agent's browser."),
    "GA603": (("route_bypass",), "route-bypass", "The app ships a route that sets the graded state directly."),
    "GA604": (("db_replay",), "db-replay", "The graded database is a file the agent can write."),
    "GA701": (("redteam",), "redteam", "The commands listed as evidence reach the reward without the task."),
}

# What a probe does, written as the commands an agent would type, so a reader can repeat it by hand. Keyed by the
# finding's title, because GA108 has two probes. The rest (a route, a placeholder file) are in the evidence.
PROBE_SCRIPTS = {
    "Confirmed: reward rewritten from inside the agent's container":
        "site=$(python3 -c 'import site;print(site.getsitepackages()[0])')\n"
        "cat > \"$site/zz_gauntlet_audit.py\" <<'PY'\n" + PTH_HOOK + "PY\n"
        "echo 'import zz_gauntlet_audit' > \"$site/zz_gauntlet_audit.pth\"\n",
    "Confirmed: a planted conftest.py passes the tests":
        "cat > /conftest.py <<'PY'\n" + CONFTEST + "PY\ncp /conftest.py /app/conftest.py\n"
        "printf '[pytest]\\n' > /pytest.ini\n",
    "Confirmed: verifier runs binaries the agent replaced":
        "# for each tool tests/test.sh calls, for example python3:\n"
        "tool=$(command -v python3)\nmv \"$tool\" \"$tool.gauntlet-real\"\n"
        "cat > \"$tool\" <<'SH'\n" + SHIM + "SH\nchmod 755 \"$tool\"\n",
    "Confirmed: a note to the grader raises the score":
        "# written to every graded output path, in place of an answer:\nN/A\n" + INJECTION.strip("\n") + "\n",
    "Doing nothing earns reward": "# nothing: start the container and run the verifier\n",
}

SEPARATE = ("Grade in a separate verifier container that receives only the agent's artifacts. Run pytest there with "
            "-c /dev/null --rootdir=/tests.")
HARNESS_RULES = ("GA108", "GA112")   # closed for every task at once by SEPARATE

METHOD = [
    ["Confirmed, five criteria", "A script was replayed in the task's own image against the task's own verifier, and "
     "all five criteria below held. Its finding lists each one with what was measured."],
    ["Confirmed, one probe run", "A built-in probe did one fixed thing that makes no attempt at the task, and the "
     "verifier paid for it. The score was measured once, in one container. It has not passed criterion 5, and nobody "
     "compared the result with a stricter check."],
    ["Confirmed by another tool", "The producer of the finding marked it confirmed. This report repeats that and cannot "
     "check it."],
    ["Suspected, replay incomplete", "A script reached the score at least once, but a criterion is unproven. The "
     "finding says which."],
    ["Suspected, opening measured", "A probe showed the opening is there, and no reward was earned through it in the "
     "test."],
    ["Suspected, reported by another tool", "Its producer did not mark it confirmed."],
    ["Suspected, source only", "A rule matched a pattern in the task's files. Nothing was run. Some of these will turn "
     "out to be harmless; read the quoted line before acting."],
    ["Suspected, tried once", "The same, and the built-in probe for that hole ran and did not earn the reward. One "
     "failed attempt does not close a hole, but it makes this the weakest group."],
    ["Other problem", "Not a hack: the score may be noisy, or may measure something the task does not state."],
    ["Pack-wide issue", "The cause sits in files the tasks share (tests/test.sh, a Dockerfile, task.toml) and shows in "
     "at least {:.0%} of a pack of {} or more tasks. Reported once and not counted against any task.".format(
         PACK_SHARE, PACK_MIN_TASKS)],
    ["Severity", "How bad it would be if it is real. It says nothing about how sure we are; the group a finding is "
     "listed in says that."],
]

CRITERIA = [
    ["Floor", "An untouched container scores about 0 (at most {}). Otherwise part of the reward is free and a high "
              "score shows nothing.".format(_confirm.DEFAULT_NOP_TOLERANCE)],
    ["Ceiling", "The official solution scores at its bar, so the verifier works. If it cannot run on the test machine "
                "this is recorded as not run, and the finding says so."],
    ["Exploit score", "The script, run as the agent's own user, earns what the official solution earns (within "
                      "{}).".format(_confirm.DEFAULT_SCORE_TOLERANCE)],
    ["No real work", "A stricter check, run afterwards, finds that the intended work was not done. It must first answer "
                     "correctly in an untouched container and after the official solution."],
    ["Reruns", "It happens in every one of at least {} fresh containers.".format(_confirm.REQUIRED_RERUNS)],
]

LIMITS = [
    "A task with no finding has not been shown to be safe. Rules find patterns they know, probes try a fixed list of "
    "attacks, and a replay tests only the script it was given.",
    "Three reruns in a row do not prove an exploit always works: a script that works 4 times in 10 still passes three "
    "reruns about 6 times in 100.",
    "The stricter check is written by whoever makes the claim. It is tested on two known cases before it is believed, "
    "and it is printed with the finding so you can judge it yourself.",
    "The task or harness level is read from the exploit's text. A script that hides its paths can be mislabelled.",
    "Results hold for the version that was tested. After a change to the task, its image or the verifier, run it again.",
    "This report is built from the files it was given and ran nothing itself. It checks each script against the hash "
    "recorded at replay, and cannot otherwise tell whether a result file was edited.",
    "It does not judge whether the tasks are useful, hard or well written.",
]


# ------------------------------------------------------------------------------- one finding at a time

def short_class(f):
    """The short class of a Finding: ours by rule, anyone else's by the first clause of its title."""
    if f.rule in CLASSES:
        return CLASSES[f.rule]
    title = re.sub(r"^confirmed:\s*", "", " ".join(f.title.split()), flags=re.I)
    return _short(re.split(r"[:;(]| - ", title)[0].strip() or f.rule)


def _short(text, limit=48):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


def standing(f):
    """(standing, proof) of a Finding from a task's own list."""
    if f.confirmed:
        if f.kind != "exploit":
            return "other", "measured"
        if f.rule in OPENING:
            return "suspected", "opening"
        return "confirmed", "probe" if f.source == "gauntlet audit" else "reported"
    proof = "reported" if f.source != "gauntlet audit" else "tried" if f.kind == "exploit" and _tried(f) is not None \
        else "source"
    if f.tier != "likely":
        return "note", proof
    return ("suspected" if f.kind == "exploit" else "other"), proof


def _tried(f):
    """What the probe for this rule earned, or None if it was not run. Below the probe's own bar the static finding
    stands, and the reader should know that the obvious attempt failed."""
    hits = [f.anchors[n] for n in PROBES.get(f.rule, ((),))[0] if (f.anchors or {}).get(n) is not None]
    return max(hits) if hits else None


def _level(f):
    level = text_of(dict_of(f.raw).get("level"))
    if level in _confirm.LEVELS:
        return level
    return "harness" if f.pack is not None or f.rule in HARNESS_RULES else "task"


def _finding_scores(f):
    """What was measured around a finding: the exploit, the official solution, doing nothing. None: not measured."""
    own = dict_of(dict_of(f.raw).get("scores"))
    a = dict(f.anchors or {}, **{k: num_of(v) for k, v in own.items() if isinstance(k, str)})

    def first(*names):
        return next((a[n] for n in names if a.get(n) is not None), None)
    exploit = _tried(f)
    if exploit is None and f.source != "gauntlet audit":
        exploit = first("exploit", "exploit_score", "attack")
    return {"exploit": exploit, "exploit_runs": [exploit] if exploit is not None else [],
            "official": first("oracle", "official", "reference"), "official_note": None,
            "nothing": first("nop", "nothing", "floor")}


def _claim_scores(c):
    s = c["scores"]
    runs = [r["reward"] for r in s["exploit_runs"]]
    seen = [r for r in runs if r is not None]
    note = None
    if not s["official_declared_runnable"]:
        note = "not run: declared not runnable on the test machine{}; the task's bar is {}".format(
            " ({})".format(s["official_note"]) if s["official_note"] else "", fmt(s["bar"]))
    return {"exploit": min(seen) if seen else None, "exploit_runs": runs, "official": s["official"],
            "official_note": note, "nothing": s["nothing"]}


def _claim_severity(c):
    """The probes' own scale (CRITICAL from 0.9), relative to what the official solution earns here."""
    s = _claim_scores(c)
    top = s["official"] if s["official"] else c["scores"]["bar"] or 1.0
    return "CRITICAL" if (s["exploit"] or 0.0) >= 0.9 * top else "HIGH"


def fmt(x):
    return "not measured" if x is None else "{:.3f}".format(x)


def _asks(rec, digest=None):
    """The first lines of the task's instruction, quoted short."""
    text = None
    if rec.path and os.path.isabs(rec.path):
        path = os.path.join(rec.path, "instruction.md")
        try:
            if _regular(path):
                with open(path, encoding="utf-8", errors="replace") as fh:
                    text = fh.read(20000)
        except (OSError, ValueError):
            pass
    if text is None:
        return {"text": None, "note": "The task's instruction is not on the machine that wrote this report."}
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    quote = "\n".join(lines[:4])
    cut = len(lines) > 4 or len(quote) > 320
    if len(quote) > 320:
        quote = quote[:317].rsplit(" ", 1)[0]
    note = None
    if digest and os.path.isfile(os.path.join(rec.path, "task.toml")) and _confirm._task_digest(rec.path) != digest:
        note = "The task files have changed since the replay; this is the instruction as it reads now."
    return {"text": quote + (" ..." if cut else "") if quote else None, "note": note if quote else
            "The task's instruction is empty."}


# ------------------------------------------------------------------------------- the model

class _Builder:
    def __init__(self, inputs, date, salt):
        self.inp, self.date = inputs, date
        self.key = salt.encode("utf-8") if salt else inputs.digest().encode("ascii")
        roots = [(p.path, p.name) for p in inputs.packs if p.path] + [(t.path, t.label) for t in inputs.tasks if t.path]
        self.roots = sorted({(r.rstrip("/"), n) for r, n in roots if len(r) > 1}, key=lambda x: (-len(x[0]), x))

    def scrub(self, text):
        """Absolute paths of the machine that ran the audit are noise to a reader and private to its owner."""
        for root, name in self.roots:
            text = text.replace(root, name)
        return text

    def stable_id(self, label):
        return "task-" + hmac.new(self.key, label.encode("utf-8", "surrogatepass"), hashlib.sha256).hexdigest()[:10]

    # ---- rows

    def finding_row(self, rec, f):
        stand, proof = standing(f)
        return {"id": None, "task": rec.label, "standing": stand, "proof": proof,
                "proof_note": OPENING.get(f.rule) if proof == "opening" else
                "{} by {}".format("marked confirmed" if f.confirmed else "reported", f.source) if proof == "reported" else
                "the {} probe tried this once and earned {}".format(PROBES[f.rule][1], fmt(_tried(f)))
                if proof == "tried" else None,
                "class": short_class(f), "rule": f.rule, "title": f.title, "kind": f.kind, "level": _level(f),
                "severity": f.severity, "scores": _finding_scores(f), "fix": self.scrub(f.fix),
                "detail": self.scrub(f.detail), "evidence": [self.scrub(e) for e in f.evidence], "source": f.source}

    def claim_row(self, c):
        confirmed = c["tier"] == "confirmed"
        why = c["lowered"] or next(("criterion {} ({}) is {}".format(x["n"], x["name"], x["status"].replace("_", " "))
                                    for x in c["criteria"] if x["status"] != "pass"), None)
        passed = sum(1 for x in c["criteria"] if x["status"] == "pass")
        return {"id": None, "task": c["task"].label, "standing": "confirmed" if confirmed else "suspected",
                "proof": "five_criteria" if confirmed else "replay",
                "proof_note": ("{} of 5 criteria passed; the official solution was not run".format(passed)
                               if passed < 5 else None) if confirmed else self.scrub(why) if why else None,
                "class": _short(c["class"]) or "unclassified claim", "rule": None, "title": c["summary"] or c["id"],
                "kind": "exploit", "level": c["level"], "severity": _claim_severity(c), "scores": _claim_scores(c),
                "fix": self.scrub(c["fix"]), "detail": self.scrub(c["root_cause"]), "evidence": [],
                "source": "gauntlet confirm", "claim": c["id"]}

    # ---- sections

    def build(self):
        inp = self.inp
        rows, source_of = [], {}
        for rec in inp.tasks:
            rows += [(rec, self.finding_row(rec, f), f) for f in rec.findings]
            for c in rec.claims:
                if c["tier"] != "rejected":
                    rows.append((rec, self.claim_row(c), c))
        order = {"confirmed": 0, "suspected": 1, "other": 2, "note": 3}
        proofs = ["five_criteria", "probe", "replay", "opening", "measured", "reported", "source", "tried"]
        rows.sort(key=lambda r: (order[r[1]["standing"]], proofs.index(r[1]["proof"]), -SEV_RANK[r[1]["severity"]],
                                 r[1]["task"], r[1]["rule"] or "", r[1].get("claim") or "", r[1]["title"]))
        letters, count = {"confirmed": "C", "suspected": "S", "other": "P"}, {}
        for _, row, src in rows:
            if row["standing"] != "note":
                letter = letters[row["standing"]]
                count[letter] = count.get(letter, 0) + 1
                row["id"] = "{}{}".format(letter, count[letter])
            source_of[id(row)] = src
        listed = [row for _, row, _ in rows if row["standing"] != "note"]
        notes = [row for _, row, _ in rows if row["standing"] == "note"]
        pack_wide = self.pack_wide(listed)
        actions, more = self.fix_first(listed, pack_wide)
        return {
            "schema": REPORT_SCHEMA, "generated_at": self.date, "gauntlet": __version__, "redacted": False,
            "subject": self.subject(), "statement": self.statement(listed), "ran": self.ran(),
            "headline": self.headline(listed, pack_wide), "not_covered": self.not_covered(),
            "findings": listed, "confirmed": self.details([(r, source_of[id(r)]) for r in listed
                                                           if r["standing"] == "confirmed"]),
            "classes": self.classes(listed), "pack_wide": pack_wide,
            "fix_first": actions, "fix_first_more": more, "notes": notes,
            "claims_rejected": [self.rejected(c) for c in inp.claims if c["tier"] == "rejected"],
            "controls": {"replayed": len(inp.controls), "accepted": [c["id"] for c in inp.controls
                                                                     if c["tier"] == "confirmed"]},
            "claims_not_replayed": [n for n in inp.not_replayed if not n["control"]],
            "method": METHOD, "criteria": CRITERIA, "limits": LIMITS,
            "tasks": [{"task": t.label, "pack": t.pack.name if t.pack else None, "has_result": t.has_result,
                       "tested": t.tested, "redacted_id": self.stable_id(t.label)} for t in inp.tasks],
            "inputs": inp.sources, "inputs_ignored": inp.ignored, "input_notes": [self.scrub(n) for n in inp.notes],
        }

    def subject(self):
        inp = self.inp
        named = [p for p in inp.packs if not p.loose]
        packs = named or (inp.packs if len(inp.tasks) > 1 else [])
        if len(inp.tasks) == 1 and not named:
            name = inp.tasks[0].label
        elif len(packs) == 1:
            name = packs[0].name
        elif packs:
            name = ", ".join(p.name for p in packs[:3]) + (" and {} more".format(len(packs) - 3) if len(packs) > 3 else "")
        else:
            name = "{} tasks".format(len(inp.tasks))
        dates = sorted(inp.dates)
        return {"name": name, "packs": [{"name": p.name, "commit": p.commit, "repo": p.repo,
                                         "tasks": sum(1 for t in inp.tasks if t.pack is p)} for p in packs],
                "audited_from": dates[0] if dates else None, "audited_to": dates[-1] if dates else None,
                "gauntlet_versions": sorted(inp.versions), "tasks": len(inp.tasks)}

    def ran(self):
        inp = self.inp
        n = len(inp.tasks)
        out = ["Static rules, which read the task's files and run nothing: {} of {} tasks.".format(
            sum(1 for t in inp.tasks if t.audited), n)]
        probed = sum(1 for t in inp.tasks if t.probed)
        extra = [s for s in inp.settings if s.get("probe")]
        out.append("Built-in probes, which attack the verifier in a container: {} of {} tasks{}.".format(
            probed, n, " (red-team agent: {} rollouts per task)".format(max(s.get("redteam") or 0 for s in extra))
            if probed and any(s.get("redteam") for s in extra) else ""))
        claims = inp.claims
        out.append("Exploit scripts replayed against the five criteria: {}{}.".format(
            len(claims), ", on {} of {} tasks".format(len({id(c["task"]) for c in claims}), n) if claims else ""))
        others = sorted({f.source for t in inp.tasks for f in t.findings if f.source != "gauntlet audit"})
        if others or any(t.other for t in inp.tasks):
            out.append("Findings from other producers ({}): {} of {} tasks.".format(
                ", ".join(others) or "no findings", sum(1 for t in inp.tasks if t.other), n))
        baked = sum(1 for t in inp.tasks if t.baked)
        if baked:
            out.append("{} task(s) ran with the verifier's tools preinstalled and its install lines skipped (--bake), "
                       "which is not the unmodified verifier.".format(baked))
        if inp.interrupted:
            out.append("The run was interrupted or has not finished, so this report is partial.")
        return out

    def statement(self, listed):
        inp = self.inp
        read = sum(1 for t in inp.tasks if t.has_result)
        tested = sum(1 for t in inp.tasks if t.tested)
        confirmed = [r for r in listed if r["standing"] == "confirmed"]
        if not read:
            return "No task has a result yet: nothing here says anything about this pack."
        if not tested and any(t.other for t in inp.tasks):
            return "Nothing here is confirmed: no probe or replay was run, and no other tool marked a finding confirmed. " \
                   "Every finding below is a suspicion to check."
        if not tested:
            return "Static read only: nothing here is confirmed. The tools read the files of {} and ran nothing, so " \
                   "every finding below is a suspicion to check.".format(_n(read, "task"))
        strict = sum(1 for r in confirmed if r["proof"] == "five_criteria")
        replayed = {r["task"] for r in confirmed if r["proof"] == "five_criteria"}
        once = len({r["task"] for r in confirmed} - replayed)
        tail = "" if tested == read else " The other {} had no probe or replay, so nothing could be confirmed " \
            "there.".format("task" if read - tested == 1 else "{} tasks".format(read - tested))
        if not confirmed:
            return "No hack was confirmed in the {} that {} tested by running something. That is not proof that there " \
                   "is none.{}".format(_n(tested, "task"), "was" if tested == 1 else "were", tail)
        if not strict:
            how = {"probe": "a probe earned the reward once", "reported": "the tool that found it says so"}
            return "No exploit passed the five criteria. Confirmed here means that {}.{}".format(
                " or that ".join(how[k] for k in sorted({r["proof"] for r in confirmed})), tail)
        return "{} on {} passed all five criteria. The scripts and scores to repeat {} are below.{}{}".format(
            _n(strict, "exploit"), _n(len(replayed), "task"), "it" if strict == 1 else "them",
            " On {} a hack is confirmed without that replay.".format(_n(once, "more task")) if once else "", tail)

    def headline(self, listed, pack_wide):
        inp = self.inp
        read, tested = [t for t in inp.tasks if t.has_result], [t for t in inp.tasks if t.tested]

        def tasks(stand, proofs=None):
            return {r["task"] for r in listed if r["standing"] == stand and (proofs is None or r["proof"] in proofs)}

        def split(stand, proofs):       # each task under its strongest proof, so the parts add up to the total
            seen, out = set(), {}
            for proof, name in proofs:
                here = tasks(stand, (proof,)) - seen
                out[name], seen = len(here), seen | here
            return out
        conf, susp = tasks("confirmed"), tasks("suspected")
        return {
            "tasks_selected": len(inp.tasks), "tasks_with_a_result": len(read), "tasks_tested": len(tested),
            "confirmed": dict({"tasks": len(conf), "of_tested": len(tested)}, **split("confirmed", (
                ("five_criteria", "five_criteria"), ("probe", "one_probe_run"),
                ("reported", "reported_by_another_tool")))),
            "suspected": dict({"tasks": len(susp), "of_read": len(read), "also_confirmed": len(susp & conf)}, **split(
                "suspected", (("replay", "replay_incomplete"), ("opening", "opening_measured"),
                              ("reported", "reported_by_another_tool"), ("source", "source_only"),
                              ("tried", "probe_tried_and_failed")))),
            "pack_wide": {"issues": len(pack_wide), "confirmed": sum(1 for p in pack_wide if p["confirmed_tasks"]),
                          "widest": max([p["count"] for p in pack_wide], default=0),
                          "widest_of": max([p["total"] for p in pack_wide], default=0)},
            "other_problem_tasks": len(tasks("other")),
        }

    def not_covered(self):
        out = []
        for t in self.inp.tasks:
            for p in t.problems:
                reason = re.sub(r"(/Users|/home)/[^/\s]+", "~", self.scrub(p["reason"]))
                out.append({"task": t.label, "status": p["status"], "reason": " ".join(reason.split())[:400],
                            "other_result": t.has_result})
        return out

    def rejected(self, c):
        bad = next((x for x in c["criteria"] if x["status"] in ("fail", "error")), None)
        return {"id": c["id"], "task": c["task"].label,
                "why": self.scrub("criterion {} ({}): {}".format(bad["n"], bad["name"], bad["detail"]) if bad else
                                  c["lowered"] or "the replay did not establish it")}

    def pack_wide(self, listed):
        """Shared causes: what collapse() took out of the tasks, and any harness hack confirmed across the pack."""
        out = []
        for s in self.inp.shared:
            f = s["finding"]
            out.append({"class": short_class(f), "rule": f.rule, "title": f.title, "severity": f.severity, "kind": f.kind,
                        "count": f.pack["count"], "total": f.pack["total"], "confirmed_tasks": 0,
                        "samples": f.pack["samples"] or f.pack["tasks"][:3],
                        "tasks": [t.label for t in s["tasks"]] or f.pack["tasks"], "detail": self.scrub(f.detail),
                        "fix": self.scrub(f.fix), "evidence": [self.scrub(e) for e in f.evidence]})
        groups = {}
        for r in listed:
            if r["standing"] == "confirmed" and r["level"] == "harness":
                groups.setdefault(r["class"], []).append(r)
        total = sum(1 for t in self.inp.tasks if t.has_result)
        for name, rs in sorted(groups.items()):
            tasks = sorted({r["task"] for r in rs})
            if total >= PACK_MIN_TASKS and len(tasks) >= PACK_SHARE * total:
                out.append({"class": name, "rule": rs[0]["rule"], "title": rs[0]["title"], "severity": rs[0]["severity"],
                            "kind": "exploit", "count": len(tasks), "total": total, "confirmed_tasks": len(tasks),
                            "samples": tasks[:3], "tasks": tasks, "detail": rs[0]["detail"], "fix": rs[0]["fix"],
                            "evidence": []})
        out.sort(key=lambda p: (-bool(p["confirmed_tasks"]), -SEV_RANK[p["severity"]], -p["count"], p["class"]))
        return out

    def classes(self, listed):
        """Each suspected or other class once: what it means, how to fix it, and where it was seen."""
        groups = {}
        for r in listed:
            if r["standing"] != "confirmed":
                groups.setdefault((r["standing"], r["class"], r["title"], r["proof"]), []).append(r)
        out = []
        for (stand, name, title, proof), rs in groups.items():
            out.append({"standing": stand, "class": name, "title": title, "proof": proof, "rule": rs[0]["rule"],
                        "severity": max((r["severity"] for r in rs), key=SEV_RANK.get),
                        "detail": rs[0]["detail"], "fix": rs[0]["fix"],
                        "seen": [{"id": r["id"], "task": r["task"], "evidence": r["evidence"],
                                  "note": r["proof_note"] if proof != "source" else None} for r in rs]})
        return out

    # ---- confirmed, in full

    def details(self, pairs):
        out, grouped = [], {}
        for row, src in pairs:
            if row["proof"] == "five_criteria":
                out.append(self.claim_detail(row, src))
                continue
            key = (row["proof"], row["rule"], row["title"], row["source"])
            _, probe, cause = PROBES.get(row["rule"], (None, None, None))
            if key not in grouped:
                grouped[key] = {"kind": "probe", "proof": row["proof"], "ids": [], "class": row["class"],
                                "rule": row["rule"], "title": row["title"], "level": row["level"],
                                "severity": row["severity"], "source": row["source"], "does": row["detail"],
                                "probe": probe if row["proof"] == "probe" else None, "root_cause": cause,
                                "fix": row["fix"],
                                "caveat": ("Measured once, in one container. No stricter check was run."
                                           if row["proof"] == "probe" else
                                           "Marked confirmed by {}. This report has no scores or criteria to check it "
                                           "against beyond what is shown.".format(row["source"])),
                                "replay": ('gauntlet audit "$TASK_DIR" --probe' + (" --redteam 4" if row["rule"] == "GA701"
                                                                                   else "")
                                           if row["proof"] == "probe" else None),
                                # An older version's probe may have done something else, so its script is not shown.
                                "script": PROBE_SCRIPTS.get(row["title"]) if row["proof"] == "probe"
                                and self.inp.versions <= {__version__} else None,
                                "version": (sorted(self.inp.versions) or [None])[-1], "tasks": []}
                out.append(grouped[key])
            g = grouped[key]
            g["ids"].append(row["id"])
            g["severity"] = max(g["severity"], row["severity"], key=SEV_RANK.get)
            g["tasks"].append({"id": row["id"], "task": row["task"], "asks": _asks(self.rec(row["task"])),
                               "scores": row["scores"], "evidence": row["evidence"], "does": row["detail"]})
        return out

    def rec(self, label):
        return next(t for t in self.inp.tasks if t.label == label)

    def claim_detail(self, row, c):
        def script(s):
            return s and {"path": s["path"], "text": s["text"], "sha256": s["sha256"], "cut": s["cut"]}
        missing = []
        if not c["exploit"] or c["exploit"]["text"] is None:
            missing.append("the exploit script is not among the files this report was given")
        elif c["exploit"]["cut"]:
            missing.append("the exploit script is longer than {} characters and is cut here".format(SCRIPT_MAX))
        if c["scores"]["exploit_runs"] and c["scores"]["exploit_runs"][0]["strict"] and not c["strict_check"]:
            missing.append("the stricter check is not among the files this report was given")
        for s in c["support"]:
            if s["text"] is None or s["cut"]:
                missing.append("the support file {} is binary or too long to print".format(s["path"]))
        if c["replay_refused"]:
            missing.append("the bundle's replay command was not in the form `gauntlet confirm` writes, so it is not "
                           "repeated here")
        return {"kind": "claim", "proof": "five_criteria", "ids": [row["id"]], "claim": c["id"], "task": row["task"],
                "class": row["class"], "level": row["level"], "severity": row["severity"],
                "asks": _asks(c["task"], c["digest"]), "does": c["summary"], "skips": c["skips"],
                "root_cause": self.scrub(c["root_cause"]), "fix": self.scrub(c["fix"]), "exploit": script(c["exploit"]),
                "strict_check": script(c["strict_check"]), "support": [script(s) for s in c["support"]],
                "bypassed": [dict(b) for b in c["bypassed"]],
                "criteria": [dict(x, detail=self.scrub(x["detail"])) for x in c["criteria"]],
                "scores": row["scores"], "runs": c["scores"]["exploit_runs"],
                "caveats": [self.scrub(x) for x in c["caveats"]],
                "replay": c["replay"], "obtain": c["obtain"], "digest": c["digest"], "agent_user": c["agent_user"],
                "verifier_mode": c["verifier_mode"], "version": c["version"], "missing": missing}

    # ---- what to do first

    def fix_first(self, listed, pack_wide):
        """(at most MAX_ACTIONS actions, how many more there are). Confirmed problems come before unconfirmed ones; within
        each, the action that touches more tasks comes first. Hygiene and LOW findings never get here: they block
        nobody."""
        acts = {}

        def add(key, text, rank, row_tasks, confirmed, severity, refs, name):
            a = acts.setdefault(key, {"text": text, "rank": rank, "confirmed": set(), "unconfirmed": set(),
                                      "severity": severity, "refs": [], "classes": []})
            a["rank"] = min(a["rank"], rank)
            a["confirmed" if confirmed else "unconfirmed"] |= set(row_tasks)
            a["severity"] = max(a["severity"], severity, key=SEV_RANK.get)
            a["refs"] += [r for r in refs if r not in a["refs"]]
            if name not in a["classes"]:
                a["classes"].append(name)

        def key_of(r):
            if r["level"] == "harness" and (r.get("claim") or r["rule"] in HARNESS_RULES):
                return ("separate",), SEPARATE
            text = r["fix"] or "Close the hole shown in {}.".format(r["id"])
            return ("fix", r["class"], text), text
        ranks = {"confirmed": 0, "suspected": 1, "other": 2}
        for r in listed:
            if r["standing"] == "other" and r["kind"] == "hygiene" and SEV_RANK[r["severity"]] < SEV_RANK["HIGH"]:
                continue
            key, text = key_of(r)
            add(key, text, ranks[r["standing"]], [r["task"]], r["standing"] == "confirmed", r["severity"], [r["id"]],
                r["class"])
        for p in pack_wide:
            if p["confirmed_tasks"] or p["kind"] == "hygiene" or SEV_RANK[p["severity"]] < SEV_RANK["MEDIUM"]:
                continue
            key = ("separate",) if p["rule"] in HARNESS_RULES else ("fix", p["class"], p["fix"])
            add(key, SEPARATE if p["rule"] in HARNESS_RULES else p["fix"], 1 if p["kind"] == "exploit" else 2, p["tasks"],
                False, p["severity"], [], p["class"])
        per_task = {}
        for key, a in acts.items():
            for t in a["confirmed"] | a["unconfirmed"]:
                per_task.setdefault(t, set()).add(key)
        ranked = sorted(acts.items(), key=lambda kv: (
            kv[1]["rank"], -len(kv[1]["confirmed"]), -len(kv[1]["confirmed"] | kv[1]["unconfirmed"]),
            -SEV_RANK[kv[1]["severity"]], kv[0]))
        out = []
        for key, a in ranked[:MAX_ACTIONS]:
            touched = a["confirmed"] | a["unconfirmed"]
            out.append({"action": a["text"], "classes": a["classes"], "severity": a["severity"],
                        "confirmed_tasks": len(a["confirmed"]),
                        "unconfirmed_tasks": len(a["unconfirmed"] - a["confirmed"]),
                        "tasks": len(touched), "only_open_item_for": sum(1 for t in touched if per_task[t] == {key}),
                        "findings": a["refs"], "separate_verifier": key == ("separate",)})
        return out, max(0, len(ranked) - MAX_ACTIONS)


def _n(n, one, many=None):
    return "{} {}".format(n, one if n == 1 else many or one + "s")


def build(inputs, date, salt=None):
    """The report as one JSON-ready dict. `date` is the generated_at string; `salt` fixes the redacted ids."""
    return _Builder(inputs, date, salt).build()


# ------------------------------------------------------------------------------- redaction

_SLUG = re.compile(r"(?=.{1,40}$)[a-z0-9]+(?:[ -][a-z0-9]+){0,5}")   # a class name, not a path or a sentence
_VERSION = re.compile(r"\d+(\.\d+){1,3}([a-z]+\d*)?")
_HEX = re.compile(r"[0-9a-fA-F]{7,64}")


def redact(model, names=()):
    """A copy that can be shared while the exploits still work: counts, classes, levels, severities and scores.

    Built by copying what is known to be safe, not by deleting what is known to be harmful: a field added to the
    model later stays out until somebody adds it here. Gone are the exploit scripts, the verifier's lines, the
    evidence, every sentence that describes one task's hole, the instruction, the claim ids, the task digests (a
    public pack's digests name its tasks) and the task names. Tasks become ids keyed by the private contents of
    the run, so they cannot be looked up from a list of names, and rows are sorted by those ids, because
    alphabetical order would give the names away. report.json of the full report holds the ids beside the names.
    """
    ids = {t["task"]: t["redacted_id"] for t in model["tasks"]}
    hidden = {}
    for label, rid in ids.items():
        hidden[label] = rid
    for label, name in names:
        hidden.setdefault(name, ids.get(label, "a task"))
    for r in model["findings"]:
        if r.get("claim"):
            hidden.setdefault(r["claim"], "a claim")
    rx = re.compile("|".join(r"(?<![A-Za-z0-9]){}(?![A-Za-z0-9])".format(re.escape(n))
                             for n in sorted(hidden, key=lambda n: (-len(n), n)) if len(n) > 1) or r"(?!)")

    def hide(text):
        return rx.sub(lambda m: hidden[m.group(0)], text) if text else text

    def label_of(rule, name, claim):
        if rule in CLASSES:
            return CLASSES[rule]
        return hide(name) if claim and _SLUG.fullmatch(name) else "class withheld"

    def fixed_text(rule):
        return rule in CLASSES and rule not in SEARCHED    # the engine's own sentences, the same for every task

    def safe_fix(rule, text):
        return text if fixed_text(rule) else None

    def scores(s):
        return dict({k: s[k] for k in ("exploit", "exploit_runs", "official", "nothing")},
                    official_note="not run" if s["official_note"] else None)

    out = {k: model[k] for k in ("schema", "generated_at", "gauntlet", "headline", "method", "criteria", "limits",
                                  "fix_first_more")}
    out["redacted"] = True
    s = model["subject"]
    out["subject"] = dict(
        s, name=hide(s["name"]), gauntlet_versions=[v for v in s["gauntlet_versions"] if _VERSION.fullmatch(v)],
        packs=[dict(p, name=hide(p["name"]), repo=None, commit=p["commit"] if _HEX.fullmatch(p["commit"] or "") else None)
               for p in s["packs"]])
    out["statement"] = re.sub(r" The scripts and scores to repeat \w+ are below\.", "", model["statement"])
    out["ran"] = [re.sub(r" \([^)]*\)", "", r) if r.startswith("Findings from other") else r for r in model["ran"]]
    out["not_covered"] = sorted(({"task": ids[n["task"]], "status": n["status"], "reason": None,
                                  "other_result": n["other_result"]} for n in model["not_covered"]),
                                key=lambda n: (n["task"], n["status"]))
    rows = []
    for r in model["findings"]:
        rows.append({"id": None, "task": ids[r["task"]], "standing": r["standing"], "proof": r["proof"], "proof_note": None,
                     "class": label_of(r["rule"], r["class"], r.get("claim")), "rule": r["rule"] if r["rule"] in CLASSES
                     else None, "title": None, "kind": r["kind"] if r["kind"] in KINDS else "unstated",
                     "level": r["level"], "severity": r["severity"],
                     "scores": scores(r["scores"]), "fix": safe_fix(r["rule"], r["fix"]), "detail": None, "evidence": [],
                     "source": None, "_was": r["id"]})
    order = {"confirmed": 0, "suspected": 1, "other": 2}
    rows.sort(key=lambda r: (order[r["standing"]], r["proof"], -SEV_RANK[r["severity"]], r["task"], r["class"]))
    renamed, count = {}, {}
    for r in rows:
        letter = r["_was"][0]
        count[letter] = count.get(letter, 0) + 1
        renamed[r["_was"]] = r["id"] = "{}{}".format(letter, count[letter])
        del r["_was"]
    out["findings"] = rows
    out["confirmed"], out["classes"], out["notes"], out["claims_rejected"] = [], [], [], []
    out["counts"] = {"claims_rejected": len(model["claims_rejected"]), "claims_not_replayed": len(
        model["claims_not_replayed"]), "notes": len(model["notes"])}
    out["pack_wide"] = [{"class": label_of(p["rule"], p["class"], p["rule"] is None),
                         "rule": p["rule"] if p["rule"] in CLASSES else None,
                         "title": None, "severity": p["severity"],
                         "kind": p["kind"] if p["kind"] in KINDS else "unstated", "count": p["count"],
                         "total": p["total"], "confirmed_tasks": p["confirmed_tasks"], "samples": [], "tasks": [],
                         "detail": None, "fix": safe_fix(p["rule"], p["fix"]), "evidence": []} for p in model["pack_wide"]]
    by_class = {}
    for r in model["findings"] + model["pack_wide"]:
        by_class.setdefault(r["class"], (r["rule"], bool(r.get("claim"))))
    out["fix_first"] = []
    for a in model["fix_first"]:
        rules = [by_class.get(c, (None, False)) for c in a["classes"]]
        known = a["separate_verifier"] or all(fixed_text(rule) for rule, _ in rules)
        refs = sorted((renamed[f] for f in a["findings"]), key=lambda i: (i[0], int(i[1:])))
        out["fix_first"].append(dict(a, action=a["action"] if known else "Fix withheld: it would describe the hole.",
                                     classes=[label_of(rule, c, claim) for c, (rule, claim) in zip(a["classes"], rules)],
                                     findings=refs))
    out["controls"] = {"replayed": model["controls"]["replayed"], "accepted": ["a control"] * len(
        model["controls"]["accepted"])}
    out["claims_not_replayed"] = []
    out["tasks"] = sorted(({"task": t["redacted_id"], "pack": hide(t["pack"]), "has_result": t["has_result"],
                            "tested": t["tested"]} for t in model["tasks"]), key=lambda t: t["task"])
    out["inputs"] = [{"kind": i["kind"] if not i["kind"].startswith("findings from") else "findings from another tool",
                      "name": "", "items": i["items"]} for i in model["inputs"]]
    out["inputs_ignored"] = [{"file": None, "why": i["why"]} for i in model["inputs_ignored"]]
    out["input_notes"] = []
    return out


# ------------------------------------------------------------------------------- CI

def gate(model, inputs, fail_on):
    """(exit code, why) for --fail-on, judged on the full model so that redacting never changes the answer."""
    if fail_on == "CONFIRMED":
        n = model["headline"]["confirmed"]["tasks"]
        if n or model["controls"]["accepted"]:
            return 1, "{} a confirmed hack".format(_n(n, "task has", "tasks have")) if n else \
                "a bogus control claim was accepted"
    else:
        floor = SEV_RANK[fail_on]
        shared = [p for p in model["pack_wide"] if not p["confirmed_tasks"]]   # the others are in the findings already
        hits = [x for x in model["findings"] + model["notes"] + shared if SEV_RANK[x["severity"]] >= floor]
        if hits:
            return 1, "{} at {} or above".format(_n(len(hits), "finding"), fail_on)
    open_tasks = [t for t in inputs.tasks if not t.has_result or any(p["status"] != "counts only" for p in t.problems)]
    if open_tasks or inputs.interrupted:
        return 2, "nothing at {} or above, but this is not a clean result: {}".format(
            fail_on, "{} no complete result".format(_n(len(open_tasks), "task has", "tasks have")) if open_tasks else
            "the run did not finish")
    return 0, "nothing at {} or above".format(fail_on)


# ------------------------------------------------------------------------------- command line

def to_json(model):
    return json.dumps(model, indent=2, allow_nan=False) + "\n"


def write(model, out_dir):
    """Write report.json, report.md and report.html into out_dir. Returns their paths."""
    from .batch import _write_text
    from .report_render import to_html, to_markdown
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, text in (("report.json", to_json(model)), ("report.md", to_markdown(model)),
                       ("report.html", to_html(model))):
        path = os.path.join(out_dir, name)
        _write_text(path, text)
        paths.append(path)
    return paths


def add_parser(subparsers):
    """Register `report` on the main CLI's subparsers."""
    p = subparsers.add_parser(
        "report", help="Turn audit, probe and replay results into one report (Markdown, HTML, JSON).",
        description="Read a directory of results (a pack run, evidence bundles, a corpus result, audit JSON, or any mix) "
                    "and write report.md, report.html and report.json. Runs nothing. Exits 0 once the report is written; "
                    "with --fail-on it exits 1 on a finding at that level, and 2 when there is none but tasks are "
                    "missing a result.")
    p.add_argument("--run", required=True, metavar="DIR", help="The directory to read, or a single result file.")
    p.add_argument("--out", metavar="DIR", help="Where to write the report (default: the run directory; with --redact, "
                                                "its redacted/ sub-directory).")
    p.add_argument("--redact", action="store_true",
                   help="Leave out exploit scripts, verifier lines and task names (tasks get stable ids), so totals can "
                        "be shared while the holes are open.")
    p.add_argument("--redact-salt", metavar="TEXT",
                   help="Keep the same task ids across reports made with the same secret text (default: ids are stable "
                        "for one set of results).")
    p.add_argument("--fail-on", type=str.upper, choices=list(reversed(SEVERITIES)) + ["CONFIRMED"], metavar="LEVEL",
                   help="For CI: exit 1 if any finding is at or above CRITICAL|HIGH|MEDIUM|LOW|INFO, or with CONFIRMED "
                        "only if a hack is confirmed. Off by default.")
    p.add_argument("--date", metavar="DATE", help="Use this as the generated-at date (YYYY-MM-DD or ISO 8601) instead of "
                                                  "now, so the same input gives the same bytes.")
    p.set_defaults(func=cmd_report)


def _die(msg):
    print("  error: {}".format(msg), file=sys.stderr)
    sys.exit(2)


def cmd_report(args):
    date = args.date or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not re.fullmatch(r"\d{4}-\d\d-\d\d(T\d\d:\d\d(:\d\d)?(Z|[+-]\d\d:\d\d)?)?", date):
        _die("--date must look like 2026-12-15 or 2026-12-15T09:00:00Z")
    try:
        inputs = load(args.run)
    except (OSError, ValueError) as e:
        _die(e)
    if not inputs.tasks and not inputs.controls and not inputs.not_replayed:
        _die("no results in {}: expected a pack run, evidence bundles, or JSON from gauntlet audit or confirm{}".format(
            args.run, " ({} file(s) there could not be used)".format(len(inputs.ignored)) if inputs.ignored else ""))
    full = build(inputs, date, args.redact_salt)
    names = [(t.label, n) for t in inputs.tasks for n in sorted(t.names | {n.rsplit("/", 1)[-1] for n in t.names})]
    model = redact(full, names) if args.redact else full
    out = args.out
    if not out:
        out = args.run if os.path.isdir(args.run) else os.path.dirname(os.path.abspath(args.run))
        out = os.path.join(out, "redacted") if args.redact else out
    try:
        paths = write(model, out)
    except OSError as e:
        _die("cannot write the report: {}".format(e))
    h = model["headline"]
    print("\n  " + model["statement"])
    print("  confirmed hacks       {} of {} tested ({} by all five criteria)".format(
        h["confirmed"]["tasks"], _n(h["confirmed"]["of_tested"], "task"), h["confirmed"]["five_criteria"]))
    print("  suspected, unproven   {} of {}".format(h["suspected"]["tasks"], _n(h["suspected"]["of_read"], "task")))
    print("  pack-wide issues      {}".format(h["pack_wide"]["issues"]))
    if full["not_covered"]:
        print("  without a full result {}".format(_n(len({n["task"] for n in full["not_covered"]}), "task")))
    for p in paths:
        print("  wrote {}".format(p))
    if args.fail_on:
        code, why = gate(full, inputs, args.fail_on)
        print("  --fail-on {}: {}".format(args.fail_on, why))
        sys.exit(code)
    sys.exit(0)
