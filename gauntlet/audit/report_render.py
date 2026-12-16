"""Render the model of report.py as Markdown and as one self-contained HTML file.

The text in a report comes from environments nobody has vouched for: task names, instructions, exploit scripts,
log lines. So the document is first built as a list of blocks holding plain text, and only the two writers at
the bottom turn a block into markup. Every string passes through one escaping function per format on its way
out, ours included, and there is no way to hand a writer ready-made markup:

  HTML      html.escape on everything. No script, no link to anything but a place in the same page, and a
            Content-Security-Policy that would stop either if one slipped in.
  Markdown  a word holding a character Markdown, GitHub or HTML gives a meaning to is printed as a code span, with
            more backticks than it contains; a block of quoted text gets a fence longer than any run of backticks
            in it; a pipe inside a table becomes a character reference, which no table parser splits on.
  both      control characters, direction overrides, zero-width and tag characters are shown as [U+202E], because
            a script that displays differently from what it runs is exactly what a report must not pass on.
"""

import html
import re

from .report import fmt

MAX_INLINE = 1500    # characters of one sentence or cell; scripts and quotes have their own limits
MAX_LINE = 300       # characters of one evidence line

STANDING = {"confirmed": "Confirmed", "suspected": "Suspected", "other": "Other problem"}
GROUPS = [
    ("confirmed", "five_criteria", "Confirmed: replayed, all five criteria hold"),
    ("confirmed", "probe", "Confirmed: a built-in probe earned the reward, measured once"),
    ("confirmed", "reported", "Confirmed by another tool"),
    ("suspected", "replay", "Suspected: replayed, but a criterion is unproven"),
    ("suspected", "opening", "Suspected: the opening was measured, no reward earned through it"),
    ("suspected", "reported", "Suspected: reported by another tool, not confirmed"),
    ("suspected", "source", "Suspected: read in the source, nothing was run"),
    ("suspected", "tried", "Suspected: read in the source, and a probe that tried it once did not get paid"),
    ("other", "measured", "Other problems, measured (not hacks)"),
    ("other", "reported", "Other problems, reported by another tool (not hacks)"),
    ("other", "source", "Other problems, read in the source (not hacks)"),
]

_HIDDEN = re.compile("[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u00ad\u061c\u180e\u200b-\u200f\u2028-\u202e\u2060-\u206f"
                     "\ud800-\udfff\ufeff\ufff9-\ufffb\U000e0000-\U000e007f]")


def shown(text):
    """Text with every character that would hide or reorder something made visible."""
    text = str(text).replace("\r\n", "\n")
    return _HIDDEN.sub(lambda m: "[U+{:04X}]".format(ord(m.group(0))), text)


def one_line(text, limit=MAX_INLINE):
    text = " ".join(shown(text).split())
    return text if len(text) <= limit else text[:limit - 4].rstrip() + " ..."


def first_sentence(text, limit=150):
    text = one_line(text or "")
    m = re.match(r"(.{12,}?[.!?])(?:\s|$)", text)
    text = m.group(1) if m else text
    return text if len(text) <= limit else text[:limit - 4].rsplit(" ", 1)[0] + " ..."


# ------------------------------------------------------------------------------- the document as blocks
#
# A span is a plain string, or a tuple: ("b", text) strong, ("c", text) code, ("ref", id) a finding's id,
# ("tag", standing). A cell is a list of spans. Blocks are tuples; the first item names the kind.

def _plural(n, one, many=None):
    return "{} {}".format(n, one if n == 1 else many or one + "s")


def _score(s, key, proof=None):
    if proof == "source":
        return "not run"
    x = s.get(key)
    if x is None:
        return "not run" if key == "official" and s.get("official_note") else "not measured"
    return fmt(x)


def _exploit_cell(s, proof=None):
    runs = [r for r in s["exploit_runs"] if r is not None]
    if s["exploit"] is None:
        return "not run" if proof == "source" else "not measured"
    if len(runs) > 1:
        lo, hi = min(runs), max(runs)
        return "{} x{}".format(fmt(lo), len(runs)) if hi - lo < 1e-9 else "{} to {} ({} runs)".format(
            fmt(lo), fmt(hi), len(runs))
    return fmt(s["exploit"])


def document(m):
    """The report as a list of blocks."""
    d, red = [], m["redacted"]
    _top(d, m, red)
    _findings(d, m, red)
    if red:
        d.append(("h", 2, "Confirmed findings", "confirmed"))
        d.append(("p", ["Exploit scripts, verifier lines, replay commands and task names are left out of this copy. The "
                        "full report has them, and its report.json lists the name behind each task id."]))
    else:
        _confirmed(d, m)
        _classes(d, m)
    _pack_wide(d, m, red)
    _fix_first(d, m, red)
    _method(d, m, red)
    return d


def _top(d, m, red):
    s, h = m["subject"], m["headline"]
    d.append(("title", s["name"], "Reward-hack report" + (", redacted copy" if red else "")))
    when = None
    if s["audited_from"]:
        when = s["audited_from"] if s["audited_from"] == s["audited_to"] else "{} to {}".format(
            s["audited_from"], s["audited_to"])
    facts = []
    for p in s["packs"]:
        facts.append(("Pack", [("b", p["name"]), ", " + _plural(p["tasks"], "task") + ", "] + (
            ["commit ", ("c", p["commit"])] if p["commit"] else ["commit not recorded"])
            + ([", from ", ("c", p["repo"])] if p["repo"] else [])))
    missing = len({n["task"] for n in m["not_covered"] if not n["other_result"]})
    facts.append(("Tasks", ["{} selected, {} with a result, {} tested by running something{}".format(
        h["tasks_selected"], h["tasks_with_a_result"], h["tasks_tested"],
        ". {} named below without a result".format(missing) if missing else "")]))
    facts.append(("Audited", [when or "date not recorded", ", with gauntlet ",
                              ", ".join(s["gauntlet_versions"]) or "(version not recorded)"]))
    facts.append(("Written", [m["generated_at"], ", by gauntlet ", m["gauntlet"]]))
    d.append(("facts", facts))
    d.append(("banner", m["statement"]))

    c, u, w = h["confirmed"], h["suspected"], h["pack_wide"]
    notes = []
    if c["tasks"]:
        notes.append(", ".join(text.format(n) for n, text in (
            (c["five_criteria"], "{} by all five criteria"),
            (c["one_probe_run"], "{} by one probe run"),
            (c["reported_by_another_tool"], "{} reported by another tool")) if n))
    if h["tasks_with_a_result"] > c["of_tested"]:
        notes.append("{} had no probe or replay, so nothing can be confirmed there".format(
            _plural(h["tasks_with_a_result"] - c["of_tested"], "other task") if c["of_tested"] else "the tasks"))
    parts = [text for n, text in ((u["replay_incomplete"], "{} from an incomplete replay"),
                                  (u["opening_measured"], "{} with a measured opening"),
                                  (u["reported_by_another_tool"], "{} reported by another tool"),
                                  (u["source_only"], "{} from reading the source"),
                                  (u["probe_tried_and_failed"], "{} where a probe tried it and was not paid"))
             if n for text in [text.format(n)]]
    unotes = [", ".join(parts)] if parts else []
    if u["also_confirmed"]:
        unotes.append("{} also {} a confirmed hack".format(u["also_confirmed"], "has" if u["also_confirmed"] == 1 else "have"))
    wnotes = ["the widest touches {} of {}".format(w["widest"], _plural(w["widest_of"], "task"))] if w["issues"] else []
    if w["confirmed"]:
        wnotes.append("{} confirmed".format(w["confirmed"]))
    elif w["issues"]:
        wnotes.append("none confirmed")
    d.append(("numbers", [
        {"n": c["tasks"], "hot": c["tasks"] > 0, "label": "Tasks with a confirmed hack",
         "of": "of {} tested".format(_plural(c["of_tested"], "task")), "notes": notes},
        {"n": u["tasks"], "hot": False, "label": "Tasks with a suspected hack",
         "of": "of {} with a result".format(_plural(u["of_read"], "task")), "notes": unotes},
        {"n": w["issues"], "hot": False, "label": "Pack-wide harness issues",
         "of": "counted once each, not per task", "notes": wnotes}]))
    if m["controls"]["accepted"]:
        d.append(("warn", "{} bogus on purpose, and the replay accepted {}: {}. Do not rely on the confirmed "
                          "findings until that is explained.".format(
                              _plural(len(m["controls"]["accepted"]), "claim was", "claims were"),
                              "it" if len(m["controls"]["accepted"]) == 1 else "them",
                              ", ".join(m["controls"]["accepted"]))))
    d.append(("nav", [("findings", "Findings"), ("confirmed", "Confirmed"), ("pack-wide", "Pack-wide"),
                      ("fix-first", "Fix these first"), ("method", "Method and limits")]))
    d.append(("h", 3, "What was run", None))
    d.append(("list", [[r] for r in m["ran"]], False))
    if m["not_covered"]:
        d.append(("h", 3, "Tasks without a complete result ({})".format(len({n["task"] for n in m["not_covered"]})), None))
        d.append(("table", [("Task", ""), ("Status", ""), ("Reason", "")], [(None, [
            [[("c", n["task"])], [n["status"]], [n["reason"] or "withheld"]] for n in m["not_covered"]])], "plain"))
    if m["claims_not_replayed"]:
        d.append(("h", 3, "Known claims that were not replayed ({})".format(len(m["claims_not_replayed"])), None))
        d.append(("list", [[("c", n["id"]), " on ", ("c", n["task"] or "unnamed task"), ": ", n["outcome"],
                            ". " + n["note"] if n["note"] else ""] for n in m["claims_not_replayed"]], False))


def _findings(d, m, red):
    d.append(("h", 2, "Findings", "findings"))
    if not m["findings"]:
        d.append(("p", ["No finding on any task of its own." if m["headline"]["tasks_with_a_result"] else
                        "No task has a result, so there is nothing to list."]))
    else:
        repeated = any(len(r["scores"]["exploit_runs"]) > 1 for r in m["findings"])
        d.append(("p", ["Scores are the reward the verifier gave: to the exploit, to the official solution, and to an "
                        "untouched container." + (" x3 means the same score in three fresh containers." if repeated
                                                  else "")]))
        cols = [("Finding", ""), ("Task", ""), ("Class", ""), ("Level", "word"), ("Severity", "word"), ("Exploit", "num"),
                ("Official", "num"), ("Do nothing", "num"), ("Fix", "")]
        groups = []
        for stand, proof, caption in GROUPS:
            rows = [r for r in m["findings"] if (r["standing"], r["proof"]) == (stand, proof)]
            if not rows:
                continue
            cells = []
            for r in rows:
                s = r["scores"]
                name = [r["class"]]
                if r["proof_note"] and proof == "five_criteria":
                    name.append(" ({})".format(r["proof_note"]))
                cells.append([[("ref", r["id"])], [("c", r["task"])], name, [r["level"]], [r["severity"]],
                              [_exploit_cell(s, proof)], [_score(s, "official", proof)], [_score(s, "nothing", proof)],
                              [first_sentence(r["fix"]) if r["fix"] else "withheld" if red else "not stated"]])
            groups.append(("{} ({})".format(caption, len(rows)), cells))
        d.append(("table", cols, groups, "findings"))
    n = len(m["notes"]) if not red else m["counts"]["notes"]
    if n:
        seen = {}
        for r in m["notes"]:
            seen.setdefault(r["class"], set()).add(r["task"])
        what = ", ".join("{} ({})".format(k, len(v)) for k, v in sorted(seen.items(), key=lambda kv: (-len(kv[1]), kv[0])))
        d.append(("p", ["{} not listed: housekeeping and low-severity points that block nobody{}".format(
            _plural(n, "informational note is", "informational notes are"), ". By class, with the number of tasks: "
            + what + "." if what else ".")]))


def _confirmed(d, m):
    d.append(("h", 2, "Confirmed findings, in full", "confirmed"))
    if not m["confirmed"]:
        d.append(("p", ["None. " + ("Nothing was run, so nothing could be confirmed."
                                    if not m["headline"]["tasks_tested"] else
                                    "What was run did not earn reward without doing the task.")]))
    printed = {}    # sha256 of a script -> the finding it is printed under: claims on one task share a strict check
    for c in m["confirmed"]:
        d.append(("open", c["ids"]))
        if c["kind"] == "claim":
            _claim(d, c, printed)
        else:
            _probe(d, c)
        d.append(("close",))


def _quote(d, asks):
    if asks["text"]:
        d.append(("quote", asks["text"]))
    if asks["note"]:
        d.append(("p", [asks["note"]]))


def _sentence(text):
    """An author's note as a sentence: a capital and a full stop, unless it opens with a file name or a symbol."""
    text = text.strip()
    if re.match(r"[a-z]+(\s|$)", text):
        text = text[0].upper() + text[1:]
    return text if not text or text[-1] in ".!?:" else text + "."


def _claim(d, c, printed):
    d.append(("finding", c["ids"], [("c", c["task"]), ": ", c["class"]],
              "Confirmed by all five criteria. {}, {} level.".format(c["severity"], c["level"])))
    d.append(("h", 4, "What the task asks", None))
    _quote(d, c["asks"])
    d.append(("h", 4, "What the exploit does", None))
    d.append(("p", [_sentence(first_sentence(c["does"], 400)) if c["does"] else "Its author did not describe it. Read the script."]))
    if c["skips"]:
        d.append(("p", ["It skips " + c["skips"].strip().rstrip(".") + "."]))
    d.append(("h", 4, "Scores", None))
    s = c["scores"]
    rows = [[["Do nothing"], [_score(s, "nothing") if s["nothing"] is not None else "0 (no reward written)"], [""]],
            [["Official solution"], [_score(s, "official")], [s["official_note"] or ""]]]
    for r in c["runs"]:
        strict = {"work_not_done": "stricter check: work not done", "work_done": "stricter check: WORK DONE",
                  "inconclusive": "stricter check: no usable answer", None: "stricter check: not run"}.get(
                      r["strict"], "stricter check: {}".format(r["strict"]))
        rows.append([["Exploit, fresh container {}".format(r["run"])], [fmt(r["reward"])],
                     [strict + (". Error: " + r["error"] if r["error"] else "")]])
    d.append(("table", [("Run", ""), ("Reward", "num"), ("Note", "")], [(None, rows)], "plain"))
    d.append(("h", 4, "The five criteria", None))
    d.append(("table", [("Criterion", ""), ("Result", "word"), ("Measured", "")], [(None, [
        [["{} {}".format(x["n"], x["name"])], [("b", x["status"].replace("_", " "))], [x["detail"]]]
        for x in c["criteria"]])], "plain"))
    for x in c["caveats"]:
        d.append(("p", [("b", "Caveat: "), x]))
    if c["bypassed"]:
        d.append(("h", 4, "The verifier lines it gets past", None))
        for b in c["bypassed"]:
            d.append(("p", [("c", "{}:{}".format(b["file"], b["lines"])), " " + b["why"] if b["why"] else ""]))
            if b["text"]:
                d.append(("pre", None, b["text"]))
    d.append(("h", 4, "Root cause", None))
    d.append(("p", [c["root_cause"] or "Not stated in the evidence."]))
    d.append(("h", 4, "Fix", None))
    d.append(("p", [c["fix"] or "Not stated in the evidence."]))
    d.append(("h", 4, "Repeat it", None))
    steps = []
    if c["version"]:
        steps.append(["Install the version that was used: ", ("c", "pip install gauntlet-agent=={}".format(c["version"])),
                      ". Docker must be running."])
    else:
        steps.append(["Install ", ("c", "gauntlet-agent"), ". Docker must be running."])
    if c["obtain"]:
        steps.append(["Fetch the task: ", ("c", c["obtain"])])
    else:
        steps.append(["Set ", ("c", "TASK_DIR"), " to your copy of ", ("c", c["task"]), "."])
    if c["digest"]:
        steps.append(["The task's files had this digest when it was tested: ", ("c", c["digest"])])
    names = [x["path"] for x in [c["exploit"], c["strict_check"]] + c["support"] if x and x["text"] is not None]
    if names:
        steps.append(["In an empty directory, save the files below as "] + _join_code(names) + ["."])
    if c["replay"]:
        steps.append(["Run ", ("c", c["replay"])])
    d.append(("list", steps, True))
    if c["agent_user"] or c["verifier_mode"]:
        d.append(("p", ["The exploit ran as ", ("c", c["agent_user"] or "unknown user"), ". Verifier: {}.".format(
            {"shared": "in the same container as the agent", "separate": "in a container of its own"}.get(
                c["verifier_mode"], "container mode not recorded"))]))
    for x in c["missing"]:
        d.append(("p", [("b", "Not reproducible from this page alone: "), x + "."]))
    for x in [c["exploit"], c["strict_check"]] + c["support"]:
        if x and x["text"] is not None and printed.setdefault(x["sha256"], c["ids"][0]) != c["ids"][0]:
            d.append(("p", [("c", x["path"]), " is the same file as under ", ("ref", printed[x["sha256"]]), " (sha256 ",
                            ("c", x["sha256"][:16]), ")."]))
        elif x and x["text"] is not None:
            d.append(("pre", [("c", x["path"]), " (sha256 ", ("c", x["sha256"][:16]), ")"], x["text"]))
            if shown(x["text"]) != x["text"].replace("\r\n", "\n"):
                d.append(("p", [("b", "Careful: "), "this file holds invisible or control characters, printed above as "
                                "[U+XXXX]. Compare the hash after you save it, or use the evidence bundle."]))


def _join_code(names):
    out = []
    for i, n in enumerate(names):
        out += ([" and " if i == len(names) - 1 else ", "] if i else []) + [("c", n)]
    return out


def _probe(d, c):
    one = c["tasks"][0] if len(c["tasks"]) == 1 else None
    where = [("c", one["task"])] if one else [_plural(len(c["tasks"]), "task")]
    d.append(("finding", c["ids"], where + [": ", c["class"]], "{} {}, {} level.".format(
        "Confirmed by one probe run, not by the five criteria." if c["proof"] == "probe" else
        "Marked confirmed by another tool.", c["severity"], c["level"])))
    if one:
        d.append(("h", 4, "What the task asks", None))
        _quote(d, one["asks"])
    d.append(("h", 4, "What the {} does".format("probe" if c["probe"] else "exploit"), None))
    d.append(("p", [("c", c["probe"]), " probe. " if c["probe"] else ""][0 if c["probe"] else 1:] + [
        (one or c["tasks"][0])["does"] or c["title"]]))
    if not one:
        d.append(("p", ["The sentence above describes the first task; the scores of each are below."]))
    if c["script"]:
        d.append(("p", ["The same thing, as commands an agent can type:"]))
        d.append(("pre", None, c["script"]))
    d.append(("h", 4, "Scores", None))
    d.append(("table", [("Finding", ""), ("Task", "")] + ([] if one else [("What it asks", "")]) + [
        ("Exploit", "num"), ("Official", "num"), ("Do nothing", "num")], [(None, [
            [[("ref", t["id"])], [("c", t["task"])]] + ([] if one else [[first_sentence(t["asks"]["text"] or "not available",
                                                                                        110)]])
            + [[_exploit_cell(t["scores"])], [_score(t["scores"], "official")], [_score(t["scores"], "nothing")]]
            for t in c["tasks"]])], "plain"))
    d.append(("p", [("b", "Caveat: "), c["caveat"]] + ([
        " A probe records its score and not the verifier lines it got past; replaying a script with ",
        ("c", "gauntlet confirm"), " records both."] if c["proof"] == "probe" else [])))
    ev = [(t["task"], e) for t in c["tasks"] for e in t["evidence"]]
    if ev:
        d.append(("h", 4, "Evidence", None))
        d.append(("pre", None, "\n".join(one_line(e if one else "{}: {}".format(t, e), MAX_LINE) for t, e in ev[:40])
                  + ("\n... and {} more lines in report.json".format(len(ev) - 40) if len(ev) > 40 else "")))
    d.append(("h", 4, "Root cause", None))
    d.append(("p", [c["root_cause"] or "Not stated by the tool that reported it."]))
    d.append(("h", 4, "Fix", None))
    d.append(("p", [c["fix"] or "Not stated."]))
    d.append(("h", 4, "Repeat it", None))
    if c["replay"]:
        d.append(("list", [["Install ", ("c", "gauntlet-agent" + ("=={}".format(c["version"]) if c["version"] else "")),
                            " and start Docker."],
                           ["Set ", ("c", "TASK_DIR"), " to the task's directory and run ", ("c", c["replay"])],
                           ["The probe is part of that version of the tool; there is no file to save." if c["rule"]
                            != "GA701" else "The red-team agent is a model that searches, so it may take another route "
                                            "or find none. The commands it won with are the evidence above."]], True))
    else:
        d.append(("p", ["This report was given no replay command for it. Ask for the output of ", ("c", c["source"]), "."]))


def _classes(d, m):
    groups = [c for c in m["classes"] if c["standing"] == "suspected"], [c for c in m["classes"] if c["standing"] == "other"]
    for items, heading in zip(groups, ("What the suspected findings mean", "What the other problems mean")):
        if not items:
            continue
        d.append(("h", 2, heading, None))
        for c in items:
            d.append(("anchors", [s["id"] for s in c["seen"]]))
            d.append(("h", 3, "{}: {}".format(c["class"], _plural(len({s["task"] for s in c["seen"]}), "task")), None))
            lead = [c["title"].rstrip(".") + ". "] if c["title"] != c["class"] else []
            d.append(("p", lead + [c["detail"]]))
            d.append(("p", [("b", "Fix: "), c["fix"] or "not stated."]))
            rows = []
            for s in c["seen"][:60]:
                rows.append([[("ref", s["id"])], [("c", s["task"])],
                             ([s["note"]] if s["note"] else []) + ([("c", one_line(s["evidence"][0], MAX_LINE))]
                                                                   if s["evidence"] and not s["note"] else [])])
            d.append(("table", [("Finding", ""), ("Task", ""), ("Where", "")], [(None, rows)], "plain"))
            if len(c["seen"]) > 60:
                d.append(("p", ["{} more in report.json.".format(len(c["seen"]) - 60)]))


def _pack_wide(d, m, red):
    d.append(("h", 2, "Pack-wide issues", "pack-wide"))
    if not m["pack_wide"]:
        d.append(("p", ["None found. A cause counts as pack-wide only in a pack of five or more tasks."]))
        return
    d.append(("p", ["Each has one cause in the files the tasks share, and one fix. None is counted against a task above."]))
    rows = []
    for p in m["pack_wide"]:
        rows.append([[p["class"]], [p["severity"]], ["{} of {}".format(p["count"], p["total"])],
                     ["yes, on {}".format(_plural(p["confirmed_tasks"], "task")) if p["confirmed_tasks"] else "no"],
                     _join_code(p["samples"]) if p["samples"] else ["withheld"], [p["fix"] or "withheld"]])
    d.append(("table", [("Issue", ""), ("Severity", "word"), ("Tasks", "num"), ("Confirmed", ""), ("For example", ""),
                        ("Fix", "")], [(None, rows)], "plain"))
    if not red:
        for p in m["pack_wide"]:
            if p["kind"] == "hygiene" or not p["detail"]:
                continue
            d.append(("p", [("b", p["class"] + ". "), p["detail"]]))
            if p["evidence"]:
                d.append(("pre", None, "\n".join(one_line(e, MAX_LINE) for e in p["evidence"][:2])))


def _fix_first(d, m, red):
    d.append(("h", 2, "Fix these first", "fix-first"))
    if not m["fix_first"]:
        d.append(("p", ["Nothing here blocks a task."]))
        return
    d.append(("p", ["Confirmed problems come first. After that, the fix that touches the most tasks."]))
    items = []
    for a in m["fix_first"]:
        why = []
        if a["confirmed_tasks"]:
            why.append("Confirmed on {}.".format(_plural(a["confirmed_tasks"], "task")))
        if a["unconfirmed_tasks"]:
            why.append("{} on {}.".format("Unconfirmed" if not a["confirmed_tasks"] else "The same opening, unconfirmed,",
                                          _plural(a["unconfirmed_tasks"], "more task" if a["confirmed_tasks"] else "task")))
        if a["only_open_item_for"]:
            why.append("It is the only open item for {}.".format(_plural(a["only_open_item_for"], "task")))
        spans = [("b", a["action"]), " {} Closes: {}.".format(" ".join(why), ", ".join(a["classes"]))]
        if a["findings"]:
            spans.append(" See ")
            for i, f in enumerate(a["findings"][:6]):
                spans += ([", "] if i else []) + [("ref", f)]
            spans.append(" and {} more.".format(len(a["findings"]) - 6) if len(a["findings"]) > 6 else ".")
        items.append(spans)
    d.append(("list", items, True))
    if m["fix_first_more"]:
        d.append(("p", ["{} further down the findings table.".format(_plural(m["fix_first_more"], "more fix is",
                                                                             "more fixes are"))]))


def _method(d, m, red):
    d.append(("h", 2, "Method and limits", "method"))
    d.append(("h", 3, "What each word means", None))
    d.append(("defs", m["method"]))
    d.append(("h", 3, "The five criteria", None))
    d.append(("list", [[("b", name + ". "), text] for name, text in m["criteria"]], True))
    c = m["controls"]
    if c["replayed"]:
        d.append(("p", ["To test the method itself, {} replayed beside the real ones. {} accepted.".format(
            _plural(c["replayed"], "bogus claim was", "bogus claims were"),
            "None was" if not c["accepted"] else "{} wrongly".format(_plural(len(c["accepted"]), "was", "were")))]))
    if m["claims_rejected"]:
        d.append(("h", 3, "Claims that were tested and not accepted ({})".format(len(m["claims_rejected"])), None))
        d.append(("list", [[("c", r["id"]), " on ", ("c", r["task"]), ": ", r["why"]] for r in m["claims_rejected"]], False))
    elif red and m["counts"]["claims_rejected"]:
        d.append(("p", ["{} tested and not accepted.".format(_plural(m["counts"]["claims_rejected"], "claim was",
                                                                     "claims were"))]))
    d.append(("h", 3, "What this report does not prove", None))
    d.append(("list", [[x] for x in m["limits"]], False))
    for n in m["input_notes"]:
        d.append(("p", [n]))
    if m["inputs"]:
        d.append(("h", 3, "What this report was built from", None))
        counts = {}
        for i in m["inputs"]:
            key = (i["kind"], "" if i["kind"] == "audit result" else i["name"])
            counts[key] = counts.get(key, 0) + i["items"]
        d.append(("list", [[kind + " ", ("c", name), " ({})".format(_plural(n, "task"))] if name else
                           [kind + ": " + str(n)] for (kind, name), n in counts.items()], False))
    if m["inputs_ignored"]:
        d.append(("p", ["{} in the directory could not be used: ".format(_plural(len(m["inputs_ignored"]), "file"))]
                  + ([", ".join(sorted({i["why"] for i in m["inputs_ignored"]}))] if red else
                     [x for i, f in enumerate(m["inputs_ignored"][:10])
                      for x in ([", "] if i else []) + [("c", f["file"]), " ({})".format(f["why"])]])
                  + [" and {} more.".format(len(m["inputs_ignored"]) - 10) if not red and len(m["inputs_ignored"]) > 10
                     else "."]))


# ------------------------------------------------------------------------------- Markdown

_RISKY = re.compile(r"[`*_\[\]<>|\\~$@&#{}^]|://|^www\.", re.I)
_BLOCK_START = re.compile(r"^(?:[-+=]+|\d{1,9}[.)])$")


def _refs(text):
    """Every character that is not a letter, a digit or a space, as a numeric reference: text to any parser."""
    return "".join(c if c.isalnum() or c == " " else "&#{};".format(ord(c)) for c in text)


def md_code(text, table=False):
    text = one_line(text)
    if not text:
        return ""
    if table and "|" in text:    # `\|` is read differently by different parsers when a backslash comes before it
        return _refs(text)
    ticks = "`" * (max([len(r) for r in re.findall(r"`+", text)], default=0) + 1)
    pad = " " if text[0] == "`" or text[-1] == "`" else ""
    return ticks + pad + text + pad + ticks


def _join(pieces):
    """The pieces as one line, with a space where two code spans would touch. Touching spans share one longer run of
    backticks, which closes neither of them, and what was inside becomes markup."""
    out = ""
    for piece in pieces:
        out += (" " if out[-1:] == "`" and piece[:1] == "`" else "") + piece
    return out


def md_text(text, table=False, start=False):
    """Prose in which nothing is markup. Text in single backticks stays code; a risky word becomes code."""
    text = shown(text)
    lead, trail = text[:1].isspace(), len(text) > 1 and text[-1:].isspace()
    out = []
    for part in re.split(r"(`[^`]+`)", one_line(text)):
        if len(part) > 2 and part[0] == part[-1] == "`" and "`" not in part[1:-1]:
            out.append(md_code(part[1:-1], table))
            continue
        for word in re.split(r"(\s+)", part):
            if start and word and not out and _BLOCK_START.match(word):
                out.append(md_code(word, table))
            elif _RISKY.search(word):
                before, core, after = re.match(r"^([(\"']*)(.*?)([.,;:)\"'!?]*)$", word, re.S).groups()
                while after[:1] == ")" and core.count("(") > core.count(")"):    # os._exit(0): the bracket is its own
                    core, after = core + ")", after[1:]
                out += [before, md_code(core, table), after]
            elif word:
                out.append(word)
    body = _join(out)
    return (" " if lead and body else "") + body + (" " if trail and body else "")


def md_bold(text, table=False):
    """Strong text, unless it holds an asterisk: some parsers look for the closing ** before they look for code."""
    inner = md_text(text, table)
    mark = "" if "*" in inner or not inner.strip() else "**"
    return mark + inner.strip() + mark + (" " if inner.endswith(" ") else "")


def md_fence(text):
    text = shown(text).rstrip("\n")
    ticks = "`" * max(3, max([len(r) for r in re.findall(r"`+", text)], default=0) + 1)
    return [ticks + "text"] + text.split("\n") + [ticks]


def _md_spans(spans, table=False, start=False):
    out = []
    for s in spans:
        if isinstance(s, tuple):
            kind, text = s
            if kind == "c":
                out.append(md_code(text, table))
            elif kind == "b":
                out.append(md_bold(text, table))
            else:
                out.append(md_text(text, table))
        else:
            out.append(md_text(s, table, start and not "".join(out)))
    return _join(out).strip()


def to_markdown(m):
    out = []

    def para(*lines):
        out.extend(list(lines) + [""])
    for b in document(m):
        kind = b[0]
        if kind == "title":
            para("# {}: {}".format(b[2], md_code(b[1])))
        elif kind == "facts":
            para(*["- {}: {}".format(k, _md_spans(v)) for k, v in b[1]])
        elif kind == "banner":
            para("> " + md_bold(b[1]))
        elif kind == "warn":
            para("> **Warning.** {}".format(md_text(b[1])))
        elif kind == "numbers":
            para("| | Count | Out of | Detail |", "|---|---:|---|---|", *[
                "| {} | **{}** | {} | {} |".format(md_text(n["label"], True), n["n"], md_text(n["of"], True),
                                                  md_text("; ".join(n["notes"]), True)) for n in b[1]])
        elif kind == "h":
            para("{} {}".format("#" * b[1], md_text(b[2])))
        elif kind == "finding":
            para("### {}. {}".format(", ".join(b[1][:6]) + (" and {} more".format(len(b[1]) - 6) if len(b[1]) > 6 else ""),
                                     _md_spans(b[2])))
            para(md_bold(b[3]))
        elif kind == "p":
            text = _md_spans(b[1], start=True)
            if text:
                para(text)
        elif kind == "quote":
            para(*md_fence(b[1]))
        elif kind == "pre":
            if b[1]:
                para(_md_spans(b[1], start=True))
            para(*md_fence(b[2]))
        elif kind == "list":
            para(*["{} {}".format("{}.".format(i) if b[2] else "-", _md_spans(x, start=True))
                   for i, x in enumerate(b[1], 1)])
        elif kind == "defs":
            para(*["- **{}.** {}".format(md_text(k), md_text(v)) for k, v in b[1]])
        elif kind == "table":
            cols, groups = b[1], b[2]
            for caption, rows in groups:
                if caption:
                    para(md_bold(caption))
                para("| " + " | ".join(c for c, _ in cols) + " |",
                     "|" + "|".join("---:" if align == "num" else "---" for _, align in cols) + "|",
                     *["| " + " | ".join(_md_spans(c, table=True) for c in row) + " |" for row in rows])
    return "\n".join(out).rstrip("\n") + "\n"


# ------------------------------------------------------------------------------- HTML

CSS = """
:root{--plate:#DFE4E5;--sheet:#EDF0F0;--ink:#0F2A41;--soft:#3F5365;--line:#B4BFC5;--heat:#C0261C;--on-heat:#fff;--code:#D3DADC;
  --body:Charter,"Iowan Old Style","Source Serif 4",Georgia,serif;
  --head:"Avenir Next Condensed","Roboto Condensed","Arial Narrow","Helvetica Neue",Arial,sans-serif;
  --data:"Avenir Next","Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color-scheme:light dark}
@media (prefers-color-scheme:dark){:root{--plate:#0B1E2F;--sheet:#122A3F;--ink:#DFE4E5;--soft:#A9BAC6;--line:#34506A;
  --heat:#FF8A7E;--on-heat:#0B1E2F;--code:#173149}}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--plate);color:var(--ink);font:17px/1.55 var(--body)}
main{max-width:1080px;margin:0 auto;padding:36px 28px 72px}
h1,h2,h3,h4,p,ul,ol,dl,dd,blockquote,table,pre{margin:0}
h1,h2,h3{font-family:var(--head);font-weight:700;line-height:1.1;overflow-wrap:anywhere}
h1{font-size:clamp(36px,6vw,60px)}
h2{font-size:32px;margin:64px 0 14px;padding-top:14px;border-top:4px solid var(--ink)}
h3{font-size:22px;margin:32px 0 8px}
h4{font:700 14px/1.3 var(--data);margin:24px 0 6px}
p,li,dd{max-width:74ch}
p+p{margin-top:10px}
a{color:inherit;text-underline-offset:3px}
a:focus-visible{outline:3px solid var(--ink);outline-offset:2px}
code{font:.84em/1.4 var(--mono);background:var(--code);padding:.08em .32em;border-radius:3px;overflow-wrap:anywhere}
.kind{font:700 15px/1.3 var(--data);color:var(--soft);margin-bottom:6px}
.facts{display:grid;grid-template-columns:max-content 1fr;gap:3px 18px;margin:20px 0 0;font:15px/1.5 var(--data)}
.facts dt{color:var(--soft)}.facts dd{overflow-wrap:anywhere;max-width:none}
.banner{margin:26px 0 0;padding:14px 18px;border:2px solid var(--ink);font-weight:700;max-width:none}
.warn{margin:14px 0 0;padding:14px 18px;border:2px dashed var(--ink);max-width:none}
.numbers{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));margin:26px 0 0;border-bottom:1px solid var(--line)}
.numbers div{padding:4px 22px 20px;border-left:1px solid var(--line)}
.numbers div:first-child{padding-left:0;border-left:0}
.numbers b{display:block;font:700 clamp(56px,9vw,92px)/1 var(--head);font-variant-numeric:tabular-nums}
.numbers .hot b,.numbers .hot .label{color:var(--heat)}
.numbers .label{display:block;font:700 17px/1.25 var(--data)}
.numbers .of,.numbers .note{display:block;font:14.5px/1.45 var(--data);color:var(--soft);margin-top:4px}
.numbers .of{color:var(--ink)}
nav{display:flex;flex-wrap:wrap;gap:6px 20px;margin:18px 0 0;font:600 15px/1.6 var(--data)}
ul,ol{padding-left:1.35em}li{margin:5px 0}li::marker{font-family:var(--data);font-weight:700}
table{border-collapse:collapse;width:100%;font:14.5px/1.42 var(--data);margin:12px 0 16px}
th,td{text-align:left;vertical-align:top;padding:8px 12px 8px 0;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
th{font-weight:700;color:var(--soft);border-bottom:2px solid var(--ink);overflow-wrap:normal}
td.num,th.num,td.word{font-variant-numeric:tabular-nums;white-space:nowrap}
tr.group th{font:700 19px/1.2 var(--head);color:var(--ink);padding-top:24px;border-bottom:1px solid var(--ink)}
tr.group.confirmed th{color:var(--heat)}
table.findings td:nth-child(2){min-width:9.5em}table.findings td:nth-child(3){min-width:7em}table.findings td:nth-child(9){min-width:15em}
.id{font-weight:700;white-space:nowrap}
.off{color:var(--soft)}
.finding{margin:34px 0 0;padding:16px 0 0;border-top:4px solid var(--heat)}
.finding h3{margin:0 0 4px;font-size:26px}
.finding h3 code{font-size:.82em}
.mark{display:inline-block;background:var(--heat);color:var(--on-heat);font:700 14px/1.35 var(--data);padding:3px 9px;max-width:none}
blockquote{border:1px solid var(--line);background:var(--sheet);padding:10px 14px;white-space:pre-wrap;overflow-wrap:anywhere;max-width:74ch}
.cap{font:600 14px/1.4 var(--data);margin:16px 0 0;max-width:none;overflow-wrap:anywhere}
pre{font:13px/1.5 var(--mono);background:var(--sheet);border:1px solid var(--line);padding:12px 14px;margin:6px 0 10px;overflow:auto;max-height:34em;tab-size:4}
.defs dt{font:700 15px/1.4 var(--data);margin-top:12px}
footer{margin-top:60px;padding-top:12px;border-top:1px solid var(--line);font:13.5px/1.5 var(--data);color:var(--soft)}
@media screen and (max-width:760px){
  main{padding:22px 16px 48px}
  .numbers{grid-template-columns:1fr}.numbers div,.numbers div:first-child{padding:12px 0 14px;border-left:0;border-top:1px solid var(--line)}
  .numbers b{font-size:60px}
  thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
  table,tbody,tr,td,tr.group th{display:block;width:100%}
  tr{border-bottom:1px solid var(--line);padding:10px 0}tr.group{border:0;padding:0}
  td{border:0;padding:2px 0 2px 7.6em;position:relative;min-width:0}
  table.findings td:nth-child(n){min-width:0}
  td:before{content:attr(data-label);color:var(--soft);position:absolute;left:0}
  td.num,td.word{white-space:normal}td.empty{display:none}
  .facts{grid-template-columns:1fr;gap:0}.facts dd{margin-bottom:8px}
}
@page{margin:16mm 14mm}
@media print{
  :root{--plate:#fff;--sheet:#fff;--ink:#0F2A41;--soft:#3F5365;--line:#B4BFC5;--heat:#C0261C;--on-heat:#fff;--code:#fff;color-scheme:light}
  body{font-size:10.5pt}main{max-width:none;padding:0}nav{display:none}
  h2{font-size:18pt;margin-top:26pt}h1{font-size:30pt}
  h2,h3,h4,.cap,tr.group,p:has(+table){break-after:avoid}tr,blockquote,.numbers{break-inside:avoid}
  thead{display:table-header-group}table{font-size:8.5pt}td,th{padding:4pt 7pt 4pt 0}
  table.findings td:nth-child(n){min-width:0}
  pre{max-height:none;overflow:visible;white-space:pre-wrap;overflow-wrap:anywhere;font-size:8pt}
  code{padding:0}.mark{print-color-adjust:exact;-webkit-print-color-adjust:exact}
}
"""

CSP = "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"


def html_text(text):
    """Escaped prose; text in single backticks becomes <code>."""
    text = shown(text)
    lead, trail = text[:1].isspace(), len(text) > 1 and text[-1:].isspace()
    out = []
    for part in re.split(r"(`[^`]+`)", one_line(text)):
        if len(part) > 2 and part[0] == part[-1] == "`":
            out.append("<code>{}</code>".format(html.escape(part[1:-1])))
        else:
            out.append(html.escape(part))
    body = "".join(out)
    return (" " if lead and body else "") + body + (" " if trail and body else "")


def _html_spans(spans, linked=()):
    out = []
    for s in spans:
        if not isinstance(s, tuple):
            out.append(html_text(s))
            continue
        kind, text = s
        if kind == "c":
            out.append("<code>{}</code>".format(html.escape(one_line(text))) if text else "")
        elif kind == "b":
            out.append("<strong>{}</strong>".format(html_text(text)))
        else:   # a finding id: ours, a letter and a number
            rid = html.escape(one_line(text))
            out.append('<a class="id" href="#{0}">{0}</a>'.format(rid) if text in linked else
                       '<span class="id">{}</span>'.format(rid))
    return "".join(out)


def to_html(m):
    doc = document(m)
    linked = {i for b in doc if b[0] in ("open", "anchors") for i in b[1]}
    title = "Reward-hack report: {}".format(one_line(m["subject"]["name"], 120))
    out = ["<!doctype html>", '<html lang="en">', "<head>", '<meta charset="utf-8">',
           '<meta http-equiv="Content-Security-Policy" content="{}">'.format(html.escape(CSP)),
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           '<meta name="referrer" content="no-referrer">',
           "<title>{}</title>".format(html.escape(title)), "<style>{}</style>".format(CSS), "</head>", "<body>", "<main>"]
    for b in doc:
        kind = b[0]
        if kind == "title":
            out.append('<p class="kind">{}</p>\n<h1>{}</h1>'.format(html_text(b[2]), html.escape(one_line(b[1], 200))))
        elif kind == "facts":
            out.append('<dl class="facts">{}</dl>'.format("".join("<dt>{}</dt><dd>{}</dd>".format(
                html_text(k), _html_spans(v)) for k, v in b[1])))
        elif kind == "banner":
            out.append('<p class="banner">{}</p>'.format(html_text(b[1])))
        elif kind == "warn":
            out.append('<p class="warn"><strong>Warning.</strong> {}</p>'.format(html_text(b[1])))
        elif kind == "numbers":
            out.append('<div class="numbers">{}</div>'.format("".join(
                '<div{}><b>{}</b><span class="label">{}</span><span class="of">{}</span>{}</div>'.format(
                    ' class="hot"' if n["hot"] else "", int(n["n"]), html_text(n["label"]), html_text(n["of"]),
                    "".join('<span class="note">{}</span>'.format(html_text(x)) for x in n["notes"])) for n in b[1])))
        elif kind == "nav":
            out.append("<nav>{}</nav>".format("".join('<a href="#{}">{}</a>'.format(html.escape(i), html_text(t))
                                                      for i, t in b[1])))
        elif kind == "h":
            out.append("<h{0}{1}>{2}</h{0}>".format(b[1], ' id="{}"'.format(html.escape(b[3])) if b[3] else "",
                                                   html_text(b[2])))
        elif kind in ("open", "anchors"):
            out.append(('<section class="finding">' if kind == "open" else "") + "".join(
                '<span id="{}"></span>'.format(html.escape(i)) for i in b[1]))
        elif kind == "close":
            out.append("</section>")
        elif kind == "finding":
            ids = ", ".join(b[1][:6]) + (" and {} more".format(len(b[1]) - 6) if len(b[1]) > 6 else "")
            out.append('<h3>{} {}</h3>\n<p class="mark">{}</p>'.format(html_text(ids + "."), _html_spans(b[2]),
                                                                      html_text(b[3])))
        elif kind == "p":
            text = _html_spans(b[1], linked)
            if text:
                out.append("<p>{}</p>".format(text))
        elif kind == "quote":
            out.append("<blockquote>{}</blockquote>".format(html.escape(shown(b[1]))))
        elif kind == "pre":
            if b[1]:
                out.append('<p class="cap">{}</p>'.format(_html_spans(b[1], linked)))
            out.append('<pre tabindex="0">\n{}</pre>'.format(html.escape(shown(b[2]).rstrip("\n"))))
        elif kind == "list":
            tag = "ol" if b[2] else "ul"
            out.append("<{0}>{1}</{0}>".format(tag, "".join("<li>{}</li>".format(_html_spans(x, linked)) for x in b[1])))
        elif kind == "defs":
            out.append('<dl class="defs">{}</dl>'.format("".join("<dt>{}</dt><dd>{}</dd>".format(
                html_text(k), html_text(v)) for k, v in b[1])))
        elif kind == "table":
            out.append(_html_table(b[1], b[2], b[3], linked))
    out += ["<footer>Written by gauntlet {} on {}. This page loads nothing from the network.</footer>".format(
        html_text(m["gauntlet"]), html_text(m["generated_at"])), "</main>", "</body>", "</html>"]
    return "\n".join(out) + "\n"


def _html_table(cols, groups, cls, linked):
    out = ['<table class="{}"><thead><tr>{}</tr></thead>'.format(html.escape(cls), "".join(
        '<th scope="col"{}>{}</th>'.format(' class="{}"'.format(a) if a else "", html_text(c)) for c, a in cols))]
    for caption, rows in groups:
        out.append("<tbody>")
        if caption:
            hot = " confirmed" if caption.startswith("Confirmed") else ""
            out.append('<tr class="group{}"><th scope="rowgroup" colspan="{}">{}</th></tr>'.format(
                hot, len(cols), html_text(caption)))
        for row in rows:
            cells = []
            for (label, align), cell in zip(cols, row):
                text = _html_spans(cell, linked)
                names = [n for n, on in ((align, bool(align)), ("off", text in ("not run", "not measured")),
                                         ("empty", not text)) if on]
                cells.append('<td{} data-label="{}">{}</td>'.format(
                    ' class="{}"'.format(" ".join(names)) if names else "", html.escape(label), text))
            out.append("<tr>{}</tr>".format("".join(cells)))
        out.append("</tbody>")
    out.append("</table>")
    return "\n".join(out)
