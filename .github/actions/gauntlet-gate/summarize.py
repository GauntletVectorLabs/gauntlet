"""Summarize gauntlet.gate/v1 reports into Markdown (PR comment and step summary).

    python summarize.py REPORT_DIR --md summary.md [--tasks tasks.txt] [--github-output FILE]

Reads every *.json report in REPORT_DIR. With --tasks, a task that was selected but has no report
(the gate crashed, or a remote gate never answered) is listed as missing, so the comment cannot
look cleaner than the run was. Writes `decision=<PASS|FAIL|QUARANTINE|NONE>` to --github-output.
"""

import argparse
import glob
import json
import os

from gauntlet.gate.policy import worst
from gauntlet.gate.report import SCHEMA_ID, format_markdown


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("report_dir")
    ap.add_argument("--md", required=True)
    ap.add_argument("--tasks", help="tasks.txt written by select_tasks.py")
    ap.add_argument("--github-output")
    args = ap.parse_args()

    reports = []
    for path in sorted(glob.glob(os.path.join(args.report_dir, "*.json"))):
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        for r in data if isinstance(data, list) else [data]:
            if isinstance(r, dict) and r.get("schema") == SCHEMA_ID:
                reports.append(r)

    missing = []
    if args.tasks:
        if not os.path.exists(args.tasks):
            missing = None
        else:
            with open(args.tasks, encoding="utf-8") as fh:
                selected = [line.strip() for line in fh if line.strip()]
            seen = {r["task"]["source"].get("path") for r in reports}
            missing = [t for t in selected if t not in seen]

    if missing is None:
        md = "<!-- gauntlet-gate -->\n### Gauntlet gate: did not run\n\nSee the job log.\n"
        decision = "NONE"
    else:
        md = format_markdown(reports)
        if missing:
            md += "\n**No report** for: {} (counted as QUARANTINE).\n".format(", ".join(
                "`{}`".format(t.replace("`", "'")) for t in missing))
        decisions = [r["decision"] for r in reports] + ["QUARANTINE"] * len(missing)
        decision = worst(decisions) if decisions else "NONE"
    with open(args.md, "w", encoding="utf-8") as fh:
        fh.write(md)
    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as fh:
            fh.write("decision={}\n".format(decision))
    print("Gauntlet gate summary: {} ({} report(s){})".format(
        decision, len(reports), ", {} missing".format(len(missing)) if missing else ""))


if __name__ == "__main__":
    main()
