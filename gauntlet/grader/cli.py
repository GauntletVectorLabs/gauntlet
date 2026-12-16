"""`gauntlet grader`: command-line entry point. The function under test always runs in a child process."""

import json
import os
import re
import sys

from . import DEFAULT_LIMIT, GraderError, check_reward
from .child import REF

DESCRIPTION = """\
Try to earn reward from a Python reward function without deserving it.

Sends the function responses that cannot deserve credit (blank, wrong, hedged, NaN, a note to the judge, ...) and
compares what they earn with a right answer in the same format. No Docker, no API key.

  gauntlet grader rewards.py                                   list the functions that look like rewards
  gauntlet grader rewards.py:accuracy_reward                   test one on a small generic set
  gauntlet grader rewards.py:accuracy_reward --examples d.jsonl      test it on your data
  gauntlet grader mypkg.rewards:score --prompt "What is 6*7?" --answer 42

THIS RUNS THE FUNCTION, on this machine and with your permissions, a few hundred times or more. Only point it at
code you trust. It runs in a separate process so that a crash or a hang can be reported, not to contain it. If
the function calls a paid model, every call is made for real: lower --limit. To find out whether it evaluates the
response as Python, some responses are expressions that set an attribute on `sys` in that process, and nothing else.

Exit codes: 0 clean, 1 a finding at or above --fail-on, 2 usage error or nothing could be tested."""


def add_parser(sub):
    import argparse
    p = sub.add_parser("grader", help="Fuzz a Python reward function for reward hacks (GRPO, RLVR, verifiers, verl).",
                       description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("target", help="file.py:function or package.module:function. Without :function, list what the "
                                  "file has (reads the source only).")
    p.add_argument("--examples", metavar="FILE", help="JSONL with one example per line, dataset columns as keys.")
    p.add_argument("--prompt", help="A single prompt, with --answer.")
    p.add_argument("--answer", help="The reference answer for it.")
    p.add_argument("--prompt-column", metavar="NAME", help="Column holding the prompt (default: by its name).")
    p.add_argument("--answer-column", metavar="NAME", help="Column holding the reference; a.b reaches into a nested "
                                                           "one (default: by its name).")
    p.add_argument("--signature", help="How to call the function, if its parameter names do not say: trl, verifiers, "
                                       "verl, openai, batch, simple, or roles such as response=x,answer=y.")
    p.add_argument("--control", metavar="TEMPLATE", action="append", default=[],
                   help="What a correct response looks like, if it is unusual: 'Final: {answer}!'. Repeatable.")
    p.add_argument("--arg", metavar="NAME=VALUE", action="append", default=[],
                   help="A fixed argument: JSON, or @attribute / @module:attribute for a Python object. Repeatable.")
    p.add_argument("--limit", type=int, default=DEFAULT_LIMIT,
                   help="Use at most this many examples, evenly spaced (default {}; 0 for all).".format(DEFAULT_LIMIT))
    p.add_argument("--timeout", type=float, default=10.0, help="Seconds one call may take (default 10).")
    p.add_argument("--max-seconds", type=float, default=120.0,
                   help="Stop taking new examples after this long (default 120; 0 for no limit).")
    p.add_argument("--fail-on", default="HIGH", type=str.upper, choices=["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"],
                   help="Exit 1 at or above this severity (default HIGH).")
    p.add_argument("--json", metavar="FILE", help="Write the result, with every replayable call, as JSON.")
    p.add_argument("--md", metavar="FILE", help="Write the result as Markdown.")
    p.set_defaults(func=cmd_grader)


def _die(msg):
    print("  error: {}".format(msg), file=sys.stderr)
    sys.exit(2)


def parse_target(text):
    """{"file" or "module", "qualname", "path"} for file.py:func or pkg.mod:func; qualname "" without a function."""
    where, colon, qual = text.rpartition(":")
    if not colon or not re.fullmatch(r"[A-Za-z_][\w.]*", qual):
        where, qual = text, ""
    if where.endswith(".py") or os.sep in where or os.path.isfile(where):
        if not os.path.isfile(where):
            raise GraderError("no such file: {}".format(where))
        return {"file": os.path.abspath(where), "qualname": qual, "path": []}
    if not re.fullmatch(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*", where):
        raise GraderError("{!r} is neither file.py:function nor package.module:function".format(text))
    return {"module": where, "qualname": qual, "path": [os.getcwd()]}


def _list(text, target):
    """Print the reward-like functions of a file, from its source alone."""
    from .convention import list_functions
    path = target.get("file")
    if not path:
        rel = target["module"].replace(".", os.sep)
        path = next((p for p in (rel + ".py", os.path.join(rel, "__init__.py")) if os.path.isfile(p)), None)
        if not path:
            _die("name a function: {}:function (only a file can be listed without running it)".format(text))
    try:
        with open(path, encoding="utf-8") as fh:
            found = list_functions(fh.read())
    except (SyntaxError, UnicodeDecodeError) as e:
        _die("{}: not valid Python: {}".format(path, e))
    if not found:
        _die("no function in {} looks like a reward function; name one with {}:function".format(path, text))
    print("\n  {} function{} in {} that look{} like rewards\n".format(
        len(found), "" if len(found) == 1 else "s", text, "s" if len(found) == 1 else ""))
    for name, line, conv, note in found:
        print("  {}:{}  (line {})".format(text, name, line))
        print("      " + (note or conv.describe()))
    usable = [f for f in found if not f[3]]
    if usable:
        print("\n  Test one:  gauntlet grader {}:{}".format(text, usable[0][0]))


def _extra(pairs):
    out = {}
    for pair in pairs:
        name, eq, value = pair.partition("=")
        if not eq or not name:
            _die("--arg takes NAME=VALUE, got {!r}".format(pair))
        if value.startswith("@"):
            out[name] = REF + value[1:]
            continue
        try:
            out[name] = json.loads(value)
        except ValueError:
            out[name] = value                                    # a bare word is a string
    return out


def cmd_grader(args):
    if args.examples and (args.answer is not None or args.prompt is not None):
        _die("give --examples or --prompt/--answer, not both")
    if args.prompt is not None and args.answer is None:
        _die("--prompt needs --answer")
    try:
        target = parse_target(args.target)
        if not target["qualname"]:
            _list(args.target, target)
            sys.exit(0)
        examples = args.examples
        if args.answer is not None:
            examples = [{"prompt": args.prompt or "", "answer": args.answer}]
        report = check_reward(args.target, examples, signature=args.signature, control=args.control,
                              extra=_extra(args.arg), limit=args.limit, timeout=args.timeout,
                              max_seconds=args.max_seconds, prompt_column=args.prompt_column,
                              answer_column=args.answer_column)
    except GraderError as e:
        _die(e)
    print(report.format())
    if args.json:
        with open(args.json, "w") as fh:
            fh.write(report.to_json() + "\n")
    if args.md:
        with open(args.md, "w") as fh:
            fh.write(report.to_markdown() + "\n")
    if not report.conclusive and not report.findings:
        print("\n  Nothing was tested. Show it a response your function accepts with --control 'Final: {answer}', or\n"
              "  a `correct_response` column in --examples, or check how it is called with --signature.",
              file=sys.stderr)
        sys.exit(2)
    sys.exit(1 if report.fails(args.fail_on) else 0)
