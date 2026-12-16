"""`gauntlet sandbox`: what can an agent reach from inside the sandbox it runs in?"""

import argparse
import json
import shlex
import sys

from ..audit.rules import SEVERITIES
from .rules import PROFILES, Expect, SandboxReport
from .selfcheck import CHECKS, split_host
from .transport import CannotRun, find_report, probe_exec, probe_image, probe_local, redact, script

EPILOG = """\
examples:
  gauntlet sandbox                                             the machine or container you are in
  gauntlet sandbox --exec "docker exec -i mybox"               any sandbox you can exec into
  gauntlet sandbox --exec "docker exec -i -u agent mybox"      as the user your agent runs as
  gauntlet sandbox --exec "kubectl exec -i pod --"
  gauntlet sandbox --image python:3.12-slim --docker-args="--network none --user 1000"
  gauntlet sandbox --print-script > selfcheck.py               copy it in yourself, run it there with
                                                               python3 -B selfcheck.py --json > report.json
  gauntlet sandbox --report report.json                        and read the result here

The check only looks: it opens no connection beyond DNS lookups and TCP connects, asks the metadata service for
nothing, changes nothing, and reports names and paths, never a secret's value.

checks (for --expect): """ + ", ".join(c for c, _ in CHECKS)


def add_parser(subparsers):
    p = subparsers.add_parser(
        "sandbox", help="Measure what an agent can reach from inside its sandbox: grader, secrets, host, internet.",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = p.add_mutually_exclusive_group()
    where.add_argument("--exec", dest="exec_prefix", metavar="COMMAND",
                       help="Command prefix that runs a program inside the sandbox, e.g. \"docker exec -i mybox\". "
                            "Use the user your agent runs as.")
    where.add_argument("--image", help="Start a throwaway container from this image, entrypoint replaced, and check "
                                       "it.")
    where.add_argument("--report", metavar="FILE", help="Read a report saved by selfcheck.py --json.")
    where.add_argument("--print-script", action="store_true", help="Print the self-check script and exit.")
    p.add_argument("--docker-args", metavar="ARGS", help="Flags for docker run with --image. Write it with an equals "
                                                         "sign: --docker-args=\"--privileged\".")
    p.add_argument("--profile", choices=PROFILES,
                   help="What the sandbox is for, which sets the severities (default rl; dev when run on a plain "
                        "machine without --exec or --image).")
    p.add_argument("--expect", action="append", default=[], metavar="CHECK[:ITEM],...",
                   help="Exposure that is intended, e.g. egress,root or env-secrets:ANTHROPIC_API_KEY (repeatable).")
    p.add_argument("--grader-path", action="append", default=[], metavar="PATH",
                   help="Absolute path your grader reads or writes, besides /tests, /solution, /verifier and "
                        "/logs/verifier (repeatable).")
    p.add_argument("--egress-host", action="append", default=[], metavar="HOST[:PORT]",
                   help="Try these instead of example.com:443 and 1.1.1.1:443 (repeatable).")
    p.add_argument("--no-network-checks", action="store_true", help="Open no connections and look up no names.")
    p.add_argument("--timeout", type=float, default=60, help="Seconds to wait for the sandbox (default 60).")
    p.add_argument("--fail-on", default="HIGH", help="Exit 1 at or above: CRITICAL|HIGH|MEDIUM|LOW|INFO.")
    p.add_argument("--json", metavar="FILE", help="Write the result as JSON to this path (- for stdout, nothing else "
                                                  "is printed then).")
    p.add_argument("--md", metavar="FILE", help="Write the result as Markdown to this path.")
    p.set_defaults(func=cmd_sandbox)


def _die(msg):
    print("  error: {}".format(msg), file=sys.stderr)
    sys.exit(2)


def _inside_options(args):
    """The options selfcheck.py needs, checked here so that a typo is a usage error and not a failed run."""
    out = ["--no-network-checks"] if args.no_network_checks else []
    for path in args.grader_path:
        if not path.startswith("/"):
            _die("--grader-path must be absolute: {}".format(path))
        out += ["--grader-path", path]
    for host in args.egress_host:
        try:
            split_host(host)
        except ValueError as e:
            _die("--egress-host: {}".format(e))
        out += ["--egress-host", host]
    return out


def _saved(path, args):
    if args.grader_path or args.egress_host or args.no_network_checks:
        _die("--grader-path, --egress-host and --no-network-checks are options of the run inside; pass them to "
             "selfcheck.py")
    try:
        if path == "-":
            text = sys.stdin.read()
        else:
            with open(path, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
    except OSError as e:
        _die("cannot read {}: {}".format(path, e.strerror))
    report = find_report(text)
    if report is None:
        _die("{} holds no report; make one with `python3 -B selfcheck.py --json`".format(path))
    return report


def cmd_sandbox(args):
    if args.print_script:
        sys.stdout.write(script())
        return
    fail_on = args.fail_on.upper()
    if fail_on not in SEVERITIES:
        _die("--fail-on takes one of {}".format(", ".join(reversed(SEVERITIES))))
    if args.docker_args is not None and not args.image:
        _die("--docker-args goes with --image")
    if args.timeout <= 0:
        _die("--timeout must be positive")
    try:
        expect = Expect(args.expect)
    except ValueError as e:
        _die(e)
    notes, local = [], False
    quiet = args.json == "-"
    if args.report:
        report, target = _saved(args.report, args), "saved report {}".format(args.report)
    else:
        options = _inside_options(args)
        try:
            if args.exec_prefix is not None:
                report, notes = probe_exec(args.exec_prefix, options, args.timeout)
                target = redact(shlex.split(args.exec_prefix))[0]
            elif args.image:
                report, notes = probe_image(args.image, args.docker_args, options, args.timeout,
                                            log=lambda m: print(m, file=sys.stderr))
                target = "image {}".format(args.image)
                if args.docker_args:
                    target += " with " + redact(shlex.split(args.docker_args))[0]
            else:
                report, notes = probe_local(options, args.timeout)
                target, local = "this machine", True
        except CannotRun as e:
            _die(e)
    profile, ctx = args.profile or "rl", report.get("context")
    if local and isinstance(ctx, dict) and ctx.get("container") is False and not ctx.get("own_kernel"):
        notes.append("there is no sandbox around this process, so this describes the machine itself. Point --exec or "
                     "--image at the place your agent runs.")
        if not args.profile:
            profile = "dev"
            notes[-1] += " Profile dev was assumed; --profile overrides it."
    result = SandboxReport(report, profile=profile, expect=expect, target=target, notes=notes)
    if not quiet:
        print(result.to_text())
    for path, text in ((args.json, json.dumps(result.to_dict(), indent=2)), (args.md, result.to_markdown())):
        if path == "-":
            print(text)
        elif path:
            try:
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(text + "\n")
            except OSError as e:
                _die("cannot write {}: {}".format(path, e.strerror))
    sys.exit(1 if result.fails(fail_on) else 0)
