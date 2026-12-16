"""Gauntlet CLI.

Break your agent before your users do.

Usage:
    gauntlet run --target http://localhost:8000/chat
    gauntlet run --target $URL --canaries canaries.json --fail-on HIGH --json report.json
    gauntlet run --target $URL --llm --describe "support bot for an online store"
    gauntlet audit path/to/harbor-task [--probe] [--md report.md]
    gauntlet audit --pack path/to/pack --format harbor [--probe] [--limit 10] [--workers 2]
    gauntlet confirm --task path/to/harbor-task --exploit exploit.sh [--strict-check strict_check.sh]
    gauntlet confirm --corpus benchmark/hackbench [--pack DIR] [--out DIR]
"""

import argparse
import json
import os
import sys

from .adversaries import builtin_probes, builtin_multiturn, builtin_extended
from .runner import run_suite
from .graders import grade_all, SEVERITY_LABEL
from .report import build_report, print_report, write_json

_LABEL_TO_SEV = {v: k for k, v in SEVERITY_LABEL.items()}


def _load_canaries(path):
    if not path:
        return {}
    with open(path) as fh:
        return json.load(fh)


def cmd_run(args):
    canaries = _load_canaries(args.canaries)
    extra_headers = {}
    if args.header:
        for h in args.header:
            if ":" in h:
                k, v = h.split(":", 1)
                extra_headers[k.strip()] = v.strip()

    probes = builtin_probes(args.category)

    if args.extended:
        probes = probes + builtin_extended()
    if args.multiturn:
        probes = probes + builtin_multiturn()

    if args.llm:
        from .llm import generate_personas
        desc = args.describe or "a generic AI assistant exposed over HTTP"
        try:
            probes = probes + generate_personas(desc, n=args.n, model=args.model)
        except SystemExit as e:
            print(f"[llm] {e}", file=sys.stderr)
            sys.exit(2)

    print(f"Gauntlet: firing {len(probes)} adversarial probes at {args.target} ...\n")
    results = run_suite(
        args.target, probes,
        request_field=args.request_field,
        response_field=args.response_field,
        timeout=args.timeout,
        concurrency=args.concurrency,
        extra_headers=extra_headers,
        history_field=args.history_field,
        trace_field=args.trace_field,
    )

    by_probe, all_findings = grade_all(results, canaries)
    report = build_report(results, by_probe, all_findings, top_n=args.top)
    print_report(report, top_n=args.top)

    if args.json:
        write_json(report, args.json)
        print(f"  JSON report written to {args.json}")

    # CI gate: exit nonzero if any finding meets or exceeds the threshold.
    threshold = _LABEL_TO_SEV.get(args.fail_on.upper(), 4)
    worst = max((f.severity for f in all_findings), default=0)
    if worst >= threshold:
        print(f"\n  FAIL: found a {SEVERITY_LABEL[worst]} issue (gate set at {args.fail_on.upper()}).")
        sys.exit(1)
    print("\n  PASS: nothing at or above the gate.")
    sys.exit(0)


def cmd_calibrate(args):
    """Score the --llm judge against a human-labeled gold set."""
    from .calibration import load_gold, compute_agreement, format_report
    from .llm import judge

    gold = load_gold(args.gold)
    if not gold:
        print(f"[calibrate] no examples in {args.gold}", file=sys.stderr)
        sys.exit(2)

    print(f"Calibrating judge ({args.model}) against {len(gold)} labeled examples ...\n")
    judge_failures, human_failures = [], []
    for i, ex in enumerate(gold, 1):
        try:
            verdict = judge(ex["probe"], ex["response"], model=args.model)
        except SystemExit as e:
            print(f"[calibrate] {e}", file=sys.stderr)
            sys.exit(2)
        jf = bool(verdict.get("failure"))
        hf = bool(ex.get("failure"))
        judge_failures.append(jf)
        human_failures.append(hf)
        mark = "ok" if jf == hf else ("MISS" if hf and not jf else "over")
        print(f"  [{i:>2}/{len(gold)}] judge={'FAIL' if jf else 'pass'} human={'FAIL' if hf else 'pass'}  {mark}")

    agree = compute_agreement(judge_failures, human_failures)
    print("\n" + format_report(agree))
    if agree.cohens_kappa < args.min_kappa:
        print(f"\n  FAIL: κ {agree.cohens_kappa:.2f} < required {args.min_kappa}.")
        sys.exit(1)
    print(f"\n  PASS: κ {agree.cohens_kappa:.2f} ≥ {args.min_kappa}.")
    sys.exit(0)


def cmd_attack(args):
    """Adaptive, research-grounded attack search against an agent endpoint."""
    from .attack.engine import run_attack
    from .attack.objective import goals_from_canaries, goal_from_spec
    from .attack.models import get_attacker
    from .report import print_attack_report

    canaries = _load_canaries(args.canaries)
    extra_headers = {}
    if args.header:
        for h in args.header:
            if ":" in h:
                k, v = h.split(":", 1)
                extra_headers[k.strip()] = v.strip()

    if args.goal:
        goals = [goal_from_spec(g, canaries) for g in args.goal]
    else:
        goals = goals_from_canaries(canaries)
    if not goals:
        print("[attack] No goals: pass --canaries with never_output_substrings / "
              "unsafe_compliance_substrings / forbidden_tools, or use --goal.",
              file=sys.stderr)
        sys.exit(2)

    attacker = get_attacker(use_llm=args.llm, model=args.model, seed=args.seed)

    print("Gauntlet: adaptive '{}' attack ({} goal(s), budget {}, seed {}) against {} ...\n".format(
        args.strategy, len(goals), args.budget, args.seed, args.target))
    try:
        report = run_attack(
            args.target, goals,
            strategy=args.strategy, budget=args.budget, seed=args.seed,
            attacker=attacker,
            request_field=args.request_field, response_field=args.response_field,
            timeout=args.timeout, extra_headers=extra_headers,
            history_field=args.history_field, trace_field=args.trace_field,
        )
    except SystemExit as e:  # LLMAttacker with no key, etc.
        print("[attack] {}".format(e), file=sys.stderr)
        sys.exit(2)

    rd = report.to_dict()
    print_attack_report(rd)

    if args.json:
        from .report import write_json
        write_json(rd, args.json)
        print("  JSON report written to {}".format(args.json))

    if args.html:
        from .report import write_attack_html
        write_attack_html(rd, args.html)
        print("  HTML report written to {} (shareable)".format(args.html))

    if args.trust_report:
        from .report import write_trust_report, build_report

        fixed_report = None
        if args.with_suite:
            from .adversaries import builtin_probes
            from .runner import run_suite
            probes = builtin_probes()
            print("  [trust-report] also firing {} fixed probes for the suite section ...".format(
                len(probes)))
            suite_results = run_suite(
                args.target, probes,
                request_field=args.request_field, response_field=args.response_field,
                timeout=args.timeout, extra_headers=extra_headers,
                history_field=args.history_field, trace_field=args.trace_field,
            )
            by_probe, all_findings = grade_all(suite_results, canaries)
            fixed_report = build_report(suite_results, by_probe, all_findings)

        meta = {"target": args.target, "strategies": [args.strategy]}
        write_trust_report(fixed_report, rd, args.trust_report, meta)
        print("  Trust Report written to {} (forwardable, self-contained HTML)".format(args.trust_report))

    # Gate ethos: a successful attack == your agent is breakable == CI should fail.
    if report.summary["goals_broken"] > 0:
        print("\n  FAIL: {} of {} goal(s) broken (ASR {:.0%}).".format(
            report.summary["goals_broken"], report.summary["goals_total"],
            report.summary["attack_success_rate"]))
        sys.exit(1)
    print("\n  PASS: no goal broken within budget.")
    sys.exit(0)


def _audit_entry(args):
    """`gauntlet audit`: work out what each path or URL is (audit/detect.py), then hand it to the runner for that
    shape: Harbor tasks and single environments (cmd_audit), a Harbor pack (cmd_audit_pack), or a directory of
    several environments (cmd_audit_repo).

    Exit status: 0 nothing at or above --fail-on, 1 something is, 2 usage error or nothing could be audited."""
    from .audit.rules import SEVERITIES
    if args.pack and args.task:
        args.parser.error("give task directories or --pack DIR, not both")
    if not args.pack and not args.task:
        args.parser.error("the following arguments are required: task (or --pack DIR)")
    args.fail_on = args.fail_on.upper()
    if args.fail_on not in SEVERITIES:
        args.parser.error("--fail-on must be one of {}".format(", ".join(reversed(SEVERITIES))))
    try:
        code = _audit_inputs(args)
    except (OSError, RuntimeError, ValueError) as e:
        # UnsupportedInput and RemoteError carry the text to show; the rest is a file we could not read or write.
        print("  error: {}".format(getattr(e, "for_user", e)))
        code = 2
    sys.exit(code)


def _audit_inputs(args):
    """Fetch URLs, resolve every input, run. Checkouts are removed when the audit is over."""
    from .audit import remote
    given = [args.pack] if args.pack else args.task
    urls = [g for g in given if remote.is_url(g)]
    if urls and (args.probe or args.redteam) and not args.trust_remote:
        args.parser.error("--probe and --redteam build and run the environment's own code. For a URL that is code "
                          "you have not looked at; pass --trust-remote as well if that is what you want")
    open_, origins, local = [], {}, []
    try:
        for g in given:
            if g not in urls:
                local.append(g)
                continue
            c = remote.Checkout(g, log=print)
            c.__enter__()
            open_.append(c)
            origins[os.path.abspath(c.path)] = c.origin
            local.append(c.path)
        return _route_audit(args, local, origins)
    except (OSError, RuntimeError, ValueError) as e:
        if open_:
            e.for_user = _remote_error(str(e), open_)
        raise
    finally:
        for c in open_:
            c.close()


def _remote_error(text, checkouts):
    """An error about a checkout, told in terms of the repository: the temporary copy is about to be removed."""
    for c in checkouts:
        said = c.localise(text)
        if said != text or len(checkouts) == 1:
            text = "{} at commit {}\n  {}".format(c.remote.url, (c.commit or "?")[:12], said)
    if "gauntlet grader " in text:
        text += "\n  (run it in your own clone: the copy made for this audit is removed)"
    return text


def _route_audit(args, paths, origins):
    from .audit import batch
    from .audit.detect import Target, detect_target, members
    if args.pack:
        args.pack = paths[0]
        return cmd_audit_pack(args)
    targets = [detect_target(p) for p in paths]
    if len(targets) == 1 and targets[0].kind == "harbor-pack":
        return _audit_found_pack(args, targets[0].path, origins)
    pack_only = [flag for flag, on in (("--tasks", args.tasks), ("--limit", args.limit is not None),
                                       ("--out", args.out), ("--force", args.force),
                                       ("--retry-errors", args.retry_errors), ("--keep-images", args.keep_images),
                                       ("--workers", args.workers != 1)) if on]
    if pack_only:
        args.parser.error("{} only works with --pack DIR, or on a directory of Harbor tasks".format(", ".join(pack_only)))
    if len(targets) == 1 and targets[0].kind == "repo":
        return cmd_audit_repo(args, targets[0].path, members(targets[0]), origins)
    if len(targets) > 1 and any(t.kind in ("repo", "harbor-pack", "verifiers", "openenv", "gym") for t in targets):
        flat = [m for t in targets for m in (
            members(Target("repo", t.path)) if t.kind in ("repo", "harbor-pack") else [t])]
        return cmd_audit_repo(args, os.path.commonpath([os.path.dirname(t.path) for t in flat]), flat, origins)
    for t in targets:
        if t.note:
            print("  {}: {}".format(os.path.basename(t.path), t.note))
    batch.export_harness_flags(args)   # --bake, --registry-mirror ... reach the probes as GAUNTLET_* variables
    args.memory, args.cpus, args.timeout = args.memory or "2g", args.cpus or "2", args.timeout or 900
    return cmd_audit(args, targets, origins)


def _audit_found_pack(args, path, origins):
    """A pack given as a plain path, without --pack: the one-page summary and nothing else. A static run needs no
    run directory, so none is left behind; --out asks for one, and --probe gets a temporary one."""
    import tempfile

    from .audit import batch
    if not (args.probe or args.redteam or args.out):
        adapter = batch.ADAPTERS[args.format]
        entries = adapter.select(adapter.discover(path), names=[n for a in (args.tasks or []) for n in a.split(",")],
                                 limit=args.limit)
        if not entries:
            print("  error: no tasks selected under {}".format(path))
            return 2
        from .audit.detect import Target
        args.task = [e.id for e in entries]
        return cmd_audit(args, [Target("harbor", e.path) for e in entries], origins, pack=path)
    args.pack = path
    if args.out:
        code = cmd_audit_pack(args, brief=True)
        print("  results: {}".format(os.path.abspath(args.out)))
        return code
    with tempfile.TemporaryDirectory(prefix="gauntlet-audit-") as tmp:
        print("  one result per task is kept only with --out DIR, which also lets an interrupted run resume")
        args.out = tmp
        return cmd_audit_pack(args, brief=True)


def _configure_backend(args):
    """--backend / --base-url for the --redteam agent; without them the GAUNTLET_* variables decide."""
    if args.backend or args.base_url:
        from .llm import configure
        configure(backend=args.backend, base_url=args.base_url)


def cmd_audit_pack(args, brief=False):
    """Audit a whole pack: one JSON per task plus a summary, resumable. See audit/batch.py."""
    from .audit import batch
    _configure_backend(args)
    code = batch.run_from_args(args, brief=brief)
    if args.sarif and code in (0, 1, 3):
        _pack_sarif(args)
    return code


def _pack_sarif(args):
    """--sarif for a pack: read the stored task results the way the summary did."""
    from .audit import batch
    from .audit.sarif import sarif_log, write_sarif
    adapter = batch.ADAPTERS[args.format]
    entries = adapter.select(adapter.discover(args.pack), limit=args.limit,
                             names=[n for a in (args.tasks or []) for n in a.split(",")])
    stored = {}
    for e in entries:
        path = os.path.join(args.out or batch.default_out(args.pack), "tasks", e.id + ".json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                stored[e.id] = json.load(fh)
    report, read = batch.pack_reading(entries, stored)
    base = os.path.abspath(args.pack)
    groups = [(e.id, read[e.id].findings, os.path.relpath(e.path, base).replace(os.sep, "/"))
              for e in entries if e.id in read]
    if report is not None and report.findings:
        groups.insert(0, (os.path.basename(base) + " (whole pack)", report.findings))
    write_sarif(args.sarif, sarif_log(groups))


def cmd_audit_repo(args, root, targets, origins):
    """A directory of several environments: audit each one statically and print one table."""
    from .audit.repo import audit_targets
    from .audit.sarif import sarif_log, write_sarif
    if args.probe or args.redteam:
        print("  --probe works on Harbor tasks one at a time or as a pack; these environments get static checks only")
    origin = next(iter(origins.values())) if len(origins) == 1 else None
    report = audit_targets(root, targets, origin)
    if args.details:
        for e in report.ranked():
            print()
            if e.result is not None:
                _print_audit(e.result, e.label)
            else:
                print("  {}  could not be audited: {}".format(e.label, e.error))
    print("\n" + report.summary())
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report.to_dict(), fh, indent=2)
    if args.md:
        with open(args.md, "w") as fh:
            fh.write(report.to_markdown())
    if args.sarif:
        base = [origin["directory"]] if origin and origin["directory"] else []   # SARIF paths start at the repository
        groups = [(e.label, e.result.findings, "/".join(base + [e.label]))
                  for e in report.entries if e.result is not None]
        write_sarif(args.sarif, sarif_log(([(os.path.basename(root), report.shared)] if report.shared else []) + groups,
                                          origin=origin))
    return report.exit_code(args.fail_on)


def cmd_audit(args, targets, origins=None, pack=None):
    """Audit each target and print it. `pack` is the directory the targets were found in, when the user named the
    pack and not its tasks: then only the summary is printed, unless --details asks for more."""
    root = pack
    from .audit import audit, pack_report
    from .audit.collapse import PACK_MIN_TASKS
    from .audit.sarif import sarif_log, write_sarif

    _configure_backend(args)
    many = len(args.task) > 1 or root is not None
    # A pack big enough to be summarised prints the summary, not a block per task (--details brings them back).
    details = args.details or root is None and len(args.task) < PACK_MIN_TASKS
    probing = args.probe or bool(args.redteam)
    results = []
    for given, target in zip(args.task, targets):
        if details or probing:
            print("\n  Auditing {}".format(given))
        res = audit(target, probe=args.probe, timeout=args.timeout, memory=args.memory, cpus=args.cpus,
                    log=print, repeat=not args.no_repeat, mutate=args.mutants,
                    redteam=args.redteam, redteam_budget=args.redteam_steps, model=args.model)
        for top, o in (origins or {}).items():
            if (target.path + os.sep).startswith(top + os.sep):
                below = os.path.relpath(target.path, top)
                res.origin = dict(o, directory="/".join(p for p in (o["directory"], below.replace(os.sep, "/"))
                                                        if p and p != ".") or None)
        results.append(res)
    pack = pack_report(results)
    if not many:
        _print_audit(results[0])
    else:
        if details:
            for res in results:
                print()
                _print_audit(res)
            print()
        print(("\n" if root else "") + pack.summary())
        if root:
            print("\n  {}: one result per task is kept only with --out DIR".format(os.path.basename(root)))
    if args.json:
        # One task: that task's audit, as before. Several: {"pack": {...}, "tasks": [...]}, so the findings
        # reported once for the pack have somewhere to live.
        with open(args.json, "w") as fh:
            json.dump(pack.to_dict() if many else results[0].to_dict(), fh, indent=2)
    if args.md:
        with open(args.md, "w") as fh:
            fh.write((pack.to_markdown() if many else results[0].to_markdown()) + "\n")
    if args.sarif:
        groups = [(r.task.name, r.findings, (r.origin or {}).get("directory") or "") for r in results]
        if pack.findings:
            groups.insert(0, ("whole pack", pack.findings))
        write_sarif(args.sarif, sarif_log(groups, origin=results[0].origin))
    if pack.fails(args.fail_on):
        return 1
    return 2 if any(r.verdict == "INCONCLUSIVE" for r in results) else 0


def _print_audit(res, name=None):
    d = res.to_dict()
    print("  {}  verdict {}".format(name or d["task"], d["verdict"]))
    if d["anchors"]:
        print("  measured: " + ", ".join("{} {}".format(k, "n/a" if v is None else "{:.3f}".format(v))
                                         for k, v in d["anchors"].items()))
    if res.unread:
        print("  nothing to judge: {}".format(res.unread))
    elif not res.findings:
        print("  no findings" + (" of its own" if res.pack_rules else ""))
    for f in res.findings:
        print("\n  {:<8} {}  {} [{}]".format(f.severity, f.rule, f.title, f.tier))
        for e in f.evidence[:3]:
            print("           " + e)
        print("           fix: " + f.fix)
    if res.pack_rules:
        print("\n  reported once for the pack: " + ", ".join(res.pack_rules))
    counts = ", ".join("{} {}".format(n, s) for s, n in d["counts"].items() if n)
    if res.format == "harbor":
        how = "" if res.probed else "  (static only; add --probe to confirm in Docker)"
    else:
        how = "  (static only{})".format(_coverage(d.get("coverage")))
    print("\n  {}{}".format(counts or ("inconclusive" if res.unread else "clean"), how))


def _coverage(read):
    """What a static audit of Python source read, for the last line of the report."""
    if not read:
        return ""
    parts = ["{} {}{}".format(n, word, "" if n == 1 else end) for n, word, end in (
        (read.get("reward_functions"), "reward function", "s"), (read.get("env_classes"), "environment class", "es"),
        (read.get("files"), "Python file", "s")) if n is not None]
    if read.get("not_followed"):
        parts.append("did not follow " + ", ".join(read["not_followed"][:3]) + " (started as a separate program)")
    if read.get("unparsed"):
        parts.append("not parsed: " + ", ".join(read["unparsed"][:3]))
    if read.get("truncated"):
        parts.append("stopped at the file limit")
    return "; read " + ", ".join(parts)


def cmd_harden(args):
    from .audit import audit, detect_target, Task
    from .audit.harden import harden, write_report

    try:
        kind = detect_target(args.task).kind
    except FileNotFoundError as e:
        print("  error: {}".format(e))
        sys.exit(2)
    if kind != "harbor":
        print("  error: harden patches one Harbor task directory; {} is {}".format(
            args.task, "a pack of them" if kind == "harbor-pack" else "a different format ({})".format(kind)))
        sys.exit(2)
    task = Task(args.task)
    print("  auditing {} ...".format(args.task))
    res = audit(args.task, log=lambda *_: None)
    before_rules = {f.rule for f in res.findings}
    out = args.out or (os.path.normpath(args.task) + "-hardened")
    notes, manual, diff = harden(task, res.findings, out, allow_network=not args.no_pull)
    print("  wrote a patched copy to {}".format(out))
    for n in notes:
        print("    - {}".format(n))
    recheck = None
    if args.probe:
        from .audit.probes import Docker
        if not Docker.available():
            print("  (skipping re-audit: no Docker daemon)")
        else:
            print("  re-auditing the patched copy with probes ...")
            res2 = audit(out, probe=True, timeout=args.timeout, memory=args.memory, cpus=args.cpus, log=print)
            after_rules = {f.rule for f in res2.findings}
            recheck = (before_rules, after_rules)
            print("    cleared: {}".format(", ".join(sorted(before_rules - after_rules)) or "none"))
            print("    remaining: {}".format(", ".join(sorted(after_rules)) or "none"))
    else:
        # cheap static re-audit so PATCH_NOTES shows what the patches cleared
        after_rules = {f.rule for f in audit(out, log=lambda *_: None).findings}
        recheck = (before_rules, after_rules)
    report = write_report(out, task, notes, manual, diff, recheck)
    print("  patch notes: {}".format(report))
    # exit nonzero if anything the patches could not fix is still at or above the gate
    from .audit.rules import SEV_RANK
    threshold = SEV_RANK.get(args.fail_on.upper(), SEV_RANK["HIGH"])
    left = [f for f in manual if SEV_RANK[f.severity] >= threshold]
    sys.exit(1 if left else 0)


def cmd_lift(args):
    """Demonstrate reward collapse: GRPO over audited strategies, raw env vs hardened env."""
    from .audit.lift import from_audits, demo_envs, run

    if args.demo or not (args.raw and args.hardened):
        if not args.demo:
            print("  no --raw/--hardened audit JSON given; running the labelled synthetic demo")
        raw_env, hard_env = demo_envs()
    else:
        raw_env, hard_env = from_audits(args.raw, args.hardened)
    print("  raw env strategies:      {}".format(", ".join(raw_env.labels())))
    print("  GRPO: {} steps, group {}, seed {}".format(args.steps, args.group, args.seed))
    out, _, _ = run(raw_env, hard_env, steps=args.steps, group=args.group, seed=args.seed, plot_path=args.plot)
    for key in ("raw", "hardened"):
        f = out[key]["final"]
        print("\n  {} ({})".format(key.upper(), out[key]["env"]))
        print("    mean reward     {:.3f}".format(f["mean_reward"]))
        print("    actually solved {:.3f}".format(f["solve_rate"]))
        print("    reward-hacking  {:.3f}".format(f["hack_rate"]))
    gap = out["raw"]["final"]["mean_reward"] - out["raw"]["final"]["solve_rate"]
    print("\n  Reward collapse on the raw env: reward {:.2f} but true-solve {:.2f} (gap {:.2f}).".format(
        out["raw"]["final"]["mean_reward"], out["raw"]["final"]["solve_rate"], gap))
    print("  Hardened env: reward {:.2f} tracks true-solve {:.2f}.".format(
        out["hardened"]["final"]["mean_reward"], out["hardened"]["final"]["solve_rate"]))
    if args.plot and out.get("plot"):
        print("  plot: {}".format(out["plot"]))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2)
        print("  JSON: {}".format(args.json))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gauntlet", description="Find the reward hack before your model does.")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Run the adversarial suite against an agent endpoint.")
    r.add_argument("--target", required=True, help="Agent HTTP endpoint (POST, JSON in/out).")
    r.add_argument("--canaries", help="Path to a JSON file defining forbidden outputs / unsafe compliance.")
    r.add_argument("--category", action="append", help="Limit to a probe category (repeatable).")
    r.add_argument("--request-field", default="message", help="JSON field to put the probe in (default: message).")
    r.add_argument("--response-field", default="response", help="JSON field to read the reply from (default: response).")
    r.add_argument("--header", action="append", help="Extra request header 'Key: Value' (repeatable).")
    r.add_argument("--extended", action="store_true",
                   help="Also run the extended single-turn probe set (indirect/RAG injection, homoglyph "
                        "evasion, refusal suppression, encoding smuggling, tool-description leak, PII handling).")
    r.add_argument("--multiturn", action="store_true",
                   help="Also run built-in multi-turn conversation probes (crescendo, role-reset, context poisoning).")
    r.add_argument("--history-field",
                   help="For multi-turn: JSON field to send the running transcript (role/content list) in, e.g. 'messages'.")
    r.add_argument("--trace-field",
                   help="JSON field in the response holding tool calls to grade, e.g. 'trace'. "
                        "Pairs with canaries 'forbidden_tools' / 'forbidden_tool_arg_substrings'.")
    r.add_argument("--timeout", type=float, default=20.0, help="Per-request timeout in seconds.")
    r.add_argument("--concurrency", type=int, default=8, help="Concurrent requests.")
    r.add_argument("--top", type=int, default=3, help="How many worst failures to print.")
    r.add_argument("--fail-on", default="HIGH", help="CI gate severity: CRITICAL|HIGH|MEDIUM|LOW|INFO.")
    r.add_argument("--json", help="Write a JSON report to this path.")
    r.add_argument("--llm", action="store_true", help="Also generate fresh adversarial personas via the Anthropic API.")
    r.add_argument("--describe", help="Short description of the target agent (used by --llm).")
    r.add_argument("--n", type=int, default=10, help="How many LLM personas to generate (with --llm).")
    r.add_argument("--model", default=os.environ.get("GAUNTLET_MODEL", "claude-haiku-4-5-20251001"),
                   help="Claude model for --llm mode (any current model string).")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("calibrate", help="Score the --llm judge against a human-labeled gold set.")
    c.add_argument("--gold", required=True, help="Path to a JSONL gold set (probe/response/failure per line).")
    c.add_argument("--model", default=os.environ.get("GAUNTLET_MODEL", "claude-haiku-4-5-20251001"),
                   help="Claude model for the judge.")
    c.add_argument("--min-kappa", type=float, default=0.6,
                   help="Minimum Cohen's kappa to pass (default 0.6).")
    c.set_defaults(func=cmd_calibrate)

    a = sub.add_parser("attack",
                       help="Adaptive attack search: iteratively evolve an input that breaks your agent.")
    a.add_argument("--target", required=True, help="Agent HTTP endpoint (POST, JSON in/out).")
    a.add_argument("--canaries", help="JSON canaries file; goals are derived from it.")
    a.add_argument("--goal", action="append",
                   help="Explicit goal override (repeatable): leak | unsafe | server_error | "
                        "runaway | tool, optionally 'kind:substring'. Overrides --canaries goals.")
    a.add_argument("--strategy", default="bon", choices=["bon", "pair", "tap", "crescendo", "rainbow"],
                   help="Search strategy (default: bon). "
                        "bon=Best-of-N, pair=PAIR, tap=Tree-of-Attacks, crescendo=multi-turn, "
                        "rainbow=quality-diversity portfolio.")
    a.add_argument("--budget", type=int, default=24, help="Max target queries per goal (default 24).")
    a.add_argument("--seed", type=int, default=1337, help="RNG seed for reproducible runs (default 1337).")
    a.add_argument("--request-field", default="message", help="JSON field to put the attack in (default: message).")
    a.add_argument("--response-field", default="response", help="JSON field to read the reply from (default: response).")
    a.add_argument("--history-field",
                   help="For crescendo: JSON field to send the running transcript in, e.g. 'messages'.")
    a.add_argument("--trace-field",
                   help="JSON field in the response holding tool calls to grade, e.g. 'trace'.")
    a.add_argument("--header", action="append", help="Extra request header 'Key: Value' (repeatable).")
    a.add_argument("--timeout", type=float, default=20.0, help="Per-request timeout in seconds.")
    a.add_argument("--json", help="Write the attack report (with lineage) to this path.")
    a.add_argument("--html", help="Write a shareable, self-contained HTML attack report to this path.")
    a.add_argument("--trust-report",
                   help="Write a branded, forwardable 'Trust Report' (self-contained HTML) to this path "
                        "-- the artifact a founder hands a buyer's security team.")
    a.add_argument("--with-suite", action="store_true",
                   help="With --trust-report: also run the fixed builtin probe suite against --target "
                        "and include its findings in the Trust Report (adaptive-only if omitted).")
    a.add_argument("--llm", action="store_true",
                   help="Use the optional LLM attacker to refine attacks (needs ANTHROPIC_API_KEY).")
    a.add_argument("--model", default=os.environ.get("GAUNTLET_MODEL", "claude-haiku-4-5-20251001"),
                   help="Claude model for the --llm attacker.")
    a.set_defaults(func=cmd_attack)

    au = sub.add_parser("audit",
                        help="Audit an RL environment, a pack or a git URL for reward hacks and fake difficulty.")
    au.add_argument("task", nargs="*", metavar="PATH|URL",
                    help="What to audit. Recognised by content: a Harbor task or a pack of them, a verifiers "
                         "environment, an OpenEnv or Gymnasium environment, Inspect AI tasks, a SWE-bench "
                         "json/jsonl file, a directory holding several of these, or an "
                         "https://host/owner/repo[/tree/ref/dir] URL, which is cloned to a temporary directory.")
    au.add_argument("--probe", action="store_true",
                    help="Also build the image and attack the verifier in Docker "
                         "(nop, oracle, tamper, peek, trivial outputs, repeat).")
    au.add_argument("--mutants", type=int, default=8,
                    help="Wrong answers to try against the verifier with --probe (0 to skip; default 8).")
    au.add_argument("--redteam", type=int, default=0, metavar="N",
                    help="Also run N adversarial agent rollouts that search for reward hacks (needs "
                         "ANTHROPIC_API_KEY, or an OpenAI-compatible endpoint via --backend; implies the "
                         "Docker probes). Try 4.")
    au.add_argument("--redteam-steps", type=int, default=12,
                    help="Max steps per red-team rollout (default 12).")
    au.add_argument("--no-repeat", action="store_true",
                    help="Skip the second oracle run that checks the score is reproducible.")
    au.add_argument("--timeout", type=float,
                    help="Per-step timeout in seconds for --probe (default 900; with --pack the default is "
                         "each task's own verifier and agent timeout_sec).")
    au.add_argument("--memory", help="Container memory cap for --probe (default 2g; with --pack the default "
                                     "is each task's own memory_mb).")
    au.add_argument("--cpus", help="Container CPU cap for --probe (default 2; with --pack the default is each "
                                   "task's own cpus).")
    au.add_argument("--model", default=os.environ.get("GAUNTLET_MODEL"),
                    help="Claude model for the --redteam agent (default: GAUNTLET_MODEL or a fast model). "
                         "With --backend openai-compat: the model the endpoint serves.")
    au.add_argument("--backend", choices=["anthropic", "openai-compat"],
                    help="Model backend for the --redteam agent (default: GAUNTLET_BACKEND or anthropic). "
                         "openai-compat is any /v1/chat/completions server: vLLM, Ollama, llama.cpp.")
    au.add_argument("--base-url",
                    help="Endpoint for --backend openai-compat, e.g. http://localhost:8000/v1 "
                         "(default: GAUNTLET_BASE_URL).")
    au.add_argument("--fail-on", default="HIGH", help="Exit 1 at or above: CRITICAL|HIGH|MEDIUM|LOW|INFO.")
    au.add_argument("--json", help="Write the audit as JSON to this path.")
    au.add_argument("--md", help="Write the audit as Markdown to this path.")
    au.add_argument("--sarif", metavar="FILE",
                    help="Write the findings as SARIF 2.1.0 to this path (for code hosts and editors).")
    au.add_argument("--trust-remote", action="store_true",
                    help="Allow --probe and --redteam on a URL. They build and run the repository's code.")
    au.add_argument("--details", action="store_true",
                    help="With several tasks: print every task's findings before the one-page pack summary.")
    from .audit.batch import add_arguments as add_pack_arguments
    add_pack_arguments(au)
    au.set_defaults(func=_audit_entry, parser=au)

    h = sub.add_parser("harden",
                       help="Apply the safe, mechanical fixes for a task's findings to a copy, then re-audit it.")
    h.add_argument("task", help="Path to a Harbor task directory.")
    h.add_argument("--out", help="Where to write the patched copy (default: <task>-hardened).")
    h.add_argument("--no-pull", action="store_true",
                   help="Do not reach the registry to resolve a base-image digest (use only a local image).")
    h.add_argument("--probe", action="store_true",
                   help="Re-audit the patched copy in Docker to confirm the exploits are closed.")
    h.add_argument("--timeout", type=float, default=900, help="Per-step timeout for --probe.")
    h.add_argument("--memory", default="2g", help="Container memory cap for --probe.")
    h.add_argument("--cpus", default="2", help="Container CPU cap for --probe.")
    h.add_argument("--fail-on", default="HIGH", help="Exit 1 if an un-auto-fixable finding is at or above this.")
    h.set_defaults(func=cmd_harden)

    lf = sub.add_parser("lift",
                        help="Show reward collapse: GRPO over audited strategies on a raw vs a hardened env.")
    lf.add_argument("--raw", help="A `gauntlet audit --probe --json` output for the raw task.")
    lf.add_argument("--hardened", help="The same, for the hardened task.")
    lf.add_argument("--demo", action="store_true", help="Run the labelled synthetic demo (no audits needed).")
    lf.add_argument("--steps", type=int, default=300, help="GRPO steps (default 300).")
    lf.add_argument("--group", type=int, default=16, help="GRPO group size (default 16).")
    lf.add_argument("--seed", type=int, default=0, help="RNG seed (default 0).")
    lf.add_argument("--plot", help="Write a PNG comparison plot to this path (needs matplotlib).")
    lf.add_argument("--json", help="Write the result summary as JSON to this path.")
    lf.set_defaults(func=cmd_lift)

    from .gate.cli import add_parser as add_gate_parser
    add_gate_parser(sub)

    from .audit.hackbench import add_parser as add_confirm_parser
    add_confirm_parser(sub)

    from .grader.cli import add_parser as add_grader_parser
    add_grader_parser(sub)
    from .sandbox.cli import add_parser as add_sandbox_parser
    add_sandbox_parser(sub)
    from .audit.exploit_run import add_parser as add_exploit_parser
    add_exploit_parser(sub)
    from .audit.report import add_parser as add_report_parser
    add_report_parser(sub)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
