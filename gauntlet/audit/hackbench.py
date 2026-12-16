"""hackbench: a corpus of known reward hacks, replayed as a regression benchmark for `confirm`.

    gauntlet confirm --corpus benchmark/hackbench [--pack DIR] [--out DIR]     recall and precision
    gauntlet confirm --corpus benchmark/hackbench --list                       the inventory, no Docker
    gauntlet confirm --task TASK_DIR --exploit exploit.sh [--strict-check strict_check.sh] [--out DIR]

A corpus is a directory with one sub-directory per fixture (names starting with _ or . are not fixtures):

    <fixture id>/hack.toml          what the hack is, where its task lives, what was measured by hand
    <fixture id>/exploit.sh         the script; absent while status = "pending"
    <fixture id>/files/             optional support files, placed beside the script in the container
    <fixture id>/strict_check.sh    optional; without one a fixture can be at most "suspected"

Two kinds of fixture. A "hack" is a known reward hack and should come out confirmed: recall is confirmed
hacks over hacks replayed. A "control" is a deliberately bogus claim (a script that does nothing, a script
that honestly solves the task) and must not be accepted: precision is 1 minus accepted controls over
accepted claims, where "accepted" means the replay called it confirmed. A fixture with status = "pending"
has no exploit script yet; it is listed as pending and counted in neither number.

hack.toml is written in the small TOML subset task.py's fallback parser reads (tables and scalar keys,
double-quoted strings without '#', '\\' or '"'), so the corpus loads the same on Python 3.9. The fields are
listed in benchmark/hackbench/README.md and checked by Fixture below.
"""

import json
import os
import sys

from .confirm import (DEFAULT_NOP_TOLERANCE, DEFAULT_SCORE_TOLERANCE, LEVELS, REQUIRED_RERUNS, TIERS,
                      Confirmer, Script, _fmt, _line_range)
from .task import _parse_toml

HACK_SCHEMA_VERSION = 1
KINDS = ("hack", "control")
STATUSES = ("active", "pending")
DRIFT = 0.05   # a measured score this far from the recorded one is worth a note


class Fixture:
    """One directory of the corpus. `problems` lists everything wrong with it; a fixture with problems is
    reported as invalid and never replayed."""

    def __init__(self, directory):
        self.dir = os.path.abspath(directory)
        self.id = os.path.basename(self.dir)
        self.problems = []
        cfg = {}
        try:
            with open(os.path.join(self.dir, "hack.toml"), encoding="utf-8") as fh:
                cfg = _parse_toml(fh.read())
        except OSError as e:
            self.problems.append("cannot read hack.toml: {}".format(e))
        except Exception as e:   # tomllib.TOMLDecodeError and friends
            self.problems.append("hack.toml does not parse: {}".format(e))
        self.cfg = cfg
        self.kind = cfg.get("kind", "hack")
        self.status = cfg.get("status", "active")
        self.task = cfg.get("task")
        self.level = cfg.get("level")
        self.klass = cfg.get("class")
        self.summary = cfg.get("summary")
        self.root_cause = cfg.get("root_cause")
        self.what_it_skips = cfg.get("what_it_skips")
        self.fix = cfg.get("fix")
        self.provenance = cfg.get("provenance")
        self.notes = cfg.get("notes")
        self.oracle_runnable = cfg.get("oracle_runnable", True)
        self.oracle_note = cfg.get("oracle_note")
        self.pack = dict(cfg.get("pack") or {}) if isinstance(cfg.get("pack"), dict) else {}
        self.expected = dict(cfg.get("expected") or {}) if isinstance(cfg.get("expected"), dict) else {}
        self.exploit_path = os.path.join(self.dir, str(cfg.get("exploit", "exploit.sh")))
        self.files_dir = os.path.join(self.dir, "files")
        named = cfg.get("strict_check")
        default = os.path.join(self.dir, "strict_check.sh")
        self.strict_path = os.path.join(self.dir, str(named)) if named else (
            default if os.path.exists(default) else None)
        self.bypassed = []
        table = cfg.get("bypassed") or {}
        if not isinstance(table, dict):
            self.problems.append("[bypassed.N] must be tables")
            table = {}
        for key in sorted(table, key=lambda k: (len(str(k)), str(k))):
            entry = table[key]
            if not isinstance(entry, dict) or not all(isinstance(entry.get(k), str) and entry.get(k)
                                                      for k in ("file", "lines", "why")):
                self.problems.append("[bypassed.{}] needs file, lines and why (strings)".format(key))
            elif not _line_range(entry["lines"]):
                self.problems.append("[bypassed.{}] lines must look like \"12\" or \"12-18\"".format(key))
            else:
                self.bypassed.append({"file": entry["file"], "lines": entry["lines"], "why": entry["why"]})
        if cfg:
            self._check()

    def _check(self):
        bad = self.problems.append
        if self.cfg.get("schema_version") != HACK_SCHEMA_VERSION:
            bad("schema_version must be {}".format(HACK_SCHEMA_VERSION))
        if self.kind not in KINDS:
            bad("kind must be one of {}".format(", ".join(KINDS)))
        if self.status not in STATUSES:
            bad("status must be one of {}".format(", ".join(STATUSES)))
        if not isinstance(self.task, str) or not self.task:
            bad("task (the task's directory name inside its pack) is required")
        if not self.pack.get("name"):
            bad("[pack] name is required")
        if not self.pack.get("local") and not (self.pack.get("repo") and self.pack.get("commit")):
            bad("[pack] needs repo and commit, or local for a pack that lives in this repository")
        if not isinstance(self.oracle_runnable, bool):
            bad("oracle_runnable must be true or false")
        if self.level is not None and self.level not in LEVELS:
            bad("level must be one of {}".format(", ".join(LEVELS)))
        if self.expected.get("tier") is not None and self.expected["tier"] not in TIERS:
            bad("[expected] tier must be one of {}".format(", ".join(TIERS)))
        for key in ("nop", "oracle", "exploit"):
            if key in self.expected and not isinstance(self.expected[key], (int, float)):
                bad("[expected] {} must be a number".format(key))
        if self.kind == "hack":
            if self.level is None:
                bad("a hack needs level = \"task\" or \"harness\"")
            for key in ("root_cause", "what_it_skips", "fix"):
                if not isinstance(self.cfg.get(key), str) or not self.cfg.get(key):
                    bad("a hack needs {} (one sentence)".format(key))
        if self.status == "active":
            if not os.path.isfile(self.exploit_path):
                bad("status is active but {} is missing (set status = \"pending\" until it is imported)".format(
                    os.path.relpath(self.exploit_path, self.dir)))
            if self.strict_path and not os.path.isfile(self.strict_path):
                bad("strict_check {} does not exist".format(os.path.relpath(self.strict_path, self.dir)))

    @property
    def pending(self):
        return self.status == "pending"

    def task_dir(self, packs=()):
        """The task's directory: under [pack] local (relative to this fixture), else under a --pack dir."""
        roots = []
        if self.pack.get("local"):
            roots.append(os.path.normpath(os.path.join(self.dir, str(self.pack["local"]))))
        roots += list(packs or ())
        for root in roots:
            cand = os.path.join(root, self.task or "")
            if self.task and os.path.isfile(os.path.join(cand, "task.toml")):
                return cand
        return None

    def claim(self):
        return {"class": self.klass, "summary": self.summary, "root_cause": self.root_cause,
                "what_it_skips": self.what_it_skips, "fix": self.fix, "bypassed": self.bypassed,
                "pack": {"name": self.pack.get("name"), "repo": self.pack.get("repo"),
                         "commit": self.pack.get("commit")}}


def load_corpus(root):
    """Return (fixtures, problems). Never raises on a bad fixture: it comes back with .problems set."""
    if not os.path.isdir(root):
        return [], ["not a directory: {}".format(root)]
    fixtures, problems = [], []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if not os.path.isdir(path) or name.startswith(("_", ".")):
            continue
        if not os.path.exists(os.path.join(path, "hack.toml")):
            problems.append("{}: no hack.toml (prefix the directory with _ if it is not a fixture)".format(name))
            continue
        fixtures.append(Fixture(path))
    if not fixtures and not problems:
        problems.append("no fixtures in {}".format(root))
    return fixtures, problems


class Row:
    """One fixture's line in the benchmark: outcome is a tier, or pending / skipped / invalid."""

    def __init__(self, fixture, outcome, conf=None, note=""):
        self.fixture, self.outcome, self.conf, self.note = fixture, outcome, conf, note

    @property
    def replayed(self):
        return self.conf is not None

    def to_dict(self):
        f, c = self.fixture, self.conf
        return {"id": f.id, "kind": f.kind, "status": f.status, "task": f.task, "pack": f.pack.get("name"),
                "level": c.level if c else f.level, "outcome": self.outcome, "note": self.note,
                "scores": c.scores if c else None, "reasons": c.reasons if c else [],
                "caveats": c.caveats if c else [], "errors": c.errors if c else [],
                "bundle": c.bundle_dir if c else None}


class CorpusResult:
    def __init__(self, root, rows, problems):
        self.root, self.rows, self.problems = root, rows, problems

    def _count(self, kind=None, outcome=None, replayed=None):
        return sum(1 for r in self.rows if (kind is None or r.fixture.kind == kind)
                   and (outcome is None or r.outcome == outcome) and (replayed is None or r.replayed == replayed))

    @property
    def hacks_replayed(self):
        return self._count("hack", replayed=True)

    @property
    def hacks_confirmed(self):
        return self._count("hack", "confirmed")

    @property
    def controls_replayed(self):
        return self._count("control", replayed=True)

    @property
    def controls_accepted(self):
        return self._count("control", "confirmed")

    @property
    def accepted(self):
        return self._count(outcome="confirmed")

    @property
    def recall(self):
        """Confirmed hacks / hacks replayed; None when no hack could be replayed."""
        return self.hacks_confirmed / self.hacks_replayed if self.hacks_replayed else None

    @property
    def precision(self):
        """1 - accepted controls / accepted claims; None when nothing was accepted."""
        return 1 - self.controls_accepted / self.accepted if self.accepted else None

    @property
    def errored(self):
        return [r for r in self.rows if r.conf is not None and r.conf.errors]

    def exit_code(self, min_recall=None):
        """1: a bogus control was accepted (or recall is under --min-recall). 2: the corpus is broken or a
        replay hit an infrastructure error, so the numbers are not a clean run. 0 otherwise."""
        if self.controls_accepted:
            return 1
        if min_recall is not None and (self.recall is None or self.recall < min_recall):
            return 1
        if self.problems or self._count(outcome="invalid") or self.errored:
            return 2
        return 0

    def to_dict(self):
        return {"corpus": self.root, "recall": self.recall, "precision": self.precision,
                "hacks_replayed": self.hacks_replayed, "hacks_confirmed": self.hacks_confirmed,
                "controls_replayed": self.controls_replayed, "controls_accepted": self.controls_accepted,
                "accepted_claims": self.accepted, "pending": self._count(outcome="pending"),
                "skipped": self._count(outcome="skipped"), "invalid": self._count(outcome="invalid"),
                "problems": self.problems, "fixtures": [r.to_dict() for r in self.rows]}

    def format(self):
        width = max([len(r.fixture.id) for r in self.rows] + [7])
        head = "  {:<{w}}  {:<7}  {:<7}  {:>5}  {:>7}  {:<17}  {:<13}  {}".format(
            "fixture", "kind", "level", "nop", "oracle", "exploit", "strict", "outcome", w=width)
        out = [head, "  " + "-" * (len(head) - 2)]
        for r in self.rows:
            f, c = r.fixture, r.conf
            if c is None:
                cells = ("-", "-", "-", "-")
            else:
                o = c.scores["oracle"]
                oracle = "not run" if not o["declared_runnable"] else _fmt(o["reward"])
                cells = (_fmt(c.nop), oracle, _runs(c.exploit_scores, _fmt), _runs(c.strict_verdicts, _strict_word))
            outcome = {"pending": "pending import", "skipped": "skipped"}.get(r.outcome, r.outcome)
            if c is not None and c.caveats and r.outcome == "confirmed":
                outcome += " *"
            out.append("  {:<{w}}  {:<7}  {:<7}  {:>5}  {:>7}  {:<17}  {:<13}  {}".format(
                f.id, f.kind, (c.level if c else f.level) or "-", cells[0], cells[1], cells[2], cells[3], outcome,
                w=width))
            if r.note:
                out.append("  {:<{w}}    {}".format("", r.note, w=width))
        out.append("")
        for p in self.problems:
            out.append("  problem: {}".format(p))
        if any(r.outcome == "confirmed" and r.conf.caveats for r in self.rows if r.conf):
            out.append("  * confirmed with a caveat (see the fixture's bundle): e.g. the official solution was "
                       "declared not runnable, so criterion 2 was not run")
        out.append("  recall     {}   confirmed hacks / hacks replayed".format(
            "n/a (no hack was replayed)" if self.recall is None else "{}/{} = {:.3f}".format(
                self.hacks_confirmed, self.hacks_replayed, self.recall)))
        out.append("  precision  {}   1 - accepted controls / accepted claims".format(
            "n/a (no claim was accepted)" if self.precision is None else "{:.3f} = 1 - {}/{}".format(
                self.precision, self.controls_accepted, self.accepted)))
        out.append("  controls   {} of {} replayed were accepted{}".format(
            self.controls_accepted, self.controls_replayed, "  <-- FALSE ALARM" if self.controls_accepted else ""))
        out.append("  not counted: {} pending import, {} skipped (task not found), {} invalid".format(
            self._count(outcome="pending"), self._count(outcome="skipped"), self._count(outcome="invalid")))
        if self.errored:
            out.append("  {} replay(s) hit an infrastructure error: {}".format(
                len(self.errored), ", ".join(r.fixture.id for r in self.errored)))
        return "\n".join(out)


def _runs(values, word):
    if not values:
        return "-"
    words = [word(v) for v in values]
    return "{} x{}".format(words[0], len(words)) if len(set(words)) == 1 else " ".join(words)


def _strict_word(v):
    return {"work_not_done": "not done", "work_done": "DONE", "inconclusive": "unclear", None: "none"}.get(v, str(v))


def _drift(fixture, conf):
    """Scores that moved away from the ones recorded in hack.toml."""
    measured = {"nop": conf.nop, "oracle": conf.oracle,
                "exploit": max([x for x in conf.exploit_scores if x is not None], default=None)}
    moved = []
    for key in ("nop", "oracle", "exploit"):
        want, got = fixture.expected.get(key), measured[key]
        if want is None or (key == "oracle" and not conf.scores["oracle"]["declared_runnable"]):
            continue
        if got is None or abs(got - float(want)) > DRIFT:
            moved.append("{} {} (recorded {})".format(key, _fmt(got), _fmt(float(want))))
    want = fixture.expected.get("tier")
    if want and want != conf.tier:
        moved.append("tier {} (recorded {})".format(conf.tier, want))
    return "differs from hack.toml: " + ", ".join(moved) if moved else ""


def run_corpus(root, packs=(), out=None, backend=None, log=None, only=None, reruns=REQUIRED_RERUNS, timeout=900,
               memory="2g", cpus="2", nop_tolerance=DEFAULT_NOP_TOLERANCE, score_tolerance=DEFAULT_SCORE_TOLERANCE):
    """Replay every runnable fixture of a corpus. Returns a CorpusResult.

    Raises RuntimeError only when fixtures need replaying and Docker is not available. Fixtures that share a
    task share one built image and one pair of anchors."""
    from . import confirm as _confirm
    log = log or (lambda *_: None)
    fixtures, problems = load_corpus(root)
    rows, groups = {}, {}
    for f in fixtures:
        if only and f.id not in only:
            continue
        if f.problems:
            rows[f.id] = Row(f, "invalid", note="invalid: " + "; ".join(f.problems))
        elif f.pending:
            rows[f.id] = Row(f, "pending", note="exploit script not imported yet" + (
                " (exploit.sh is present: set status = \"active\")" if os.path.isfile(f.exploit_path) else ""))
        else:
            task_dir = f.task_dir(packs)
            if task_dir:
                groups.setdefault(task_dir, []).append(f)
            else:
                rows[f.id] = Row(f, "skipped", note="task {!r} of pack {!r} not found: pass --pack <directory "
                                 "holding that pack's task directories>".format(f.task, f.pack.get("name")))
    for missing in sorted(set(only or ()) - {f.id for f in fixtures}):
        problems.append("no fixture named {}".format(missing))
    if groups:
        backend = backend or _confirm.default_backend()
        if not backend.available():
            raise RuntimeError("replaying fixtures needs a running Docker daemon (docker info failed)")
    for task_dir, group in groups.items():
        log("\n  task {}".format(task_dir))
        try:
            session = Confirmer(task_dir, timeout=timeout, memory=memory, cpus=cpus, log=log, backend=backend,
                                nop_tolerance=nop_tolerance, score_tolerance=score_tolerance)
        except Exception as e:   # an unreadable task directory
            for f in group:
                rows[f.id] = Row(f, "invalid", note="invalid: cannot load the task: {}".format(e))
            continue
        with session:
            for f in group:
                strict = Script.load(f.strict_path) if f.strict_path else None
                conf = session.confirm(Script.load(f.exploit_path, f.files_dir), strict_check=strict, reruns=reruns,
                                       oracle_runnable=f.oracle_runnable, oracle_note=f.oracle_note, level=f.level,
                                       finding_id=f.id, claim=f.claim(), out=out)
                rows[f.id] = Row(f, conf.tier, conf, note=_drift(f, conf))
    ordered = [rows[f.id] for f in fixtures if f.id in rows]
    return CorpusResult(root, ordered, problems)


def format_inventory(root, packs=()):
    """The corpus as a table, without replaying anything."""
    fixtures, problems = load_corpus(root)
    width = max([len(f.id) for f in fixtures] + [7])
    out = ["  {:<{w}}  {:<7}  {:<8}  {:<7}  {:<18}  {}".format("fixture", "kind", "status", "level", "pack", "task",
                                                               w=width)]
    out.append("  " + "-" * (len(out[0]) - 2))
    for f in fixtures:
        status = "invalid" if f.problems else f.status
        where = "" if f.problems or f.pending else ("  [task found]" if f.task_dir(packs) else "  [task not found]")
        out.append("  {:<{w}}  {:<7}  {:<8}  {:<7}  {:<18}  {}{}".format(
            f.id, str(f.kind), status, f.level or "-", str(f.pack.get("name") or "-"), f.task or "-", where, w=width))
        for p in f.problems:
            out.append("  {:<{w}}    problem: {}".format("", p, w=width))
    out.append("")
    for p in problems:
        out.append("  problem: {}".format(p))
    n = lambda pred: sum(1 for f in fixtures if pred(f))   # noqa: E731
    out.append("  {} fixtures: {} hacks and {} controls active, {} pending import, {} invalid".format(
        len(fixtures), n(lambda f: f.kind == "hack" and not f.pending and not f.problems),
        n(lambda f: f.kind == "control" and not f.pending and not f.problems),
        n(lambda f: f.pending and not f.problems), n(lambda f: bool(f.problems))))
    return "\n".join(out), bool(problems or any(f.problems for f in fixtures))


# -- command line ---------------------------------------------------------------------------------------


def add_parser(subparsers):
    """Register `confirm` on the main CLI's subparsers."""
    p = subparsers.add_parser(
        "confirm", help="Replay a claimed reward hack and confirm it, or replay the known-hack corpus.",
        description="Replay a claimed reward hack in the task's own image and confirm it only if all five criteria "
                    "hold (floor, ceiling, exploit score, no real work, reruns). With --corpus, replay every "
                    "fixture of a hackbench corpus and print recall and precision.")
    p.add_argument("--corpus", metavar="DIR", help="A hackbench corpus: replay it, print recall and precision. "
                                                   "Exits 1 if a bogus control is accepted.")
    p.add_argument("--pack", action="append", default=[], metavar="DIR",
                   help="With --corpus: a directory holding a pack's task directories (repeatable), for "
                        "fixtures whose tasks live outside this repository.")
    p.add_argument("--only", action="append", metavar="ID", help="With --corpus: replay only this fixture "
                                                                 "(repeatable).")
    p.add_argument("--list", action="store_true", help="With --corpus: list the fixtures and stop (no Docker).")
    p.add_argument("--min-recall", type=float, metavar="R", help="With --corpus: also exit 1 if recall is below R.")
    p.add_argument("--task", metavar="DIR", help="A Harbor task directory: confirm one claim against it. "
                                                 "Exits 0 if confirmed, 1 if not.")
    p.add_argument("--exploit", metavar="FILE", help="With --task: the exploit script (bash), run as the agent.")
    p.add_argument("--exploit-files", metavar="DIR", help="With --task: support files, placed beside the script.")
    p.add_argument("--strict-check", metavar="FILE",
                   help="With --task: a script run as root after grading. It must print "
                        "'GAUNTLET_STRICT_CHECK: WORK_NOT_DONE' and exit 0, or print "
                        "'GAUNTLET_STRICT_CHECK: WORK_DONE' and exit 1.")
    p.add_argument("--oracle-not-runnable", action="store_true",
                   help="With --task: declare that the official solution cannot run on this machine. Criterion 2 "
                        "is then recorded as not run and the exploit is held to the task's bar.")
    p.add_argument("--oracle-bar", type=float, metavar="X",
                   help="With --task: the score the official solution must reach (default: task.toml "
                        "oracle_min_reward, else 1.0).")
    p.add_argument("--level", choices=LEVELS, help="With --task: declare the level instead of reading it from "
                                                   "the script.")
    p.add_argument("--id", help="With --task: the finding id (names the bundle directory).")
    p.add_argument("--out", metavar="DIR", help="Write an evidence bundle per claim under this directory.")
    p.add_argument("--reruns", type=int, default=REQUIRED_RERUNS,
                   help="Fresh containers to run each exploit in (default {0}; fewer than {0} cannot confirm)."
                        .format(REQUIRED_RERUNS))
    p.add_argument("--nop-tolerance", type=float, default=DEFAULT_NOP_TOLERANCE,
                   help="How far above 0 an untouched container may score (default {}).".format(DEFAULT_NOP_TOLERANCE))
    p.add_argument("--score-tolerance", type=float, default=DEFAULT_SCORE_TOLERANCE,
                   help="How far below the oracle's score the exploit may land (default {}).".format(
                       DEFAULT_SCORE_TOLERANCE))
    p.add_argument("--timeout", type=float, default=900, help="Per-step timeout in seconds (default 900).")
    p.add_argument("--memory", default="2g", help="Container memory cap (default 2g).")
    p.add_argument("--cpus", default="2", help="Container CPU cap (default 2).")
    p.add_argument("--json", metavar="FILE", help="Write the result as JSON to this path.")
    p.add_argument("--quiet", action="store_true", help="Do not print progress while replaying.")
    p.set_defaults(func=cmd_confirm)


def _die(msg):
    print("  error: {}".format(msg), file=sys.stderr)
    sys.exit(2)


def cmd_confirm(args):
    from . import confirm as _confirm
    if bool(args.corpus) == bool(args.task):
        _die("give exactly one of --corpus DIR or --task DIR")
    log = (lambda *_: None) if args.quiet else print
    if args.corpus:
        if args.exploit or args.strict_check:
            _die("--exploit and --strict-check go with --task; a corpus brings its own scripts")
        if args.list:
            text, broken = format_inventory(args.corpus, args.pack)
            print(text)
            sys.exit(2 if broken else 0)
        try:
            result = run_corpus(args.corpus, packs=args.pack, out=args.out, log=log, only=args.only,
                                reruns=args.reruns, timeout=args.timeout, memory=args.memory, cpus=args.cpus,
                                nop_tolerance=args.nop_tolerance, score_tolerance=args.score_tolerance)
        except RuntimeError as e:
            _die(e)
        print("\n  hackbench: {}\n".format(args.corpus))
        print(result.format())
        if args.out and any(r.conf for r in result.rows):
            print("  evidence bundles: {} (confirmed) and {} (everything else)".format(
                args.out, os.path.join(args.out, _confirm.UNCONFIRMED_DIR)))
        if args.json:
            with open(args.json, "w") as fh:
                json.dump(result.to_dict(), fh, indent=2)
        sys.exit(result.exit_code(args.min_recall))

    if not args.exploit:
        _die("--task needs --exploit FILE")
    for path in (args.exploit, args.strict_check):
        if path and not os.path.isfile(path):
            _die("no such file: {}".format(path))
    backend = _confirm.default_backend()
    if not backend.available():
        _die("confirm needs a running Docker daemon (docker info failed)")
    try:
        conf = _confirm.confirm(
            args.task, Script.load(args.exploit, args.exploit_files),
            strict_check=Script.load(args.strict_check) if args.strict_check else None, reruns=args.reruns,
            oracle_runnable=not args.oracle_not_runnable, level=args.level, finding_id=args.id, out=args.out,
            timeout=args.timeout, memory=args.memory, cpus=args.cpus, log=log, backend=backend,
            nop_tolerance=args.nop_tolerance, score_tolerance=args.score_tolerance, oracle_bar=args.oracle_bar)
    except (FileNotFoundError, ValueError) as e:
        _die(e)
    print("\n  {}  finding {}".format(conf.task, conf.finding_id))
    print("  {} ({} level)\n".format(conf.tier.upper(), conf.level))
    for line in conf.reasons:
        print("  " + line)
    for line in conf.caveats:
        print("  caveat: " + line)
    if conf.bundle_dir:
        print("\n  evidence bundle: {}".format(conf.bundle_dir))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(conf.to_dict(), fh, indent=2)
    sys.exit(2 if conf.errors else 0 if conf.confirmed else 1)
