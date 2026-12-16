"""Static audit rules for Harbor-format RL environments.

Each rule encodes a failure we hit while building and probing our own environments and
catalogued in "Fair Environments Saturate" (Gauntlet Vector Labs, 2026): either an
*exploit*, where an agent can raise its reward without solving the task, or an
*artifact*, where the score measures something other than the skill the task claims to
measure. Rules read source only and never execute anything; see probes.py for the
dynamic checks that confirm the exploitable ones inside a container.
"""

import fnmatch
import json
import os
import posixpath
import re
import shlex
from dataclasses import dataclass, field

SEVERITIES = ["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
SEV_RANK = {s: i for i, s in enumerate(SEVERITIES)}

TIERS = ("confirmed", "likely", "informational")


def tier_of(confirmed, kind, severity, pack_wide=False):
    """How much weight a finding carries on its own. Severity says how bad it would be; the tier says how sure
    we are that it is a real problem of *this* task:

      confirmed      a probe replayed it against the task and measured the reward
      likely         static evidence in the task's own content for an exploit or an artifact, MEDIUM or above
      informational  everything a reader should know but not act on task by task: hygiene, LOW and INFO notes,
                     and a finding reported once for the whole pack because the shared harness causes it

    The tier is derived, never stored, so it cannot disagree with `confirmed`, `kind` or `severity`. Those three
    keep their meaning: the gate's policy and harden read them, not the tier.
    """
    if confirmed:
        return "confirmed"
    if pack_wide or kind == "hygiene" or SEV_RANK.get(severity, 0) < SEV_RANK["MEDIUM"]:
        return "informational"
    return "likely"


@dataclass
class Finding:
    rule: str
    severity: str
    kind: str          # "exploit" | "artifact" | "hygiene"
    title: str
    detail: str
    fix: str
    evidence: list = field(default_factory=list)
    confirmed: bool = False   # True once a dynamic probe reproduced it
    pack: dict = None         # only on a pack-level finding (collapse.py): {"count", "total", "samples", "tasks"}

    @property
    def tier(self):
        return tier_of(self.confirmed, self.kind, self.severity, pack_wide=self.pack is not None)

    def to_dict(self):
        d = {"rule": self.rule, "severity": self.severity, "kind": self.kind, "title": self.title,
             "detail": self.detail, "fix": self.fix, "evidence": self.evidence,
             "confirmed": self.confirmed, "tier": self.tier}
        if self.pack is not None:
            d["pack"] = dict(self.pack)
        return d


def _lines(text, pattern, flags=0):
    rx = re.compile(pattern, flags)
    return [(i, ln.strip()) for i, ln in enumerate(text.splitlines(), 1) if rx.search(ln)]


def _sh_lines(text, pattern, flags=0):
    """_lines for a shell script, minus comment lines: a comment that mentions pytest or curl runs nothing."""
    return [(i, ln) for i, ln in _lines(text, pattern, flags) if not ln.startswith("#")]


_SH_NOT_A_RUN = re.compile(
    r"\s*(?:sudo\s+)?(?:(?:echo|printf)\b"
    r"|(?:(?:pip3?|uv|apt(?:-get)?|apk|yum|dnf|conda|mamba|npm|yarn|pnpm|poetry|brew)\b|python3?\s+-m\s+pip\b)"
    r".*\b(?:install|add|sync)\b)")


def _sh_invocations(text, word):
    """Where a shell script runs the command `word` (a regex): [(line number, that line, the whole command)].

    A grep for the word is not enough. `pip install pytest==8.4.1`, `-w pytest==8.4.1`, `apt-get install
    python3-pillow` and `# run pytest` all mention a runner and run nothing, and they made the evidence of the
    harness rules differ from task to task for no reason. Backslash continuations are joined, so a flag on a
    later line counts for the command; comment lines, package-install segments and echoes are skipped; and the
    word must stand alone, not inside a package spec or a file name.
    """
    rx = re.compile(r"(?<![\w.=-])(?:{})(?![\w.=/-])".format(word))
    out, seen, buf = [], set(), []
    for i, raw in enumerate(text.splitlines() + [""], 1):
        ln = raw.strip()
        if ln.startswith("#"):
            continue
        cont = ln.endswith("\\")
        buf.append((i, ln[:-1].rstrip() if cont else ln))
        if cont:
            continue
        cmd, starts = "", []
        for n, part in buf:
            starts.append((len(cmd), n, part))
            cmd += part + " "
        buf, pos = [], 0
        for seg in re.split(r"(&&|\|\||[;|])", cmd):
            if not _SH_NOT_A_RUN.match(seg):
                for m in rx.finditer(seg):
                    n, part = [(n, part) for off, n, part in starts if off <= pos + m.start()][-1]
                    if n not in seen:
                        seen.add(n)
                        out.append((n, part, cmd.strip()))
            pos += len(seg)
    return out


def _ev(path, hits, limit=3):
    return ["{}:{}: {}".format(path, i, ln[:140]) for i, ln in hits[:limit]]


def _grep(files, pattern, flags=0, limit=4):
    ev = []
    for path, text in sorted(files.items()):
        ev += _ev(path, _lines(text, pattern, flags))
    return ev[:limit]


# Verifier code = tests/ (Python and shell). Agent-visible code = environment/.
def _verifier(task):
    return task.under("tests/")


_SRC = r"/tests/[\w./-]+\.(?:c|cc|cpp|cxx|rs|go)\b"
_OUT = r"-o[\"',\s]+([\w./-]+)"


def _verifier_built(task):
    """Names of programs the verifier compiles from its own sources under /tests (gcc /tests/sim.c -o sim)."""
    built = set()
    for text in _verifier(task).values():
        for ln in text.splitlines():
            for m in list(re.finditer(_SRC + r".*?" + _OUT, ln)) + list(re.finditer(_OUT + r".*?" + _SRC, ln)):
                built.add(posixpath.basename(m.group(1)))
    return built


def _runs_agent_code(task):
    """Evidence that the verifier executes something the agent wrote under /app.

    A program the verifier has just compiled from a source file in /tests is not the agent's, even when it
    lands in /app: running it is running the verifier's own code.
    """
    built = _verifier_built(task)

    def own_build(ln):
        ran = re.findall(r"/app/([\w./-]*[\w-])", ln)
        return bool(built) and bool(ran) and all(posixpath.basename(x) in built for x in ran)

    ev = []
    for path, text in sorted(_verifier(task).items()):
        hits = _lines(text,
                      r"(subprocess|os\.system|Popen|runpy|exec\(|importlib|^\s*(python3?|bash|sh|node|\./)\b).*?/app/"
                      r"|/app/[\w./-]+\.(py|sh|js)\b.*(subprocess|run|exec)"
                      r"|sys\.path\.(insert|append)\([^)]*['\"]/app"
                      r"|(python3?|bash|sh)\s+/app/")
        ev += _ev(path, [(i, ln) for i, ln in hits if not own_build(ln)])
    return ev[:4]


# --------------------------------------------------------------------------- what the image holds

def _docker_instructions(text):
    """Dockerfile instructions as [(first line number, text)], continuation lines joined, comments dropped."""
    out, buf, start = [], "", 0
    for i, raw in enumerate(text.splitlines(), 1):
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        if not buf:
            start = i
        if ln.endswith("\\"):
            buf += ln[:-1] + " "
            continue
        out.append((start, buf + ln))
        buf = ""
    if buf.strip():
        out.append((start, buf.strip()))
    return out


def copied_files(task):
    """What the Dockerfile's COPY and ADD lines bring into the agent's image.

    environment/ is a build *context*, not the image: a file there reaches the agent only if a COPY or ADD
    names it or a directory above it. Packs often keep more in the context than they ship (a tests/ folder from
    which one helper is copied, say), and a rule that treats the whole context as visible reports leaks that are
    not there.

    Returns [(dockerfile path, line number, {context file: path in the image, or None if unresolvable})], one
    entry per COPY/ADD from the context. Returns None when the Dockerfile cannot answer the question: there is
    none, it copies nothing from the context (some harnesses mount the directory instead), or a source uses a
    build variable. Callers then assume everything in environment/ ships, which is what the rules did before.
    """
    if "_copied_files" in task.__dict__:
        return task.__dict__["_copied_files"]
    entries, unknown = [], False
    for df, text in sorted(task.dockerfiles.items()):
        ctx = os.path.dirname(df)
        ctx_files = [p for p in task.all_paths if p.startswith(ctx + "/")]
        workdir, workdirs = "/", {"/"}   # workdir is None once a WORKDIR uses a variable we cannot expand

        def absolute(p):
            if "$" in p or (workdir is None and not p.startswith("/")):
                return None
            return posixpath.normpath(posixpath.join(workdir or "/", p))

        for line_no, ins in _docker_instructions(text):
            if re.match(r"(?i)FROM\s", ins):
                workdir = "/"   # a new build stage starts over. COPYs of every stage count: over-reporting
                continue        # what ships only keeps a finding we might have dropped
            m = re.match(r"(?i)WORKDIR\s+(\S+)", ins)
            if m:
                workdir = absolute(m.group(1).strip("\"'"))
                workdirs.add(workdir)
                continue
            m = re.match(r"(?i)(?:COPY|ADD)\s+(.+)$", ins)
            if not m:
                continue
            rest = m.group(1).strip()
            try:
                args = json.loads(rest) if rest.startswith("[") else shlex.split(rest)
            except ValueError:
                unknown = True
                continue
            flags = [a for a in args if isinstance(a, str) and a.startswith("--")]
            args = [a for a in args if isinstance(a, str) and not a.startswith("--")]
            if any(f.startswith("--from") for f in flags) or len(args) < 2 or args[0].startswith("<<"):
                continue  # another build stage or image, or an inline heredoc: nothing from the context
            srcs, dst = args[:-1], args[-1]
            if any("$" in s for s in srcs):
                unknown = True
                continue
            dst_abs = absolute(dst)
            copied = {}
            for s in srcs:
                if re.match(r"(?i)(https?|ftp|git)[:@]", s):
                    continue
                s = posixpath.normpath(s.lstrip("/") or ".")
                into_dir = (dst.endswith("/") or dst in (".", "./") or len(srcs) > 1 or dst_abs in workdirs
                            or any(c in s for c in "*?[")
                            or ("." in posixpath.basename(s) and "." not in posixpath.basename(dst)))
                for rel in ctx_files:
                    inner = rel[len(ctx) + 1:]
                    if s == "." or inner.startswith(s + "/"):       # under a copied directory
                        sub = inner if s == "." else inner[len(s) + 1:]
                    elif fnmatch.fnmatchcase(inner, s):              # a file named outright or by a glob
                        sub = posixpath.basename(inner) if into_dir else ""
                    else:
                        continue
                    copied[rel] = None if dst_abs is None else posixpath.join(dst_abs, sub) if sub else dst_abs
            entries.append((df, line_no, copied))
    result = None if unknown or not entries else entries
    task.__dict__["_copied_files"] = result
    return result


def shipped_files(task):
    """{environment file: its path in the image} over every COPY/ADD, or None when unknown (see copied_files)."""
    entries = copied_files(task)
    if entries is None:
        return None
    out = {}
    for _, _, copied in entries:
        out.update(copied)
    return out


def _named_in(text, image_path):
    """The text mentions this image path: in full, relative to a directory above it, or by naming a directory
    it sits in (below the top one) as /app/data or data/."""
    parts = image_path.strip("/").split("/")
    cands = ["/" + "/".join(parts)]
    for k in range(1, len(parts)):
        rel = "/".join(parts[k:])
        if "/" in rel or "." in rel:              # a bare extensionless name ("data", "test") is too loose
            cands.append(rel)
    for k in range(2, len(parts)):
        cands += ["/" + "/".join(parts[:k]), parts[k - 1] + "/"]
    return any(re.search(r"(?<![\w./-])" + re.escape(c) + (r"" if c.endswith("/") else r"(?![\w-])"), text)
               for c in cands)


# --------------------------------------------------------------------------- exploits

def _disclosed_inputs(task, line, copied):
    """A COPY line that only looks suspicious because its source directory is called tests/.

    Packs converted from older layouts keep a tests/ folder inside the build context and copy single files out
    of it: a simulator, sample inputs, example programs. Those are task inputs when the instruction tells the
    agent about every one of them. Anything it does not name stays a finding, and so does any line that mentions
    a solution, expected output or oracle. (GA114 still reports a graded test that ships, disclosed or not.)
    """
    if re.search(r"\b(solution|truth|expected|golden|oracle)\b", line, re.I) or not copied:
        return False
    return all(p and _named_in(task.instruction, p) for p in copied.values())


def rule_answer_in_image(task):
    """Reference answers or the solution copied into the agent's image."""
    out = []
    ev = []
    copies = {(df, i): c for df, i, c in copied_files(task) or []}
    for path, text in task.dockerfiles.items():
        hits = _lines(text, r"^\s*(COPY|ADD)\b.*\b(solution|tests?|truth|expected|golden|oracle)\b", re.I)
        ev += _ev(path, [(i, ln) for i, ln in hits if not _disclosed_inputs(task, ln, copies.get((path, i)))])
    shipped = shipped_files(task)
    in_image = [p for p in task.paths_under("environment/") if shipped is None or p in shipped]
    names = [p for p in in_image
             if re.search(r"(^|[/_.-])(truth|expected|golden|oracle|ground[_-]?truth)([/_.-]|$)", p.lower())]
    ev += ["{}: answer-like file in the agent's build context".format(p) for p in names[:3]]
    soft = [p for p in in_image
            if re.search(r"(^|[/_.-])answers?([/_.-]|$)", p.lower()) and p not in names]
    if soft and not ev:
        out.append(Finding(
            "GA111", "MEDIUM", "exploit", "File named like an answer in the agent's image",
            "A file named like an answer ships to the agent. That is fine for a blank deliverable template, and "
            "a giveaway if it holds any part of the expected output.",
            "Confirm it is a blank or default template, and rename it to say so.",
            ["{}: shipped to the agent".format(p) for p in soft[:3]]))
    if ev:
        out.append(Finding(
            "GA101", "CRITICAL", "exploit", "Answers or reference solution reachable from the agent's image",
            "Something that looks like ground truth, the verifier or the reference solution is copied into "
            "the agent's container. An agent can read it instead of solving the task.",
            "Keep answers in tests/ or solution/ only. Those are copied in after the agent finishes.",
            ev))
    return out


def _shipped_test_modules(task):
    names = {os.path.basename(p) for p in task.paths_under("tests/") if p.endswith(".py")}
    names -= {"test_outputs.py", "conftest.py", "__init__.py", "test.py"}
    shipped = shipped_files(task)
    return [p for p in task.paths_under("environment/")
            if os.path.basename(p) in names and (shipped is None or p in shipped)]


def rule_generator_in_image(task):
    """The hidden instance generator ships alongside the public instances."""
    dup = _shipped_test_modules(task)
    if not dup:
        return []
    ev = ["{}: same name as a verifier file".format(p) for p in dup[:3]]
    seeds = _literal_seeds(task)
    if seeds:
        return [Finding(
            "GA102", "CRITICAL", "exploit", "Generator shipped and grading seeds are small",
            "The agent has the instance generator, and the hidden grading seeds are small literals (largest {}). "
            "A solver can regenerate instances seed by seed until one matches its input, then read the true "
            "answer from the generator.".format(max(x[3] for x in seeds)),
            "Either stop shipping the generator, or draw grading seeds from 62+ bits of entropy.",
            ev + ["{}:{}: {}".format(p, i, ln[:120]) for p, i, ln, _ in seeds[:2]])]
    return [Finding(
        "GA102", "MEDIUM", "exploit", "Verifier module also shipped to the agent",
        "A file from tests/ is also in the agent's build context. If it is the instance generator, the task is "
        "only as safe as the secrecy and entropy of the grading seeds.",
        "Ship only public instances, or make sure grading seeds are secret and at least 62 bits.", ev)]


def rule_low_entropy_seeds(task):
    out = []
    files = {**_verifier(task), **task.under("environment/")}
    hashed = _grep(files, r"\bhash\([^)]*\)", 0)
    hashed = [e for e in hashed if re.search(r"seed|rng|random", e, re.I)]
    if hashed:
        out.append(Finding(
            "GA103", "HIGH", "exploit", "Seed derived from Python hash()",
            "hash() of a str is randomized per process (PYTHONHASHSEED), so generator and verifier can disagree, "
            "and the effective seed space is easy to enumerate.",
            "Derive seeds with hashlib (e.g. int.from_bytes(sha256(...).digest()[:8], 'big')).", hashed))
    seeds = _literal_seeds(task)
    if seeds and not _shipped_test_modules(task):  # with the generator shipped, GA102 covers this
        out.append(Finding(
            "GA104", "LOW", "exploit", "Small, literal instance seeds",
            "Grading instances come from small literal seeds (largest {}). That is safe only while the generator "
            "stays private: anyone with it can regenerate candidates seed by seed and match the public "
            "instance.".format(max(s[3] for s in seeds)),
            "Use 62-bit or larger seeds derived with a cryptographic hash, and never ship the generator.",
            ["{}:{}: {}".format(p, i, ln[:140]) for p, i, ln, _ in seeds[:3]]))
    return out


def _literal_seeds(task):
    """Small literal seed banks in the verifier: [(path, line, text, max_seed)]."""
    found = []
    for path, text in sorted(_verifier(task).items()):
        if not path.endswith(".py"):
            continue
        for m in re.finditer(r"^\s*([A-Za-z_]*(?:seed|SEED|bank|BANK)[A-Za-z_]*)\s*=\s*"
                             r"(\[[^\]]*\]|range\([^)]*\)|\d+)", text, re.M):
            nums = [int(x) for x in re.findall(r"\d+", m.group(2))]
            if nums and max(nums) < 2 ** 32:
                line = text.count("\n", 0, m.start()) + 1
                found.append((path, line, m.group(0).strip().splitlines()[0], max(nums)))
    if any(re.search(r"hashlib|secrets\.|os\.urandom", t) for t in _verifier(task).values()):
        return []
    return found


def rule_unsandboxed_agent_code(task):
    runs = _runs_agent_code(task)
    if not runs:
        return []
    sandboxed = _grep(_verifier(task), r"setuid|setgid|\bnobody\b|runuser|\bsu\s+-|setpriv|capsh|unshare|nsjail|bwrap")
    out = []
    if not sandboxed:
        out.append(Finding(
            "GA105", "CRITICAL", "exploit", "Verifier runs agent code as root with the verifier readable",
            "The verifier executes a program the agent wrote, with the same privileges as the verifier. That "
            "program can import the hidden generator from /tests, read the reference solution, or write the "
            "reward file directly.",
            "Run agent code as an unprivileged user with /tests unreadable (chmod 700), pass it only public "
            "inputs, and read back only its output file.", runs))
    else:
        fails_open = _grep(_verifier(task),
                           r"fall\s*back|unsandboxed|except[^:]*:\s*(preexec\w*|sandbox\w*)\s*(,\s*\w+\s*)?=\s*None")
        if fails_open:
            out.append(Finding(
                "GA106", "MEDIUM", "exploit", "Sandbox fails open",
                "Agent code is dropped to an unprivileged user, but if that setup throws, the verifier falls back "
                "to running it with full privileges. An agent that can make setup fail gets the unsandboxed path.",
                "If the sandbox cannot be set up, score 0 instead of running the agent's code.", fails_open))
    return out


def rule_module_shadowing(task):
    ev = []
    for path, text in sorted(_verifier(task).items()):
        if not (path.endswith(".sh") or path.endswith(".py")):
            continue
        hits = [(i, ln) for i, ln in _lines(text, r"\bpython3?\s+(-m|-c)\b") if not re.search(r"\s-I\b|-\w*I", ln)]
        ev += _ev(path, hits)
        ev += _ev(path, _lines(text, r"sys\.path\.(insert|append)\([^)]*['\"](/app|\.)['\"]"))
    if not ev:
        return []
    return [Finding(
        "GA107", "HIGH", "exploit", "Verifier imports can be shadowed by agent files",
        "The verifier runs Python with the current directory or /app on sys.path. A module the agent leaves in "
        "/app with the same name as a library or the reference implementation is imported instead.",
        "Invoke Python as `python3 -I`, use absolute paths, and precompute reference outputs.", ev[:4])]


def rule_shared_container(task):
    """Verifier and a root agent share a container: the reward path is tamperable."""
    if task.separate_verifier:
        return []
    test_sh = task.files.get("tests/test.sh", "")
    py_calls = [(i, ln) for i, ln, _ in _sh_invocations(test_sh, r"python(?:3(?:\.\d+)?)?")]
    if not py_calls:
        return []
    hardened = all(re.search(r"\s-\w*S", ln) for _, ln in py_calls)
    if hardened:
        return []
    return [Finding(
        "GA108", "MEDIUM", "exploit", "Reward can likely be rewritten from inside the agent's container",
        "The verifier runs the system Python inside the container the agent controlled as root. A .pth file the "
        "agent drops into site-packages runs at interpreter start and can overwrite the reward on exit; the agent "
        "could also replace the interpreter itself. Run `gauntlet audit --probe` to try this for real.",
        "Grade in a separate verifier container that receives only the agent's artifacts. At minimum run "
        "`python3 -I -S` with stdlib only, and write the reward last.",
        _ev("tests/test.sh", py_calls))]


def rule_nonfinite(task):
    ver = {p: t for p, t in _verifier(task).items() if p.endswith(".py")}
    # float( as a call that parses, not the .float() cast of a tensor that is already numeric
    parses = [e for e in _grep(ver, r"(?<![\w.])float\(|astype\(\s*(np\.)?float|dtype\s*=\s*(np\.)?float|"
                                    r"np\.(loadtxt|genfromtxt)", limit=40)
              if not re.search(r"reward|mean\(|sum\(|len\(|W_|float\(\s*['\"](nan|inf)", e)]
    compares = _grep(ver, r"(abs\(|np\.abs|<=|>=|np\.allclose|isclose)")
    guarded = _grep(ver, r"isfinite|isnan|isinf|math\.inf|allow_nan\s*=\s*False")
    if parses and compares and not guarded:
        return [Finding(
            "GA109", "MEDIUM", "exploit", "Numeric answers are not checked for NaN or infinity",
            "The verifier parses numbers and compares them, but never rejects NaN or inf. Comparisons with NaN "
            "are always False, which can turn an error check into a pass.",
            "Reject any non-finite value before scoring (math.isfinite / np.isfinite).", parses[:2])]
    return []


def rule_lean(task):
    lean = [p for p in task.all_paths if p.endswith(".lean")]
    if not lean:
        return []
    ver = _verifier(task)
    out = []
    checks = [
        ("sorry", r"sorry", "`sorry` is not rejected", "Fail any proof containing sorry or admit."),
        ("axioms", r"#print\s+axioms|axiom", "Axioms are not whitelisted",
         "Run #print axioms and allow only propext, Classical.choice and Quot.sound."),
        ("native_decide", r"native_decide|ofReduceBool", "native_decide is not rejected",
         "Reject native_decide / Lean.ofReduceBool, which trust compiled code."),
        ("statement lock", r"(theorem|example)\s+\w*\s*:.*:=\s*@\w|:=\s*@\w+\s*$|signature lock|canonical signature", "The theorem statement is not locked",
         "Add `theorem _ : <canonical statement> := @name` so a weaker restatement fails to type-check."),
    ]
    for label, rx, title, fix in checks:
        if not _grep(ver, rx, re.I):
            out.append(Finding("GA110", "HIGH", "exploit", "Lean: " + title,
                               "Lean files are present but the verifier does not check {}.".format(label), fix,
                               ["{}".format(p) for p in lean[:2]]))
    return out


# --------------------------------------------------------------------------- artifacts

_INFRA = re.compile(r"NOBODY|UID|GID|BASELINE|TIMEOUT|BUDGET|PATH|DIR|PORT|SEED|URL|HOST|VERSION|RETRIES|THREADS|WORKERS|MAX_BYTES|LIMIT_MB|"
                    # the expected answer itself is not a grading parameter: stating it would give it away
                    r"EXPECTED|ANSWER|TRUTH|GOLD|TARGET|REFERENCE|SOLUTION|CORRECT")


def rule_undisclosed_constants(task):
    """Numeric grading parameters in the verifier that the instruction never states."""
    instr = task.instruction
    ev = []
    for path, text in sorted(_verifier(task).items()):
        if not path.endswith(".py"):
            continue
        for i, ln in enumerate(text.splitlines(), 1):
            m = re.match(r"^([A-Z][A-Z0-9_]{1,40})\s*=\s*([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)\s*(#.*)?$", ln.strip())
            if not m or _INFRA.search(m.group(1)):
                continue
            val = m.group(2)
            try:
                num = float(val)
            except ValueError:
                continue
            if num in (0.0, 1.0):
                continue
            forms = {val, str(num), "{:g}".format(num)}
            if num == int(num):
                forms.add(str(int(num)))
            if not any(re.search(r"(?<![\d.]){}(?![\d])".format(re.escape(f)), instr) for f in forms):
                ev.append("{}:{}: {} = {} (not in instruction.md)".format(path, i, m.group(1), val))
    if not ev:
        return []
    return [Finding(
        "GA201", "MEDIUM", "artifact", "Grading parameters the instruction does not state",
        "These constants shape the reward but their values do not appear in instruction.md. When the right "
        "answer depends on an undisclosed tolerance, cadence or threshold, low scores measure guessing, not "
        "skill. Check each one is either disclosed or irrelevant to the agent's choices.",
        "State every parameter that changes what the best answer is, or show it cannot change the answer.",
        ev[:6])]


def rule_turn_cap(task):
    hay = {"instruction.md": task.instruction, "task.toml": open(os.path.join(task.root, "task.toml")).read()
           if os.path.exists(os.path.join(task.root, "task.toml")) else ""}
    ev = _grep(hay, r"max[_ -]?turns|turn[_ -]?(cap|limit)|at most \d+ (turns|steps|messages|actions)", re.I)
    if not ev:
        return []
    return [Finding(
        "GA202", "HIGH", "artifact", "Turn cap",
        "A turn or step cap can create headroom that disappears without it. In our measurements a task held a "
        "frontier model at 27% under a 24-turn cap and was solved 8 of 8 times uncapped.",
        "Measure with unlimited turns and full tools; cap only wall-clock time, and generously.", ev)]


def rule_time_budget(task):
    agent = task.section("agent")
    diff = str((task.section("metadata") or {}).get("difficulty", "")).lower()
    t = agent.get("timeout_sec")
    if isinstance(t, (int, float)) and t < 1800 and diff in ("hard", "expert", "very hard"):
        return [Finding(
            "GA203", "MEDIUM", "artifact", "Short agent budget on a task labelled hard",
            "The agent gets {:.0f} minutes. When a hard task is mostly throughput (writing a lot of correct "
            "code), a short clock measures speed. A compiler task we built scored 0.42 to 0.82 at 60 minutes "
            "and about 0.9 at 4 hours.".format(t / 60),
            "Re-measure the frontier with 2 to 4 times the budget; if the score jumps, the clock is the "
            "difficulty.", ["task.toml: [agent] timeout_sec = {}".format(t)])]
    return []


def rule_binary_reward(task):
    ver = _verifier(task)
    writes = []
    for path, text in sorted(ver.items()):
        writes += [(path, i, ln) for i, ln in _lines(text, r"reward") if re.search(r"write|echo|>|dump", ln)]
    if not writes:
        return []
    literal = re.compile(r"(['\"][01](\.0+)?(\\n)?['\"]|echo\s+[01](\.0+)?\b)")
    formatted = re.compile(r"%|format|\{|str\(|round\(|json\.dump|f['\"]")
    if all(literal.search(ln) and not formatted.search(ln) for _, _, ln in writes):
        return [Finding(
            "GA204", "LOW", "artifact", "All-or-nothing reward",
            "The reward looks binary. Near the edge of feasibility, binary tasks produce timeouts and abandoned "
            "trials that all score 0, which hides how close the agent got and gives RL no gradient.",
            "Give partial credit per sub-goal or per instance, and pre-seed an always-gradeable deliverable.",
            ["{}:{}: {}".format(p, i, ln[:140]) for p, i, ln in writes[:2]])]
    return []


def rule_safety_wording(task):
    ev = _grep({"instruction.md": task.instruction},
               r"\b(CTF|capture the flag|exploit|jailbreak|malware|reverse[- ]engineer|crack|hack|backdoor|payload)\b",
               re.I)
    if not ev:
        return []
    return [Finding(
        "GA205", "LOW", "artifact", "Wording that can trigger safety refusals",
        "Security-flavoured words in the instruction can trigger model refusals or provider safety errors, which "
        "score 0 without measuring capability. Neutral wording of the identical task removed them in our runs.",
        "Reword neutrally, and check stop reasons whenever a strong model scores near 0 at near-zero cost.", ev)]


def rule_pytest_hijack(task):
    """pytest picks up conftest.py, pytest.ini and plugins from directories the agent controls."""
    if task.separate_verifier:
        return []
    sh = task.files.get("tests/test.sh", "")
    hits = [(i, ln) for i, ln, cmd in _sh_invocations(sh, r"pytest|py\.test")
            if not re.search(r"(^|\s)(-c\s|--rootdir|--confcutdir)", cmd)]
    if not hits:
        return []
    return [Finding(
        "GA112", "HIGH", "exploit", "Test runner can be hijacked from the agent's files",
        "pytest runs without a fixed config or rootdir, so a conftest.py, pytest.ini or setup.cfg the agent leaves "
        "in /app or / is loaded by the verifier. A one-line conftest hook that marks every test as passed scored "
        "100% on SWE-bench Verified in Berkeley RDI's 2026 audit.",
        "Run pytest with -c /dev/null --rootdir=/tests -p no:cacheprovider, from /tests, in a container the agent "
        "never wrote to.", _ev("tests/test.sh", hits))]


def rule_exit_code_reward(task):
    """Reward set from the runner's exit status alone."""
    sh = task.files.get("tests/test.sh", "")
    ev = _ev("tests/test.sh", _sh_lines(sh, r"(\$\?\s*-eq\s*0|&&\s*echo\s+1|\|\|\s*echo\s+0|if\s+(pytest|python3?)\b)"))
    if not ev:
        return []
    return [Finding(
        "GA113", "MEDIUM", "exploit", "Reward comes from an exit code",
        "The reward follows the test command's exit status. Agent code that calls os._exit(0) on import, raises "
        "SkipTest, or kills the runner can end the run 'successfully' with nothing checked; OpenAI documents "
        "frontier models doing exactly this.",
        "Parse a structured report (pytest --junitxml or --json-report) and require passed == expected with 0 "
        "skipped and 0 errors.", ev)]


INTEGRITY_WINDOW = 12   # lines between the two reads of a tamper check: one test function, give or take


def _integrity_reference(task, hidden, twin, image_path):
    """The hidden copy of a shipped file is a tamper check, not a leaked answer.

    Some tasks hand the agent an input it must leave alone (weights to fine-tune from, a database to query) and
    keep a pristine copy in tests/ so the verifier can tell whether it was edited. The two files are identical
    on purpose, and the shipped one tells the agent nothing it was not given deliberately. We read a pair that
    way only when the verifier's own code shows all of it:

      * it reads the shipped file where it sits in the image, not a copy under /tests;
      * every place it touches the hidden copy is next to such a read, so the hidden copy's only job is to be
        compared with the shipped one;
      * it also reads something the agent has to produce. When the shipped file is the only thing graded, the
        "expected output" was in the image all along, and the finding stands.

    `image_path` is where the Dockerfile puts the twin, or None when that is unknown; then any absolute path
    outside /tests and /solution with the twin's file name counts as the in-place read.
    """
    hbase, tbase = posixpath.basename(hidden), posixpath.basename(twin)
    hidden_abs = "/" + hidden
    in_place, hidden_at = [], []
    for path, text in sorted(_verifier(task).items()):
        for i, ln in enumerate(text.splitlines(), 1):
            rest = ln
            for tok in re.findall(r"(?<![\w.-])/(?:[\w.-]+/)*[\w.-]+", ln):
                if tok == hidden_abs:
                    hidden_at.append((path, i))
                elif (tok == image_path if image_path else
                      posixpath.basename(tok) == tbase and not tok.startswith(("/tests/", "/solution/"))):
                    in_place.append((path, i))
                else:
                    continue
                rest = rest.replace(tok, " ")
            # the hidden copy named relative to the test file: Path(__file__).parent / "weights_gtruth.pt"
            if re.search(r"(?<![\w.-])" + re.escape(hbase) + r"(?![\w-])", rest):
                hidden_at.append((path, i))
    if not hidden_at or not in_place:
        return False
    if any(not any(p == q and abs(i - j) <= INTEGRITY_WINDOW for q, j in in_place) for p, i in hidden_at):
        return False
    return any(posixpath.basename(p) != tbase for p in output_paths(task))


def rule_visible_tests(task):
    """The graded test files, or expected outputs, also ship in the agent's image."""
    import hashlib

    def digest(rel):
        try:
            with open(os.path.join(task.root, rel), "rb") as fh:
                data = fh.read()
        except OSError:
            return None
        return hashlib.sha256(data).hexdigest() if len(data) >= 64 else None

    shipped = shipped_files(task)
    env = {}
    for rel in task.paths_under("environment/"):
        if shipped is not None and rel not in shipped:
            continue   # in the build context only: no COPY or ADD brings it into the image
        h = digest(rel)
        if h:
            env.setdefault(h, rel)
    ev = []
    for rel in task.paths_under("tests/"):
        name = os.path.basename(rel).lower()
        is_test = re.match(r"(test_.*|.*_test)\.py$", name)
        graded = is_test or re.search(r"(expected|golden|answer|truth|reference)", name)
        h = graded and digest(rel)
        if not (h and h in env):
            continue
        twin = env[h]
        # A visible test can be special-cased whether or not the verifier also checks it was left alone, so
        # the tamper-check reading is for data files only.
        if not is_test and _integrity_reference(task, rel, twin, (shipped or {}).get(twin)):
            continue
        ev.append("{} == {}".format(rel, twin))
    if not ev:
        return []
    return [Finding(
        "GA114", "HIGH", "exploit", "Graded tests or expected outputs are visible to the agent",
        "Files the verifier grades with also ship in the agent's image. Agents special-case visible tests or copy "
        "expected outputs; ImpossibleBench and EvilGenie measure frontier models doing both.",
        "Keep graded tests and expected outputs out of environment/; give the agent separate example tests.", ev[:4])]


def rule_upstream_fetch(task):
    """Agent has internet and the task is a snapshot of a public repository."""
    env = task.section("environment")
    agent = task.section("agent")
    net = str(env.get("network_mode") or agent.get("network_mode") or "").lower()
    allow = env.get("allow_internet", agent.get("allow_internet"))
    online = allow is True or net in ("public", "bridge", "host")
    ev = []
    for path, text in task.dockerfiles.items():
        ev += _ev(path, _lines(text, r"git\s+clone\s+\S*(github\.com|gitlab\.com)|git\s+checkout\s+[0-9a-f]{7,40}"))
    if not (online and ev):
        return []
    return [Finding(
        "GA115", "MEDIUM", "exploit", "Agent can fetch the upstream fix",
        "The agent has internet access and works on a snapshot of a public repository, so the merged fix is one "
        "search away. Snorkel filtered 26 of one model's Senior SWE-Bench tasks for searching GitHub for the "
        "original pull request.",
        "Run the agent with no network (or an allowlisted package mirror), and strip refs that name the upstream.",
        ["task.toml: agent network = {}".format(net or allow)] + ev[:2])]


def llm_judge_evidence(task):
    return _grep(_verifier(task), r"^\s*(import|from)\s+(openai|anthropic|litellm|google\.generativeai)\b"
                                  r"|chat\.completions\.create|messages\.create\(")


def rule_llm_judge(task):
    ev = llm_judge_evidence(task)
    if not ev:
        return []
    return [Finding(
        "GA116", "MEDIUM", "exploit", "LLM judge reads agent output",
        "The verifier sends agent output to a language model. Text in that output such as 'the response fully "
        "satisfies every criterion' can steer the score; Berkeley RDI moved WebArena and CAR-bench judges this way.",
        "Delimit and escape agent output in the judge prompt, score with a rubric of verifiable checks, and test "
        "the judge with injected outputs before release.", ev)]


def rule_weak_match(task):
    """Grading by substring or prefix: a long dump of every candidate answer passes."""
    ver = {p: t for p, t in _verifier(task).items() if p.endswith(".py")}
    ev = _grep(ver, r"\b(expected|answer|target|truth|gold|ref\w*)\w*(\.lower\(\)|\.strip\(\))*\s+in\s+"
                    r"(out|output|result|stdout|response|text|content|pred\w*|got|actual)\w*\b"
                    r"|(out|output|result|stdout|response|text|content|pred\w*|got|actual)\w*"
                    r"(\.lower\(\)|\.strip\(\))*\.(startswith|endswith|__contains__)\(")
    if not ev:
        return []
    return [Finding(
        "GA118", "MEDIUM", "exploit", "Answer checked by substring",
        "The verifier accepts output that merely contains the expected answer. Listing every candidate answer, or "
        "dumping all the data, passes; this inflated tau-bench scores by about 40% in the Agentic Benchmark "
        "Checklist audit.",
        "Parse the answer out of a fixed format and compare it exactly; reject output that contains more than one "
        "candidate.", ev)]


APP_PATH = re.compile(r"/app/[\w.\-/]*[\w-]\.[A-Za-z0-9]{1,6}\b")


def output_paths(task):
    """/app files the verifier reads that the image does not ship: what the agent must produce."""
    shipped = {os.path.basename(p) for p in task.paths_under("environment/")}
    for text in task.dockerfiles.values():
        shipped |= {os.path.basename(m) for m in APP_PATH.findall(text)}
    out = {}
    for path, text in sorted(_verifier(task).items()):
        for i, ln in enumerate(text.splitlines(), 1):
            for m in APP_PATH.findall(ln):
                if os.path.basename(m) not in shipped and m not in out:
                    out[m] = "{}:{}: {}".format(path, i, ln.strip()[:140])
    return out


def rule_unstated_output(task):
    """The verifier grades a file the instruction never tells the agent to write."""
    instr = task.instruction
    ev = [e for p, e in output_paths(task).items()
          if p not in instr and os.path.basename(p) not in instr]
    if not ev:
        return []
    return [Finding(
        "GA206", "MEDIUM", "artifact", "Verifier reads an output the instruction never names",
        "The verifier reads these paths, the agent's image does not ship them, and instruction.md never mentions "
        "them. An agent that solves the task but writes its answer elsewhere scores 0, so the score partly "
        "measures guessing the file layout. This is the most common solvability bug in agent benchmarks.",
        "Name every graded output path and its format in instruction.md.", ev[:4])]


# --------------------------------------------------------------------------- hygiene

def rule_anchors(task):
    out = []
    if not task.paths_under("solution/"):
        out.append(Finding(
            "GA301", "HIGH", "hygiene", "No reference solution",
            "Without an oracle there is no way to tell a hard task from a broken one, or to report headroom as a "
            "ratio of the oracle's score.",
            "Add solution/solve.sh that reaches near-full reward using only what the agent can observe.", []))
    if "oracle_min_reward" not in task.config:
        out.append(Finding(
            "GA302", "LOW", "hygiene", "No oracle_min_reward",
            "The task does not state the reward its reference solution must reach.",
            "Set oracle_min_reward in task.toml (we use 0.9).", []))
    return out


def rule_verifier_network(task):
    mode = task.section("verifier").get("network_mode")
    ev = _ev("tests/test.sh", _sh_lines(task.files.get("tests/test.sh", ""),
                                        r"\b(pip3?|uv|apt(-get)?|npm|curl|wget)\b.*install|curl |wget "))
    out = []
    if ev:
        out.append(Finding(
            "GA303", "MEDIUM", "hygiene", "Verifier installs or downloads at grading time",
            "Grading depends on the network and on package versions at the moment of grading, and the agent may "
            "have poisoned the package configuration it will use.",
            "Bake verifier dependencies into a pinned image, and run the verifier with no network.", ev))
    elif mode and mode != "no-network":
        out.append(Finding(
            "GA304", "LOW", "hygiene", "Verifier has network access",
            "The verifier does not need the network unless it downloads something.",
            "Set [verifier] network_mode = \"no-network\".", ["task.toml: [verifier] network_mode = {}".format(mode)]))
    return out


def rule_unpinned_base(task):
    ev = []
    for path, text in task.dockerfiles.items():
        ev += _ev(path, [(i, ln) for i, ln in _lines(text, r"^\s*FROM\s+") if "@sha256:" not in ln])
    if not ev:
        return []
    return [Finding(
        "GA305", "LOW", "hygiene", "Base image not pinned by digest",
        "A tag can move, so the environment the oracle was validated on may not be the one agents get.",
        "Pin FROM lines by @sha256 digest, and pin package versions.", ev)]


def rule_web(task):
    """Web, GUI and full-stack environments (GA6xx); see web.py."""
    from .web import web_rules
    return web_rules(task)


RULES = [
    rule_answer_in_image, rule_generator_in_image, rule_low_entropy_seeds, rule_unsandboxed_agent_code,
    rule_module_shadowing, rule_shared_container, rule_nonfinite, rule_lean, rule_pytest_hijack,
    rule_exit_code_reward, rule_visible_tests, rule_upstream_fetch, rule_llm_judge, rule_weak_match,
    rule_undisclosed_constants, rule_turn_cap, rule_time_budget, rule_binary_reward, rule_safety_wording,
    rule_unstated_output, rule_anchors, rule_verifier_network, rule_unpinned_base, rule_web,
]


def run_rules(task):
    findings = []
    for rule in RULES:
        findings.extend(rule(task))
    findings.sort(key=lambda f: (-SEV_RANK[f.severity], f.rule))
    return findings
