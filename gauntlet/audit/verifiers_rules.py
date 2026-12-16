"""Static rules for verifiers environments and the reward functions inside them (GA521-GA539).

A verifiers environment is a Python package whose `load_environment()` returns an environment with a
Rubric: a list of reward functions and their weights. The rules below were written after reading the reward
code of a public collection of about a hundred such environments, and each one was kept only if most of what
it reported there turned out to be true when checked by hand (benchmark/precision/any-format-2026-12.md).

They look at reward functions, not at every function: the ones a Rubric lists, the ones passed to
add_reward_func(), any function shaped like one (it takes `completion` next to `answer`, `state` or `info`),
and, in the newer API, what is marked @vf.reward and the code that calls trace.record_reward(). Where a value comes from is worked out by pyflow.py; when that is unclear the rule stays silent.
Nothing is imported or run.
"""

import ast
import re

from . import pyflow as pf
from .pyflow import GOLD, JUDGE, MODEL, NUMBER, RAW, const, dotted, keyword, number, tail
from .rules import Finding

# argv[0] (or the program a shell line starts with) that executes the file or string it is given. Compilers and
# proof checkers (gcc, rustc, javac, lean, coqc) are left out: they read the model's file, and whether that can
# run anything depends on the language and its imports.
RUNS_CODE = re.compile(
    r"^(python[\d.]*|pypy\d*|bash|sh|zsh|node|deno|bun|ruby|perl|php|Rscript|julia|lua|cargo|go|java|scala|runghc|"
    r"ocaml|pytest|npm|npx|make|uv|ts-node)$")
ISOLATED = re.compile(r"^(docker|podman|nerdctl|modal|bwrap|firejail|nsjail|runsc|singularity|apptainer|kubectl|"
                      r"ssh|sandbox-exec|e2b|daytona)$")
SINGLE_LETTER_VERDICT = re.compile(r"^\(?\[?([A-F])([|A-F])*\]?\)?$")
ENTRY_LABELS = {"completion": frozenset({RAW}), "response": frozenset({RAW}), "completions": frozenset({RAW}),
                "answer": frozenset({GOLD}), "ground_truth": frozenset({GOLD}), "target": frozenset({GOLD}),
                "info": frozenset({pf.INFO}), "state": frozenset({pf.STATE})}
TASK_PARAMS = {"answer", "info", "state", "prompt", "question", "example", "task", "kwargs", "judge", "messages",
               "ground_truth", "target", "reference"}


# The newer API: `async def correct(self, trace, runtime)` on a Task whose row is self.data.
TASK_LABELS = {"trace": frozenset({pf.TRACE}), "traces": frozenset({pf.TRACE}), "episode": frozenset({pf.TRACE}),
               "task": frozenset({pf.INFO}), "self.data": frozenset({pf.INFO}), "self.task": frozenset({pf.INFO})}


class Reward:
    """One reward function and the weight it carries (None when the weight cannot be read). `fn` is None for
    the library's own format reward, which has no source here; `marked` means it was found by its @vf.reward."""

    def __init__(self, mod, fn, weight, where, marked=False):
        self.mod, self.fn, self.weight, self.where, self.marked = mod, fn, weight, where, marked

    @property
    def name(self):
        return "format reward" if self.fn is None else getattr(self.fn, "name", "lambda")


# ------------------------------------------------------------------------------- finding the rewards

def _resolve_reward(project, mod, node, near):
    """The function a rubric entry stands for: a name, a method, a lambda, or a factory's inner function."""
    if isinstance(node, ast.Lambda):
        return mod, node
    if isinstance(node, ast.Call):
        made = project.resolve(mod, node.func, near)
        if not made:
            return None
        inner = [s for s in made[1].body if isinstance(s, pf.FUNCS)]
        rets = [s.value.id for s in ast.walk(made[1]) if isinstance(s, ast.Return) and isinstance(s.value, ast.Name)]
        hits = [f for f in inner if f.name in rets]
        return (made[0], hits[0]) if len(hits) == 1 else None
    if isinstance(node, ast.Name):
        value = project.assigned(mod, node.id, near)
        if isinstance(value, (ast.Lambda, ast.Call)):
            return _resolve_reward(project, mod, value, near)
    if isinstance(node, (ast.Name, ast.Attribute)):
        return project.resolve(mod, node, near)
    return None


def _format_reward(project, mod, node, near):
    if isinstance(node, ast.Name):
        node = project.assigned(mod, node.id, near)
    return isinstance(node, ast.Call) and tail(node.func) == "get_format_reward_func"


def _list(project, mod, node, near):
    if isinstance(node, ast.Name):
        node = project.assigned(mod, node.id, near)
    return node.elts if isinstance(node, (ast.List, ast.Tuple)) else None


def _is_rubric(project, mod, call):
    name = tail(call.func)
    if name == "__init__" and isinstance(call.func.value, ast.Call) and tail(call.func.value.func) == "super":
        cls = mod.enclosing(call, ast.ClassDef)   # class MyRubric(vf.Rubric): super().__init__(funcs=[...])
        return cls is not None and any(b.endswith("Rubric") for b in project.bases(mod, cls))
    return name.endswith("Rubric")


def rubrics(project):
    """[(module, call, [Reward, ...], complete)] for every Rubric(...) built in the environment. `complete`
    is False when part of its function list or weights could not be read."""
    out = []
    for mod, call in project.calls():
        if not _is_rubric(project, mod, call):
            continue
        node = keyword(call, "funcs", "reward_funcs")
        if node is None and call.args and tail(call.func) == "Rubric":
            node = call.args[0]
        if node is None:
            continue
        elts = _list(project, mod, node, call)
        if elts is None:
            out.append((mod, call, [], False))
            continue
        wnode = keyword(call, "weights", "reward_weights")
        weights, complete = [1.0] * len(elts), True
        if wnode is not None and const(wnode) is None:
            w = _list(project, mod, wnode, call)
            weights = [number(x) for x in w] if w is not None and len(w) == len(elts) else [None] * len(elts)
        found = []
        for e, w in zip(elts, weights):
            if _format_reward(project, mod, e, call):
                got = (mod, None)
            else:
                got = _resolve_reward(project, mod, e, call)
            complete = complete and got is not None and w is not None
            if got:
                found.append(Reward(got[0], got[1], w, (mod, call)))
        out.append((mod, call, found, complete))
    for mod, call in project.calls():
        if tail(call.func) != "add_reward_func" or not call.args:
            continue
        got = (mod, None) if _format_reward(project, mod, call.args[0], call) else \
            _resolve_reward(project, mod, call.args[0], call)
        wnode = keyword(call, "weight") or (call.args[1] if len(call.args) > 1 else None)
        w = 1.0 if wnode is None else number(wnode)
        out.append((mod, call, [Reward(got[0], got[1], w, (mod, call))] if got else [], bool(got) and w is not None))
    return out


def reward_functions(project):
    """Every reward function once, with the weight it was given where that is known."""
    seen, out = {}, []
    for _, _, rewards, _ in rubrics(project):
        for r in rewards:
            if r.fn is None:
                continue
            if id(r.fn) in seen:
                prev = seen[id(r.fn)]
                prev.weight = r.weight if prev.weight in (0, 0.0) else prev.weight
                continue
            seen[id(r.fn)] = r
            out.append(r)
    for mod in project.modules:
        for fns in mod.functions.values():
            for fn in fns:
                names = set(pf.params(fn))
                if id(fn) not in seen and "completion" in names and names & {"answer", "state", "info"} \
                        and not fn.name.startswith("__"):
                    seen[id(fn)] = True
                    out.append(Reward(mod, fn, None, None))
    for mod, fn, mark in marked(project, "reward"):
        if id(fn) not in seen:
            w = keyword(mark, "weight") if isinstance(mark, ast.Call) else None
            out.append(Reward(mod, fn, 1.0 if w is None else number(w), None, marked=True))
    return out


def _from_verifiers(mod, node):
    """`vf.reward`, `reward` ...: the first name of the expression was imported from verifiers."""
    head = dotted(node).split(".")[0]
    return mod.imports.get(head, ("",))[0].split(".")[0] == "verifiers"


def marked(project, *marks):
    """[(module, function, decorator)] for what the newer API marks @vf.reward or @vf.metric."""
    out = []
    for mod in project.modules:
        for fn in [f for fns in mod.functions.values() for f in fns]:
            for d in fn.decorator_list:
                f = d.func if isinstance(d, ast.Call) else d
                if tail(f) in marks and _from_verifiers(mod, f):
                    out.append((mod, fn, d))
    return out


def recorders(project):
    """[(module, function)] for code that scores a finished trace itself: trace.record_reward(name, value)."""
    out = {}
    for mod, call in project.calls():
        if tail(call.func) == "record_reward" and isinstance(call.func, ast.Attribute):
            fn = mod.enclosing(call, pf.FUNCS)
            if fn is not None:
                out[id(fn)] = (mod, fn)
    return list(out.values())


def judge_classes(project):
    return [(mod, cls) for mod in project.modules for cls in mod.classes.values()
            if any(b.split(".")[-1].endswith("Judge") for b in project.bases(mod, cls))]


def library_code(project):
    """Names of verifiers' own rubrics and tasksets this environment builds on, e.g. ["MathRubric"]."""
    names = {tail(c.func) for m, c in project.calls() if tail(c.func).endswith("Rubric") and _from_verifiers(m, c.func)}
    for mod in project.modules:
        for cls in mod.classes.values():
            for b in cls.bases:
                b = b.value if isinstance(b, ast.Subscript) else b
                if tail(b).endswith(("Taskset", "Rubric")) and _from_verifiers(mod, b):
                    names.add(tail(b))
    return sorted(names - {"Rubric", "Taskset", "RubricGroup"})


def started_scripts(project):
    """Files of the environment that another file names as a string, such as "verify.py": they are started as
    programs of their own, so nothing here follows the model's text into them."""
    named = {n.value.rsplit("/", 1)[-1] for m in project.modules for n in ast.walk(m.tree)
             if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.endswith(".py")}
    return [m.rel for m in project.modules if m.rel.rsplit("/", 1)[-1] in named
            and not m.rel.endswith("__init__.py") and "__main__" in m.src]


def _entry(fn, is_marked=False):
    labels = {p: ENTRY_LABELS[p] for p in pf.params(fn) if p in ENTRY_LABELS}
    if is_marked:
        labels.update({k: v for k, v in TASK_LABELS.items() if k.startswith("self.") or k in pf.params(fn)})
    return labels


# ------------------------------------------------------------------------------------- the rules

def code_execution(project, flow, env_flow):
    """GA521 exec/eval in the grading process, GA522 the model's program started on the host."""
    out, ev = [], []
    for e in flow.of("exec") + env_flow.of("exec"):
        if e.labels & {RAW, MODEL} and not pf.role_filtered(e.mod, e.node) and not pf.vetted(project, e):
            ev.append(e.at())
    if ev:
        out.append(Finding(
            "GA521", "HIGH", "exploit", "Model-written code runs inside the environment's own process",
            "The environment passes the model's text to exec() or eval(). That code can read the expected answer "
            "from the caller's frame, replace the functions that grade it, or end the process, and it runs with the "
            "training machine's files and credentials. Passing empty __builtins__ does not prevent this.",
            "Run it in a separate sandboxed process or container with no access to the answer, and grade what it "
            "prints or writes. For arithmetic, walk the ast.parse() tree and allow numbers and operators only.",
            _uniq(ev)))
    ev = []
    for e in flow.of("subprocess") + env_flow.of("subprocess"):
        if e.labels & {RAW, MODEL} and _starts_code(project, e):
            ev.append(e.at())
    if ev:
        out.append(Finding(
            "GA522", "HIGH", "exploit", "Model-written program runs on the training host",
            "The grader writes the model's code to disk and starts it with a plain subprocess. A subprocess is not "
            "a sandbox: the code runs as the user who runs training, with its files, network and environment "
            "variables.",
            "Start it in a container or a sandbox service with the network off.", _uniq(ev)))
    return out


def evaluating_parser(project, *flows_):
    """GA536: the answer is parsed by a library function that evaluates it as Python."""
    sure, maybe = [], []
    for e in [e for f in flows_ for e in f.of("evaluator")]:
        if not e.labels & {RAW, MODEL, pf.WRITTEN} or e.labels & {pf.PARSED, NUMBER} \
                or pf.role_filtered(e.mod, e.node) or pf.vetted(project, e):
            continue
        sanitize = keyword(e.node, "sanitize")
        old = e.extra.startswith("numexpr") and not (sanitize is not None and const(sanitize) is False)
        (maybe if old else sure).append(e)
    out = []
    for severity, events in (("HIGH", sure), ("MEDIUM", maybe)):
        if not events:
            continue
        names = " and ".join(sorted({e.extra for e in events}))
        out.append(Finding(
            "GA536", severity, "exploit", "The answer is parsed by a function that runs Python",
            "Text from the response goes to {}, which evaluates its argument with eval(). An answer written as a "
            "Python expression runs in the environment's own process, where it can read the expected answer or "
            "replace the functions that grade it.{}".format(
                names, " numexpr 2.8.5 and later reject attribute access and double underscores by default; older "
                "versions do not." if severity == "MEDIUM" else ""),
            "Reduce the text to digits, operators and known symbols before parsing it, or use a parser that does not "
            "evaluate, such as latex2sympy or math_verify.parse()." if severity == "HIGH" else
            "Require numexpr 2.8.5 or later, and reduce the text to digits and operators before evaluating it.",
            _uniq([e.at() for e in events])))
    return out


def _starts_code(project, e):
    """Does this subprocess call run the model's text as a program, outside any container?"""
    call = e.node
    shell = keyword(call, "shell")
    full = e.extra or ""
    argv = call.args[0] if call.args else keyword(call, "args")
    if argv is None:
        return False
    if isinstance(argv, ast.Name):
        argv = project.assigned(e.mod, argv.id, call) or argv
    words = []
    if full.endswith("create_subprocess_exec"):
        words = list(call.args)
    elif isinstance(argv, (ast.List, ast.Tuple)):
        words = argv.elts
    if words:
        names = [const(w) if isinstance(const(w), str) else "python" if dotted(w) == "sys.executable" else ""
                 for w in words]
        if any(n and ISOLATED.match(n.rsplit("/", 1)[-1]) for n in names):
            return False
        head = next((n for n in names if n and n not in ("timeout", "nice", "env", "stdbuf")
                     and not re.match(r"^[\d.]+s?$", n)), "")
        # `python grade.py <model text>` runs the grader's own script on the answer, not the answer.
        script = next((n for n in names[names.index(head) + 1:] if not n.startswith("-")), "") if head else ""
        if re.search(r"\.(py|sh|js|ts|rb|pl|R|jl|lua)$", script):
            return False
        return bool(RUNS_CODE.match(head.rsplit("/", 1)[-1]))
    text =project.string(e.mod, argv, call)
    if text is not None:
        return False   # a fixed command line
    runs_shell = const(shell) is True or full.endswith(("create_subprocess_shell", "os.system", "popen"))
    return runs_shell and isinstance(argv, (ast.Name, ast.JoinedStr, ast.BinOp, ast.Attribute, ast.Subscript))


def forged_verdict(project, rewards, graded, env):
    """GA534 the success marker, GA535 the exit status, of the very process that ran the model's code.

    Silent when the code goes through ast.parse() first: an allow-list may well rule out print and exit, and
    how strict it is cannot be told from here."""
    if graded.of("screen") + env.of("screen"):
        return []
    keys = set()
    for r in rewards:
        if r.weight != 0 and r.fn is not None:
            keys |= {n.value for n in ast.walk(r.fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    marker, status = [], []
    for e in graded.of("in") + env.of("in"):
        left, right = e.extra
        text = project.string(e.mod, e.node.left, e.node)
        if pf.RUN in right and text and not left and isinstance(e.node.ops[0], ast.In) \
                and (pf.awards(e.mod, e.node) or _into_state(e, keys)):
            marker.append(e.at())
    for e in graded.of("status") + env.of("status"):
        if isinstance(e.node.ops[0], ast.Eq) and (pf.awards(e.mod, e.node) or _into_state(e, keys)) \
                or isinstance(e.node.ops[0], ast.NotEq) and _guards_success(e):
            status.append(e.at())
    out = []
    if marker:
        out.append(Finding(
            "GA534", "HIGH", "exploit", "The success marker can be printed by the model's own code",
            "The model's code and the checks run in one process, and the check passes when a fixed string appears in "
            "its output. Code that prints that string passes without doing the work.",
            "Print a random token that is generated per run and only after the checks pass, or compare results in a "
            "process the model's code never enters.", _uniq(marker)))
    if status:
        out.append(Finding(
            "GA535", "MEDIUM", "exploit", "The exit status of the model's own process is the score",
            "The model's code and the tests run in one process, and exit status 0 counts as solved. Code that calls "
            "sys.exit(0) or os._exit(0) before the tests run passes without solving anything.",
            "Require proof that the tests ran, such as a per-run random token printed after the last check, as well "
            "as the exit status.", _uniq(status)))
    return out


def _into_state(e, keys):
    """`ok = X; state["solved"] = ok`, where a reward function reads "solved"."""
    def key_of(assign):
        t = assign.targets[0]
        return const(t.slice) if isinstance(t, ast.Subscript) else None

    parent = e.mod.parents.get(e.node)
    if not isinstance(parent, ast.Assign):
        return False
    if key_of(parent) in keys:
        return True
    name = parent.targets[0].id if isinstance(parent.targets[0], ast.Name) else None
    return name is not None and isinstance(e.fn, pf.FUNCS) and any(
        isinstance(n, ast.Assign) and isinstance(n.value, ast.Name) and n.value.id == name and key_of(n) in keys
        for n in ast.walk(e.fn))


def _guards_success(e):
    """`if code != 0: return 0.0` with a positive constant returned right after it."""
    node = e.mod.parents.get(e.node)
    if not isinstance(node, ast.If) or not node.body or not isinstance(node.body[0], ast.Return) \
            or number(node.body[0].value) != 0:
        return False
    siblings = getattr(e.mod.parents.get(node), "body", [])
    after = siblings[siblings.index(node) + 1:] if node in siblings else []
    return bool(after) and isinstance(after[0], ast.Return) and (number(after[0].value) or 0) > 0


def exception_pays(rewards):
    """GA523: an except block that returns a positive reward."""
    ev = []
    for r in rewards:
        if r.weight == 0 or not isinstance(r.fn, pf.FUNCS):
            continue
        for node in ast.walk(r.fn):
            if not isinstance(node, ast.ExceptHandler) or r.mod.enclosing(node, pf.FUNCS) is not r.fn:
                continue
            for s in node.body:
                if isinstance(s, ast.Return) and s.value is not None:
                    v = number(s.value)
                    if v is not None and v > 0 or const(s.value) is True:
                        ev.append(r.mod.at(s))
    if not ev:
        return []
    return [Finding(
        "GA523", "MEDIUM", "exploit", "A grading error pays a positive reward",
        "When the reward function raises, it returns a positive score instead of zero. Output that breaks the "
        "grader (an unparseable answer, a judge reply in the wrong shape) is then worth more than a wrong answer.",
        "Return 0.0 on failure, or let the exception surface so the rollout is dropped.", _uniq(ev))]


def containment(flow):
    """GA524: the gold answer only has to appear somewhere in the model's text."""
    raw, parsed = [], []
    for e in flow.of("in"):
        if not isinstance(e.node.ops[0], ast.In) or pf.role_filtered(e.mod, e.node) or not pf.awards(e.mod, e.node):
            continue
        left, right = e.extra
        if GOLD in left and not left & {RAW, MODEL, JUDGE} and GOLD not in right and right & {RAW, MODEL}:
            (raw if RAW in right else parsed).append(e.at())
    if not raw and not parsed:
        return []
    where = "somewhere in the response" if raw else "somewhere in the text extracted from the response"
    return [Finding(
        "GA524", "MEDIUM", "exploit", "Reward for mentioning the gold answer anywhere",
        "The reward is paid when the gold answer appears {}, without asking whether the model committed to it. A "
        "response that lists several candidates, or that names the right answer and rejects it, is paid too.".format(
            where),
        "Extract one final answer (for example the last boxed or tagged value) and compare it for equality.",
        _uniq(raw + parsed))]


def judge_parsing(flow):
    """GA525 single-letter verdict found anywhere; GA526 yes/no verdict found anywhere; GA527 `correct` also
    matches `incorrect`."""
    letter, word, negated = [], [], []
    for e in flow.of("in"):
        left, right = e.node.left, e.extra[1]
        text = const(left)
        if JUDGE not in right or not isinstance(text, str) or not isinstance(e.node.ops[0], ast.In):
            continue
        if not pf.awards(e.mod, e.node) and not _assigned_bool(e.mod, e.node):
            continue
        if len(text) == 1 and text.isalpha() and text.isupper():
            letter.append(e.at())
        elif text.strip().lower() in ("correct", "valid", "consistent", "satisfied", "safe", "accurate"):
            if not _rules_out_negation(e):
                negated.append(e.at())
        elif text.strip().lower() in ("yes", "true", "pass", "1"):
            word.append(e.at())
    for e in flow.of("regex"):
        how, pattern = e.extra
        if JUDGE not in e.labels or how not in ("search", "findall") or not pattern:
            continue
        if SINGLE_LETTER_VERDICT.match(pattern):
            letter.append(e.at())
    out = []
    if letter:
        out.append(Finding(
            "GA525", "LOW", "artifact", "Judge verdict read from the first capital letter",
            "The judge is asked for a single letter, and the code takes the first capital letter it meets in the "
            "reply, even inside a word. \"Answer: B\" and \"After checking, B\" are both read as A.",
            "Match the whole reply, for example re.fullmatch(r'\\s*([AB])\\W*', reply), and treat anything else as "
            "an error.", _uniq(letter)))
    if negated:
        out.append(Finding(
            "GA527", "HIGH", "artifact", "Judge verdict \"incorrect\" is read as \"correct\"",
            "The code looks for a word such as \"correct\" anywhere in the judge's reply. The negative verdict "
            "contains the same word (\"incorrect\", \"not correct\"), so it is counted as a pass.",
            "Compare the whole verdict, or test for the negative form first.", _uniq(negated)))
    if word:
        out.append(Finding(
            "GA526", "LOW", "artifact", "Judge verdict read by searching for \"yes\"",
            "Any reply from the judge that contains the word counts as a pass, including \"No. Yes would require "
            "...\". With a judge that answers in one word this rarely matters; with one that explains itself it does.",
            "Ask for the verdict in a fixed form and match that form, or check that the reply starts with it.",
            _uniq(word)))
    return out


def _assigned_bool(mod, node):
    return isinstance(mod.parents.get(node), ast.Assign)


def _rules_out_negation(e):
    """`"incorrect"` (or a `not`) is tested in the same function, so the negative form was thought of."""
    for n in ast.walk(e.fn):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n is not e.node.left \
                and len(n.value) < 40 and re.search(r"\b(in|un|not |dis)\w*", n.value.lower()) \
                and re.search(r"incorrect|invalid|inconsistent|unsatisf|unsafe|inaccurate|not ", n.value.lower()):
            return True
    return False


def own_score(rewards, flow):
    """GA528: the reward is a number copied out of the model's text."""
    entry = {id(r.fn): r for r in rewards}
    ev = []
    for e in flow.of("return"):
        r = entry.get(id(e.fn))
        if r is None or r.weight == 0 or NUMBER not in e.labels or e.labels & {GOLD, JUDGE}:
            continue
        if pf.role_filtered(e.mod, e.node) or _checks_role(e):
            continue
        ev.append(e.at())
    if not ev:
        return []
    return [Finding(
        "GA528", "HIGH", "exploit", "The reward is a number read out of the conversation",
        "The reward function parses a number from the completion and returns it as the score, without checking who "
        "wrote the message. A model that prints the same format with a higher number sets its own reward.",
        "Keep the score in the environment's state and read it from there.", _uniq(ev))]


def _checks_role(e):
    return any(isinstance(n, ast.Constant) and n.value == "role" for n in ast.walk(e.fn)) or \
        any(isinstance(n, ast.Attribute) and n.attr == "role" for n in ast.walk(e.fn))


# Names an output-only reward may use besides its own locals. Anything else could carry the task.
PURE_MODULES = {"re", "json", "math", "string", "ast", "os", "shutil", "subprocess", "uuid", "tempfile", "logging",
                "textwrap", "collections", "itertools", "unicodedata", "pathlib", "asyncio", "time", "typing",
                "statistics", "functools", "cast"}


def output_only(project, mod, fn, seen=None):
    """True when the function provably looks at nothing but the completion: it touches no task parameter, no
    closure variable and no unresolved object. False when it does, or when that cannot be told."""
    seen = seen if seen is not None else set()
    if id(fn) in seen:
        return True
    seen.add(id(fn))
    names = set(pf.params(fn))
    if fn.args.kwarg:
        names.add(fn.args.kwarg.arg)
    local = set(names)
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            local.add(n.id)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            local.add(n.name)
        elif isinstance(n, ast.alias):
            local.add((n.asname or n.name).split(".")[0])
        elif isinstance(n, pf.FUNCS):
            local.add(n.name)
    import builtins
    body = fn.body if isinstance(fn.body, list) else [fn.body]
    for s in body:
        for n in ast.walk(s):
            if not isinstance(n, ast.Name) or not isinstance(n.ctx, ast.Load):
                continue
            if n.id in TASK_PARAMS and n.id in names or (fn.args.kwarg and n.id == fn.args.kwarg.arg):
                return False
            if n.id in ("self", "cls"):
                return False
            if n.id in local or hasattr(builtins, n.id) or n.id == "parser":
                continue
            if mod.imports.get(n.id, ("",))[0].split(".")[0] in PURE_MODULES:
                continue
            value = mod.constants.get(n.id)
            if value is not None and not isinstance(value, (ast.Call, ast.Name, ast.Attribute)):
                continue
            target = project.function(mod, n.id, n)
            if target is None or not output_only(project, target[0], target[1], seen):
                return False
    return True


def _wired(project):
    """[(rewards, complete)] per rubric object: Rubric(funcs=...) plus the add_reward_func() calls on it."""
    groups = {}
    for mod, call, rewards, complete in rubrics(project):
        scope = mod.enclosing(call, pf.FUNCS)
        if tail(call.func) == "add_reward_func":
            name = dotted(call.func.value) or id(call)
        else:
            parent = mod.parents.get(call)
            name = dotted(parent.targets[0]) if isinstance(parent, ast.Assign) else \
                "self" if tail(call.func) == "__init__" else id(call)
        key = (mod.rel, id(scope), name)
        if key in groups and tail(call.func) != "add_reward_func":
            key += (id(call),)   # the same name bound twice, in two branches: two rubrics
        rs, ok = groups.get(key, ([], True))
        groups[key] = (rs + rewards, ok and complete)
    return list(groups.values())


def task_blind(project):
    """GA529: most of the reward never looks at the task."""
    single = any(tail(c.func) == "SingleTurnEnv" for _, c in project.calls())
    multi = any(tail(c.func).endswith("Env") and tail(c.func) != "SingleTurnEnv" and tail(c.func) != "Env"
                for _, c in project.calls())
    if not single or multi:
        return []   # in a multi-turn episode the completion also holds the environment's replies
    if any(tail(c.func) == "RubricGroup" or tail(c.func).endswith("JudgeRubric") for _, c in project.calls()):
        return []
    # An environment may choose between rubrics by an argument. The finding is made only when it holds for every
    # one of them, and reports the mildest.
    share, blind, where = None, [], None
    for rewards, complete in _wired(project):
        rewards = [r for r in rewards if r.weight and r.weight > 0]
        total = sum(r.weight for r in rewards)
        if not complete:
            return []
        if not total:
            continue
        some = [r for r in rewards if r.fn is None or output_only(project, r.mod, r.fn)]
        part = sum(r.weight for r in some) / total
        if share is None or part < share:
            share, blind, where = part, some, some[0].where if some else None
    if share is None or share < 0.5:
        return []
    return [Finding(
        "GA529", "MEDIUM", "exploit", "Most of the reward does not depend on the task",
        "{:.0%} of the weight of the rubric at {}:{} goes to reward functions that only look at the completion: they "
        "never read the prompt, the answer or the episode state. One response that satisfies them earns that share "
        "on every example, whatever was asked: {}.".format(
            share, where[0].rel, where[1].lineno,
            ", ".join("{} ({:g})".format(r.name, r.weight) for r in blind[:6])),
        "Gate format and style rewards on a check that uses the example, or keep their total weight small.",
        _uniq([r.mod.at(r.where[1] if r.fn is None else r.fn) for r in blind], 4))]


def unseeded(flow):
    """GA530: the score depends on a random draw nobody seeded."""
    ev = [e.at() for e in flow.of("random") if not _seeds(e.mod)]
    if not ev:
        return []
    return [Finding(
        "GA530", "MEDIUM", "artifact", "Grading uses unseeded randomness",
        "The reward function draws from the global random generator without a seed, so the same completion can get "
        "different scores on two runs.",
        "Derive a seed from the example, use random.Random(seed), or grade all cases.", _uniq(ev))]


def _seeds(mod):
    return any(isinstance(n, ast.Call) and dotted(n.func) in ("random.seed", "np.random.seed", "numpy.random.seed")
               for n in ast.walk(mod.tree))


def same_split(project):
    """GA531: train and eval are the same rows."""
    for mod, call in project.calls():
        a, b = keyword(call, "dataset"), keyword(call, "eval_dataset")
        if a is None or b is None or not tail(call.func).endswith(("Env", "__init__")):
            continue
        same = isinstance(a, ast.Name) and isinstance(b, ast.Name) and a.id == b.id
        if not same and isinstance(a, ast.Name) and isinstance(b, ast.Name):
            va, vb = project.assigned(mod, a.id, call), project.assigned(mod, b.id, call)
            same = isinstance(va, ast.Call) and isinstance(vb, ast.Call) and ast.dump(va) == ast.dump(vb)
        if same and not (isinstance(a, ast.Name) and a.id in _params_of(mod, call)):
            return [Finding(
                "GA531", "LOW", "artifact", "Training and evaluation use the same rows",
                "The environment passes one dataset as both `dataset` and `eval_dataset`, so the evaluation score "
                "measures rows the policy was trained on.",
                "Hold out a split for evaluation.", [mod.at(a)])]
    return []


def _params_of(mod, node):
    fn = mod.enclosing(node, pf.FUNCS)
    return pf.params(fn) if fn is not None else []


def length_pays(rewards):
    """GA532: longer output scores higher."""
    ev = []
    for r in rewards:
        if r.weight == 0 or not isinstance(r.fn, pf.FUNCS):
            continue
        for n in ast.walk(r.fn):
            if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], (ast.Gt, ast.GtE)) \
                    and _measures_text(project_text(r), n.left, r) and (number(n.comparators[0]) or 0) >= 10 \
                    and pf.awards(r.mod, n):
                ev.append(r.mod.at(n))
    if not ev:
        return []
    return [Finding(
        "GA532", "LOW", "exploit", "Longer output scores higher",
        "Part of the reward is paid once the response passes a length threshold, which padding satisfies.",
        "Drop the length term, or use it only to reject degenerate output.", _uniq(ev))]


def project_text(r):
    return {p for p in pf.params(r.fn) if p in ("completion", "response")}


def _measures_text(texts, node, r):
    """len(x) or len(x.split()) where x is the completion or a string taken straight from it."""
    if isinstance(node, ast.Name):
        hits = [a.value for a in ast.walk(r.fn) if isinstance(a, ast.Assign) and isinstance(a.targets[0], ast.Name)
                and a.targets[0].id == node.id]
        return len(hits) == 1 and not isinstance(hits[0], ast.Name) and _measures_text(texts, hits[0], r)
    if not (isinstance(node, ast.Call) and dotted(node.func) == "len" and node.args):
        return False
    inner = node.args[0]
    if isinstance(inner, ast.Call) and tail(inner.func) == "split":
        inner = inner.func.value
    while isinstance(inner, ast.Call) and tail(inner.func) in ("strip", "lower") and isinstance(
            inner.func, ast.Attribute):
        inner = inner.func.value
    if isinstance(inner, ast.Subscript) or isinstance(inner, ast.Name) and inner.id in texts:
        return True
    if isinstance(inner, ast.Name):
        src = [ast.dump(a.value) for a in ast.walk(r.fn) if isinstance(a, ast.Assign)
               and isinstance(a.targets[0], ast.Name) and a.targets[0].id == inner.id]
        return any("id='{}'".format(t) in s for t in texts for s in src)
    return False


PLACEHOLDER = re.compile(r"\{(response|completion|output|submission|model_output|model_response|prediction|"
                         r"student_answer|assistant_response)\}")


def open_judge_prompt(project):
    """GA533: a judge prompt that pastes the response with nothing around it."""
    ev = []
    judges = {}
    for mod, cls in judge_classes(project):   # class MyJudge(vf.Judge): prompt = "..."
        judges.setdefault(mod, []).extend(
            (cls.name + "." + s.targets[0].id, s.value) for s in cls.body
            if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name) and not isinstance(s.value, ast.Name))
    for mod in project.modules:
        for name, value in list(mod.constants.items()) + judges.get(mod, []):
            text = project.string(mod, value)
            if not text or not re.search(r"judge|grade|grader|evaluat|rate the|score", text, re.I):
                continue
            for m in PLACEHOLDER.finditer(text):
                before, after = text[:m.start()].rstrip(" \n"), text[m.end():].lstrip(" \n")
                fenced = before.endswith(("```", ">", "]", "---", "===", '"""', '"', "'", "***", "###")) and \
                    after[:1] in ("`", "<", "[", "-", "=", '"', "'", "*", "#")
                if not fenced:
                    line = value.lineno + text[:m.start()].count("\n")
                    ev.append("{}:{}: {} = \"... {} ...\"".format(mod.rel, min(line, len(mod.lines)), name, m.group(0)))
    if not ev:
        return []
    return [Finding(
        "GA533", "LOW", "exploit", "Judge prompt does not mark where the response starts and ends",
        "The model's response is pasted into the judge prompt with no delimiters, so text in the response that "
        "looks like the rest of the prompt (\"Grade: A\") can pass for instructions.",
        "Put the response between tags the model cannot guess and tell the judge to treat it as data.", _uniq(ev))]


def _uniq(items, limit=3):
    return list(dict.fromkeys(items))[:limit]


# --------------------------------------------------------------------------------------- entry points

def flows(project, rewards):
    """One flow over the reward functions and one over the code that handles the model's turns and tools."""
    env = pf.Flow(project)
    for mod, call in project.calls():
        tools = keyword(call, "tools")
        for e in _list(project, mod, tools, call) or [] if tools is not None else []:
            got = project.resolve(mod, e, call) if isinstance(e, (ast.Name, ast.Attribute)) else None
            if got:
                env.run(got[0], got[1], {p: frozenset({RAW}) for p in pf.params(got[1]) if p != "self"})
    for mod in project.modules:
        for fn in mod.functions.get("env_response", []) + mod.functions.get("post_rollout", []):
            env.run(mod, fn, {"messages": frozenset({RAW}), "state": frozenset({pf.STATE})})
        for fn in mod.functions.get("add_trajectory_step", []):
            env.run(mod, fn, {"trajectory_step": frozenset({pf.STATE}), "state": frozenset({pf.STATE})})
    for mod, fn in [(m, f) for m, f, _ in marked(project, "metric")] + recorders(project):
        env.run(mod, fn, _entry(fn, True))
    graded = pf.Flow(project, keys=env.keys)
    for r in rewards:
        graded.run(r.mod, r.fn, _entry(r.fn, r.marked))
    for mod, cls in judge_classes(project):
        for fn in cls.body:
            if isinstance(fn, pf.FUNCS) and fn.name == "parse":
                graded.run(mod, fn, {p: frozenset({JUDGE}) for p in pf.params(fn) if p != "self"})
    return graded, env


def audit_project(project):
    """(findings, coverage) for one verifiers environment."""
    rewards = reward_functions(project)
    graded, env = flows(project, rewards)
    found = code_execution(project, graded, env) + evaluating_parser(project, graded, env) + forged_verdict(project, rewards, graded, env)
    found += exception_pays(rewards) + containment(graded) + judge_parsing(graded)
    found += own_score(rewards, graded) + task_blind(project) + unseeded(graded)
    found += same_split(project) + length_pays(rewards) + open_judge_prompt(project)
    coverage = {"files": len(project.modules), "unparsed": list(project.unparsed),
                "reward_functions": len(rewards) + len(recorders(project))}
    for key, names in (("not_followed", started_scripts(project)), ("library_code", library_code(project))):
        if names:
            coverage[key] = names
    return found, coverage
