"""Follow the model's text through an environment's Python, without importing any of it.

The verifiers and OpenEnv rules (verifiers_rules.py, openenv_rules.py) ask questions a text search gets
wrong: does the string being exec'd come from the model or from the dataset? is the left side of this `in`
the gold answer? is that regex reading the judge's reply or the model's? This module answers them with a
small label propagation over the syntax tree:

  RAW      the model's text as it arrived, at most trimmed, re-cased or joined
  MODEL    something computed from the model's text (a regex group, a parsed field, a run's stdout)
  GOLD     the reference answer
  JUDGE    the reply of a grading model
  CLIENT   tests or scores that arrived inside the action (OpenEnv and Gym only)
  WRITTEN  a fragment of the model's text, word for word (a regex group, a field of its JSON)
  NUMBER   such a fragment converted to a number and not compared with anything yet
  RUN      the output or exit status of a process that ran the model's code
  PARSED   an expression or number object made from the model's text, no longer text

Labels flow through assignments, f-strings, containers and calls, and into functions defined in the same
environment (bounded depth). Everything unknown carries no label, so an unresolved call makes a rule stay
silent rather than guess. Files are parsed with `ast` only; a file that does not parse is listed in
`Project.unparsed` and skipped.
"""

import ast
import os
import re

RAW, MODEL, GOLD, JUDGE, CLIENT = "raw", "model", "gold", "judge", "client"
WRITTEN, NUMBER, RUN, PARSED = "written", "number", "run", "parsed"
# Containers: what a subscript or attribute of them means. TRACE is a rollout in the newer verifiers API.
INFO, STATE, ACTION, TRACE = "info", "state", "action", "trace"
NONE = frozenset()

SKIP_DIRS = {"__pycache__", "node_modules", "site-packages", "build", "dist", "outputs"}
TEST_DIRS = {"tests", "test"}
MAX_FILES = 400
MAX_BYTES = 1_000_000
MAX_DEPTH = 6

GOLD_KEY = re.compile(
    r"^_*(answers?|gold(en)?(_?(answer|label|patch|solution|text))?|ground_?truths?|"
    r"(correct|expected|reference|target|true)_(answers?|solution|output|result|label|value)|"
    r"answer_key|solution)$", re.I)
TRACE_TEXT = {"last_reply", "assistant_messages", "root_reply", "messages", "last_message", "transcript", "branches"}
CLIENT_KEY = re.compile(r"^(tests?|test_(code|cases?|script|suite)|unit_tests?|checks?|verifier(_code)?)$", re.I)
# String methods and builtins that leave the model free to write whatever it likes in the result.
TRANSPARENT = {"strip", "lstrip", "rstrip", "lower", "upper", "casefold", "title", "join", "format", "encode",
               "decode", "replace", "removeprefix", "removesuffix", "splitlines", "split", "expandtabs",
               "get", "copy", "group", "groups", "str", "repr", "list", "tuple", "reversed", "dedent", "cast", "normalize"}
JUDGE_CALLS = {"judge", "acompletion", "generate_content", "call_judge", "ask_judge"}
JUDGE_ATTRS = re.compile(r"(chat\.completions|responses|messages|completions)\.(create|parse)$")
# Ways to run a command in a sandbox: prime and modal sandboxes, e2b, verifiers' own self.bash().
EXEC_CALLS = {"execute_command", "exec", "aio", "bash", "run_code", "run_command", "exec_run", "execute", "run",
              "run_python", "execute_code", "run_script", "commands"}
UPLOADS = EXEC_CALLS | {"write", "write_text", "upload", "upload_file", "put", "write_file", "create"}
INTERPRETER = re.compile(r"\b(python[\d.]*|node|julia|ruby|perl|Rscript|deno|bun)\b")
# What turns text into an expression or number object. Reading the object again does not evaluate text.
PARSERS = {"sympify", "parse_expr", "parse_latex", "latex2sympy", "simplify", "nsimplify", "Fraction", "Decimal",
           "literal_eval"}
SUBPROCESS = {"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput"}


def dotted(node):
    """`a.b.c` for a Name/Attribute chain, "" for anything else."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def tail(node):
    """The last name of a call target: `create` for client.chat.completions.create."""
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def const(node):
    return node.value if isinstance(node, ast.Constant) else None


def number(node):
    """The value of a numeric literal (signs included), else None. True and False are not numbers here."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = number(node.operand)
        return None if v is None else -v if isinstance(node.op, ast.USub) else v
    v = const(node)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def keyword(call, *names):
    for k in call.keywords:
        if k.arg in names:
            return k.value
    return None


def params(fn):
    a = fn.args
    return [p.arg for p in getattr(a, "posonlyargs", []) + a.args + a.kwonlyargs]


FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)


class Module:
    def __init__(self, path, rel, src, tree):
        self.path, self.rel, self.src, self.tree = path, rel, src, tree
        self.lines = src.splitlines()
        self.parents, self.functions, self.classes = {}, {}, {}
        self.constants, self.imports = {}, {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                self.parents[child] = node
            if isinstance(node, FUNCS):
                self.functions.setdefault(node.name, []).append(node)
            elif isinstance(node, ast.ClassDef):
                self.classes[node.name] = node
            elif isinstance(node, ast.Import):
                for a in node.names:
                    self.imports[a.asname or a.name.split(".")[0]] = (a.name, None)
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    self.imports[a.asname or a.name] = (node.module or "", a.name)
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                self.constants[node.targets[0].id] = node.value

    def enclosing(self, node, kinds):
        node = self.parents.get(node)
        while node is not None and not isinstance(node, kinds):
            node = self.parents.get(node)
        return node

    def text(self, node, limit=110):
        line = self.lines[node.lineno - 1] if 0 < node.lineno <= len(self.lines) else ""
        return re.sub(r"\s+", " ", line).strip()[:limit]

    def at(self, node):
        """Evidence in the form every other rule uses: `path:line: source`."""
        return "{}:{}: {}".format(self.rel, node.lineno, self.text(node))


class Project:
    """Every parseable .py file of one environment."""

    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.modules, self.unparsed, self.truncated = [], [], False
        base = self.root if os.path.isdir(self.root) else os.path.dirname(self.root)
        for path in python_files(self.root):
            if len(self.modules) >= MAX_FILES:
                self.truncated = True
                break
            rel = os.path.relpath(path, base).replace(os.sep, "/")
            try:
                if os.path.getsize(path) > MAX_BYTES:
                    self.unparsed.append(rel)
                    continue
                with open(path, encoding="utf-8", errors="replace") as fh:
                    src = fh.read()
                self.modules.append(Module(path, rel, src, ast.parse(src)))
            except (OSError, SyntaxError, ValueError, RecursionError):
                self.unparsed.append(rel)
        self._by_name = {}
        for m in self.modules:
            for name, fns in m.functions.items():
                self._by_name.setdefault(name, []).extend((m, f) for f in fns)

    def calls(self):
        for m in self.modules:
            for node in ast.walk(m.tree):
                if isinstance(node, ast.Call):
                    yield m, node

    def module_named(self, name):
        """The project module an import names, by its last component (packages are not resolved further)."""
        last = name.rsplit(".", 1)[-1]
        if not last:
            return None
        for m in self.modules:
            stem = m.rel[:-3]
            if stem == last or stem.endswith("/" + last) or stem == last + "/__init__" \
                    or stem.endswith("/" + last + "/__init__"):
                return m
        return None

    def resolve(self, mod, func, near=None):
        """(module, function node) for a call target defined in this project, else None."""
        if isinstance(func, ast.Name):
            return self.function(mod, func.id, near)
        if not isinstance(func, ast.Attribute):
            return None
        owner = func.value
        if isinstance(owner, ast.Name) and owner.id in ("self", "cls"):
            cls = mod.enclosing(near, ast.ClassDef) if near is not None else None
            return self.method(mod, cls, func.attr)
        if isinstance(owner, ast.Name) and owner.id in mod.imports:
            target = self.module_named(mod.imports[owner.id][1] or mod.imports[owner.id][0])
            return self.function(target, func.attr) if target else None
        # parser.parse_answer(...): the receiver's type is unknown, so accept the name only when it is unique.
        found = self._by_name.get(func.attr, [])
        if len(found) == 1 and found[0][0].enclosing(found[0][1], ast.ClassDef) is not None:
            return found[0]
        return None

    def methods_named(self, name):
        return [(m, f) for m, f in self._by_name.get(name, []) if isinstance(m.parents.get(f), ast.ClassDef)]

    def function(self, mod, name, near=None):
        if mod is None:
            return None
        fns = [f for f in mod.functions.get(name, []) if not isinstance(mod.parents.get(f), ast.ClassDef)]
        if len(fns) > 1 and near is not None:
            scope = mod.enclosing(near, FUNCS)
            while scope is not None:
                inner = [f for f in fns if mod.enclosing(f, FUNCS) is scope]
                if inner:
                    return mod, inner[-1]
                scope = mod.enclosing(scope, FUNCS)
        if fns:
            return mod, fns[0]
        if name in mod.imports:
            origin, original = mod.imports[name]
            target = self.module_named(origin)
            if target is not None and target is not mod:
                return self.function(target, original or name)
        return None

    def method(self, mod, cls, name, seen=()):
        if cls is None or cls in seen:
            return None
        for node in cls.body:
            if isinstance(node, FUNCS) and node.name == name:
                return mod, node
        for b in cls.bases:
            found = self.klass(mod, b)
            if found:
                hit = self.method(found[0], found[1], name, seen + (cls,))
                if hit:
                    return hit
        return None

    def klass(self, mod, base):
        name = tail(base)
        if name in mod.classes:
            return mod, mod.classes[name]
        if name in mod.imports:
            target = self.module_named(mod.imports[name][0])
            if target is not None and (mod.imports[name][1] or name) in target.classes:
                return target, target.classes[mod.imports[name][1] or name]
        return None

    def bases(self, mod, cls, seen=()):
        """Every base-class name of `cls`, following bases defined in the project."""
        out = []
        for b in cls.bases:
            b = b.value if isinstance(b, ast.Subscript) else b   # Environment[Action, Obs, State]
            out.append(dotted(b) or tail(b))
            found = self.klass(mod, b)
            if found and found[1] not in seen:
                out += self.bases(found[0], found[1], seen + (cls,))
        return out

    def string(self, mod, node, near=None):
        """The text of a string literal, or of the module or local constant a name refers to."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in ("strip", "dedent", "lstrip", "rstrip"):
            return self.string(mod, node.func.value, near) or (
                self.string(mod, node.args[0], near) if node.args else None)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            a, b = self.string(mod, node.left, near), self.string(mod, node.right, near)
            return a + b if a is not None and b is not None else None
        if isinstance(node, ast.Name):
            value = self.assigned(mod, node.id, near)
            if value is not None and not isinstance(value, ast.Name):
                return self.string(mod, value, near)
            if node.id in mod.imports:
                target = self.module_named(mod.imports[node.id][0])
                if target is not None and target is not mod:
                    return self.string(target, ast.Name(id=mod.imports[node.id][1] or node.id, ctx=ast.Load()))
        return None

    def assigned(self, mod, name, near=None):
        """The one value `name` is bound to: in an enclosing function if it is assigned there exactly once,
        else at module level."""
        scope = mod.enclosing(near, FUNCS) if near is not None else None
        while scope is not None:
            hits = [n.value for n in ast.walk(scope) if isinstance(n, ast.Assign) and len(n.targets) == 1
                    and isinstance(n.targets[0], ast.Name) and n.targets[0].id == name]
            if hits:
                return hits[0] if len(hits) == 1 else None
            if name in params(scope):
                return None
            scope = mod.enclosing(scope, FUNCS)
        return mod.constants.get(name)


def source_dir(parent, name):
    """Worth reading for the environment's own code: not hidden, not a build product or virtualenv, not a link
    out of the tree, not tests."""
    path = os.path.join(parent, name)
    return not (name.startswith(".") or name in SKIP_DIRS or name in TEST_DIRS or name.endswith(".egg-info")
                or os.path.islink(path) or os.path.isfile(os.path.join(path, "pyvenv.cfg")))


def python_files(root):
    if os.path.isfile(root):
        return [root]
    out = []
    for cur, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if source_dir(cur, d))
        for f in sorted(files):
            path = os.path.join(cur, f)
            if f.endswith(".py") and not f.startswith("test_") and f != "conftest.py" and not os.path.islink(path):
                out.append(path)
    return out


class Event:
    """Something the flow met on the way: an exec, a subprocess, an `in`, a regex over a judge reply ..."""

    __slots__ = ("kind", "mod", "node", "fn", "labels", "extra")

    def __init__(self, kind, mod, node, fn, labels, extra=None):
        self.kind, self.mod, self.node, self.fn, self.labels, self.extra = kind, mod, node, fn, labels, extra

    def at(self):
        return self.mod.at(self.node)


class Flow:
    """Run one entry function with labelled parameters; `events` collects what the rules look at."""

    def __init__(self, project, keys=None):
        self.project = project
        self.events = []
        # What the environment stored in the episode state: state["code"] = <model text> in env_response()
        # is the model's text again when a reward function reads state["code"].
        self.keys = {} if keys is None else keys
        self._memo, self._seen, self._stack = {}, set(), []

    def run(self, mod, fn, labels):
        """Labels of the function's return value. `labels` maps parameter names to label sets."""
        key = (mod.rel, fn.lineno, fn.name if isinstance(fn, FUNCS) else "lambda",
               tuple(sorted((k, tuple(sorted(v))) for k, v in labels.items() if v)))
        if key in self._memo:
            return self._memo[key]
        if len(self._stack) >= MAX_DEPTH or fn in self._stack:
            return frozenset(MODEL for v in labels.values() for x in v if x in (RAW, MODEL))
        self._stack.append(fn)
        self._memo[key] = NONE
        frame = _Frame(self, mod, fn, dict(labels))
        out = frame.execute()
        self._stack.pop()
        self._memo[key] = out
        return out

    def emit(self, kind, mod, node, fn, labels, extra=None):
        key = (kind, mod.rel, node.lineno, node.col_offset, tuple(sorted(labels)))
        if key not in self._seen:
            self._seen.add(key)
            self.events.append(Event(kind, mod, node, fn, labels, extra))

    def of(self, *kinds):
        return [e for e in self.events if e.kind in kinds]


def _merge(a, b):
    return {k: a.get(k, NONE) | b.get(k, NONE) for k in set(a) | set(b)}


def _derived(labels):
    """What is left of a set of labels after a transformation nobody modelled."""
    # RUN, MODEL, GOLD, JUDGE and CLIENT stay.
    out = set(labels) - {RAW, INFO, STATE, ACTION, TRACE, WRITTEN, NUMBER}
    if labels & {RAW, ACTION, WRITTEN, NUMBER}:
        out.add(MODEL)
    return frozenset(out)


def _written(labels):
    return frozenset({WRITTEN}) if labels & {RAW, WRITTEN} else NONE


class _Frame:
    def __init__(self, flow, mod, fn, env):
        self.flow, self.project, self.mod, self.fn, self.env = flow, flow.project, mod, fn, env
        self.returned = set()

    def execute(self):
        if isinstance(self.fn, ast.Lambda):
            self.returned |= self.ev(self.fn.body)
        else:
            self.block(self.fn.body)
        return frozenset(self.returned)

    # ---------------------------------------------------------------------------------- statements

    def block(self, body):
        for s in body:
            self.stmt(s)

    def branch(self, *bodies):
        start, outs = dict(self.env), []
        for body in bodies:
            self.env = dict(start)
            self.block(body)
            outs.append(self.env)
        merged = outs[0]
        for o in outs[1:]:
            merged = _merge(merged, o)
        self.env = merged

    def stmt(self, s):
        if isinstance(s, ast.Assign):
            labels = self.ev(s.value)
            for t in s.targets:
                self.bind(t, labels, s.value)
        elif isinstance(s, ast.AnnAssign) and s.value is not None:
            self.bind(s.target, self.ev(s.value), s.value)
        elif isinstance(s, ast.AugAssign):
            labels = self.ev(s.value)
            if isinstance(s.target, ast.Name):
                self.env[s.target.id] = self.env.get(s.target.id, NONE) | labels
        elif isinstance(s, ast.Return):
            if s.value is not None:
                labels = self.ev(s.value)
                self.returned |= labels
                self.flow.emit("return", self.mod, s, self.fn, labels)
        elif isinstance(s, ast.Expr):
            self.ev(s.value)
        elif isinstance(s, ast.If):
            self.ev(s.test)
            self.branch(s.body, s.orelse)
        elif isinstance(s, (ast.For, ast.AsyncFor)):
            it = self.ev(s.iter)
            for _ in range(2):   # twice, so a value set late in the body reaches its start
                self.bind(s.target, it, None)
                self.branch(s.body, [])
            self.block(s.orelse)
        elif isinstance(s, ast.While):
            self.ev(s.test)
            for _ in range(2):
                self.branch(s.body, [])
            self.block(s.orelse)
        elif isinstance(s, (ast.With, ast.AsyncWith)):
            opened = []
            for item in s.items:
                labels = self.ev(item.context_expr)
                if item.optional_vars is not None:
                    self.bind(item.optional_vars, labels, item.context_expr)
                    opened.append(item)
            self.block(s.body)
            for item in opened:   # with open(path, "w") as f: f.write(code)  ->  path now holds the code
                if isinstance(item.optional_vars, ast.Name) and isinstance(item.context_expr, ast.Call):
                    written = self.env.get(item.optional_vars.id, NONE) & {RAW, MODEL}
                    call = item.context_expr
                    target = call.args[0] if call.args and tail(call.func) == "open" and \
                        isinstance(call.func, ast.Name) else \
                        call.func.value if isinstance(call.func, ast.Attribute) else None
                    if written and target is not None:
                        self.taint(target, frozenset({MODEL}))
        elif isinstance(s, ast.Try) or type(s).__name__ == "TryStar":
            self.block(s.body)
            after = dict(self.env)
            outs = []
            for h in s.handlers:
                self.env = dict(after)
                self.block(h.body)
                outs.append(self.env)
            self.env = after
            self.block(s.orelse)
            for o in outs:
                self.env = _merge(self.env, o)
            self.block(s.finalbody)
        elif type(s).__name__ == "Match":
            self.ev(s.subject)
            for c in s.cases:
                self.branch(c.body, [])
        elif isinstance(s, (ast.Assert, ast.Raise, ast.Delete)):
            for child in ast.iter_child_nodes(s):
                if isinstance(child, ast.expr):
                    self.ev(child)

    def bind(self, target, labels, value):
        if isinstance(target, ast.Name):
            self.env[target.id] = labels
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts):
                for t, v in zip(target.elts, value.elts):
                    self.bind(t, self.ev(v), v)
            else:
                for t in target.elts:
                    self.bind(t, labels, None)
        elif isinstance(target, ast.Starred):
            self.bind(target.value, labels, None)
        elif isinstance(target, ast.Attribute):
            name = dotted(target)
            if name:
                self.env[name] = labels
        elif isinstance(target, ast.Subscript):
            self.ev(target.slice)
            self.taint(target, labels)

    def taint(self, node, labels):
        """Add labels to whatever variable an expression is rooted at."""
        key = node.slice if isinstance(node, ast.Subscript) else node.args[0] if isinstance(node, ast.Call) \
            and tail(node.func) in ("setdefault", "get") and node.args else None
        if key is not None:
            owner = node.value if isinstance(node, ast.Subscript) else getattr(node.func, "value", None)
            if STATE in self.ev(owner):
                if isinstance(const(key), str):
                    kept = labels & {RAW, MODEL, WRITTEN, GOLD, RUN}
                    self.flow.keys[const(key)] = self.flow.keys.get(const(key), NONE) | kept
                return
            return self.taint(owner, labels)
        if isinstance(node, ast.Call) and node.args and tail(node.func) in ("str", "Path", "join", "fspath"):
            node = node.args[0]
        name = dotted(node)
        if name and labels:
            self.env[name] = self.env.get(name, NONE) | labels

    # --------------------------------------------------------------------------------- expressions

    def ev(self, n):
        if n is None or isinstance(n, ast.Constant):
            return NONE
        if isinstance(n, ast.Name):
            return self.env.get(n.id, NONE)
        if isinstance(n, ast.Await):
            return self.ev(n.value)
        if isinstance(n, ast.Attribute):
            return self.attribute(n)
        if isinstance(n, ast.Subscript):
            return self.subscript(n)
        if isinstance(n, ast.Call):
            return self.call(n)
        if isinstance(n, ast.Compare):
            return self.compare(n)
        if isinstance(n, ast.BoolOp):
            out = NONE
            for v in n.values:
                out = out | self.ev(v)
            return out
        if isinstance(n, ast.BinOp):
            left, right = self.ev(n.left), self.ev(n.right)
            out = left | right
            if isinstance(n.op, (ast.Mod, ast.Add)) or not out & {RAW, NUMBER}:
                return out if number(n.left) is not None or number(n.right) is not None else out - {NUMBER}
            return _derived(out) | (out & {NUMBER} if number(n.left) is not None or number(n.right) is not None
                                    else NONE)
        if isinstance(n, ast.UnaryOp):
            return NONE if isinstance(n.op, ast.Not) and self.ev(n.operand) is not None else self.ev(n.operand)
        if isinstance(n, ast.IfExp):
            self.ev(n.test)
            return self.ev(n.body) | self.ev(n.orelse)
        if isinstance(n, ast.JoinedStr):
            out = NONE
            for v in n.values:
                if isinstance(v, ast.FormattedValue):
                    out = out | self.ev(v.value)
            return out
        if isinstance(n, ast.NamedExpr):
            labels = self.ev(n.value)
            self.bind(n.target, labels, n.value)
            return labels
        if isinstance(n, (ast.Tuple, ast.List, ast.Set)):
            out = NONE
            for e in n.elts:
                out = out | self.ev(e)
            return out
        if isinstance(n, ast.Dict):
            out = NONE
            for k, v in zip(n.keys, n.values):
                if k is not None:
                    self.ev(k)
                out = out | self.ev(v)
            return out - {NUMBER}
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            saved = dict(self.env)
            for g in n.generators:
                self.bind(g.target, self.ev(g.iter), None)
                for cond in g.ifs:
                    self.ev(cond)
            out = self.ev(n.elt) if not isinstance(n, ast.DictComp) else self.ev(n.key) | self.ev(n.value)
            self.env = saved
            return out
        if isinstance(n, ast.Starred):
            return self.ev(n.value)
        if isinstance(n, ast.Slice):
            for x in (n.lower, n.upper, n.step):
                self.ev(x)
            return NONE
        return NONE

    def attribute(self, n):
        name = dotted(n)
        if name and name in self.env:
            return self.env[name]
        owner = self.ev(n.value)
        if ACTION in owner:
            return _action_field(n.attr)
        if TRACE in owner:
            return _trace_field(n.attr)
        if owner & {STATE, INFO} and GOLD_KEY.match(n.attr):
            return frozenset({GOLD})
        if owner & {STATE, INFO} and n.attr in ("data", "info", "input"):
            return frozenset({INFO})   # task.data.info["answer"]
        if isinstance(n.value, ast.Name) and n.value.id == "self" and GOLD_KEY.match(n.attr) \
                and n.attr not in ("solution", "answer"):
            return frozenset({GOLD})
        return owner - {STATE, INFO}

    def subscript(self, n):
        owner = self.ev(n.value)
        self.ev(n.slice)
        return self.item(owner, const(n.slice))

    def item(self, owner, key):
        """Labels of container[key] / container.get(key)."""
        if isinstance(key, str):
            if STATE in owner:
                if key in ("completion", "response", "responses"):
                    return frozenset({RAW})
                if key in ("info", "input"):
                    return frozenset({INFO})
                if key in self.flow.keys and not GOLD_KEY.match(key):
                    return self.flow.keys[key] | (owner - {STATE})
            if owner & {INFO, STATE, GOLD} and GOLD_KEY.match(key):
                return frozenset({GOLD})
            return owner - {INFO, STATE}
        return owner

    def compare(self, n):
        left = self.ev(n.left)
        rights = [self.ev(c) for c in n.comparators]
        if len(n.ops) == 1 and isinstance(n.ops[0], (ast.In, ast.NotIn)):
            self.flow.emit("in", self.mod, n, self.fn, left | rights[0], (left, rights[0]))
        elif len(n.ops) == 1 and isinstance(n.ops[0], (ast.Eq, ast.NotEq)) and number(n.comparators[0]) == 0 \
                and RUN in left:
            self.flow.emit("status", self.mod, n, self.fn, left)
        return NONE

    # --------------------------------------------------------------------------------------- calls

    def call(self, n):
        name, full = tail(n.func), dotted(n.func)
        args = [self.ev(a) for a in n.args]
        kwargs = {k.arg: self.ev(k.value) for k in n.keywords}
        owner = self.ev(n.func.value) if isinstance(n.func, ast.Attribute) else NONE
        everything = owner.union(*args, *kwargs.values()) if args or kwargs else owner

        # asyncio.to_thread(f, x), loop.run_in_executor(None, f, x), Process(target=f, args=(x,))
        via = self.indirect(n, name, args)
        if via is not None:
            return via

        if isinstance(n.func, ast.Name) and name in ("exec", "eval", "compile") and not self.shadowed(name):
            if args and args[0]:
                self.flow.emit("exec" if name != "compile" else "compile", self.mod, n, self.fn, args[0], name)
            return _derived(everything) | (args[0] & {RAW, MODEL} if name == "compile" and args else NONE)
        if self.is_subprocess(n, name, full):
            self.flow.emit("subprocess", self.mod, n, self.fn, everything, full)
            return _derived(everything) | self.ran(n, everything)
        if full.split(".")[0] in ("random", "np", "numpy") and self.unseeded(full):
            self.flow.emit("random", self.mod, n, self.fn, everything, full)

        if name in ("write", "write_text", "write_bytes", "writestr", "append", "extend", "add", "insert", "put",
                    "update") and isinstance(n.func, ast.Attribute):
            added = NONE.union(*args, *kwargs.values()) - {NUMBER}
            if added:
                self.taint(n.func.value, added)

        if isinstance(n.func, ast.Attribute) and full.split(".")[0] == "re" and name in (
                "search", "match", "fullmatch", "findall", "finditer") and len(n.args) >= 2:
            self.flow.emit("regex", self.mod, n, self.fn, args[1],
                           (name, self.project.string(self.mod, n.args[0], n)))
            return _derived(args[1]) | _written(args[1])
        if full == "ast.parse" and args and args[0] & {RAW, MODEL, WRITTEN}:
            self.flow.emit("screen", self.mod, n, self.fn, args[0])   # the code is inspected before it runs
        runs = self.evaluates(name, full)
        if runs and args and args[0] and not isinstance(n.args[0], ast.BinOp):
            self.flow.emit("evaluator", self.mod, n, self.fn, args[0], runs)
        if name in PARSERS and full != "ast.literal_eval" and args and args[0]:
            return _derived(args[0]) | {PARSED}
        if full in ("json.loads", "ast.literal_eval") and args:
            return _derived(args[0]) | _written(args[0])

        target = self.project.resolve(self.mod, n.func, n)
        judged = name in JUDGE_CALLS or bool(JUDGE_ATTRS.search(full)) or \
            (JUDGE_ATTRS.search("." + _chain(n.func)) is not None)
        if judged and (target is None or name in JUDGE_CALLS):
            self.flow.emit("judge", self.mod, n, self.fn, everything, None)
            return frozenset({JUDGE})
        if target is not None:
            return self.enter(n, target, args, kwargs, everything)
        if isinstance(n.func, ast.Attribute) and name not in TRANSPARENT and name not in UPLOADS \
                and full.split(".")[0] not in self.mod.imports:
            # backend.compile(x) with a handful of classes that define compile(): any of them may be the one.
            several = self.project.methods_named(name)
            if 2 <= len(several) <= 6:
                return NONE.union(*[self.enter(n, t, args, kwargs, everything) for t in several])
        if isinstance(n.func, ast.Attribute) and name in UPLOADS and full.split(".")[0] not in self.mod.imports:
            ran = self.ran(n, everything)
            if everything & {RAW, MODEL, WRITTEN} and full.split(".")[0] != "self":
                self.taint(_root(n.func), frozenset({MODEL}))   # the sandbox now holds the model's code
            if ran:
                return _derived(everything) | ran

        if name in ("float", "int") and isinstance(n.func, ast.Name) and args and args[0] & {RAW, WRITTEN}:
            return frozenset({MODEL, NUMBER}) | (args[0] & {JUDGE, CLIENT, GOLD})
        if name in ("min", "max", "round", "abs") and isinstance(n.func, ast.Name):
            others = [a for a, node in zip(args, n.args) if not a and number(node) is None]
            return everything if not others else everything - {NUMBER}
        if name == "get" and isinstance(n.func, ast.Attribute) and n.args:
            return self.item(owner, const(n.args[0])) | (args[1] if len(args) > 1 else NONE)
        if name == "getattr" and isinstance(n.func, ast.Name) and len(n.args) >= 2:
            field = const(n.args[1])
            if ACTION in args[0]:
                return _action_field(field if isinstance(field, str) else "")
            return self.item(args[0], field)
        if name in TRANSPARENT:
            return everything - {NUMBER}
        if name in ("len", "bool", "isinstance", "any", "all", "hasattr", "type", "print"):
            return NONE
        return _derived(everything)

    def enter(self, n, target, args, kwargs, everything):
        mod, fn = target
        if _remote(fn):
            return _derived(everything)
        names = params(fn)
        if names and names[0] in ("self", "cls") and isinstance(mod.parents.get(fn), ast.ClassDef) \
                and not _static(fn):
            names = names[1:]
        labels = {}
        if dotted(n.func).startswith("self."):   # a method called on the same object sees the same attributes
            labels = {k: v for k, v in self.env.items() if k.startswith("self.") and v}
        for i, a in enumerate(args):
            if i < len(names) and not isinstance(n.args[i], ast.Starred):
                labels[names[i]] = a
        for k, v in kwargs.items():
            if k in names:
                labels[k] = v
        got = self.flow.run(mod, fn, labels)
        # A helper that runs the model's code and returns `ok` depends on the code even though no label
        # travels through `returncode == 0`.
        return got | (_derived(everything) - {GOLD, JUDGE} if not got else NONE)

    def ran(self, n, labels):
        """{RUN} when this call starts an interpreter on something the model wrote."""
        if not labels & {RAW, MODEL, WRITTEN}:
            return NONE
        words = " ".join(self.words(a) for a in list(n.args) + [k.value for k in n.keywords])
        return frozenset({RUN}) if INTERPRETER.search(words) or tail(n.func) in ("run_code", "run_python") else NONE

    def words(self, node, depth=0):
        """The literal parts of a command: list elements, f-string text, and the constants names refer to."""
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, str) else ""
        if dotted(node) == "sys.executable":
            return "python"
        if isinstance(node, ast.JoinedStr):
            # Only the head of an f-string is the command; a program pasted in later may mention anything.
            return "".join(self.words(v) for v in node.values[:2])[:80]
        if isinstance(node, (ast.List, ast.Tuple)):
            return " ".join(self.words(e, depth) for e in node.elts)
        if isinstance(node, ast.BinOp):
            return self.words(node.left, depth) + self.words(node.right, depth)
        if isinstance(node, ast.Name) and depth < 2:
            value = self.project.assigned(self.mod, node.id, node if node in self.mod.parents else self.fn)
            return self.words(value, depth + 1) if value is not None else ""
        return ""

    def indirect(self, n, name, args):
        fnode, rest, labels = None, [], []
        if name == "to_thread" and n.args:
            fnode, rest, labels = n.args[0], n.args[1:], args[1:]
        elif name == "run_in_executor" and len(n.args) >= 2:
            fnode, rest, labels = n.args[1], n.args[2:], args[2:]
        elif name in ("Process", "Thread", "Timer") and keyword(n, "target") is not None:
            fnode = keyword(n, "target")
            packed = keyword(n, "args")
            if isinstance(packed, (ast.Tuple, ast.List)):
                rest, labels = packed.elts, [self.ev(e) for e in packed.elts]
        if fnode is None:
            return None
        if isinstance(fnode, ast.Lambda):
            return self.flow.run(self.mod, fnode, {k: v for k, v in self.env.items() if v})
        fake = ast.Call(func=fnode, args=list(rest), keywords=[k for k in n.keywords if name == "to_thread"])
        ast.copy_location(fake, n)
        self.mod.parents.setdefault(fake, self.mod.parents.get(n))
        return self.call(fake)

    def evaluates(self, name, full):
        """The library function behind this call when it evaluates its text argument as Python, else None."""
        origin = self.mod.imports.get(full.split(".")[0])
        if not origin:
            return None
        package, original = origin[0].split(".")[0], origin[1] if "." not in full and origin[1] else name
        if package == "sympy" and original in ("sympify", "parse_expr"):
            return "sympy's " + original
        return "numexpr.evaluate" if package == "numexpr" and original == "evaluate" else None

    def shadowed(self, name):
        return name in self.mod.imports or name in self.mod.functions or name in self.env

    def is_subprocess(self, n, name, full):
        head = full.split(".")[0]
        origin = self.mod.imports.get(head)
        if isinstance(n.func, ast.Name):
            return bool(origin) and origin[0] == "subprocess" and (origin[1] or name) in SUBPROCESS
        if origin and origin[0] == "subprocess" and origin[1] is None:
            return name in SUBPROCESS
        if origin and origin[0] == "os" and origin[1] is None:
            return name in ("system", "popen")
        return name in ("create_subprocess_exec", "create_subprocess_shell")

    def unseeded(self, full):
        parts = full.split(".")
        origin = self.mod.imports.get(parts[0])
        if not origin or origin[1] is not None:
            return False
        draws = ("random", "choice", "choices", "sample", "shuffle", "randint", "uniform", "randrange", "gauss",
                 "rand", "randn", "normal", "permutation")
        if parts[-1] not in draws:
            return False
        if origin[0] == "random" and len(parts) == 2 or origin[0] == "numpy" and parts[1:2] == ["random"] \
                and len(parts) == 3:
            return True
        return False


def _root(func):
    """The object a chained call acts on: `sandbox` for sandbox.exec.aio, `sb` for sb.files.write."""
    node = func.value
    while isinstance(node, ast.Attribute) and not (isinstance(node.value, ast.Name) and node.value.id == "self"):
        node = node.value
    return node


def _chain(node):
    """Like dotted(), but sees through calls and subscripts: `get_client().chat.completions.create`."""
    parts = []
    while True:
        if isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        elif isinstance(node, ast.Call):
            node = node.func
        elif isinstance(node, (ast.Subscript, ast.Await)):
            node = node.value
        else:
            break
    return ".".join(reversed(parts))


def _static(fn):
    return any(tail(d) == "staticmethod" for d in fn.decorator_list)


def _remote(fn):
    """Decorated to run somewhere else (Modal, Ray), so its body is not host code."""
    for d in getattr(fn, "decorator_list", []):
        head = _chain(d.func if isinstance(d, ast.Call) else d)
        if re.search(r"\bfunction$|\bremote$|\bmodal\b", head) and head != "function":
            return True
    return False


def _trace_field(field):
    if field in TRACE_TEXT:
        return frozenset({RAW})
    return frozenset({TRACE}) if field == "traces" else frozenset({INFO}) if field == "task" else \
        frozenset({STATE}) if field in ("state", "info") else NONE


def _action_field(field):
    return frozenset({RAW, CLIENT}) if CLIENT_KEY.match(field or "") else frozenset({RAW})


# ------------------------------------------------------------------------ text checked before it runs

def _arithmetic_only(pattern, how):
    """Does this regex, used this way, leave only digits and operators? `^[\\d+*/() .-]+$` with match() does, and
    so does removing or looking for `[^0-9+*/() .-]`."""
    negated = re.match(r"^\[\^(.*)\]\+?$", pattern)
    if how in ("search", "sub", "findall") and not negated:
        return False
    if how == "match" and not pattern.endswith(("$", r"\Z")):
        return False
    rest = negated.group(1) if negated else pattern
    rest = re.sub(r"\\[dsZ.()+\-*/^%$,=<>\[\]]", "", rest)
    if re.search(r"[A-Za-z_\\]|\[\^", rest):
        return False
    return bool(negated) or "." not in re.sub(r"\[[^\]]*\]", "", rest)


def vetted(project, e):
    """The text that reaches event `e` is first reduced to arithmetic, or its syntax tree is walked, in the
    function that evaluates it or in one that calls it. How strict an allow-list is cannot be told from here, so
    the rules stay silent."""
    here = e.fn if isinstance(e.fn, FUNCS) else e.mod.enclosing(e.fn, FUNCS)
    if here is None:
        return False
    callers = [f for fns in e.mod.functions.values() for f in fns if f is not here and any(
        isinstance(n, ast.Call) and tail(n.func) == here.name for n in ast.walk(f))]
    for fn in [here] + callers:
        for n in ast.walk(fn):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "0123456789" in n.value \
                    and not re.search(r"[A-Za-z_]", n.value):
                return True
            if not isinstance(n, ast.Call):
                continue
            name, full = tail(n.func), dotted(n.func)
            if full in ("ast.walk", "ast.iter_child_nodes") or name in ("visit", "generic_visit"):
                return True
            if name in ("match", "fullmatch", "search", "sub", "findall") and n.args:
                text = project.string(e.mod, n.args[0], n)
                if text and _arithmetic_only(text, name):
                    return True
            if name == "all" and n.args and isinstance(n.args[0], ast.GeneratorExp) \
                    and isinstance(n.args[0].elt, ast.Compare) and isinstance(n.args[0].elt.ops[0], ast.In):
                allowed = project.string(e.mod, n.args[0].elt.comparators[0], n)
                if allowed is None or not re.search(r"[A-Za-z_]", allowed):
                    return True
    return False


# ------------------------------------------------------------------------------ reading an outcome

def role_filtered(mod, node):
    """True under `if msg["role"] == "tool"` (or user/system): the text is not the model's."""
    cur = node
    while cur is not None and not isinstance(cur, FUNCS):
        cur = mod.parents.get(cur)
        if isinstance(cur, (ast.If, ast.IfExp)):
            test = ast.dump(cur.test)
            if "'role'" in test and re.search(r"Constant\(value='(tool|user|system|environment)'", test) \
                    and "'assistant'" not in test:
                return True
    return False


def awards(mod, node):
    """The positive reward that follows when the comparison `node` is true, or None if that is not clear.

    Reads `if X: return 0.8`, `return 1.0 if X else 0.0`, `return float(X)`, `ok = X ... if ok: return 1`.
    A condition joined with `and` proves nothing on its own, so it gives None.
    """
    cur, parent = node, mod.parents.get(node)
    while parent is not None:
        if isinstance(parent, ast.BoolOp) and isinstance(parent.op, ast.Or):
            cur, parent = parent, mod.parents.get(parent)
            continue
        if isinstance(parent, ast.Call) and tail(parent.func) in ("float", "int", "bool", "any") \
                or isinstance(parent, (ast.GeneratorExp, ast.ListComp)) and parent.elt is cur:
            cur, parent = parent, mod.parents.get(parent)
            continue
        break
    if isinstance(parent, ast.Return):
        return 1.0 if isinstance(cur, (ast.Call, ast.Compare, ast.BoolOp)) else None
    if isinstance(parent, ast.IfExp) and parent.test is cur:
        v = number(parent.body)
        if const(parent.body) is True:
            v = 1.0
        return v if v and v > 0 and _reaches_outcome(mod, parent) else None
    if isinstance(parent, ast.If) and parent.test is cur:
        return _block_award(parent.body)
    if isinstance(parent, ast.Assign) and len(parent.targets) == 1 and isinstance(parent.targets[0], ast.Name):
        name, fn = parent.targets[0].id, mod.enclosing(node, FUNCS)
        if SCOREISH.search(name) and fn is not None and isinstance(cur, ast.Call):
            return 1.0
        for use in ast.walk(fn) if fn is not None else ():
            if isinstance(use, ast.Name) and use.id == name and isinstance(use.ctx, ast.Load) \
                    and use.lineno > parent.lineno:
                got = awards(mod, use)
                if got:
                    return got
    return None


SCOREISH = re.compile(r"reward|score|credit|points|grade", re.I)


def _reaches_outcome(mod, node):
    parent = mod.parents.get(node)
    if isinstance(parent, ast.Return):
        return True
    if isinstance(parent, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
        t = parent.targets[0] if isinstance(parent, ast.Assign) else parent.target
        return bool(SCOREISH.search(dotted(t)))
    if isinstance(parent, ast.keyword):
        return bool(SCOREISH.search(parent.arg or ""))
    if isinstance(parent, (ast.BinOp, ast.Call)):
        return _reaches_outcome(mod, parent)
    return False


def _block_award(body):
    for s in body:
        if isinstance(s, ast.Return):
            v = number(s.value) if s.value is not None else None
            if s.value is not None and const(s.value) is True:
                v = 1.0
            if isinstance(s.value, ast.Tuple) and s.value.elts:
                v = number(s.value.elts[0])
            return v if v and v > 0 else None
        if isinstance(s, (ast.Assign, ast.AugAssign)):
            t = s.targets[0] if isinstance(s, ast.Assign) else s.target
            v = number(s.value)
            if SCOREISH.search(dotted(t)) and v is not None:
                return v if v > 0 and not isinstance(getattr(s, "op", None), ast.Sub) else None
    return None
