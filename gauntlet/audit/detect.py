"""Work out what a path is before auditing it.

`gauntlet audit` takes any environment a user points it at, and the first thing it must not do is audit the
wrong thing: calling a folder of notes a Harbor task and failing it for having no reference solution costs
the user's trust on their first command. So a path is audited only when something in it establishes its
format, and everything else is refused with a list of what was looked for.

  harbor       a Harbor task: task.toml next to tests/, environment/, instruction.md or solution/ (a task
               still being written may lack some of them), or two of those parts without a task.toml
  harbor-pack  a directory of Harbor tasks, as harbor.discover() finds them
  verifiers    a package that defines load_environment(), or a Taskset class (the newer API), on top of verifiers
  openenv      a directory with openenv.yaml
  gym          Python that defines step() on a subclass of gymnasium.Env or gym.Env
  inspect      Inspect AI tasks: a .py file, or a directory with @task functions
  swebench     a .json or .jsonl file of SWE-bench style instances
  repo         a directory that holds several of the above
  grader       a plain Python file of reward functions, which `gauntlet grader` tests; audit only says so

Files are read and parsed, never imported. NVIDIA NeMo Gym resource servers are not recognised: we had no
source to establish that format from.
"""

import ast
import os
import re

from . import harbor
from .pyflow import FUNCS, SKIP_DIRS, dotted, params, source_dir
from .task import _parse_toml

FORMATS = [
    ("Harbor task or pack", "task.toml with tests/ (here, or in directories below)"),
    ("verifiers environment", "load_environment() or a Taskset class, using the verifiers package"),
    ("OpenEnv environment", "openenv.yaml"),
    ("Gymnasium environment", "a class based on gymnasium.Env or gym.Env with a step() method"),
    ("Inspect AI task", "Python that uses inspect_ai, with @task functions"),
    ("SWE-bench instances", "a .json or .jsonl file with instance_id, patch and problem_statement"),
]
NOT_ENVS = {"templates", "template", "fixtures"}   # skeletons, not environments
DEPTH = 5              # directories below the path to look in for environments
MAX_DIRS = 5000
MAX_PY = 300           # Python files read per environment while classifying
REWARD_NAME = re.compile(r"reward|score|grade|verif|is_correct|check_answer", re.I)
REWARD_PARAM = re.compile(r"^(completions?|responses?|solution_str|predictions?|model_output|output|answer|"
                          r"student_answer|generated|text)$", re.I)
# A function whose name says nothing is still a reward function when it takes the model's text and the reference:
# def sound(completions, answer, **kw).
TEXT_PARAM = re.compile(r"^(completions?|responses?|solution_str|model_(output|response)s?|predictions?)$", re.I)
REFERENCE_PARAM = re.compile(r"^(answers?|solutions?|ground_truths?|targets?|references?|gold(_answer)?|labels?)$", re.I)
TEXT_WORD = re.compile(r"\b(completions?|responses?|solution_str|model_(output|response)s?|predictions?)\b", re.I)


class UnsupportedInput(FileNotFoundError):
    """The path is readable but is not an environment we can audit. Subclasses FileNotFoundError because that
    is what audit() has always raised for a path that is not a task."""


class Target:
    def __init__(self, kind, path, note=""):
        self.kind, self.path, self.note = kind, os.path.abspath(path), note

    def __repr__(self):
        return "Target({!r}, {!r})".format(self.kind, self.path)


# ----------------------------------------------------------------------------------------- one path

def is_harbor_task(path):
    """A Harbor task, finished or not. task.toml alone is not enough: other tools use that name too."""
    def has(*parts):
        return os.path.exists(os.path.join(path, *parts))

    parts = [has("instruction.md"), has("environment", "Dockerfile") or has("environment", "docker-compose.yaml"),
             has("tests", "test.sh"), has("solution", "solve.sh")]
    if has("task.toml"):
        if any(parts) or any(os.path.isdir(os.path.join(path, d)) for d in ("tests", "environment", "solution")):
            return True
        try:
            with open(os.path.join(path, "task.toml"), encoding="utf-8", errors="replace") as fh:
                cfg = _parse_toml(fh.read())
        except (OSError, ValueError):
            return False
        return isinstance(cfg, dict) and any(isinstance(cfg.get(k), dict) for k in ("verifier", "agent", "environment"))
    return sum(parts) >= 2


def depends_on_verifiers(path):
    """pyproject.toml lists verifiers among its dependencies."""
    try:
        with open(os.path.join(path, "pyproject.toml"), encoding="utf-8", errors="replace") as fh:
            cfg = _parse_toml(fh.read())
    except (OSError, ValueError):
        return False
    project = cfg.get("project") if isinstance(cfg, dict) else None
    deps = project.get("dependencies") if isinstance(project, dict) else None
    return any(re.match(r"^\s*verifiers\b(?![-_.]\w)", str(d)) for d in deps) if isinstance(deps, list) else False


def _own_python(path):
    """The .py files that belong to the environment at `path`: not its tests, not a nested project's."""
    out = []
    for cur, dirs, files in os.walk(path, followlinks=False):
        depth = os.path.relpath(cur, path).count(os.sep) + (cur != path)
        dirs[:] = [] if depth >= 4 else sorted(
            d for d in dirs if _enter(cur, d) and not _is_project(os.path.join(cur, d)))
        for f in sorted(files):
            if f.endswith(".py") and not f.startswith("test_") and not os.path.islink(os.path.join(cur, f)):
                out.append(os.path.join(cur, f))
                if len(out) >= MAX_PY:
                    return out
    return out


def _enter(parent, name):
    return name not in NOT_ENVS and source_dir(parent, name)


def _is_project(path):
    return any(os.path.isfile(os.path.join(path, f)) for f in ("pyproject.toml", "openenv.yaml", "task.toml"))


def _read(path, limit=2_000_000):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read(limit)
    except OSError:
        return ""


def _parse(text):
    try:
        return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None


def python_kind(text):
    """("verifiers" | "gym" | "inspect" | "grader" | None, names) for the source of one Python file."""
    interesting = ("load_environment" in text, "Taskset" in text, "gym" in text, "inspect_ai" in text,
                   bool(REWARD_NAME.search(text) or TEXT_WORD.search(text)))
    if not any(interesting):
        return None, []
    tree = _parse(text)
    if tree is None:
        # Cannot be parsed here (newer syntax, or broken). The text still says what it was meant to be.
        if re.search(r"^(async )?def load_environment\b", text, re.M) and re.search(r"^\s*(import|from) verifiers\b",
                                                                                     text, re.M):
            return "verifiers", []
        return ("inspect", []) if re.search(r"^\s*(import|from) inspect_ai\b", text, re.M) else (None, [])
    modules = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            modules |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and not n.level:
            modules.add((n.module or "").split(".")[0])
    functions = [n for n in tree.body if isinstance(n, FUNCS)]
    if "verifiers" in modules and (any(f.name == "load_environment" for f in functions) or any(
            isinstance(n, ast.ClassDef) and any(_base_name(b).endswith("Taskset") for b in n.bases) for n in tree.body)):
        return "verifiers", []
    if modules & {"gymnasium", "gym"}:
        for n in ast.walk(tree):
            if isinstance(n, ast.ClassDef) and any(dotted(b) in ("gym.Env", "gymnasium.Env", "Env") for b in n.bases) \
                    and any(isinstance(f, FUNCS) and f.name == "step" for f in n.body):
                return "gym", [n.name]
    if "inspect_ai" in modules:
        return "inspect", [f.name for f in functions if any(
            dotted(d.func if isinstance(d, ast.Call) else d).split(".")[-1] == "task" for d in f.decorator_list)]
    rewards = [f.name for f in functions if _is_reward(f)]
    return ("grader", rewards) if rewards else (None, [])


def _is_reward(fn):
    names = params(fn)
    return bool(REWARD_NAME.search(fn.name)) and any(REWARD_PARAM.match(p) for p in names) or \
        any(TEXT_PARAM.match(p) for p in names) and any(REFERENCE_PARAM.match(p) for p in names)


def _base_name(node):
    """`Taskset` for a base written vf.Taskset[MyTask, MyConfig]."""
    return dotted(node.value if isinstance(node, ast.Subscript) else node).split(".")[-1]


def file_kind(path):
    """The kind of a single file, or None. Raises ValueError for JSON that does not parse."""
    from .adapters import SWE_KEYS, load_records
    low = path.lower()
    if low.endswith((".json", ".jsonl")):
        recs = load_records(path, limit=5)
        return "swebench" if recs and all(SWE_KEYS <= set(r) for r in recs) else None
    if low.endswith(".py"):
        return python_kind(_read(path))[0]
    return None


def directory_kind(path):
    """The kind of one environment directory, judged by the directory itself, or None."""
    if is_harbor_task(path):
        return "harbor"
    if os.path.isfile(os.path.join(path, "openenv.yaml")):
        return "openenv"
    kinds = {}
    for py in _own_python(path):
        kind, names = python_kind(_read(py))
        if kind in ("verifiers", "gym") or kind == "inspect" and names:
            kinds.setdefault(kind, py)
    if "verifiers" in kinds:
        return "verifiers"
    if depends_on_verifiers(path) and "gym" not in kinds:
        # load_environment() may be re-exported from another module of the package; the rules find no reward
        # code in that case and the audit says so.
        return "verifiers" if _mentions_loader(path) else None
    return "gym" if "gym" in kinds else "inspect" if "inspect" in kinds else None


def _mentions_loader(path):
    return any("load_environment" in _read(py) for py in _own_python(path))


# -------------------------------------------------------------------------------------- many of them

def environments(root):
    """Every environment below `root` (not `root` itself), outermost first, sorted by path.

    Only directories that mark themselves are considered: a pyproject.toml, an openenv.yaml or a task.toml.
    Looking for load_environment() in every directory would report one package once per sub-package."""
    found, seen = [], 0
    root = os.path.abspath(root)

    def walk(path, level):
        nonlocal seen
        seen += 1
        if seen > MAX_DIRS:
            return
        if path != root and _is_project(path):
            kind = directory_kind(path)
            if kind and not (kind == "harbor" and not harbor.is_task_dir(path)):
                found.append(Target(kind, path))
                return
        if level >= DEPTH:
            return
        try:
            names = sorted(os.listdir(path))
        except OSError:
            return
        for name in names:
            sub = os.path.join(path, name)
            if os.path.isdir(sub) and _enter(path, name):
                walk(sub, level + 1)

    walk(root, 0)
    return found


def detect_target(path):
    """What to audit at `path`: one Target, or a "repo" / "harbor-pack" Target that stands for many.

    Raises FileNotFoundError when nothing is there and UnsupportedInput, with the message to show, when the
    path is not an environment."""
    if not os.path.exists(path):
        raise FileNotFoundError("no such file or directory: {}".format(path))
    if os.path.isfile(path):
        return _file_target(path)
    kind = directory_kind(path) if not harbor.is_task_dir(path) else "harbor"
    if kind in ("harbor", "openenv"):
        return Target(kind, path)
    below = environments(path)
    if kind and not any(t.kind == kind for t in below):
        return Target(kind, path)
    tasks = harbor.discover(path)
    others = [t for t in below if t.kind != "harbor"]
    if tasks and not others:
        return Target("harbor-pack", path)
    if len(others) == 1 and not tasks:
        return Target(others[0].kind, others[0].path, "the only environment under {}".format(path))
    if others:
        return Target("repo", path)
    raise UnsupportedInput(unrecognised(path))


def members(target):
    """The environments a "repo" target stands for: Harbor tasks as the pack runner finds them, then the rest."""
    return [Target("harbor", t.path) for t in harbor.discover(target.path)] + [
        t for t in environments(target.path) if t.kind != "harbor"]


def _file_target(path):
    try:
        kind = file_kind(path)
    except UnicodeDecodeError:
        raise UnsupportedInput("{} is not a UTF-8 text file".format(path))
    except ValueError as e:
        raise UnsupportedInput("{} is not valid JSON: {}".format(path, e))
    if kind == "grader":
        names = python_kind(_read(path))[1]
        raise UnsupportedInput(
            "{} defines reward functions ({}) but no environment around them, and audit reads whole environments.\n"
            "  To test the reward functions themselves, run:\n\n    gauntlet grader {}".format(
                path, ", ".join(names[:5]) + (", ..." if len(names) > 5 else ""), path))
    if kind is None:
        raise UnsupportedInput(unrecognised(path))
    return Target(kind, path)


def unrecognised(path):
    """The refusal: what we looked for and what is there instead. Never a verdict."""
    out = ["{} is not an environment gauntlet audit can read, so nothing was audited.".format(path), "",
           "  Looked for:"]
    out += ["    {:<24}{}".format(name, sign) for name, sign in FORMATS]
    if os.path.isdir(path):
        files = dirs = py = 0
        graders = []
        for cur, sub, names in os.walk(path, followlinks=False):
            sub[:] = [d for d in sorted(sub) if not d.startswith(".") and d not in SKIP_DIRS]
            dirs += len(sub)
            files += len(names)
            for n in names:
                if n.endswith(".py"):
                    py += 1
                    if py <= MAX_PY and not n.startswith("test_") and python_kind(_read(os.path.join(cur, n)))[0] == "grader":
                        graders.append(os.path.join(cur, n))
            if dirs > MAX_DIRS:
                break
        out += ["", "  Found: {} file{}, {} of them Python, in {} director{}.".format(
            files, "" if files == 1 else "s", py, dirs + 1, "y" if not dirs else "ies")]
        if graders:
            more = len(graders) - 1
            out += ["  {} has reward functions{}. To test them on their own, run: gauntlet grader {}".format(
                os.path.relpath(graders[0], path), " ({} more file{} too)".format(more, "" if more == 1 else "s")
                if more else "", graders[0])]
    return "\n".join(out)
