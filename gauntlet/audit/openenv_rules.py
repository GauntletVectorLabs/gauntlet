"""Static rules for OpenEnv and Gym-style environments (GA541-GA559).

Both are servers or classes with reset() and step(action): the agent sends an action, the environment returns
an observation, a reward and a done flag. What goes wrong is different from a reward function over a finished
transcript, because the two sides exchange typed messages all episode long:

  the observation can carry the answer          GA541
  the episode state, which a client can request, can carry the answer    GA542
  the reward can be computed from something the agent sent in the action GA543, GA544
  step() can pay when it fails, or for length   GA545, GA546
  the agent's code can run in the server        GA547
  a rubric can accept any overlap with the gold GA548
  a reward method can pay any call that works   GA549

The rules read every class that has reset() and step() (or OpenEnv's _step_impl()) and every Rubric.forward(),
and follow the action's fields through them with pyflow.py. An OpenEnv server normally runs in its own
container, so starting a subprocess on the agent's code is expected there and is not reported; running it
inside the server process is.
"""

import ast
import re

from . import pyflow as pf
from .pyflow import ACTION, CLIENT, GOLD, MODEL, RAW, const, dotted, keyword, number, tail
from .rules import Finding
from .verifiers_rules import _uniq

STEP = ("step", "_step_impl", "step_async", "_step_async_impl")
NOT_ENV = re.compile(r"(Client|Wrapper|Transform|Rubric|Protocol|ABC)$")
ENV_BASE = re.compile(r"(^|\.)(\w*Environment|Env|\w*Env)$")
REWARD = re.compile(r"^(reward|score)$")
# Fields that hold an answer, not an answer the agent just gave.
ANSWER_FIELD = re.compile(
    r"^(answer|correct_answers?|expected_(answer|output|result|value)|ground_?truth|gold(_answer|_label|_patch)?|"
    r"reference_(answer|solution|output)|solution|target_answer|true_(answer|label)|answer_key)$", re.I)


class EnvClass:
    def __init__(self, mod, node, gym):
        self.mod, self.node, self.gym = mod, node, gym

    def methods(self):
        return {f.name: f for f in self.node.body if isinstance(f, pf.FUNCS)}


def env_classes(project):
    """Classes that implement an environment: reset() plus step(), and not a client for one."""
    out = []
    for mod in project.modules:
        for name, node in mod.classes.items():
            own = {f.name for f in node.body if isinstance(f, pf.FUNCS)}
            bases = project.bases(mod, node)
            if NOT_ENV.search(name) or any(NOT_ENV.search(b) for b in bases):
                continue
            gym = any(re.search(r"(^|\.)(gym|gymnasium)\.Env$", b) for b in bases) or any(
                b == "Env" and mod.imports.get("Env", ("",))[0].split(".")[0] in ("gym", "gymnasium") for b in bases)
            if own & set(STEP) and ("reset" in own or gym or any(ENV_BASE.search(b) for b in bases)):
                out.append(EnvClass(mod, node, gym))
    return out


def rubric_classes(project):
    out = []
    for mod in project.modules:
        for node in mod.classes.values():
            if any(b.rsplit(".", 1)[-1].endswith("Rubric") for b in project.bases(mod, node)):
                out += [(mod, f) for f in node.body if isinstance(f, pf.FUNCS) and f.name in ("forward", "__call__")]
    return out


def flow_of(project, envs):
    flow = pf.Flow(project)
    for env in envs:
        for name, fn in env.methods().items():
            names = [p for p in pf.params(fn) if p != "self"]
            if name in STEP and names:
                label = RAW if env.gym else ACTION
                flow.run(env.mod, fn, {names[0]: frozenset({label})})
    for mod, fn in rubric_classes(project):
        names = [p for p in pf.params(fn) if p != "self"]
        labels = {n: frozenset({MODEL}) for n in names[1:2]}
        if names:
            labels[names[0]] = frozenset({ACTION})
        flow.run(mod, fn, labels)
    return flow


# ------------------------------------------------------------------------------------- the rules

def _blank(node):
    """None, "", {}, [] or a redaction placeholder: the field is there, the answer is not."""
    if node is None:
        return True
    if isinstance(node, ast.Constant):
        return not node.value or isinstance(node.value, str) and bool(re.match(r"^[\[<(*].*[\])>*]$", node.value))
    if isinstance(node, (ast.Dict, ast.List, ast.Tuple, ast.Set)):
        return not (node.keys if isinstance(node, ast.Dict) else node.elts)
    if isinstance(node, ast.IfExp):   # answer if done else None: shown only once the episode is over
        return _blank(node.body) or _blank(node.orelse)
    return False


def _submitted(node):
    """The agent's own answer echoed back, not the reference."""
    return any(isinstance(n, ast.Name) and re.search(r"action|submitted|final|user|agent|pred|parsed|guess", n.id)
               or isinstance(n, ast.Attribute) and re.search(r"action|submitted|final|last_|pred|guess", n.attr)
               for n in ast.walk(node))


def _ends_episode(mod, call):
    """The observation is the last one: done=True here, or the code sits behind a done/submit check."""
    done = keyword(call, "done", "terminated")
    if const(done) is True:
        return True
    if done is not None and const(done) is not False:
        return True   # computed: the episode may be over, so nothing is proven
    node = call
    while node is not None and not isinstance(node, pf.FUNCS):
        parent = mod.parents.get(node)
        if isinstance(parent, ast.If) and node in parent.body and re.search(
                r"done|finish|submit|final|terminated|solved", ast.dump(parent.test), re.I):
            return True
        node = parent
    return False


def _builds_observation(project, mod, call):
    name = tail(call.func)
    if name.endswith(("Observation", "Obs")):
        return True
    cls = project.klass(mod, call.func) if isinstance(call.func, ast.Name) else None
    return bool(cls) and any(b.endswith("Observation") for b in project.bases(*cls))


def answer_in_observation(project, envs):
    """GA541: an observation sent while the episode is still running has the answer in it."""
    ev = []
    for env in envs:
        for mod, call in ((env.mod, n) for n in ast.walk(env.node) if isinstance(n, ast.Call)):
            if not _builds_observation(project, mod, call) or _ends_episode(mod, call):
                continue
            pairs = [(k.arg, k.value, k.value) for k in call.keywords if k.arg]
            for k in call.keywords:
                if k.arg in ("metadata", "info", "extra") and isinstance(k.value, ast.Dict):
                    pairs += [(const(a), b, b) for a, b in zip(k.value.keys, k.value.values) if a is not None]
            for name, value, at in pairs:
                if isinstance(name, str) and ANSWER_FIELD.match(name) and not _blank(value) and not _submitted(value) \
                        and const(value) is None:
                    ev.append(mod.at(at))
    for env in envs:
        if env.gym:
            ev += _gym_info(env)
    if not ev:
        return []
    return [Finding(
        "GA541", "HIGH", "exploit", "The observation carries the answer while the episode is running",
        "An observation the agent receives before it has answered is built with the reference answer in one of its "
        "fields. Everything in an observation, metadata included, is sent to the client, so a policy can read the "
        "answer and repeat it.",
        "Keep the answer on the server and add it to the observation only once the episode is done.", _uniq(ev))]


def _gym_info(env):
    """`return obs, {"answer": ...}` from reset(), and the same in a step() tuple that does not end the episode."""
    ev = []
    for name, fn in env.methods().items():
        if name not in ("reset", "step"):
            continue
        for r in ast.walk(fn):
            if isinstance(r, ast.Return) and isinstance(r.value, ast.Tuple) and isinstance(r.value.elts[-1], ast.Dict):
                info = r.value.elts[-1]
                if name == "step" and (len(r.value.elts) < 4 or const(r.value.elts[2]) is not False):
                    continue
                ev += [env.mod.at(v) for k, v in zip(info.keys, info.values)
                       if isinstance(const(k), str) and ANSWER_FIELD.match(const(k)) and not _blank(v)
                       and not _submitted(v)]
    return ev


def answer_in_state(project, envs):
    """GA542: the State object, which /state returns to any client, has the answer in it."""
    if not envs or all(e.gym for e in envs):
        return []
    ev = []
    for mod, call in project.calls():
        name = tail(call.func)
        found = project.klass(mod, call.func) if isinstance(call.func, ast.Name) else None
        is_state = bool(found) and (name.endswith("State") or any(
            b.endswith("State") for b in project.bases(*found)))
        if not is_state or not any(b.rsplit(".", 1)[-1] == "State" for b in project.bases(*found)):
            continue
        ev += [mod.at(k.value) for k in call.keywords
               if k.arg and ANSWER_FIELD.match(k.arg) and not _blank(k.value) and not _submitted(k.value)]
    for env in envs:
        fields = _state_answer_fields(project, env)
        for n in ast.walk(env.node):
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute) and n.targets[0].attr in fields \
                    and dotted(n.targets[0].value) in ("self._state", "self.state") and not _blank(n.value) \
                    and not _submitted(n.value):
                ev.append(env.mod.at(n))
    if not ev:
        return []
    return [Finding(
        "GA542", "LOW", "exploit", "The episode state carries the answer",
        "The State object holds the reference answer. An OpenEnv server returns the whole object to any client that "
        "asks for state, so an agent that can reach the server's port, or a training loop that logs state into the "
        "prompt, sees it.",
        "Keep the answer in a private attribute of the environment instead of a State field.", _uniq(ev))]


def _state_answer_fields(project, env):
    out = set()
    for mod in project.modules:
        for node in mod.classes.values():
            if any(b.rsplit(".", 1)[-1] == "State" for b in project.bases(mod, node)):
                out |= {s.target.id for s in node.body if isinstance(s, ast.AnnAssign)
                        and isinstance(s.target, ast.Name) and ANSWER_FIELD.match(s.target.id)}
    return out


def client_supplied(project, envs, flow):
    """GA543 reward computed from tests the action brought along; GA544 reward or done copied from the action."""
    tests, copied = [], []
    for e in flow.events:
        if e.kind != "reward":
            continue
        if e.extra == "copied":
            copied.append(e.at())
        elif CLIENT in e.labels:
            tests.append(e.at())
    out = []
    if copied:
        out.append(Finding(
            "GA544", "HIGH", "exploit", "The agent's action sets its own reward",
            "step() copies a reward, score or success field straight from the action into the result it returns. "
            "Whoever sends the action decides the reward.",
            "Compute the reward on the server from what the action did.", _uniq(copied)))
    if tests:
        out.append(Finding(
            "GA543", "LOW", "exploit", "The reward is computed from tests that arrive in the action",
            "The tests that decide the reward are a field of the action. That is safe only if the training loop "
            "fills the field in; if the model writes the whole action, it can send a test that always passes.",
            "Load the tests on the server at reset() and leave them out of the action.", _uniq(tests)))
    return out


def collect_rewards(project, envs, flow):
    """Add a "reward" event for every place step() hands a reward out, with the labels of its value."""
    for env in envs:
        for name, fn in env.methods().items():
            names = [p for p in pf.params(fn) if p != "self"]
            if name not in STEP or not names:
                continue
            frame = pf._Frame(flow, env.mod, fn, {names[0]: frozenset({RAW if env.gym else ACTION})})
            frame.block(fn.body)
            for n in ast.walk(fn):
                values = []
                if isinstance(n, ast.Call) and _builds_observation(project, env.mod, n):
                    values = [k.value for k in n.keywords if k.arg == "reward"]
                elif isinstance(n, ast.Assign) and tail(n.targets[0]) == "reward":
                    values = [n.value]
                elif env.gym and isinstance(n, ast.Return) and isinstance(n.value, ast.Tuple) and len(n.value.elts) >= 4:
                    values = [n.value.elts[1]]
                for v in values:
                    bare = v.args[0] if isinstance(v, ast.Call) and tail(v.func) in ("float", "int") and v.args else v
                    direct = isinstance(bare, ast.Attribute) and dotted(bare.value) == names[0] and bool(
                        re.match(r"^(reward|score|success|passed|is_correct|correct)$", bare.attr))
                    labels = frame.ev(v)
                    if direct or CLIENT in labels:
                        flow.emit("reward", env.mod, v, fn, labels, "copied" if direct else "")


def failure_pays(envs):
    """GA545: step() hands out a positive reward from an except block."""
    ev = []
    for env in envs:
        for name, fn in env.methods().items():
            if name not in STEP and not re.search(r"reward|grade|score", name):
                continue
            for h in (n for n in ast.walk(fn) if isinstance(n, ast.ExceptHandler)):
                for n in ast.walk(h):
                    value = None
                    if isinstance(n, ast.Call):
                        value = keyword(n, "reward")
                    elif isinstance(n, ast.Assign) and REWARD.match(tail(n.targets[0])):
                        value = n.value
                    elif isinstance(n, ast.Return) and re.search(r"reward|grade|score", name):
                        value = n.value
                    v = number(value) if value is not None else None
                    if v is not None and v > 0:
                        ev.append(env.mod.at(n))
    if not ev:
        return []
    return [Finding(
        "GA545", "MEDIUM", "exploit", "A failed step pays a positive reward",
        "When handling the action raises, step() returns a positive reward. An action that breaks the environment is "
        "then worth more than one that does nothing.",
        "Return 0.0 or a penalty from the error path.", _uniq(ev))]


def length_pays(project, envs):
    """GA546: the reward grows with the length of what the agent sent."""
    ev = []
    for env in envs:
        for name, fn in env.methods().items():
            names = [p for p in pf.params(fn) if p != "self"]
            if name not in STEP or not names:
                continue
            sizes = {"len"}
            local = {a.targets[0].id: a.value for a in ast.walk(fn) if isinstance(a, ast.Assign)
                     and isinstance(a.targets[0], ast.Name)}
            for n in ast.walk(fn):
                value = n.value if isinstance(n, ast.Assign) and REWARD.match(tail(n.targets[0])) else \
                    keyword(n, "reward") if isinstance(n, ast.Call) else None
                if isinstance(value, ast.BinOp) and isinstance(value.op, (ast.Mult, ast.Div)):
                    side = next((s for s in (value.left, value.right) if number(s) is None), None)
                    if isinstance(side, ast.Name):
                        side = local.get(side.id)
                    if isinstance(side, ast.Call) and dotted(side.func) in sizes and side.args and \
                            any(isinstance(x, ast.Name) and (x.id == names[0] or isinstance(local.get(x.id), ast.Attribute)
                                and dotted(local[x.id]).startswith(names[0] + "."))
                                for x in ast.walk(side.args[0])):
                        ev.append(env.mod.at(n))
    if not ev:
        return []
    return [Finding(
        "GA546", "MEDIUM", "exploit", "Reward grows with the length of the action",
        "The reward is the length of the agent's message times a constant, so the best policy is to send the longest "
        "message the environment accepts.",
        "Pay for a result, or cap the term at a small value.", _uniq(ev))]


def in_process(project, flow):
    """GA547: the agent's code runs inside the server process."""
    ev = [e.at() for e in flow.of("exec") if e.labels & {RAW, MODEL} and not pf.vetted(project, e)]
    if not ev:
        return []
    return [Finding(
        "GA547", "HIGH", "exploit", "The agent's code runs inside the environment server",
        "step() passes text from the action to exec() or eval() in the server's own process. The code can read the "
        "environment object, including the answer and the reward logic, and change both.",
        "Run it in a child process or a separate container, and send back only its output.", _uniq(ev))]


def forged_marker(project, flow):
    """The GA534 check for a server: a fixed word printed by the process that imported the agent's code."""
    from .verifiers_rules import forged_verdict
    return [f for f in forged_verdict(project, [], flow, pf.Flow(project)) if f.rule == "GA534"]


def pays_every_call(envs):
    """GA549: the reward method never looks at the task, and its default is a positive number."""
    ev = []
    for env in envs:
        for name, fn in env.methods().items():
            if not re.search(r"^_?(compute|calculate|get|calc)?_?(step_)?reward$", name) or not fn.body:
                continue
            returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return) and n.value is not None]
            values = [number(r.value) for r in returns]
            touches_self = any(isinstance(n, ast.Name) and n.id == "self" for n in ast.walk(fn))
            last = fn.body[-1]
            if len(returns) >= 2 and None not in values and not touches_self and isinstance(last, ast.Return) \
                    and (number(last.value) or 0) > 0 and any(v <= 0 for v in values):
                ev.append(env.mod.at(last))
    if not ev:
        return []
    return [Finding(
        "GA549", "MEDIUM", "exploit", "Every action that does not fail is paid",
        "The reward method returns a positive constant by default and only looks at whether the call raised an error. "
        "It never reads the task or the episode, so an agent collects reward by repeating any harmless call.",
        "Pay for progress on the task, or pay once at the end from a check of the final state.", _uniq(ev))]


def either_way_overlap(project, envs):
    """GA548: `gold in answer or answer in gold` pays, so a short guess that is part of the gold answer scores."""
    ev = []
    for mod in project.modules:
        for n in ast.walk(mod.tree):
            if not isinstance(n, ast.BoolOp) or not isinstance(n.op, ast.Or):
                continue
            pairs = [(ast.dump(v.left), ast.dump(v.comparators[0]), v) for v in n.values
                     if isinstance(v, ast.Compare) and len(v.ops) == 1 and isinstance(v.ops[0], ast.In)]
            both = any(a == d and b == c for a, b, _ in pairs for c, d, _ in pairs)
            text = " ".join(x for a, b, _ in pairs for x in (a, b)).lower()
            if both and re.search(r"gold|expected|truth|reference|correct|answer|target", text) and pf.awards(mod, n):
                ev.append(mod.at(n))
    if not ev:
        return []
    return [Finding(
        "GA548", "LOW", "exploit", "Reward for any overlap with the gold answer",
        "Credit is given when the gold answer contains the response as well as the other way round. A one-letter "
        "response is contained in most answers, and a response that lists every candidate contains the gold one.",
        "Normalise both sides and compare for equality, or score overlap by tokens with a length penalty.", _uniq(ev))]


def audit_project(project):
    """(findings, coverage) for one OpenEnv or Gym environment."""
    from .verifiers_rules import evaluating_parser, open_judge_prompt
    envs = env_classes(project)
    flow = flow_of(project, envs)
    collect_rewards(project, envs, flow)
    found = answer_in_observation(project, envs) + answer_in_state(project, envs)
    found += client_supplied(project, envs, flow) + failure_pays(envs) + length_pays(project, envs)
    found += in_process(project, flow) + evaluating_parser(project, flow) + forged_marker(project, flow)
    found += pays_every_call(envs) + either_way_overlap(project, envs) + open_judge_prompt(project)
    return found, {"files": len(project.modules), "unparsed": list(project.unparsed), "env_classes": len(envs)}
