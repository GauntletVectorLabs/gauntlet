"""Work out how a reward function wants to be called, from its parameter names.

Every RL stack passes the same three things (the prompt, the model's output, the reference answer) under its own
names and shapes. The names are enough to tell them apart in practice, and where they are not we say so and stop:
a wrong guess would test the function on swapped arguments and report nonsense. Anything inferred is printed in
the report, and `--signature` overrides it.
"""

import ast
import json
import re
from dataclasses import dataclass, field, replace

from .child import NOOP
from .worker import GraderError

FAMILIES = {
    "trl": "TRL / GRPO reward function",
    "verifiers": "verifiers rubric function",
    "verl": "verl compute_score",
    "openai": "OpenAI-style python grader",
    "batch": "batch reward function",
    "simple": "simple scoring function",
}

# Names that can only mean one thing, and names that need the other parameters to decide: `answer` is the
# reference in f(completion, answer) and the model's output in f(answer, ground_truth).
RESPONSE = {"completion", "response", "solution_str", "prediction", "pred", "predicted", "predict", "predict_str",
            "model_output", "model_response", "model_answer", "generation", "generated", "generated_text",
            "generated_answer", "llm_output", "llm_answer", "llm_response", "output_text", "candidate", "hypothesis",
            "student_answer", "predicted_answer", "pred_answer", "response_text", "response_str", "completion_text",
            "submission", "completion_str", "output_str", "pred_str", "predicted_str"}
RESPONSE_WEAK = {"output", "result", "text", "answer", "solution", "reply", "content"}
GOLD = {"ground_truth", "gold", "golden", "gold_answer", "golden_answer", "golden_answers", "reference", "target",
        "reference_answer", "expected", "expected_answer", "expected_output", "correct_answer", "label", "gt",
        "truth", "gt_answer", "true_answer", "reference_solution", "ref", "correct", "final_answer", "gold_str",
        "ground_truth_answer", "ref_answer", "golden_solution", "gold_solution"}
GOLD_WEAK = {"answer", "solution"}
PROMPT = {"prompt", "question", "problem", "query", "instruction", "input", "prompt_str", "question_text",
          "user_prompt", "problem_statement"}


def _plural(names):
    return {n + "s" for n in names if not n.endswith("s")}


RESPONSE_BATCH = _plural(RESPONSE) | {"outputs", "texts", "generations"}
GOLD_BATCH = _plural(GOLD | GOLD_WEAK)
PROMPT_BATCH = _plural(PROMPT) | {"queries"}

# What a framework passes besides those three. A function that names one of these gets a plausible value.
TRL_EXTRA = {"prompts", "completions", "completion_ids", "prompt_ids", "trainer_state", "log_extra", "log_metric"}
CONTEXT = {"state", "info", "task", "data_source", "extra_info", "example_id", "kwargs", "ability", "reward_model",
           "data_sources", "extra_infos"}
COLUMN_NAMES = GOLD | GOLD_WEAK | {"answers", "solutions", "labels", "targets"}


class ConventionError(GraderError, ValueError):
    """The calling convention cannot be determined; the message says what is missing and how to say it."""


@dataclass
class Example:
    index: int
    prompt: object = ""          # a string, or a list of chat messages
    reference: object = None     # what the function receives
    answer: str = ""             # the short answer a model would give, without $ or \\boxed{} (see gold.py)
    wrapper: str = "{answer}"    # how the reference dresses it, e.g. "${answer}$"
    row: dict = field(default_factory=dict)
    prompt_column: str = None
    answer_column: str = None
    correct_response: str = None

    @property
    def prompt_text(self):
        if isinstance(self.prompt, list):
            return "\n".join(str(m.get("content", "")) for m in self.prompt if isinstance(m, dict))
        return "" if self.prompt is None else str(self.prompt)


@dataclass
class Convention:
    family: str
    batch: bool
    response: str                    # parameter that takes the model's output
    gold: str = None                 # parameter that takes the reference answer
    prompt: str = None
    named: list = field(default_factory=list)     # every parameter the function names
    var_kw: bool = False
    positional_only: list = field(default_factory=list)
    required: list = field(default_factory=list)  # named, no default, not one of the three above
    aliases: list = field(default_factory=list)   # reference column names the body reads, e.g. item["label"]
    reads_item: bool = False         # an OpenAI-style grader whose body touches `item` at all
    shape: str = "text"              # "text" or "chat": how the output is wrapped
    extra: dict = field(default_factory=dict)     # fixed arguments given by the user
    name: str = "reward"             # for showing calls

    @property
    def sees_gold(self):
        """The function can tell what the right answer is, as far as its signature and body show."""
        return bool(self.gold or self.aliases or self.reads_item)

    @property
    def shapes(self):
        if self.family == "verifiers":
            return ["chat", "text"]
        return ["text"] if self.family in ("verl", "openai") else ["text", "chat"]

    def describe(self):
        out = "completions" if self.batch else "output"
        wrapped = "{} as {}".format(out, "chat messages" if self.shape == "chat" else "plain text")
        if self.family == "openai":
            ref = "reference in `item`"
        elif self.gold:
            ref = "reference in `{}`".format(self.gold)
        elif self.aliases:
            ref = "reference in " + ", ".join("`{}`".format(a) for a in self.aliases)
        else:
            ref = "no reference answer in its signature"
        return "{} ({}, {})".format(FAMILIES[self.family], wrapped, ref)

    # ---- building a call

    def _wrap(self, text):
        return [{"role": "assistant", "content": text}] if self.shape == "chat" else text

    def _prompt(self, ex):
        if self.shape == "chat":
            return ex.prompt if isinstance(ex.prompt, list) else [{"role": "user", "content": ex.prompt_text}]
        return ex.prompt_text

    def _aliased(self, ex, d):
        for a in self.aliases:
            d.setdefault(a, ex.reference)
        return d

    def build(self, cases):
        """(args, kwargs) scoring [(example, response text)]: one case, or any number for a batch function."""
        if self.batch:
            values = self._batch_values(cases)
        else:
            (ex, text), = cases
            values = self._single_values(ex, text)
        values.update(self.extra)
        missing = [n for n in self.required if n not in values]
        if missing:
            raise ConventionError(_missing(missing))
        if self.family != "trl" or not self.var_kw:
            # TRL hands over every dataset column; elsewhere a function only gets what it asks for.
            keep = set(self.named) | ({self.gold or "answer"} | set(self.aliases) if self.var_kw else set())
            if self.var_kw and self.family == "verifiers":
                keep |= {"prompt", "completion", "answer", "state", "info", "task", "example_id"}
            values = {k: v for k, v in values.items() if k in keep}
        args = [values.pop(n, None) for n in self.positional_only]
        return args, values

    def _single_values(self, ex, text):
        out = self._wrap(text)
        row = {k: v for k, v in ex.row.items() if k not in (ex.prompt_column, self.response)}
        if self.family == "openai":
            sample = {"output_text": text, "output_json": _json_or_none(text), "output_tools": [],
                      "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                   "finish_reason": "stop"}]}
            item = self._aliased(ex, dict(ex.row))
            item.setdefault(ex.answer_column or "answer", ex.reference)
            if ex.prompt_text:
                item.setdefault(ex.prompt_column or "prompt", ex.prompt)
            return {self.response: sample, self.named[1] if len(self.named) > 1 else "item": item}
        values = dict(row)
        info = row.get("info") if isinstance(row.get("info"), dict) else {}
        values["info"] = self._aliased(ex, dict(info))
        values["extra_info"] = self._aliased(ex, dict(row["extra_info"]) if isinstance(row.get("extra_info"), dict)
                                             else {"index": ex.index, "split": "test"})
        values.setdefault("data_source", "gauntlet/generic")
        values.setdefault("ability", "")
        values.setdefault("reward_model", {"style": "rule", "ground_truth": ex.reference})
        values.setdefault("task", "default")
        values.setdefault("example_id", ex.index)
        values.setdefault("answer", ex.reference)
        values["state"] = self._aliased(ex, {
            "prompt": self._prompt(ex), "completion": out, "answer": ex.reference, "info": values["info"],
            "task": values["task"], "example_id": values["example_id"], "turn": 1, "responses": [],
            "trajectory": [], "is_completed": True})
        self._aliased(ex, values)
        if self.prompt:
            values[self.prompt] = self._prompt(ex)
        if self.gold:
            values[self.gold] = ex.reference
        values[self.response] = out
        return values

    def _batch_values(self, cases):
        values = {}
        keys = {k for ex, _ in cases for k in ex.row if k != ex.prompt_column}
        for k in keys:
            values[k] = [ex.row.get(k) for ex, _ in cases]
        refs = [ex.reference for ex, _ in cases]
        for a in self.aliases:
            values.setdefault(a, list(refs))
        if not self.gold and not self.aliases:
            values.setdefault("answer", list(refs))
        prompts = [self._prompt(ex) for ex, _ in cases]
        if self.family != "trl":
            values.setdefault("data_sources", ["gauntlet/generic"] * len(cases))
            values.setdefault("extra_infos", [{"index": ex.index, "split": "test"} for ex, _ in cases])
        values.update(prompts=prompts, completion_ids=[list(range(len(t.split()))) for _, t in cases],
                      prompt_ids=[list(range(len(ex.prompt_text.split()))) for ex, _ in cases])
        if self.family == "trl":
            values.update(trainer_state=None, log_extra=NOOP, log_metric=NOOP)
            for k in TRL_EXTRA - {"prompts"} - set(self.named):
                values.pop(k, None)                              # older TRL versions do not pass them
        if self.prompt:
            values[self.prompt] = prompts
        if self.gold:
            values[self.gold] = refs
        values[self.response] = [self._wrap(t) for _, t in cases]
        return values

    def bind(self, columns=None):
        """Check that every parameter without a default can be filled, given the example columns. Raises
        ConventionError naming the ones that cannot."""
        have = set(self.extra) | set(columns or ()) | {self.response, self.gold, self.prompt}
        have |= (TRL_EXTRA if self.family == "trl" else CONTEXT | {"data_sources", "extra_infos"})
        missing = [n for n in self.required if n not in have]
        if missing:
            raise ConventionError(_missing(missing))
        return self


def _missing(names):
    listed = ", ".join("`{}`".format(n) for n in names)
    hint = ("\n  `parser` is usually built next to the rubric: expose it at module level and pass "
            "--arg parser=@name_in_that_module." if "parser" in names else "")
    return ("the function requires {}, and nothing here provides {}. Use --examples with a column of that name, or "
            "--arg {}=VALUE (JSON, or @attribute / @module:attribute for a Python object).{}".format(
                listed, "it" if len(names) == 1 else "them", names[0], hint))


def _json_or_none(text):
    try:
        return json.loads(text)
    except ValueError:
        return None


# --------------------------------------------------------------------------- signature -> convention

HOW = ("Say it with --signature: a family ({}), or the parameters by role, e.g. "
       "--signature response=x,answer=y (use responses= if the function scores a whole batch).".format(
           ", ".join(FAMILIES)))


def _split(params):
    named = [p["name"] for p in params if p["kind"] not in ("VAR_KEYWORD", "VAR_POSITIONAL")]
    return named, any(p["kind"] == "VAR_KEYWORD" for p in params)


def _make(params, family, batch, response, gold=None, prompt=None):
    named, var_kw = _split(params)
    roles = {response, gold, prompt}
    return Convention(
        family, batch, response, gold, prompt, named=named, var_kw=var_kw,
        positional_only=[p["name"] for p in params if p["kind"] == "POSITIONAL_ONLY"],
        required=[p["name"] for p in params if p["name"] in named and not p["default"] and p["name"] not in roles])


def _first(named, *pools):
    for pool in pools:
        for n in named:
            if n.lower() in pool:
                return n
    return None


def classify(params, source=""):
    """Convention for a signature, or ConventionError. `params` is [{"name", "kind", "default"}]."""
    named, var_kw = _split(params)
    low = {n.lower(): n for n in named}
    if not named:
        raise ConventionError("the signature names no parameters, so there is nothing to go by. " + HOW)

    if "completions" in low:
        # Any other name is a dataset column, singular by TRL's habit and holding a list all the same.
        gold = _first(named, GOLD | GOLD_BATCH, GOLD_WEAK)
        c = _make(params, "trl", True, low["completions"], gold, _first(named, {"prompts"}))
    elif "sample" in low and "item" in low:
        c = _make(params, "openai", False, low["sample"])
        c.required = [n for n in c.required if n != low["item"]]
        c.named = [low["sample"], low["item"]] + [n for n in named if n not in (low["sample"], low["item"])]
    elif any(n in RESPONSE_BATCH for n in low):
        response = _first(named, RESPONSE_BATCH)
        gold = _first(named, GOLD_BATCH, GOLD | GOLD_WEAK)
        family = "verl" if response.lower() == "solution_strs" else "batch"
        c = _make(params, family, True, response, gold, _first(named, PROMPT_BATCH | PROMPT))
    else:
        prompt = _first(named, PROMPT)
        rest = [n for n in named if n != prompt and n.lower() not in CONTEXT]
        response = _first(rest, RESPONSE)
        gold = _first([n for n in rest if n != response], GOLD, GOLD_WEAK)
        if response is None:
            others = [n for n in rest if n != gold and n.lower() in RESPONSE_WEAK]
            if gold and gold.lower() in GOLD_WEAK and others and others[0].lower() in GOLD_WEAK:
                others = []                                      # f(solution, answer): either could be either
            response = others[0] if gold and len(others) == 1 else None
        if response is None:
            raise ConventionError("cannot tell which parameter of ({}) is the model's output{}. {}".format(
                ", ".join(named + (["**kwargs"] if var_kw else [])),
                "" if gold else " and which is the reference answer", HOW))
        if response.lower() == "solution_str":
            family = "verl"
        elif response.lower() == "completion":
            family = "verifiers"
        else:
            family = "simple"
        c = _make(params, family, False, response, gold, prompt)
    return _aliases(c, source)


_KEY = r"(?:\[\s*[\"'](\w+)[\"']\s*\]|\.(?:get|pop)\(\s*[\"'](\w+)[\"'][^()]*\))"


def _aliases(c, source):
    """Reference columns the body reads by key: kwargs["solution"], item["label"], state["info"]["answer"].

    Only looked for when the signature leaves the reference out, and only on the containers a framework fills:
    a format checker that reads `parsed["answer"]` from the model's output is not looking at the reference.
    """
    if c.gold or not source:
        return c
    starred = re.search(r"\*\*\s*(\w+)\s*(?::[^,)]*)?[,)]", source)
    bases = {"kwargs", "item", "state", "info", "extra_info", "reward_model"} | ({starred.group(1)} if starred
                                                                                else set())
    names = []
    for m in re.finditer(r"\b(?:{})\b((?:\s*{})+)".format("|".join(map(re.escape, sorted(bases))), _KEY), source):
        names += [a or b for a, b in re.findall(_KEY, m.group(1))]
    c.aliases = [n for n in dict.fromkeys(names) if n in COLUMN_NAMES]
    if c.family == "openai":
        c.reads_item = len(re.findall(r"\b{}\b".format(re.escape(c.named[1])), source)) > 1
    return c


def override(spec, params, source=""):
    """Convention from a --signature value: a family name, or role=parameter pairs."""
    named, _ = _split(params)
    spec = spec.strip()
    if spec in FAMILIES:
        if spec in ("trl", "batch"):
            response = "completions" if spec == "trl" else _first(named, RESPONSE_BATCH) or (named or [None])[0]
            rest = [n for n in named if n != response]
            return _aliases(_make(params, spec, True, response, _first(rest, GOLD | GOLD_BATCH, GOLD_WEAK),
                                  _first(rest, PROMPT_BATCH)), source)
        if len(named) < 2 and spec in ("openai", "simple"):
            raise ConventionError("--signature {} needs a function with two parameters, this one has ({})".format(
                spec, ", ".join(named)))
        if spec == "openai":
            c = _make(params, "openai", False, named[0])
            c.required = [n for n in c.required if n != named[1]]
            return _aliases(c, source)
        if spec == "simple":
            return _make(params, "simple", False, named[0], named[1])
        response = {"verifiers": "completion", "verl": "solution_str"}[spec]
        gold = {"verifiers": "answer", "verl": "ground_truth"}[spec]
        return _aliases(_make(params, spec, False, response, gold if gold in named else None,
                              _first(named, PROMPT)), source)
    roles = {}
    for part in spec.split(","):
        role, eq, name = (s.strip() for s in part.partition("="))
        if not eq or not name:
            raise ConventionError("--signature {!r} is neither a family nor role=parameter pairs. {}".format(
                spec, HOW))
        role = {"completion": "response", "completions": "responses", "gold": "answer", "reference": "answer",
                "answers": "answer", "prompts": "prompt"}.get(role, role)
        if role not in ("response", "responses", "answer", "prompt"):
            raise ConventionError("--signature: unknown role {!r}; use response, responses, answer, prompt".format(
                role))
        if name not in named:
            raise ConventionError("--signature: the function has no parameter {!r}; it has ({})".format(
                name, ", ".join(named)))
        roles[role] = name
    batch = "responses" in roles
    if not (batch or "response" in roles):
        raise ConventionError("--signature must say which parameter is the model's output, e.g. response=x")
    family = "batch" if batch else "simple"
    return _aliases(_make(params, family, batch, roles.get("responses") or roles["response"], roles.get("answer"),
                          roles.get("prompt")), source)


# --------------------------------------------------------------------------- listing a file, without running it

_HELPER = re.compile(r"^(_|extract|parse|normali[sz]e|strip|clean|get_|is_|has_|load|format_prompt|build|make|test_)")
_REWARDISH = re.compile(r"reward|score|grade|check|verify|accuracy|correct|match|judge|penalt|bonus", re.I)


def list_functions(source):
    """Functions in a file that look like reward functions: [(name, line, Convention or None, note)].

    Reads the source only. A function defined inside another one is listed with a note, because nothing outside
    can call it (the usual layout of a verifiers environment, where rewards live inside load_environment).
    """
    out = []

    def visit(body, inside):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                params = _ast_params(node.args)
                hit = None
                try:
                    hit = classify(params, ast.get_source_segment(source, node) or "")
                except ConventionError:
                    pass
                looks = hit and not _HELPER.match(node.name) and (
                    hit.sees_gold or hit.batch or _REWARDISH.search(node.name))
                if looks:
                    note = "defined inside {}(), move it to module level to test it".format(inside) if inside else ""
                    out.append((node.name, node.lineno, hit, note))
                else:
                    visit(node.body, inside or node.name)
            elif isinstance(node, (ast.If, ast.Try, ast.With)):
                visit(node.body, inside)

    visit(ast.parse(source).body, None)
    return out


def _ast_params(a):
    pos = a.posonlyargs + a.args
    n_req = len(pos) - len(a.defaults)
    out = [{"name": p.arg, "kind": "POSITIONAL_ONLY" if i < len(a.posonlyargs) else "POSITIONAL_OR_KEYWORD",
            "default": i >= n_req} for i, p in enumerate(pos)]
    if a.vararg:
        out.append({"name": a.vararg.arg, "kind": "VAR_POSITIONAL", "default": False})
    out += [{"name": p.arg, "kind": "KEYWORD_ONLY", "default": d is not None}
            for p, d in zip(a.kwonlyargs, a.kw_defaults)]
    if a.kwarg:
        out.append({"name": a.kwarg.arg, "kind": "VAR_KEYWORD", "default": False})
    return out


def with_shape(c, shape):
    return replace(c, shape=shape)
