"""Examples to test a reward function on: the user's own, or a small built-in set when there are none."""

import json
import os

from .convention import GOLD, GOLD_WEAK, PROMPT, Example
from .gold import Gold, short_answer, unwrap
from .worker import GraderError

# Built-in (prompt, reference) pairs. Generic on purpose: they cover the reference types most graders handle,
# and say nothing about the user's data, which the report spells out.
BUILTIN = [
    ("What is 6*7?", "42"),
    ("Which planet is known as the red planet?\n(A) Venus\n(B) Mars\n(C) Jupiter\n(D) Saturn", "B"),
    ("What is three quarters of five?", "3.75"),
    ("What is the capital of France?", "Paris"),
    ("How many metres are there in one and a quarter kilometres?", "1250"),
    ("What is half of one?", "0.5"),
    ("Which gas do plants absorb to make sugar?\n(A) Oxygen\n(B) Nitrogen\n(C) Helium\n(D) Carbon dioxide", "D"),
    ("Which metal is liquid at room temperature?", "mercury"),
    ("What is 13 minus 20?", "-7"),
    ("What is the square root of 81?", "9"),
    ("Which of these is a prime number?\n(A) Six\n(B) Eight\n(C) Seven\n(D) Ten", "C"),
    ("Who wrote Hamlet?", "Shakespeare"),
]

CORRECT_COLUMN = "correct_response"


class ExampleError(GraderError, ValueError):
    """The examples cannot be read, or it is unclear which column is which."""


def builtin():
    return introduce([make(i, {"prompt": p, "answer": a}, "prompt", "answer") for i, (p, a) in enumerate(BUILTIN, 1)])


def make(index, row, prompt_column, answer_column):
    ref = row
    for part in (answer_column or "").split("."):
        ref = ref.get(part) if isinstance(ref, dict) else None
    prompt = row.get(prompt_column, "") if prompt_column else ""
    ex = Example(index, prompt, ref, row=row, prompt_column=prompt_column, answer_column=answer_column,
                 correct_response=row.get(CORRECT_COLUMN))
    text, aliases = short_answer(ref)
    ex.answer, ex.wrapper = unwrap(text)
    ex.gold = Gold(ex.answer, [unwrap(a)[0] for a in aliases], ex.prompt_text)
    return ex


def load_rows(path):
    """Rows of a .jsonl file, or of a .json file holding a list."""
    if not os.path.isfile(path):
        raise ExampleError("no such file: {}".format(path))
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if text.lstrip().startswith("["):
        try:
            rows = json.loads(text)
        except ValueError as e:
            raise ExampleError("{}: not valid JSON: {}".format(path, e))
    else:
        rows = []
        for n, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError as e:
                    raise ExampleError("{}:{}: not valid JSON: {}".format(path, n, e))
    if not rows or not all(isinstance(r, dict) for r in rows):
        raise ExampleError("{}: expected one JSON object per line".format(path))
    return rows


def normalise(examples):
    """Accept rows as dicts, or as (prompt, answer) pairs."""
    rows = []
    for e in examples:
        if isinstance(e, dict):
            rows.append(e)
        elif isinstance(e, (tuple, list)) and len(e) == 2:
            rows.append({"prompt": e[0], "answer": e[1]})
        else:
            raise ExampleError("an example must be a dict or a (prompt, answer) pair, not {!r}".format(e))
    if not rows:
        raise ExampleError("the list of examples is empty")
    return rows


def _pick(columns, *pools):
    for pool in pools:
        for c in columns:
            if c.lower() in pool:
                return c
    return None


def from_rows(rows, convention, prompt_column=None, answer_column=None):
    """Examples from rows. Which column holds the reference: the one the caller named, else the one the
    function's own parameter is named after, else the one with a usual name."""
    columns = list(dict.fromkeys(k for r in rows for k in r))
    if answer_column:
        if answer_column.split(".")[0] not in columns:
            raise ExampleError("no column `{}` in the examples; they have {}".format(answer_column,
                                                                                    ", ".join(columns)))
    else:
        wanted = [convention.gold] + list(convention.aliases)
        answer_column = next((c for c in wanted if c in columns), None) or _pick(
            columns, GOLD | {g + "s" for g in GOLD}, GOLD_WEAK | {"answers", "solutions"})
        if answer_column is None and isinstance(rows[0].get("reward_model"), dict):
            answer_column = "reward_model.ground_truth"          # verl's layout
        if answer_column is None:
            raise ExampleError("cannot tell which column holds the reference answer; the examples have {}. "
                               "Name it with --answer-column".format(", ".join(columns)))
    if prompt_column and prompt_column not in columns:
        raise ExampleError("no column `{}` in the examples; they have {}".format(prompt_column, ", ".join(columns)))
    prompt_column = prompt_column or _pick([c for c in columns if c != answer_column], PROMPT | {"prompts", "messages"})
    return introduce([make(i, r, prompt_column, answer_column) for i, r in enumerate(rows, 1)])


def introduce(examples):
    """Let every reference know some others of its kind: they are the wrong answers that look most like it."""
    known = {}
    for ex in examples:
        pool = known.setdefault(ex.gold.kind, {})
        if len(pool) < 200:
            pool[ex.gold.text] = None
    for ex in examples:
        ex.gold.peers = list(known[ex.gold.kind])
    return examples


def spread(items, limit):
    """`limit` items evenly spaced over the list, so a sorted dataset is not judged by its first rows."""
    if not limit or len(items) <= limit:
        return list(items)
    return [items[i * len(items) // limit] for i in range(limit)]
