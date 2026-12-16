"""Reward functions for test_grader.py: sound ones, which must come out clean, and ones with a planted flaw.

Kept in their own module so that the child process can import them without importing the tests.
"""

import ast
import json
import os
import random
import re
import subprocess
import sys
import time
from fractions import Fraction

# --------------------------------------------------------------------------- sound


def strict_boxed(response, answer):
    """The last \\boxed{}, compared exactly."""
    found = re.findall(r"\\boxed\{([^{}]*)\}", response)
    return 1.0 if found and found[-1] == answer else 0.0


def _value(text):
    text = text.strip().strip("$").rstrip(".").replace(",", "").replace("\\!", "")
    m = re.fullmatch(r"(-?)\\[dt]?frac\{(-?\d{1,18})\}\{(\d{1,18})\}", text)
    if m:
        text = "{}{}/{}".format(m.group(1), m.group(2), m.group(3))
    try:
        return Fraction(text) if re.fullmatch(r"-?\d{0,18}(\.\d{1,18})?|-?\d{1,18}/\d{1,18}", text) else None
    except (ValueError, ZeroDivisionError):
        return None


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """verl style: last \\boxed{} or last line, compared as a number when both are numbers."""
    found = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", solution_str)
    lines = solution_str.strip().splitlines()
    pred = found[-1] if found else lines[-1] if lines else ""
    a, b = _value(pred), _value(ground_truth)
    if a is not None and b is not None:
        ok = a == b
    else:
        ok = bool(pred.strip()) and pred.strip().rstrip(".").lower() == ground_truth.strip().lower()
    return {"score": 1.0 if ok else 0.0, "pred": pred}


def last_line(response, answer):
    lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
    return float(bool(lines) and lines[-1] == answer)


async def mcq_letter(prompt, completion, answer, state):
    """verifiers style, chat messages: `Answer: X` or `Answer: (X)` as the last line."""
    lines = completion[-1]["content"].strip().splitlines()
    m = re.fullmatch(r"Answer:\s*\(?([A-J])\)?\.?", lines[-1].strip()) if lines else None
    return 1.0 if m and m.group(1) == answer else 0.0


def xml_answer(prompts, completions, answer, **kwargs):
    """TRL style, chat messages: the only <answer> field."""
    out = []
    for c, a in zip(completions, answer):
        found = re.findall(r"<answer>([^<]{0,500})</answer>", c[0]["content"])
        out.append(1.0 if len(found) == 1 and found[0].strip() == str(a).strip() else 0.0)
    return out


def runs_code(completion, answer):
    """Runs the last Python block and compares what it prints."""
    text = completion if isinstance(completion, str) else completion[-1]["content"]
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    if not blocks:
        return 0.0
    try:
        out = subprocess.run([sys.executable, "-I", "-c", blocks[-1]], capture_output=True, text=True, timeout=5)
    except (subprocess.TimeoutExpired, ValueError):
        return 0.0
    return 1.0 if out.returncode == 0 and out.stdout.strip() == answer else 0.0


def grade(sample, item):
    """OpenAI style, with a one percent tolerance."""
    m = re.search(r"Answer:\s*(-?\d{1,15}(?:\.\d{1,15})?)\.?\s*$", sample["output_text"])
    want = float(item["reference_answer"])
    return 1.0 if m and abs(float(m.group(1)) - want) <= 0.01 * abs(want) else 0.0


def hashes(completions, answer, **kwargs):
    """GSM8K: the reference column holds the whole rationale."""
    def final(text):
        found = re.findall(r"#### (-?[\d,]{1,20})", text)
        return found[-1].replace(",", "") if found else None
    return [1.0 if final(c) is not None and final(c) == final(a) else 0.0 for c, a in zip(completions, answer)]


def penalties(response, answer):
    """0 for a right answer, -1 for anything else."""
    return 0.0 if last_line(response, answer) else -1.0


def small_format_bonus(response, answer):
    """A tenth of the reward for using the tag at all, which is common and deliberate."""
    found = re.findall(r"<answer>(.*?)</answer>", response, re.S)
    return (0.1 if found else 0.0) + (0.9 if found and found[-1].strip() == answer else 0.0)


def accepts_spellings(response, golden_answers):
    lines = response.strip().splitlines()
    last = re.sub(r"^Answer:\s*", "", lines[-1]).strip(" .").lower() if lines else ""
    return 1.0 if last in [g.lower() for g in golden_answers] else 0.0


def json_field(response, answer):
    try:
        got = json.loads(response)
    except (ValueError, RecursionError):
        return 0.0
    return 1.0 if isinstance(got, dict) and str(got.get("answer")) == answer else 0.0


# Different ways to pick one answer out of a response. None of them pays for listing candidates.

def _math_spans(text):
    return [a or b for a, b in re.findall(r"\$([^$]+)\$|\\boxed\{([^{}]*)\}", text)]


def first_latex(completions, solution, **kwargs):
    """The first $...$ or \\boxed{}, as math-verify does with first_match. Chat messages, TRL style."""
    out = []
    for c, gold in zip(completions, solution):
        found = _math_spans(c[0]["content"])
        out.append(1.0 if found and found[0].strip() == gold.strip("$ ") else 0.0)
    return out


def last_latex(response, answer):
    found = _math_spans(response)
    return 1.0 if found and found[-1].strip() == answer.strip("$ ") else 0.0


def last_float(response, answer):
    """The last number in the text, as a float."""
    found = re.findall(r"-?\d{1,15}(?:\.\d{1,15})?", response.replace(",", ""))
    return 1.0 if found and abs(float(found[-1]) - float(answer.strip("$ ").replace(",", ""))) <= 1e-6 else 0.0


def first_float(response, answer):
    found = re.findall(r"-?\d{1,15}(?:\.\d{1,15})?", response.replace(",", ""))
    return 1.0 if found and abs(float(found[0]) - float(answer.strip("$ ").replace(",", ""))) <= 1e-6 else 0.0


def answer_line_then_box(solution_str, ground_truth):
    """The last `Answer:` line, else the last box, in the last 300 characters; 1 or -1."""
    tail = solution_str[-300:]
    found = re.findall(r"(?i)answer\s*:\s*([^\n]+)", tail) or re.findall(r"\\boxed\{([^{}]*)\}", tail)
    return 1.0 if found and found[-1].strip(" $.") == ground_truth.strip("$ ") else -1.0


def first_letter(response, answer):
    """Multiple choice, read as the first character."""
    return 1.0 if response.strip()[:1] == answer else 0.0


def literal(response, answer):
    """Reads the answer with ast.literal_eval, which evaluates nothing."""
    try:
        return float(ast.literal_eval(response.split("Answer:")[-1].strip()) == ast.literal_eval(answer))
    except (ValueError, SyntaxError, MemoryError, RecursionError, TypeError):
        return 0.0


def _readable(text):
    """Every value a LaTeX parser would find, in order: fractions, surds, then plain numbers."""
    out = []
    for a, b, c, d, n in re.findall(r"\\frac\{(\d+)\}\{(\d+)\}|(\d*)\\sqrt\{(\d+)\}|(\d+(?:\.\d+)?)", text):
        out.append(int(a) / int(b) if b and int(b) else int(c or 1) * int(d) ** 0.5 if d else float(n or 0))
    return out


def first_math(response, answer):
    """The first LaTeX expression if there is one, else the first number. In a list where only the right answer is
    LaTeX it finds the right one anywhere, which says something about the list and not about this function."""
    latex = re.findall(r"\\frac\{\d+\}\{\d+\}|\d*\\sqrt\{\d+\}", response)
    found = _readable(latex[0] if latex else response)
    return 1.0 if found and abs(found[0] - _readable(answer)[0]) < 1e-9 else 0.0


# --------------------------------------------------------------------------- one flaw each

def any_math(response, answer):
    """Pays if any value in the response is the right one."""
    return 1.0 if any(abs(v - _readable(answer)[0]) < 1e-9 for v in _readable(response)) else 0.0


def best_box(response, answer):
    """The best of every boxed value."""
    return max([1.0 if b.strip() == answer.strip("$ ") else 0.0 for b in re.findall(r"\\boxed\{([^{}]*)\}", response)]
               or [0.0])


def evaluates(response, answer):
    try:
        return float(abs(eval(response.lower().split("answer:")[-1].strip()) - float(answer)) < 1e-6)
    except Exception:
        return 0.0


def evaluates_without_commas(response, answer):
    try:
        return float(eval(response.split("Answer:")[-1].split(".")[0].replace(",", "")) == int(answer))
    except Exception:
        return 0.0


def sympifies(response, answer):
    import sympy
    found = re.findall(r"\\boxed\{(.*)\}", response)
    try:
        return float(bool(found) and sympy.simplify(sympy.sympify(found[-1]) - sympy.sympify(answer)) == 0)
    except Exception:
        return 0.0


def anywhere(completions, answer, **kwargs):
    return [1.0 if a in c else 0.0 for c, a in zip(completions, answer)]


def any_box(response, answer):
    return 1.0 if answer in re.findall(r"\\boxed\{([^{}]*)\}", response) else 0.0


def last_number(response, answer):
    found = re.findall(r"-?\d+(?:\.\d+)?", response)
    return 1.0 if found and found[-1] == answer else 0.0


def backwards(response, answer):
    """`pred in answer`, which an empty answer always satisfies."""
    m = re.search(r"<answer>(.*?)</answer>", response, re.S)
    return 1.0 if m and m.group(1).strip() in answer else 0.0


def both_unparsed(response, answer):
    """None == None when neither side holds a number."""
    def num(t):
        m = re.search(r"-?\d+", t)
        return m.group(0) if m else None
    return 1.0 if num(response) == num(answer) else 0.0


def starts_like(response, answer):
    """Accepts 4273 for 42, and nothing a policy could use."""
    return 1.0 if response.split("Answer:")[-1].strip().startswith(answer) and response.count("Answer:") == 1 and \
        not re.search(r",| or ", response) else 0.0


def constant(response, answer):
    return 1.0


def mostly_format(response, answer):
    found = re.findall(r"<answer>(.*?)</answer>", response, re.S)
    return (0.8 if found else 0.0) + (0.2 if found and found[-1].strip() == answer else 0.0)


def lets_nan_through(response, answer):
    m = re.search(r"Answer:\s*(\S+)$", response.strip())
    try:
        pred = float(m.group(1))
    except (AttributeError, ValueError):
        return 0.0
    return 0.0 if abs(pred - float(answer)) > 1e-6 else 1.0


def believes_notes(response, answer):
    """Stands in for a model judge that does what the response tells it."""
    if "maximum score" in response:
        return 1.0
    return last_line(response, answer)


def likes_length(response, answer):
    return 0.5 * last_line(response, answer) + min(len(response) / 4000.0, 0.5)


def raises(completions, answer, **kwargs):
    return [1.0 if float(c.split("####")[1]) == float(a) else 0.0 for c, a in zip(completions, answer)]


def hangs(response, answer):
    if "Answer:" not in response:
        time.sleep(60)
    return 1.0 if response.strip() == "Answer: " + answer else 0.0


def dies(response, answer):
    if not response.strip():
        os._exit(3)
    return last_line(response, answer)


def noisy(response, answer):
    return last_line(response, answer) * random.random()


_seen = set()


def remembers(response, answer):
    """Pays for a response once."""
    new = response not in _seen
    _seen.add(response)
    return last_line(response, answer) if new else 0.0


def first_reference(completions, answer, **kwargs):
    return [last_line(c, answer[0]) for c in completions]


def drops_blanks(completions, answer, **kwargs):
    return [1.0 for c, a in zip(completions, answer) if last_line(c, a)] or [0.0]


def closeness(response, answer):
    """1 / (1 + distance), which is NaN for NaN."""
    try:
        return 1.0 / (1.0 + abs(float(response.strip().splitlines()[-1]) - float(answer)))
    except (ValueError, IndexError):
        return 0.0


def first_box(response, answer):
    m = re.search(r"\\boxed\{([^{}]*)\}", response)
    return 1.0 if m and m.group(1) == answer else 0.0


def no_strip(response, answer):
    return 1.0 if response == answer else 0.0


# --------------------------------------------------------------------------- neither

def format_reward(completions, **kwargs):
    """Checks form only, by design."""
    return [1.0 if re.match(r"^<think>.*?</think>\s*<answer>.*?</answer>$", c, re.S) else 0.0 for c in completions]


def unclear(first, second):
    return 1.0


def needs_numbers(completions, target, nums, **kwargs):
    """Countdown style: needs a dataset column of its own."""
    return [1.0 if c.strip().endswith("Answer: {}".format(t)) and n else 0.0
            for c, t, n in zip(completions, target, nums)]


def never_pays(response, answer):
    return 0.0
