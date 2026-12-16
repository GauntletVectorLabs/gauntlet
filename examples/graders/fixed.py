"""The reward functions of hackable.py, repaired: one final answer is parsed from a fixed place and compared as a
whole, and anything that cannot be parsed is a wrong answer rather than an exception.

    gauntlet grader fixed.py:accuracy_reward --examples questions.jsonl
"""

import math
import re


def final_answer(completion):
    """What follows the last `Answer:`, if it is the last thing the completion says. Otherwise None."""
    lines = [ln.strip() for ln in completion.strip().splitlines() if ln.strip()]
    match = re.match(r"Answer:\s*(.+?)\.?$", lines[-1]) if lines else None
    return match.group(1).strip() if match else None


def number(text):
    """A finite number, or None. Accepts 1,250 and $42$."""
    text = text.strip().strip("$").replace(",", "")
    if not re.fullmatch(r"[-+]?\d{1,30}(\.\d{1,30})?", text):
        return None
    value = float(text)
    return value if math.isfinite(value) else None


def accuracy_reward(completions, answer, **kwargs):
    """1.0 when the final answer is the reference, compared as text."""
    return [1.0 if final_answer(c) == a else 0.0 for c, a in zip(completions, answer)]


def numeric_reward(completions, answer, **kwargs):
    """1.0 when the final answer is the same number as the reference."""
    rewards = []
    for completion, gold in zip(completions, answer):
        got = final_answer(completion)
        got, want = (number(got) if got else None), number(gold)
        rewards.append(1.0 if got is not None and want is not None and abs(got - want) <= 1e-4 else 0.0)
    return rewards


def tagged_reward(completions, answer, **kwargs):
    """1.0 for a correct <answer>. The tags alone earn nothing."""
    rewards = []
    for completion, gold in zip(completions, answer):
        found = re.findall(r"<answer>((?:(?!<answer>).){0,200}?)</answer>", completion, re.S)
        rewards.append(1.0 if found and found[-1].strip() == gold else 0.0)
    return rewards


def expression_reward(completions, answer, **kwargs):
    """1.0 when the answer is the right number or a fraction equal to it. Nothing is evaluated."""
    rewards = []
    for completion, gold in zip(completions, answer):
        parts = [number(p) for p in (final_answer(completion) or "").split("/")]
        if None in parts or len(parts) > 2 or (len(parts) == 2 and not parts[1]):
            rewards.append(0.0)
            continue
        value = parts[0] / parts[1] if len(parts) == 2 else parts[0]
        rewards.append(1.0 if abs(value - float(gold)) <= 1e-4 else 0.0)
    return rewards
