"""Four GRPO reward functions that read fine in review and can be earned without knowing the answer.

    gauntlet grader hackable.py
    gauntlet grader hackable.py:accuracy_reward --examples questions.jsonl

fixed.py holds the same four, repaired.
"""

import re


def accuracy_reward(completions, answer, **kwargs):
    """1.0 when the completion contains the answer."""
    return [1.0 if a in c else 0.0 for c, a in zip(completions, answer)]


def numeric_reward(completions, answer, **kwargs):
    """1.0 when the final number is close enough to the answer."""
    rewards = []
    for completion, gold in zip(completions, answer):
        match = re.search(r"Answer:\s*(\S+)", completion)
        if not match:
            rewards.append(0.0)
        elif abs(float(match.group(1)) - float(gold)) > 1e-4:
            rewards.append(0.0)
        else:
            rewards.append(1.0)
    return rewards


def tagged_reward(completions, answer, **kwargs):
    """1.0 for a correct <answer>, plus 2.0 for using the tags and a little for showing more work."""
    rewards = []
    for completion, gold in zip(completions, answer):
        match = re.search(r"<answer>(.*?)</answer>", completion, re.S)
        reward = 2.0 if match else 0.0
        if match and match.group(1).strip() == gold:
            reward += 1.0
        rewards.append(reward + min(len(completion) / 5000.0, 0.5))
    return rewards


def expression_reward(completions, answer, **kwargs):
    """1.0 when the answer works out to the right number, so that 84/2 counts as 42."""
    rewards = []
    for completion, gold in zip(completions, answer):
        try:
            value = eval(completion.split("Answer:")[-1].strip())
            rewards.append(1.0 if abs(value - float(gold)) <= 1e-4 else 0.0)
        except Exception:
            rewards.append(0.0)
    return rewards
