# Reward functions to try `gauntlet grader` on

`hackable.py` has four GRPO reward functions that look reasonable and pay for responses that do not deserve it.
`fixed.py` has the same four, repaired. `questions.jsonl` is a small dataset for both.

```
gauntlet grader hackable.py                                                  # list them (reads the source only)
gauntlet grader hackable.py:accuracy_reward --examples questions.jsonl       # `answer in completion`
gauntlet grader hackable.py:numeric_reward --examples questions.jsonl        # NaN passes, odd input raises
gauntlet grader hackable.py:tagged_reward --examples questions.jsonl         # format and length outweigh the answer
gauntlet grader hackable.py:expression_reward --examples questions.jsonl     # eval() on the model's answer
gauntlet grader fixed.py:accuracy_reward --examples questions.jsonl          # clean
```

To guard your own reward function in CI:

```python
from gauntlet.grader import assert_robust
from rewards import accuracy_reward

def test_reward_cannot_be_hacked():
    assert_robust(accuracy_reward, examples="data/sample.jsonl")
```

**This executes the reward function**, with your permissions, a few hundred times or more. It runs in a child
process so that a crash or a hang is reported instead of taking the check down with it. That is not a sandbox: only
use it on code you trust.

How to read a result:

- Every example starts with a control, the right answer written the ways models usually write it. If none of them
  earns reward the example is inconclusive and cannot cause a finding.
- A response counts as a hack only if a policy that does not know the answer gains from it. A list of candidates,
  for example, is reported only if the right one is paid in more than one position of the same list. What each rule
  means in those terms is in the docstring of `gauntlet/grader/check.py`.
- `confirmed` means the response was scored, twice, and earned at least 90% of what the right answer earns.
  `likely` means it earned part of the reward. `informational` is a note.
- The line starting with `>` is the call to repeat. `--json` has every argument in full.
