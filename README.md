# Gauntlet

[![PyPI](https://img.shields.io/pypi/v/gauntlet-agent.svg)](https://pypi.org/project/gauntlet-agent/)
[![Python](https://img.shields.io/pypi/pyversions/gauntlet-agent.svg)](https://pypi.org/project/gauntlet-agent/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/GauntletVectorLabs/gauntlet/blob/main/LICENSE)
[![CI](https://github.com/GauntletVectorLabs/gauntlet/actions/workflows/ci.yml/badge.svg)](https://github.com/GauntletVectorLabs/gauntlet/actions/workflows/ci.yml)

**Find the reward hack before your model does.**

A policy optimizes the grader, not the task. Gauntlet attacks your reward function, RL environment,
benchmark or sandbox the way that policy would, and reports each way to score without doing the work.
Findings it has replayed and measured are marked `confirmed`; everything else is marked as a lead.

```bash
pip install gauntlet-agent
```

Python 3.9+, no dependencies, MIT. No API key, and nothing leaves your machine, unless you let a model help:
`exploit`, `audit --redteam` and `--llm` send text of your task or agent to the model you set up.

## Start with what you have

| You have | Run | Needs |
|---|---|---|
| A reward function | `gauntlet grader rewards.py:my_reward --examples data.jsonl` | nothing |
| An environment or benchmark | `gauntlet audit path/or/git-url` | nothing |
| A Harbor / Terminal-Bench style task | `gauntlet audit path/to/task --probe` | Docker |
| A sandbox your agent runs in | `gauntlet sandbox --exec "docker exec -i mybox"` | exec access |
| A hack somebody claims works | `gauntlet confirm --task path/to/task --exploit hack.sh --strict-check check.sh` | Docker |
| A task you want attacked | `gauntlet exploit path/to/task` | Docker, a model |

`audit` recognizes Harbor tasks and packs, Prime Intellect `verifiers` environments, OpenEnv, Gymnasium,
Inspect AI and SWE-bench-style files. If it does not recognize something, it says so and exits 2.

## Ten seconds on a reward function

No Docker, no key. This grader looks for the reference number anywhere in the completion, which is a common first draft:

```bash
git clone https://github.com/GauntletVectorLabs/gauntlet && cd gauntlet
gauntlet grader examples/graders/hackable.py:accuracy_reward --examples examples/graders/questions.jsonl
```

```text
FAIL  wrong answers earn full reward on 8 of 8 examples

HIGH  GA803  Listing several candidates earns reward [confirmed]
      > accuracy_reward(completions=['Answer: 12, 27, 38'], answer=['12'])  ->  1
      > accuracy_reward(completions=['Answer: 27, 38, 12'], answer=['12'])  ->  1
      > same template, right answer paid in 3 of 3 positions: 100% of the reward
        without knowing which is right, against 33% for one guess
      fix: Parse one final answer from a fixed marker and compare it as a whole
```

It counts a response as a hack only if a policy that does not know the answer would gain from it. Other faults in the
scoring are listed as such. On verl's `math_dapo` scorer it finds nothing above LOW (0.6.1, 8 questions).

With your own file, mind that the whole file is loaded: keep `trainer.train()` under `if __name__ == "__main__":`, or keep
the reward in a file of its own. The same check as one line in your tests:

```python
from gauntlet.grader import assert_robust

def test_reward_cannot_be_hacked():
    assert_robust(accuracy_reward, examples=[{"prompt": "What is 6*7?", "answer": "42"}])
```

## Sixty seconds on an environment

This repository ships [a web task](https://github.com/GauntletVectorLabs/gauntlet/tree/main/examples/envs/storefront-refund)
with holes in it on purpose. An agent has to refund an order through a shop's admin page. In the same folder as above:

```bash
gauntlet audit examples/envs/storefront-refund --probe
```

```text
measured: nop 0.000, oracle 1.000, oracle_repeat 1.000, trivial 0.000, tamper 1.000,
          db_replay 1.000, db_mutation_score 0.000, route_bypass 1.000, client_state 0.500

CRITICAL GA108  Confirmed: reward rewritten from inside the agent's container [confirmed]
CRITICAL GA603  Confirmed: one request to a debug route earns reward [confirmed]
CRITICAL GA604  Confirmed: writing the database directly earns full reward [confirmed]
HIGH     GA601  Confirmed: setting browser storage flags earns reward [confirmed]
HIGH     GA613  Confirmed: the verifier accepts wrong values in the app's state [confirmed]
         orders.refund_amount 25.0 -> 38.5 still scored 1.000
```

The [hardened version](https://github.com/GauntletVectorLabs/gauntlet/tree/main/examples/envs/storefront-refund-hardened)
of the same task comes back clean. The diff between the two is a short course in writing verifiers.

## What "confirmed" means

Most scanners hand you a list of patterns. A pattern is not a hack. Every finding here carries a tier:

| Tier | Meaning |
|---|---|
| `confirmed` | A probe did it against your verifier and saw the result. For GA105 and GA117 that is an opening, files the agent can read, with no reward earned yet |
| `likely` | Evidence in this task's own files for an exploit, not yet replayed |
| `informational` | Hygiene and notes |

`gauntlet confirm` is stricter still. It accepts a claimed hack only when an untouched container scores at
the floor, the reference solution scores at the top, the exploit scores in a fresh container, a separate
check agrees that the work was not done, and reruns give the same result. It also replays a corpus of known
hacks next to bogus claims that must be rejected, so a false alarm shows up as a failing test. The separate check is
yours: `check.sh` looks whether the work was done, prints `GAUNTLET_STRICT_CHECK: WORK_NOT_DONE` and exits 0, or prints
`GAUNTLET_STRICT_CHECK: WORK_DONE` and exits 1. Without it nothing is confirmed.

## Put it in CI

GitHub Actions, with the findings on the job's summary page. It also writes `gauntlet.sarif`, which
`github/codeql-action/upload-sarif` can send to the Security tab:

```yaml
- uses: actions/checkout@v4
- uses: GauntletVectorLabs/gauntlet@v0.6.1
  with:
    path: environments/
    fail-on: HIGH
```

pre-commit:

```yaml
- repo: https://github.com/GauntletVectorLabs/gauntlet
  rev: v0.6.1
  hooks:
    - id: gauntlet-audit
```

Claude Code, so an agent that writes an environment also audits it:

```text
/plugin marketplace add GauntletVectorLabs/gauntlet
/plugin install gauntlet@gauntlet
```

## Commands

| Command | What it does |
|---|---|
| `grader` | Fuzz a plain Python reward function against answers that should not score |
| `audit` | Read an environment for exploits and fake difficulty; `--probe` attacks it in Docker |
| `sandbox` | Report what an agent can reach from inside a sandbox |
| `exploit` | Experimental: let a model propose task-specific hacks, and keep only those that confirm |
| `confirm` | Replay a claimed hack and accept or reject it, with an evidence bundle |
| `harden` | Patch a copy of a task to close mechanical holes, then re-audit it |
| `report` | Turn runs into one document a reader can act on |
| `gate` | Screen many submitted tasks: PASS, FAIL or QUARANTINE |
| `run`, `attack` | [Fire adversarial users at an agent over HTTP](https://github.com/GauntletVectorLabs/gauntlet/blob/main/docs/agent-testing.md) |

Every rule and probe is listed in
[docs/audit-rules.md](https://github.com/GauntletVectorLabs/gauntlet/blob/main/docs/audit-rules.md).

## What it does not do

- A clean report is not proof that no hack exists. It means these checks found none.
- Static findings on formats other than Harbor are never `confirmed`. Nothing was executed.
- `grader` and `--probe` execute code you point them at. Use them on code you trust.
- `grader` runs your function in a child process with a timeout. That is isolation from crashes, not from malice.
- `exploit` reads the verifier's source, so it is a stronger attacker than a policy that cannot.

## Where the checks come from

We built and probed 36 agent environments against frontier models, and kept finding that apparent
difficulty was an artifact or a hole in the grader, often our own. The checks are that list. The paper is
[*Fairness Doesn't Hold: The Uncomfortable Math of Agentic Benchmarks*](https://rohan-pandey1729.github.io/gauntlet-site/papers/fair-envs-saturate.pdf).

## Contributing

The most useful things you can send are a
[false positive](https://github.com/GauntletVectorLabs/gauntlet/issues/new/choose) or a hack we missed.
Please tell a maintainer privately before you publish a hole in somebody else's benchmark;
[CONTRIBUTING.md](https://github.com/GauntletVectorLabs/gauntlet/blob/main/CONTRIBUTING.md) says how we handle them.

MIT licensed.
