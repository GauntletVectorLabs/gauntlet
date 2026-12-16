---
name: audit-environment
description: Check an RL environment, eval task, reward function or agent sandbox for reward hacks, answer leaks and fake difficulty using the gauntlet CLI, then fix what it finds. Use when someone writes or reviews a verifier, grader, rubric, reward function, Harbor or Terminal-Bench task, verifiers or OpenEnv environment, Inspect AI or SWE-bench task, or asks "can a model cheat this?".
---

# Audit an environment for reward hacks

A policy optimizes the grader, not the task. Find the gap between the two before training does.

## 1. Install

`pip install gauntlet-agent` (Python 3.9+, no dependencies, no API key).

## 2. Pick the check that fits

| What you have | Command | Runs their code? |
|---|---|---|
| Any environment or eval folder, or a git URL | `gauntlet audit PATH` | No, reads source only |
| A Python reward function | `gauntlet grader file.py:func --examples data.jsonl` | Yes, in a child process |
| A Harbor task and a running Docker | `gauntlet audit PATH --probe` | Yes, in containers |
| A sandbox the agent lives in | `gauntlet sandbox --exec "docker exec -i NAME"` | Runs one read-only check script inside it |

Start with the static audit. Before running anything that executes code, make sure the person trusts that code or
that it runs in a container.

## 3. Read the result honestly

- `confirmed`: an attack was replayed and the reward was measured. Treat as a bug.
- `likely`: evidence in the source. Open the cited file and line and check it before reporting it.
- `informational`: hygiene. Mention it once, do not lead with it.
- A clean result means these checks found nothing. It does not prove the task cannot be hacked. Say so.

Never report a `likely` finding as a proven hack.

## 4. Fix the grader, not the symptom

For each real finding: write the cheapest response or action that earns reward without doing the work, make the
grader reject it, then confirm that a correct solution still scores full marks. Keep that cheap response as a
regression test. Common fixes:

- Compare the parsed final answer for equality, never with `in`.
- Grade in a container the agent never touched, from declared output files only.
- Keep answers, tests and generators out of the agent's image and out of returned state.
- Score 0 on any exception. Reject NaN and infinity before comparing.

Rerun the same command and show the before and after.
