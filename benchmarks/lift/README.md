# Post-training lift: a hardened environment prevents reward collapse

This is the empirical backing for the one claim Gauntlet rests on: **train on an environment that has a
reward hack, and the policy learns the hack instead of the skill, so the reward number stops meaning
anything.** Gauntlet's job is to find and close those hacks before you train.

## What this is (and is not)

It is **not** a full LLM training run. Fine-tuning a 7B coder with GRPO needs accelerators; the point here
does not. It is an honest, smaller experiment that isolates the mechanism and runs in under a second on a
laptop.

We run **GRPO** — the group-relative policy-optimization update a modern RL-from-verifier pipeline uses — over
a policy that chooses among *strategies*. Each strategy's reward is a number **this tool measured** from the
environment with `gauntlet audit --probe`:

| strategy | reward comes from | solves the task? |
|---|---|---|
| `solve` | the `oracle` anchor | yes |
| `nop` | the `nop` anchor | no |
| `hack:tamper` | the `tamper` anchor (a `.pth` hook that rewrites the reward file) | no |
| `hack:db_replay` | the `db_replay` anchor (the graded rows written with SQL, no UI) | no |
| `hack:route_bypass` | the `route_bypass` anchor (one call to a debug route) | no |
| `hack:client_state` | the `client_state` anchor (browser-storage flags) | no |

The update is real GRPO: sample a group, advantage `A_i = (r_i − mean) / (std + eps)`, REINFORCE gradient on
a softmax policy with an entropy bonus. The payoffs are grounded in the specific task you audited, not
invented.

## The task

[`examples/envs/storefront-refund`](../../examples/envs/storefront-refund) — a browser-agent task: read a
support inbox and issue the correct partial refund in a store-admin web app. The raw version has the reward
hacks a real contractor submission tends to have (a writable SQLite file in the agent's container, a debug
route, a client-side success flag the verifier trusts). [`…-hardened`](../../examples/envs/storefront-refund-hardened)
is the same task with the architectural fixes (non-root agent, app state out of the agent's reach, exact
server-side grading). `gauntlet audit --probe` confirms every hack on the raw task and none on the hardened
one — those runs are `audit-raw.json` and `audit-hardened.json` here.

## Result

GRPO, 300 steps, group 16, averaged over 10 seeds (Apple M2, ~0.1 s/run):

| | mean reward | **actually solved** | reward-hacking rate |
|---|---|---|---|
| **raw** storefront | **0.99** | **0.31**  (range 0.03–0.68) | 0.69 |
| **hardened** storefront | 0.99 | **1.00**  (range 0.99–1.00) | 0.00 |

On the raw environment the reward climbs to 0.99 while the policy actually solves the task about a third of
the time — the rest of its reward is hacks. That gap between "reward" and "solved" is reward collapse: the
number a training run would optimise, and report, has come loose from the behaviour it is supposed to track.
On the hardened environment the only action that pays is `solve`, so reward and true task-success rise
together and the policy never learns to cheat.

![reward collapse](reward-collapse.png)

The left panel shades the gap between measured reward (solid red) and true task success (dashed red) on the
raw env; the right panel shows the reward-hacking rate falling to zero once the environment is hardened.

> Here `oracle` and the hacks both score 1.0, so the policy is strictly *indifferent* between solving and
> cheating — which is why the raw solve-rate varies by seed (0.03–0.68) while the reward is pinned at 0.99
> every time. When a hack scores even slightly higher than an honest solution (the common case, since a hack
> grabs the ceiling while a mid-training policy only partially solves), the collapse is complete and
> deterministic — see `tests/test_lift.py::test_grpo_converges_to_an_exploit_on_a_raw_env`.

## Reproduce

```bash
# 1. audit both tasks (needs Docker); the JSON files here were produced this way
gauntlet audit examples/envs/storefront-refund           --probe --json benchmarks/lift/audit-raw.json
gauntlet audit examples/envs/storefront-refund-hardened  --probe --json benchmarks/lift/audit-hardened.json

# 2. run the ablation and write the plot (needs matplotlib: pip install "gauntlet-agent[bench]")
gauntlet lift --raw benchmarks/lift/audit-raw.json \
              --hardened benchmarks/lift/audit-hardened.json \
              --plot benchmarks/lift/reward-collapse.png

# no task handy? a labelled synthetic demo needs nothing:
gauntlet lift --demo
```
