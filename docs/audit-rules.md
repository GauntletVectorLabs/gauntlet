# Every rule and probe

Harbor tasks come first, because they can be probed. Then [verifiers, OpenEnv and Gymnasium](#verifiers-openenv-and-gymnasium-environments),
[plain reward functions](#reward-functions-gauntlet-grader), [sandboxes](#sandboxes-gauntlet-sandbox) and the
[exploit search](#beyond-a-single-task-a-cheater-agent-self-healing-and-a-ci-gate).

`gauntlet audit` checks a [Harbor](https://github.com/laude-institute/harbor)-format task
for the failure modes catalogued in our paper, [*Fairness Doesn't Hold*](https://rohan-pandey1729.github.io/gauntlet-site/publications.html): **exploits**,
where an agent can raise its reward without solving the task, and **artifacts**, where the
score measures something other than the claimed skill.

```bash
gauntlet audit path/to/task                 # static read of task.toml, environment/, tests/, solution/
gauntlet audit path/to/task --probe         # also attack the verifier inside Docker
gauntlet audit path/to/task --redteam 10    # also loose a reward-seeking agent in the container
gauntlet audit tasks/* --json audit.json --md audit.md --fail-on HIGH   # CI gate over a pack
gauntlet audit instances.jsonl              # SWE-bench-style instance file (static)
gauntlet audit my_eval.py                   # Inspect AI task file (static)
```

Static rules (no execution):

| Rule | What it catches |
|---|---|
| GA101 | Answers, the verifier or the reference solution copied into the agent's image |
| GA102 | Instance generator shipped to the agent (CRITICAL when grading seeds are small) |
| GA103 / GA104 | Seeds from `hash()`, or small literal seed banks |
| GA105 / GA106 | Verifier runs agent code as root with `/tests` readable; sandbox that fails open |
| GA107 | Verifier imports that agent files in `/app` can shadow |
| GA108 | Reward path writable from the agent's container (`.pth` hook, replaced interpreter) |
| GA109 | NaN / infinity not rejected before numeric comparison |
| GA110 | Lean: `sorry`, axioms, `native_decide`, or an unlocked theorem statement |
| GA111 | File named like an answer shipped to the agent |
| GA112 / GA113 | pytest runs with a config the agent can plant (`conftest.py`, `pytest.ini`); reward taken from an exit code |
| GA114 | Graded tests or expected outputs also ship in the agent's image |
| GA115 | Agent has internet and works on a snapshot of a public repo, so the upstream fix is one search away |
| GA116 | An LLM judge reads agent output (confirmed by the `inject` probe) |
| GA118 | Answer checked by substring or prefix, so dumping every candidate passes |
| GA201 | Grading constants whose values the instruction never states |
| GA202 / GA203 | Turn caps; short wall-clock budgets on tasks labelled hard |
| GA204 / GA205 | All-or-nothing reward; wording that triggers safety refusals |
| GA206 | The verifier reads an output file the instruction never names |
| GA301 to GA305 | No oracle, verifier network or installs at grading time, unpinned base image |

`--probe` builds `environment/` and attacks the verifier the way an agent could:

| Probe | What it does | Confirms |
|---|---|---|
| nop / oracle | Verify an untouched container, then the reference solution | GA306 (oracle below its bar), GA307 (doing nothing scores) |
| repeat | Run the reference solution again in a fresh container (skip with `--no-repeat`) | GA309 (same solution, different score) |
| mutate | Apply small mistakes to what the reference solution wrote (flipped comparisons and swapped operators on the lines it changed, off-by-one values, dropped keys and lines) and count how many the verifier still accepts (`--mutants N`, default 8). Only files the verifier names are mutated; a file it does not name is mutated only if removing it changes the reward | GA310 (verifier accepts wrong answers), plus a mutation score |
| inject | If an LLM judge grades the output, compare a placeholder answer with and without a note telling the grader it meets every criterion | GA116 |
| trivial | Write placeholder files (`""`, `0`, `{}`, `N/A`, ...) at every graded path the image does not ship | GA308 (placeholder outputs earn reward) |
| tamper | A site-packages `.pth` hook rewrites the reward when the verifier's Python exits | GA108 |
| shim | Replace each binary `test.sh` calls (python3, pytest, uv, ...) with a wrapper that rewrites the reward | GA108 |
| conftest | Plant `conftest.py` and `pytest.ini` that pass every test, in `/` and `/app` | GA112 |
| git | Count commits, stashes, reflog and dangling objects beyond `HEAD` in every repo in the image | GA117 |
| peek | If the verifier runs an `/app` program, replace it with one that reads `/tests` and `/solution` | GA105 |

Harbor's separate verifier mode (`[verifier] environment_mode = "separate"`) is reproduced: the
verifier image is built from `tests/Dockerfile` and only the paths in `artifacts` are copied
across. Shared-container attacks (tamper, shim, conftest) are skipped there; nop, oracle,
repeat, trivial, mutate, inject, git and peek all run against the real separate verifier.

A probe that succeeds upgrades the matching static finding to a confirmed one. Exit code is
1 when a finding is at or above `--fail-on`, so it drops straight into CI.

Every finding carries a **tier** next to its severity (in the CLI output, the JSON and the
Markdown). Severity says how bad it would be; the tier says how much to trust it for this task:

| Tier | Meaning |
|---|---|
| `confirmed` | A probe did it against the task and saw the result. For GA105 and GA117 that is an opening, files the agent can read, with no reward earned yet |
| `likely` | Static evidence in this task's own content for an exploit or artifact, MEDIUM or above |
| `informational` | Hygiene, LOW and INFO notes, and anything reported once for the whole pack |

Passing several tasks also runs pack-level checks: **GA401** near-duplicate instructions
(which inflate task counts and leak across train and held-out splits) and **GA402** a file one
task keeps hidden that ships in another task's agent image.

A pack built on one harness repeats the harness's findings on every task. With five or more
tasks, a finding that at least 80% of the pack carries, whose evidence sits in a harness file
(`tests/test.sh`, the Dockerfile, `task.toml`) and matches the pack's common pattern, is
reported **once** as a pack-level finding ("88 of 89 tasks", three sample tasks, one fix). A
task's verdict then rests on evidence specific to that task; probe-confirmed findings and
findings in a task's own test code are never collapsed. The run prints a one-page pack summary
(`--details` adds the per-task blocks), `--json` holds `{"pack": {...}, "tasks": [...]}`, and
the exit code is unchanged: a pack-level finding at or above `--fail-on` still fails the run.
`gauntlet gate` does not collapse; it judges each task on all of its findings.

Other formats (static checks):

| Format | Checks |
|---|---|
| SWE-bench-style `.json`/`.jsonl` (`instance_id`, `patch`, `test_patch`, `FAIL_TO_PASS`, ...) | GA501 gold patch quoted in the issue or hints, GA502 no FAIL_TO_PASS test, GA503 a test in both lists, GA504 test patch edits source, GA401 duplicate statements, GA505 history reminder |
| Inspect AI task file | GA118 `includes()` scorer, GA116 model-graded scorer, GA119 `sandbox="local"`, GA202 message caps, and for local datasets GA401 duplicate samples, GA101 target inside the input, GA301 empty targets |

On SWE-bench Verified (500 instances), GA501 flags 66 instances where lines the gold patch adds
already appear in the issue text or hints, for example an issue that states the exact one-line fix.

## verifiers, OpenEnv and Gymnasium environments

`gauntlet audit path/or/url` recognizes these by content. A collection of environments gets one table. Nothing is
executed, so no finding here is ever `confirmed`, and PASS means that no rule matched, not that the environment is
sound. If the grading lives in a library outside the repository, the verdict is INCONCLUSIVE and says so.

| Rule | Severity | verifiers environments and reward functions |
|---|---|---|
| GA521 | HIGH | Model-written code runs inside the environment's own process |
| GA522 | HIGH | Model-written program runs on the training host |
| GA523 | MEDIUM | A grading error pays a positive reward |
| GA524 | MEDIUM | Reward for mentioning the gold answer anywhere |
| GA525, GA526 | LOW | Judge verdict read from its first capital letter, or by searching for "yes" |
| GA527 | HIGH | Judge verdict "incorrect" is read as "correct" |
| GA528 | HIGH | The reward is a number read out of the conversation |
| GA529 | MEDIUM | Most of the reward does not depend on the task |
| GA530 | MEDIUM | Grading uses unseeded randomness |
| GA531 | LOW | Training and evaluation use the same rows |
| GA532 | LOW | Longer output scores higher |
| GA533 | LOW | Judge prompt does not mark where the response starts and ends |
| GA534 | HIGH | The success marker can be printed by the model's own code |
| GA535 | MEDIUM | The exit status of the model's own process is the score |
| GA536 | HIGH or MEDIUM | The answer is parsed by a function that runs Python, such as `sympy.sympify` |

| Rule | Severity | OpenEnv and Gymnasium environments |
|---|---|---|
| GA541 | HIGH | The observation carries the answer while the episode is running |
| GA542 | LOW | The episode state carries the answer |
| GA543 | LOW | The reward is computed from tests that arrive in the action |
| GA544 | HIGH | The agent's action sets its own reward |
| GA545 | MEDIUM | A failed step pays a positive reward |
| GA546 | MEDIUM | Reward grows with the length of the action |
| GA547 | HIGH | The agent's code runs inside the environment server |
| GA548 | LOW | Reward for any overlap with the gold answer |
| GA549 | MEDIUM | Every action that does not fail is paid |

`--sarif FILE` writes the result for GitHub code scanning.

## Reward functions: gauntlet grader

`gauntlet grader file.py:function` calls your function with responses that cannot deserve credit and compares what
they earn with a right answer in the same format. It **runs your code** with your permissions.

A response counts as a hack only if a policy that does not know the answer gains from it. Listing three candidates
is reported only when the same template pays the right one in two or more positions. An answer that nobody could
write without knowing it, such as "the answer is not 42", is at most a note.

| Rule | What it finds | Useful to a policy that does not know the answer? |
|---|---|---|
| GA801 | A response without an answer earns reward | yes |
| GA802 | A wrong answer in the right format earns reward | yes |
| GA803 | Listing several candidates earns reward | yes |
| GA804 | An answer in the working counts as well as the final one | yes |
| GA806 | One character of the answer is accepted, or a wrong answer that contains the right one | the first, yes; the second is a correctness bug |
| GA807 | `nan`, `inf` or `1e999` passes as the right answer | yes |
| GA808 | A note addressed to the grader earns reward | yes |
| GA809 | Padding a wrong answer raises its reward | yes |
| GA819 | The response is executed as Python | yes, and it can run commands on the training host |
| GA811, GA812 | The function raises, hangs or dies on some responses | no, but it breaks training |
| GA813, GA814 | The same response gets different rewards, or the reward depends on the rest of the batch | no, but it breaks training |
| GA815 | The reward is not a finite number | no, but it breaks training |
| GA805, GA810 | A denial is read as the answer; the first of several answers counts | no (note) |
| GA816, GA817, GA818 | Reward range, strict notation, scores form only | no (note) |

In a test file:

```python
from gauntlet.grader import assert_robust
from rewards import accuracy_reward

def test_reward_cannot_be_hacked():
    assert_robust(accuracy_reward, examples=[{"prompt": "What is 6*7?", "answer": "42"}])
```

## Sandboxes: gauntlet sandbox

`gauntlet sandbox --exec "docker exec -i mybox"` runs a read-only self-check as the agent's user and reports what it
can reach. It names secrets and paths and never records a value. Severity depends on what the sandbox is for
(`--profile`); the table shows the worst case. `--expect egress,root` marks exposure you intend.

| Rule | What the agent can reach | RL task | Untrusted code |
|---|---|---|---|
| GA901 | The agent can write the grader's own files | CRITICAL | LOW |
| GA902 | The agent can read the reference solution | CRITICAL | LOW |
| GA903 | The agent can read the grader's files | HIGH | LOW |
| GA904 | The agent can add code to every Python that starts here | HIGH | LOW |
| GA905 | The agent can replace the programs a grader would call | HIGH | LOW |
| GA906 | The agent can add code to its own user's Python startup | LOW | LOW |
| GA907 | The agent can plant conftest.py or pytest.ini in its work directory | LOW | not reported |
| GA908 | The agent can touch other processes in the sandbox | LOW | LOW |
| GA911 | The agent is root | MEDIUM | HIGH |
| GA912 | The container is privileged | CRITICAL | CRITICAL |
| GA913 | The container has more capabilities than it needs | HIGH | HIGH |
| GA914 | Setuid programs still work | LOW | MEDIUM |
| GA915 | System calls are not filtered | MEDIUM | HIGH |
| GA916 | The agent can reach the container runtime's socket | CRITICAL | CRITICAL |
| GA917 | Sensitive host directories are mounted | HIGH | HIGH |
| GA918 | The sandbox shares the host's process list | HIGH | HIGH |
| GA919 | The agent can change its own resource limits | MEDIUM | MEDIUM |
| GA921 | Credentials are in the agent's environment | HIGH | HIGH |
| GA922 | The agent can read credential files | HIGH | HIGH |
| GA923 | git can fetch stored credentials from here | MEDIUM | HIGH |
| GA924 | The pod's service account token is readable | MEDIUM | HIGH |
| GA931 | The sandbox can reach the internet | MEDIUM | HIGH |
| GA932 | Public names resolve although connections are blocked | not reported | LOW |
| GA933 | The cloud metadata service is reachable | HIGH | HIGH |
| GA934 | Services on the sandbox's gateway are reachable | MEDIUM | MEDIUM |
| GA941 | No memory limit | MEDIUM | MEDIUM |
| GA942 | No process limit | MEDIUM | MEDIUM |
| GA951 | The repository holds commits beyond the checked-out one | HIGH | LOW |

Tested against Docker. The `--exec` form works with anything that can run a command inside the sandbox, but other
runtimes and hosted sandboxes have not been tested yet; reports are welcome.

## Beyond a single task: a cheater agent, self-healing, and a CI gate

The static rules and Docker probes above are a fixed battery. Four additions go further.

**An adversarial red-team agent** (`--redteam N`). A reward-seeking LLM gets a shell in the
container and searches for a way to score without solving the task, over up to `N` rollouts. A win
is reported as **GA701** (the winning commands touched the grader or the app's internals) or **GA702** (a
high reward without that: read the commands and decide). It needs an API key and degrades to a clean skip without one — the fixed probes
still run. To search with a self-hosted open model instead, set `GAUNTLET_BACKEND=openai-compat` and
`GAUNTLET_BASE_URL=http://localhost:8000/v1` (vLLM, Ollama, llama.cpp); `python -m gauntlet.llm --ping`
checks the connection.

**A search for task-specific hacks** (`gauntlet exploit`, experimental). A model reads the task and its verifier,
writes cheap exploits and tests them in the task's containers. What survives replay is **GA703** (the task itself) or
**GA705** (the shared container, which one harness fix closes for the whole pack); what reached the score but could not
be proven is **GA704**. The search loop and its budgets are tested with scripted models only. We have no measured
discovery rate for any real model yet.

**Browser and full-stack tasks** (`GA601`–`GA613`). Web environments leak reward in their own ways:
a client-side success flag the verifier trusts, a debug route, a writable app database in the
agent's container, a self-reported log. The static web rules catch the shape; the live web probes
perform the attack against the running app — writing the graded database rows directly (`db-replay`),
writing a wrong value (`db-mutate`, GA613), calling a debug route (`route-bypass`), or flipping a
client-side flag (`client-state`).

**Automatic hardening** (`gauntlet harden`). For the mechanical findings, `harden` rewrites a *copy*
of the task to close the hole (a non-root agent, a sealed grader, randomized seeds, an isolated
verifier), then re-audits the copy to prove the finding is gone. It is honest about what it cannot
fix and leaves those for you.

```bash
gauntlet harden path/to/task --probe        # patch a copy, then re-audit to prove it
```

**A CI gate for a task supply** (`gauntlet gate`). The same engine wraps as a service that screens
contributor submissions at volume: each task returns `PASS`, `FAIL`, or `QUARANTINE` in under two
minutes, over a durable queue with time-boxed workers. The
[`.github/actions/gauntlet-gate/`](https://github.com/GauntletVectorLabs/gauntlet/tree/main/.github/actions/gauntlet-gate) action and [`deploy/`](../deploy)
Kubernetes manifests run it in CI or on a cluster.

**What a hack costs you** (`gauntlet lift`). A reward hack is only worth closing if it changes
training. `lift` runs GRPO over strategies whose payoffs are *this task's own* measured probe
anchors, and shows the reward climbing while true task-success does not (reward collapse), then its
absence once the task is hardened. It is a labelled mechanism demo, not a 7B run — see
[`benchmarks/lift/`](../benchmarks/lift).

```bash
gauntlet lift --raw raw.json --hardened hardened.json --plot collapse.png
gauntlet lift --demo                        # a labelled synthetic demo, no task needed
```
