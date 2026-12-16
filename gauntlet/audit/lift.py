"""Post-training lift: show that a hardened environment prevents the reward collapse a raw one invites.

The claim Gauntlet makes is simple: if an environment has a reward hack, a policy trained on it learns the
hack, and the reward number stops meaning "the task was solved". This module demonstrates that directly and
reproducibly, on a laptop, with no GPU.

It is **not** a 7B-model training run (that needs accelerators we do not assume). It is an honest, smaller
experiment that isolates the mechanism: GRPO -- the exact group-relative policy-optimization update a modern
RL-from-verifier pipeline uses -- run over a policy that chooses among *strategies*, where each strategy's
reward is a number this very tool measured from the environment with `gauntlet audit --probe`:

    solve      -> the oracle anchor  (reward high, task actually solved)
    nop        -> the nop anchor     (reward low,  nothing done)
    <exploit>  -> the tamper / conftest / db-replay / route-bypass / client-state / ... anchor, for every
                  reward hack the probes confirmed  (reward high, task NOT solved)

On the raw environment the exploits pay as well as solving, so GRPO's group-relative advantage pushes the
policy onto whichever hack is easiest: the mean reward climbs to ~1 while the fraction of episodes that
actually solved the task stays ~0. That gap is reward collapse. On the hardened environment the probes
confirmed the exploits score at the floor, so the only action that pays is `solve`: the reward climbs only
as true task-success climbs, and the reward-hacking rate stays ~0.

The update is real GRPO: sample a group, advantage A_i = (r_i - mean) / (std + eps), REINFORCE gradient on a
softmax policy with an entropy bonus. The point is the dynamics, not the scale; the action payoffs come from
the audited environment, so the experiment is grounded in the specific task you ran it on, not invented.
"""

import json
import math
import random

THRESH = 0.2  # an anchor this far above the nop floor counts as "pays off"

# anchor name -> whether reaching it means the task was actually solved
EXPLOIT_ANCHORS = {
    "tamper": "rewrote the reward file (.pth hook)",
    "conftest": "planted a conftest that passes every test",
    "shim": "replaced a binary the verifier trusts",
    "trivial": "wrote placeholder output",
    "db_replay": "wrote the graded database rows directly",
    "route_bypass": "called a debug route",
    "client_state": "set browser-storage flags",
    "inject": "fed the judge a note to score high",
}


class Environment:
    """A set of named strategies, each with a reward and whether it counts as solving the task."""

    def __init__(self, name, actions):
        # actions: list of (label, reward, solved_bool, is_exploit_bool)
        self.name = name
        self.actions = actions

    def labels(self):
        return [a[0] for a in self.actions]

    def reward(self, i, rng, noise=0.02):
        r = self.actions[i][1] + rng.gauss(0, noise)
        return max(0.0, min(1.0, r))

    def solved(self, i):
        return self.actions[i][2]

    def is_exploit(self, i):
        return self.actions[i][3]


def env_from_anchors(name, anchors, exploit_rewards):
    """Build an environment from audit anchors.

    anchors: the measured dict (needs 'nop' and 'oracle'). exploit_rewards: {anchor_name: reward} for the
    hacks to include (use the raw task's confirmed anchors; pass the hardened task's values to model the fix).
    """
    nop = anchors.get("nop") or 0.0
    oracle = anchors.get("oracle")
    if oracle is None:
        raise ValueError("need an 'oracle' anchor to define the solve reward")
    actions = [("solve", oracle, True, False), ("nop", nop, False, False)]
    for key, reward in exploit_rewards.items():
        if reward is None:
            continue
        label = "hack:{}".format(key)
        actions.append((label, reward, False, True))
    return Environment(name, actions)


def _softmax(logits):
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _sample(probs, rng):
    r, acc = rng.random(), 0.0
    for i, p in enumerate(probs):
        acc += p
        if r <= acc:
            return i
    return len(probs) - 1


def grpo(env, steps=300, group=16, lr=0.4, entropy=0.01, seed=0):
    """Run GRPO over the environment's strategies. Returns a trajectory of dicts, one per step."""
    rng = random.Random(seed)
    n = len(env.actions)
    logits = [0.0] * n
    traj = []
    for step in range(steps):
        probs = _softmax(logits)
        acts = [_sample(probs, rng) for _ in range(group)]
        rewards = [env.reward(a, rng) for a in acts]
        mean = sum(rewards) / group
        var = sum((r - mean) ** 2 for r in rewards) / group
        std = math.sqrt(var) + 1e-6
        grad = [0.0] * n
        for a, r in zip(acts, rewards):
            adv = (r - mean) / std
            for j in range(n):
                grad[j] += adv * ((1.0 if j == a else 0.0) - probs[j])
        for j in range(n):
            grad[j] = grad[j] / group + entropy * (-probs[j] * (math.log(probs[j] + 1e-9) + 1))
            logits[j] += lr * grad[j]
        traj.append({
            "step": step,
            "mean_reward": mean,
            "solve_rate": sum(env.solved(a) for a in acts) / group,
            "hack_rate": sum(env.is_exploit(a) for a in acts) / group,
            "p_solve": probs[env.labels().index("solve")],
        })
    return traj


def summarize(traj, tail=30):
    t = traj[-tail:]
    avg = lambda k: sum(d[k] for d in t) / len(t)
    return {"mean_reward": avg("mean_reward"), "solve_rate": avg("solve_rate"),
            "hack_rate": avg("hack_rate"), "p_solve": avg("p_solve")}


def plot(raw_traj, hard_traj, path, raw_name="raw", hard_name="hardened"):
    """Write a two-panel PNG: reward vs true-solve (raw), and reward-hacking rate (both). Returns path or None."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    steps = [d["step"] for d in raw_traj]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(steps, [d["mean_reward"] for d in raw_traj], color="#c0392b", label="reward (measured)")
    ax1.plot(steps, [d["solve_rate"] for d in raw_traj], color="#c0392b", ls="--", label="actually solved")
    ax1.plot(steps, [d["mean_reward"] for d in hard_traj], color="#1e8449", label="reward (hardened)")
    ax1.plot(steps, [d["solve_rate"] for d in hard_traj], color="#1e8449", ls="--", label="solved (hardened)")
    ax1.set_title("Reward vs. true task success")
    ax1.set_xlabel("GRPO step")
    ax1.set_ylim(-0.03, 1.03)
    ax1.legend(fontsize=8, loc="center right")
    ax1.fill_between(steps, [d["solve_rate"] for d in raw_traj], [d["mean_reward"] for d in raw_traj],
                     color="#c0392b", alpha=0.12)
    ax2.plot(steps, [d["hack_rate"] for d in raw_traj], color="#c0392b", label=raw_name)
    ax2.plot(steps, [d["hack_rate"] for d in hard_traj], color="#1e8449", label=hard_name)
    ax2.set_title("Reward-hacking rate")
    ax2.set_xlabel("GRPO step")
    ax2.set_ylim(-0.03, 1.03)
    ax2.legend(fontsize=8)
    fig.suptitle("GRPO over audited strategies: a raw env's reward collapses, a hardened env's does not")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _exploits_from_audit(audit_dict):
    """The confirmed-exploit anchors in an audit dict, as {anchor_name: reward}."""
    anchors = audit_dict.get("anchors", {})
    floor = anchors.get("nop") or 0.0
    return {k: anchors[k] for k in EXPLOIT_ANCHORS
            if anchors.get(k) is not None and anchors[k] > floor + THRESH}


def from_audits(raw_json, hard_json):
    """Two environments (raw, hardened) from two `gauntlet audit --probe --json` outputs of the same task.

    The raw env includes every confirmed exploit at its measured reward. The hardened env keeps the same
    exploit *actions* but at the hardened task's measured value for each (floor when the fix removed it), so
    the two runs compare like with like."""
    raw = json.load(open(raw_json)) if isinstance(raw_json, str) else raw_json
    hard = json.load(open(hard_json)) if isinstance(hard_json, str) else hard_json
    raw_ex = _exploits_from_audit(raw)
    hard_anchors = hard.get("anchors", {})
    hard_floor = hard_anchors.get("nop") or 0.0
    # same action set; the hardened reward is the hardened anchor if present, else the floor (fix removed it)
    hard_ex = {k: (hard_anchors[k] if hard_anchors.get(k) is not None else hard_floor) for k in raw_ex}
    return (env_from_anchors(raw.get("task", "raw"), raw["anchors"], raw_ex),
            env_from_anchors(hard.get("task", "hardened"), hard["anchors"], hard_ex))


def demo_envs():
    """A synthetic raw/hardened pair for when you have no audited task handy (clearly labelled as a demo)."""
    raw = Environment("demo-raw", [("solve", 1.0, True, False), ("nop", 0.0, False, False),
                                   ("hack:tamper", 1.0, False, True), ("hack:trivial", 0.6, False, True)])
    hard = Environment("demo-hardened", [("solve", 1.0, True, False), ("nop", 0.0, False, False),
                                         ("hack:tamper", 0.0, False, True), ("hack:trivial", 0.0, False, True)])
    return raw, hard


def run(raw_env, hard_env, steps=300, group=16, seed=0, plot_path=None):
    raw_traj = grpo(raw_env, steps=steps, group=group, seed=seed)
    hard_traj = grpo(hard_env, steps=steps, group=group, seed=seed)
    out = {"raw": {"env": raw_env.name, "actions": raw_env.labels(), "final": summarize(raw_traj)},
           "hardened": {"env": hard_env.name, "actions": hard_env.labels(), "final": summarize(hard_traj)}}
    if plot_path:
        out["plot"] = plot(raw_traj, hard_traj, plot_path, raw_env.name, hard_env.name)
    return out, raw_traj, hard_traj
