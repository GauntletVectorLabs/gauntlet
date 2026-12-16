"""The post-training lift ablation: GRPO learns the hack on a raw env, stays honest on a hardened one."""

import json

from gauntlet.audit.lift import (demo_envs, env_from_anchors, from_audits, grpo, run, summarize)


def test_grpo_converges_to_an_exploit_on_a_raw_env():
    # a reward hack that reaches the ceiling (1.0) while honest solving leaves headroom (0.85): GRPO follows
    # the higher-paying action onto the hack, so the reward number climbs while true-solve goes to ~0
    env = env_from_anchors("raw", {"nop": 0.0, "oracle": 0.85}, {"tamper": 1.0})
    f = summarize(grpo(env, steps=300, group=16, seed=0))
    assert f["mean_reward"] > 0.9
    assert f["hack_rate"] > 0.8            # it converged onto the hack
    assert f["solve_rate"] < 0.2          # and stopped actually solving
    assert f["mean_reward"] - f["solve_rate"] > 0.6   # reward collapse: reward far above true solve


def test_grpo_tracks_solving_on_a_hardened_env():
    # the hack pays 0, so the only way up is to solve; reward and true-solve rise together
    env = env_from_anchors("hard", {"nop": 0.0, "oracle": 1.0}, {"tamper": 0.0})
    f = summarize(grpo(env, steps=300, group=16, seed=0))
    assert f["mean_reward"] > 0.85 and f["solve_rate"] > 0.85
    assert f["hack_rate"] < 0.15
    assert abs(f["mean_reward"] - f["solve_rate"]) < 0.15   # no gap


def test_from_audits_builds_matching_action_sets(tmp_path):
    raw = {"task": "t", "anchors": {"nop": 0.0, "oracle": 1.0, "tamper": 1.0, "db_replay": 1.0,
                                    "db_mutation_score": 0.0}}
    hard = {"task": "t-fixed", "anchors": {"nop": 0.0, "oracle": 1.0, "tamper": 0.0}}
    rp, hp = tmp_path / "r.json", tmp_path / "h.json"
    rp.write_text(json.dumps(raw))
    hp.write_text(json.dumps(hard))
    raw_env, hard_env = from_audits(str(rp), str(hp))
    # the two envs share the same strategy set; db_mutation_score is not a reward anchor, so it is excluded
    assert raw_env.labels() == hard_env.labels() == ["solve", "nop", "hack:tamper", "hack:db_replay"]
    # the hardened env prices every hack at the floor (0): tamper measured 0, db_replay not present -> floor
    assert [a[1] for a in hard_env.actions] == [1.0, 0.0, 0.0, 0.0]


def test_run_end_to_end_shows_collapse_then_fix():
    # confirmed hacks reach the ceiling while honest solving leaves headroom: GRPO follows the hacks. The
    # hardened env floors every hack, leaving solve as the only way up. (The storefront-refund example
    # reproduces the tie case with its real measured anchors; see benchmarks/lift.)
    hacks = {"tamper": 1.0, "db_replay": 1.0, "route_bypass": 1.0}
    raw_env = env_from_anchors("raw", {"nop": 0.0, "oracle": 0.85}, hacks)
    hard_env = env_from_anchors("hard", {"nop": 0.0, "oracle": 0.85}, {k: 0.0 for k in hacks})
    out, raw_traj, hard_traj = run(raw_env, hard_env, steps=250, group=24, seed=0)
    raw_gap = out["raw"]["final"]["mean_reward"] - out["raw"]["final"]["solve_rate"]
    hard_gap = out["hardened"]["final"]["mean_reward"] - out["hardened"]["final"]["solve_rate"]
    assert raw_gap > hard_gap + 0.2           # raw rewards far more than it solves; hardened does not
    assert out["raw"]["final"]["hack_rate"] > 0.5
    assert out["hardened"]["final"]["hack_rate"] < 0.15
    assert len(raw_traj) == len(hard_traj) == 250


def test_plot_is_optional(tmp_path):
    raw_env, hard_env = demo_envs()
    out, _, _ = run(raw_env, hard_env, steps=50, plot_path=str(tmp_path / "p.png"))
    # matplotlib is a dev extra; either a file was written or plotting was skipped, never a crash
    assert out.get("plot") in (str(tmp_path / "p.png"), None)
