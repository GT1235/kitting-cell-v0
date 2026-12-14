"""Checks that the DAgger relabeler gives sensible labels, before spending any training compute on them.

    python -m dagger.check_relabel --episodes 10

1. calibrate: expert drives; record the command-vs-measured joint lag (sets DEFAULT_RESYNC_TOL).
2. shadow:    expert drives, a RelabelingExpert shadows it. Its labels should equal the expert's actions
              (if the shadow disagrees on states the expert itself visits, the labels would be wrong).
3. recovery:  the relabeler drives, but a random "bad policy" takes over for 1-2 s bursts (random joint drift,
              random gripper). If following the labels from those off-nominal states completes the task, the
              labels are task-completing, which is the property DAgger needs.
   recovery_expert_ref: the same seeds and bursts with the plain expert driving between bursts: the
              reference for how recoverable those bursts are at all.

No cameras are rendered (privileged state only), so this runs on CPU in a few minutes.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from env import make_env
from expert import ScriptedExpert
from dagger.relabel import RelabelingExpert

from dagger.collect import CHECK_SEED_BASE as SEED_BASE  # training range, clear of demos/rollouts/eval


class _PlainExpertLabeler:
    def __init__(self, env, seed):
        self.x = ScriptedExpert(env)
        self.x.reset(seed)
        self.stats = {}

    def label(self, info):
        return self.x.act(None, info)


def calibrate(episodes: int, condition: str) -> dict:
    env = make_env(condition, render_cameras=False)
    lags, succ, steps = [], 0, 0
    for k in range(episodes):
        obs, info = env.reset(seed=SEED_BASE + k)
        ex = ScriptedExpert(env)
        ex.reset(SEED_BASE + k)
        e = env.unwrapped
        while True:
            a = ex.act(obs, info)
            q = e.data.qpos[e.joint_qadr]
            lags.append(np.max(np.abs(ex.q_cmd - q[:5])))
            obs, _, term, trunc, info = env.step(a)
            steps += 1
            if term or trunc:
                succ += int(info["success"])
                break
    lags = np.array(lags)
    return {"episodes": episodes, "expert_success": succ / episodes, "steps": steps,
            "lag_p50": float(np.percentile(lags, 50)), "lag_p99": float(np.percentile(lags, 99)),
            "lag_p999": float(np.percentile(lags, 99.9)), "lag_max": float(lags.max())}


def shadow(episodes: int, condition: str) -> dict:
    env = make_env(condition, render_cameras=False)
    diffs, resyncs, n = [], 0, 0
    for k in range(episodes):
        obs, info = env.reset(seed=SEED_BASE + 100 + k)
        ex = ScriptedExpert(env)
        ex.reset(SEED_BASE + 100 + k)
        rl = RelabelingExpert(env)
        rl.reset(SEED_BASE + 100 + k)
        while True:
            lab = rl.label(info)
            a = ex.act(obs, info)
            diffs.append(np.max(np.abs(lab - a)))
            obs, _, term, trunc, info = env.step(a)
            n += 1
            if term or trunc:
                break
        resyncs += rl.stats["arm_resync"]
    d = np.array(diffs)
    return {"steps": n, "label_vs_expert_max_abs_p50": float(np.percentile(d, 50)),
            "p99": float(np.percentile(d, 99)), "frac_steps_differ_gt_0.05rad": float(np.mean(d > 0.05)),
            "arm_resyncs": int(resyncs)}


def recovery(episodes: int, condition: str, bursts: int, seed: int = 0, driver: str = "relabeler") -> dict:
    """driver="relabeler": labels from the shadow expert drive between bursts (what DAgger trains on).
    driver="expert": the plain ScriptedExpert drives between bursts, keeping its own internal state: the
    reference for how recoverable the same bursts are at all. Same seeds and same bursts for both."""
    env = make_env(condition, render_cameras=False)
    rng = np.random.default_rng(seed)
    out = {"driver": driver, "episodes": episodes, "success": 0, "placed": [], "stats": {}}
    for k in range(episodes):
        obs, info = env.reset(seed=SEED_BASE + 200 + k)
        if driver == "relabeler":
            rl = RelabelingExpert(env)
            rl.reset(SEED_BASE + 200 + k)
        else:
            rl = _PlainExpertLabeler(env, SEED_BASE + 200 + k)
        e = env.unwrapped
        horizon = int(e.max_sim_seconds * 30)
        starts = sorted(rng.choice(np.arange(30, min(horizon // 2, 900)), size=bursts, replace=False))
        bad_until, drift, grip = -1, None, None
        t = 0
        while True:
            lab = rl.label(info)               # always called: keeps the shadow's state advancing
            if starts and t == starts[0]:
                starts.pop(0)
                bad_until = t + int(rng.integers(30, 60))
                drift = rng.normal(0, 0.012, 5)  # rad / step random drift
                grip = rng.uniform(-0.17, 0.6)
                q_bad = e.data.qpos[e.joint_qadr][:5].copy()
            if t < bad_until:
                q_bad = q_bad + drift
                a = np.concatenate([q_bad, [grip]]).astype(np.float32)
            else:
                a = lab
            obs, _, term, trunc, info = env.step(a)
            t += 1
            if term or trunc:
                break
        out["success"] += int(info["success"])
        out["placed"].append(info["parts_placed"])
        for kk, v in rl.stats.items():
            out["stats"][kk] = out["stats"].get(kk, 0) + v
    out["success_rate"] = out["success"] / episodes
    out["mean_parts_placed"] = float(np.mean(out["placed"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--condition", default="nominal")
    ap.add_argument("--bursts", type=int, default=2, help="bad-policy bursts per recovery episode")
    ap.add_argument("--only", choices=["calibrate", "shadow", "recovery"], default=None)
    args = ap.parse_args()
    res = {}
    for name, fn in [("calibrate", lambda: calibrate(args.episodes, args.condition)),
                     ("shadow", lambda: shadow(args.episodes, args.condition)),
                     ("recovery", lambda: recovery(args.episodes, args.condition, args.bursts)),
                     ("recovery_expert_ref", lambda: recovery(args.episodes, args.condition, args.bursts,
                                                              driver="expert"))]:
        if args.only and not name.startswith(args.only):
            continue
        t0 = time.time()
        res[name] = fn()
        res[name]["wall_s"] = round(time.time() - t0, 1)
        print(name, json.dumps(res[name], default=float), flush=True)


if __name__ == "__main__":
    main()
