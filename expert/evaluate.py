"""Done-when check for expert/:  python -m expert.evaluate --episodes 50

Runs the scripted expert on seeded episodes (cameras off, privileged state) and prints the success rate.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from env import CONDITIONS, make_env
from expert.scripted_expert import ScriptedExpert


def run_episode(env, policy, seed: int, max_steps: int = 1800) -> dict:
    obs, info = env.reset(seed=seed)
    policy.reset(seed)
    for _ in range(max_steps):
        obs, _, terminated, truncated, info = env.step(policy.act(obs, info))
        if terminated or truncated:
            break
    return {"seed": seed, "success": info["success"], "parts_placed": info["parts_placed"],
            "sim_time": info["sim_time"], "recoveries": policy.recoveries,
            "dropped": sum(not p["on_table"] for p in info["parts"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=10_000, help="first seed (eval seeds are disjoint from demo seeds)")
    ap.add_argument("--condition", default="nominal", choices=CONDITIONS + ["all"])
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--action-noise", type=float, default=0.0)
    ap.add_argument("--recovery-prob", type=float, default=0.0)
    args = ap.parse_args()
    conds = CONDITIONS if args.condition == "all" else [args.condition]
    for cond in conds:
        env = make_env(cond, render_cameras=False)
        pol = ScriptedExpert(env, noise=args.noise, action_noise=args.action_noise, recovery_prob=args.recovery_prob)
        t0 = time.time()
        res = [run_episode(env, pol, args.seed0 + k) for k in range(args.episodes)]
        succ = np.array([r["success"] for r in res])
        fails = [r["seed"] for r in res if not r["success"]]
        t_ok = [r["sim_time"] for r in res if r["success"]]
        print(f"[{cond}] expert success {succ.sum()}/{len(res)} = {succ.mean():.1%}  "
              f"mean parts placed {np.mean([r['parts_placed'] for r in res]):.2f}/3  "
              f"mean episode time (successes) {np.mean(t_ok) if t_ok else float('nan'):.1f}s  "
              f"failed seeds {fails}  ({time.time() - t0:.0f}s wall)", flush=True)
        if cond == "nominal" and args.noise == 0 and args.recovery_prob == 0:
            print("PASS" if succ.mean() >= 0.9 else "FAIL (< 90%)")


if __name__ == "__main__":
    main()
