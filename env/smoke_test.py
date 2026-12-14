"""Done-when check for env/:  python -m env.smoke_test

Loads the scene, steps 200 random actions (seeded), saves one overhead and one wrist frame, and checks the
observation/info contract from docs/STATUS.md for every condition.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from env import ALL_CONDITIONS, make_env

OUT = Path(__file__).parent / "smoke_out"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    env = make_env("nominal", seed=args.seed)
    obs, info = env.reset(seed=args.seed)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    home = obs["state"].copy()
    for k in range(args.steps):
        # random joint targets around the start pose (uniform over the full range would just slam the arm)
        a = np.clip(home + rng.normal(0, 0.3, 6), env.action_space.low, env.action_space.high).astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(a)
        assert obs["state"].shape == (6,) and obs["state"].dtype == np.float32
        assert obs["overhead"].shape == (240, 320, 3) and obs["overhead"].dtype == np.uint8
        assert obs["wrist"].shape == (240, 320, 3)
        assert np.all(np.isfinite(obs["state"]))
    dt = time.time() - t0
    imageio.imwrite(OUT / "overhead.png", obs["overhead"])
    imageio.imwrite(OUT / "wrist.png", obs["wrist"])
    assert abs(info["sim_time"] - args.steps / 30) < 1e-6, info["sim_time"]
    print(f"stepped {args.steps} random actions in {dt:.1f}s wall ({args.steps / dt:.1f} steps/s with 2 cameras), "
          f"sim_time={info['sim_time']:.2f}s")

    keys = {"sim_time", "success", "parts_placed", "gripper_holding", "parts", "slots", "collision", "grasp_attempted"}
    pkeys = {"id", "name", "type", "pos", "quat", "held", "slot", "correct_slot", "seated", "on_table", "is_distractor"}
    for cond in ALL_CONDITIONS:
        e = make_env(cond, render_cameras=False)
        _, i1 = e.reset(seed=7)
        _, i2 = e.reset(seed=7)
        assert keys <= set(i1), keys - set(i1)
        assert all(pkeys <= set(p) for p in i1["parts"])
        same = all(np.allclose(a["pos"], b["pos"]) for a, b in zip(i1["parts"], i2["parts"]))
        assert same, f"{cond}: reset(seed) not reproducible"
        n_distr = sum(p["is_distractor"] for p in i1["parts"])
        info_r = e.respawn_parts()
        assert keys <= set(info_r)
        print(f"  {cond:16s} ok  parts={len(i1['parts'])} distractors={n_distr} reproducible={same}")
    e = make_env("sensor_noise", overhead_depth=True)
    o, _ = e.reset(seed=3)
    d = o["overhead_depth"]
    assert d.shape == (240, 320) and d.dtype == np.float32 and 0.3 < float(np.median(d)) < 0.5, np.median(d)
    print(f"  overhead_depth ok  median {np.median(d):.3f} m (table ~0.42 m below the camera)")
    print(f"saved {OUT / 'overhead.png'} and {OUT / 'wrist.png'}")
    print("PASS")


if __name__ == "__main__":
    main()
