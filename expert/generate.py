"""Generate expert demos as a LeRobotDataset (schema: docs/STATUS.md).

    python -m expert.generate --num-demos 200                 # -> datasets/kitting_expert_v0
    python -m expert.generate --num-demos 4 --workers 1 --root /tmp/kit_small   # quick test
    python -m expert.generate --num-demos 200 --part-set industrial --start-id 200000 \
        --root datasets/kitting_expert_industrial_v0       # industrial parts (bolt / nut / coupler)

Mix: most demos use DART-style correlated action noise + small waypoint noise; a fraction are recovery
episodes (deliberate offset grasps / mid-carry drops that the expert recovers from). The *executed* action is
noisy but the *recorded* action is the expert's clean intended action for the visited state. Only successful
episodes are kept. Work is split over worker processes, each writing a shard; shards are then aggregated.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO_ID = "local/kitting_expert_v0"
DEFAULT_ROOT = Path("datasets/kitting_expert_v0")
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAMERAS = ("overhead", "wrist")
TAIL_FRAMES = 15          # frames kept after success (arm settles; teaches the policy to stop)


def repo_id_for(root: Path) -> str:
    """local/<folder name>: local/kitting_expert_v0 for the default root."""
    return f"local/{Path(root).name}"


def features(h: int, w: int) -> dict:
    f = {f"observation.images.{c}": {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
         for c in CAMERAS}
    f["observation.state"] = {"dtype": "float32", "shape": (6,), "names": JOINT_NAMES}
    f["action"] = {"dtype": "float32", "shape": (6,), "names": JOINT_NAMES}
    return f


def episode_plan(k: int, recovery_frac: float) -> dict:
    """Deterministic per-demo settings from the demo index."""
    rng = np.random.default_rng(k)
    recovery = rng.random() < recovery_frac
    return {"seed": k, "noise": 0.0, "action_noise": 0.02, "recovery_prob": 0.6 if recovery else 0.0,
            "kind": "recovery" if recovery else "noisy"}


def worker(args) -> dict:
    import os
    os.environ.setdefault("LP_NUM_THREADS", "1")   # one software-GL thread per worker (Mesa llvmpipe)
    shard_idx, n_workers, quota, start_id, recovery_frac, root, h, w, max_steps, vcodec, part_set = args
    repo_id = repo_id_for(Path(root))
    from env import TASK, make_env  # noqa: import inside worker (sets MUJOCO_GL before mujoco loads)
    from expert.scripted_expert import ScriptedExpert
    from lerobot.datasets import LeRobotDataset

    shard_root = Path(root).parent / f"_{Path(root).name}_shard{shard_idx}"
    if shard_root.exists():
        shutil.rmtree(shard_root)
    from lerobot.configs.video import RGBEncoderConfig
    ds = LeRobotDataset.create(repo_id=f"{repo_id}_shard{shard_idx}", fps=30, features=features(h, w),
                               root=shard_root, robot_type="so101_sim", use_videos=True,
                               rgb_encoder=RGBEncoderConfig(vcodec=vcodec))
    env = make_env("nominal", image_size=(h, w), part_set=part_set)
    log = []
    kept, k = 0, start_id + shard_idx
    while kept < quota:
        plan = episode_plan(k, recovery_frac)
        pol = ScriptedExpert(env, noise=plan["noise"], action_noise=plan["action_noise"],
                             recovery_prob=plan["recovery_prob"])
        obs, info = env.reset(seed=plan["seed"])
        pol.reset(plan["seed"])
        t_sim = time.time()
        frames, tail = [], None
        for _ in range(max_steps):
            a_exec = pol.act(obs, info)
            frames.append({"observation.images.overhead": obs["overhead"], "observation.images.wrist": obs["wrist"],
                           "observation.state": obs["state"], "action": pol.last_clean_action.astype(np.float32),
                           "task": TASK})
            obs, _, term, trunc, info = env.step(a_exec)
            if term and tail is None:
                tail = TAIL_FRAMES
            if tail is not None:
                tail -= 1
                if tail <= 0:
                    break
            if trunc:
                break
        ok = info["success"]
        t_sim, t_enc = time.time() - t_sim, time.time()
        if ok:
            for fr in frames:
                ds.add_frame(fr)
            ds.save_episode(parallel_encoding=False)   # workers are already parallel
            kept += 1
        log.append({"demo": k, "kind": plan["kind"], "success": bool(ok), "frames": len(frames),
                    "recoveries": pol.recoveries})
        print(f"[shard {shard_idx}] demo {k} {plan['kind']:8s} success={ok} frames={len(frames)} "
              f"recoveries={pol.recoveries} sim+render {t_sim:.0f}s encode {time.time() - t_enc:.0f}s", flush=True)
        k += n_workers
        if k > start_id + 50 * (quota + 5) * n_workers:
            raise RuntimeError("expert keeps failing; aborting shard")
    ds.finalize()
    return {"shard_root": str(shard_root), "repo_id": f"{repo_id}_shard{shard_idx}", "log": log}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-demos", type=int, default=200, help="number of successful demos to keep")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--recovery-frac", type=float, default=0.3)
    ap.add_argument("--image-size", type=int, nargs=2, default=[240, 320])
    ap.add_argument("--max-steps", type=int, default=900, help="30 s cap; failed demos are dropped anyway")
    ap.add_argument("--vcodec", default="h264", help="video codec (h264 encodes ~much faster than LeRobot's "
                    "default libsvtav1 on CPU; both decode with torchcodec/pyav)")
    ap.add_argument("--part-set", default="blocks", choices=["blocks", "industrial"])
    ap.add_argument("--start-id", type=int, default=100_000,
                    help="first demo seed. Training seeds (demos, DAgger) must stay < 1,000,000; eval uses >= 1,000,000 "
                    "(eval/splits.py). Demos default to 100,000+")
    args = ap.parse_args()
    t0 = time.time()
    h, w = args.image_size
    # Each worker takes demo ids start+i, start+i+W, ... and keeps going until it has its quota of successes.
    quotas = [args.num_demos // args.workers + (1 if i < args.num_demos % args.workers else 0)
              for i in range(args.workers)]
    jobs = [(i, args.workers, quotas[i], args.start_id, args.recovery_frac, str(args.root), h, w, args.max_steps,
             args.vcodec, args.part_set) for i in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(worker, jobs))

    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.aggregate import aggregate_datasets

    if args.root.exists():
        shutil.rmtree(args.root)
    repo_id = repo_id_for(args.root)
    aggregate_datasets(repo_ids=[r["repo_id"] for r in results], aggr_repo_id=repo_id,
                       roots=[Path(r["shard_root"]) for r in results], aggr_root=args.root)
    for r in results:
        shutil.rmtree(r["shard_root"], ignore_errors=True)
    ds = LeRobotDataset(repo_id, root=args.root)
    log = sorted((e for r in results for e in r["log"]), key=lambda e: e["demo"])
    ok = [e for e in log if e["success"]]
    summary = {
        "repo_id": repo_id, "part_set": args.part_set, "start_id": args.start_id,
        "episodes_kept": ds.num_episodes, "frames": ds.num_frames, "attempted": len(log),
        "expert_success_rate_with_noise": len(ok) / len(log),
        "recovery_episodes_kept": sum(e["kind"] == "recovery" for e in ok),
        "episodes_with_recoveries": sum(e["recoveries"] > 0 for e in ok),
        "wall_s": round(time.time() - t0, 1),
    }
    (args.root / "generation_log.json").write_text(json.dumps({"summary": summary, "episodes": log}, indent=1))
    print(json.dumps(summary, indent=1))
    if ds.num_episodes < args.num_demos:
        print(f"WARNING: only {ds.num_episodes} successful demos (< {args.num_demos}); rerun with --start-id")


if __name__ == "__main__":
    main()
