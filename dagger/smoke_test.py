"""End-to-end code test for dagger/ on CPU (a few minutes). NOT a training run: the ACT model is a tiny
throwaway trained for 20 CPU steps only so there is a real checkpoint to roll out. Real training is on the
DGX Spark GPU (see dagger/README.md).

    python -m dagger.smoke_test

1. base dataset: 2 real expert demos from `expert.generate` (seeds 80,000+), the same writer as the real base
2. tiny ACT, 20 CPU steps, via the shared policies/act/train_cmd command
3. python -m dagger.run_round on it: 2 short DAgger rollouts + matched control + aggregation
4. reload both aggregated datasets with LeRobot and check counts, schema, and that frames decode
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", type=Path, default=Path(tempfile.gettempdir()) / "dagger_smoke")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    work = args.workdir
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    print("[1/4] base dataset: 2 expert demos via expert.generate")
    base = work / "base"
    subprocess.run([sys.executable, "-m", "expert.generate", "--num-demos", "2", "--workers", "1",
                    "--root", str(base), "--start-id", "80000"], check=True)

    print("[2/4] tiny ACT, 20 CPU steps (code test only)")
    from policies.act.train_cmd import build_train_cmd

    ckpt = work / "act_tiny"
    cmd = build_train_cmd(dataset_repo_id="local/kitting_expert_v0", dataset_root=str(base), output_dir=str(ckpt),
                          job_name="dagger_smoke", steps=20, batch_size=4, save_freq=20, device="cpu",
                          num_workers=0, log_freq=10, tiny=True)
    subprocess.run(cmd, check=True)

    print("[3/4] dagger.run_round")
    out = work / "datasets"
    subprocess.run([sys.executable, "-m", "dagger.run_round", "--checkpoint", str(ckpt),
                    "--base-dataset", str(base), "--base-repo-id", "local/kitting_expert_v0", "--out-root", str(out),
                    "--name", "smoke", "--episodes", "2", "--max-frames-per-episode", "90", "--device", "cpu",
                    "--tiny-train-cmd", "--train-steps", "20"], check=True)

    print("[4/4] reload + checks")
    from lerobot.datasets import LeRobotDataset

    man = json.loads((out / "smoke_manifest.json").read_text())
    assert man["dagger_new"]["frames"] == man["control_new"]["frames"] == 180, man
    sizes = {}
    for arm in ("dagger", "control"):
        ds = LeRobotDataset(f"local/smoke_{arm}", root=out / f"smoke_{arm}")
        assert ds.num_episodes == man["aggregated"][arm]["episodes"]
        assert ds.num_frames == man["aggregated"][arm]["frames"]
        for i in (0, ds.num_frames - 1):
            it = ds[i]
            assert tuple(it["observation.images.overhead"].shape) == (3, 240, 320)
            assert tuple(it["observation.images.wrist"].shape) == (3, 240, 320)
            assert it["observation.state"].shape == (6,) and it["action"].shape == (6,)
            assert np.isfinite(it["action"].numpy()).all()
        sizes[arm] = (ds.num_episodes, ds.num_frames)
        print(f"  smoke_{arm}: {ds.num_episodes} episodes, {ds.num_frames} frames, frames decode OK")
    assert sizes["dagger"][1] == sizes["control"][1], sizes
    for arm in ("dagger_new", "control_new", "dagger", "control"):
        log = json.loads((out / f"smoke_{arm}" / "generation_log.json").read_text())
        seeds = [e["seed"] for e in log["episodes"]]
        assert seeds and all(0 <= s <= 999_999 for s in seeds), (arm, seeds)
    print("  generation_log.json seeds present and in the training range")
    print(f"  new frames matched: {man['dagger_new']['frames']} dagger vs {man['control_new']['frames']} control")

    if not args.keep:
        shutil.rmtree(work)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
