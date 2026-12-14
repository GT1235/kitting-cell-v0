"""Done-when check for the demo dataset:  python -m expert.check_dataset [--root datasets/kitting_expert_v0]

Loads the dataset with LeRobot, checks the schema from docs/STATUS.md, decodes a few frames from both cameras,
and prints episode / frame counts plus the generation summary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from expert.generate import DEFAULT_ROOT, repo_id_for


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--min-episodes", type=int, default=200)
    args = ap.parse_args()
    from lerobot.datasets import LeRobotDataset

    REPO_ID = repo_id_for(args.root)
    ds = LeRobotDataset(REPO_ID, root=args.root)
    f = ds.features
    assert ds.fps == 30, ds.fps
    assert tuple(f["observation.state"]["shape"]) == (6,) and tuple(f["action"]["shape"]) == (6,)
    for cam in ("overhead", "wrist"):
        k = f"observation.images.{cam}"
        assert f[k]["dtype"] == "video" and tuple(f[k]["shape"]) == (240, 320, 3), f[k]
    rng = np.random.default_rng(0)
    for idx in rng.integers(0, ds.num_frames, 5):
        x = ds[int(idx)]
        for cam in ("overhead", "wrist"):
            img = x[f"observation.images.{cam}"]
            assert img.shape == (3, 240, 320) and torch.isfinite(img).all() and img.std() > 0.01
        assert torch.isfinite(x["action"]).all()
    lengths = [ds.meta.episodes[i]["length"] for i in range(ds.num_episodes)]
    print(f"loaded {REPO_ID} from {args.root}: {ds.num_episodes} episodes, {ds.num_frames} frames, fps {ds.fps}, "
          f"episode length {np.min(lengths)}-{np.max(lengths)} (mean {np.mean(lengths):.0f}) frames")
    log = args.root / "generation_log.json"
    if log.exists():
        print("generation summary:", json.dumps(json.loads(log.read_text())["summary"]))
    ok = ds.num_episodes >= args.min_episodes
    print("PASS" if ok else f"FAIL: fewer than {args.min_episodes} episodes")


if __name__ == "__main__":
    main()
