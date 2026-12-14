"""Build a tiny synthetic LeRobotDataset that matches the kitting-cell contract.

Only for CPU smoke-testing the Diffusion Policy training command and wrapper; the data is noise.
Copied from policies/act/ so this workstream does not import another workstream's folder.
Feature layout is the dataset contract in docs/STATUS.md (what expert/ writes):
  observation.images.overhead, observation.images.wrist : video 240x320x3
  observation.state : float32[6] joint positions (rad)
  action            : float32[6] absolute joint position targets (rad)

  python -m policies.diffusion.make_dummy_dataset --root /tmp/kitting_dummy
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]
CAMERAS = ("overhead", "wrist")


def build_features(height: int, width: int) -> dict:
    features = {
        f"observation.images.{cam}": {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        }
        for cam in CAMERAS
    }
    features["observation.state"] = {"dtype": "float32", "shape": (6,), "names": JOINT_NAMES}
    features["action"] = {"dtype": "float32", "shape": (6,), "names": JOINT_NAMES}
    return features


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--repo-id", default="local/kitting_dummy")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--frames", type=int, default=40)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    from lerobot.datasets import LeRobotDataset

    if args.root.exists():
        shutil.rmtree(args.root)
    rng = np.random.default_rng(args.seed)
    ds = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        features=build_features(args.height, args.width),
        root=args.root,
        robot_type="so101_sim",
        use_videos=True,
    )
    for _ in range(args.episodes):
        q = rng.uniform(-0.5, 0.5, size=6).astype(np.float32)
        for _ in range(args.frames):
            target = (q + rng.normal(0, 0.02, size=6)).astype(np.float32)
            frame = {
                f"observation.images.{cam}": rng.integers(0, 256, (args.height, args.width, 3), dtype=np.uint8)
                for cam in CAMERAS
            }
            frame["observation.state"] = q.copy()
            frame["action"] = target
            frame["task"] = "kit the parts into the tray"
            ds.add_frame(frame)
            q = target
        ds.save_episode()
    ds.finalize()
    print(f"wrote {args.episodes} episodes x {args.frames} frames to {args.root}")


if __name__ == "__main__":
    main()
