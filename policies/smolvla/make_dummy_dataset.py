"""Tiny synthetic LeRobotDataset in the docs/STATUS.md schema (noise data, testing only).

Same layout `expert/` writes: two 240x320 video cameras (`overhead`, `wrist`), `observation.state` and
`action` float32[6], fps 30, one task string per frame. Enough episodes to test the demo-count sweep's
episode subsets.

    python -m policies.smolvla.make_dummy_dataset --root /tmp/smolvla_dummy --episodes 8
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from policies.smolvla.instructions import instruction

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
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


def build(root: Path, repo_id: str, episodes: int, frames: int, height: int, width: int, seed: int, task: str):
    from lerobot.datasets import LeRobotDataset

    if root.exists():
        shutil.rmtree(root)
    rng = np.random.default_rng(seed)
    ds = LeRobotDataset.create(
        repo_id=repo_id,
        fps=30,
        features=build_features(height, width),
        root=root,
        robot_type="so101_sim",
        use_videos=True,
    )
    for _ in range(episodes):
        q = rng.uniform(-0.5, 0.5, size=6).astype(np.float32)
        for _ in range(frames):
            target = (q + rng.normal(0, 0.02, size=6)).astype(np.float32)
            frame = {
                f"observation.images.{cam}": rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
                for cam in CAMERAS
            }
            frame["observation.state"] = q.copy()
            frame["action"] = target
            frame["task"] = task
            ds.add_frame(frame)
            q = target
        ds.save_episode()
    ds.finalize()
    return ds


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--repo-id", default="local/smolvla_dummy")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--frames", type=int, default=20)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--task", default=instruction())
    a = p.parse_args()
    build(a.root, a.repo_id, a.episodes, a.frames, a.height, a.width, a.seed, a.task)
    print(f"wrote {a.episodes} episodes x {a.frames} frames to {a.root}")


if __name__ == "__main__":
    main()
