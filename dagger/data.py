"""LeRobotDataset I/O for dagger/: the schema from docs/STATUS.md, a streaming episode writer, aggregation."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from env import TASK

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAMERAS = ("overhead", "wrist")
FPS = 30
ROBOT_TYPE = "so101_sim"


def build_features(height: int = 240, width: int = 320) -> dict:
    feats = {f"observation.images.{c}": {"dtype": "video", "shape": (height, width, 3),
                                         "names": ["height", "width", "channels"]} for c in CAMERAS}
    feats["observation.state"] = {"dtype": "float32", "shape": (6,), "names": JOINT_NAMES}
    feats["action"] = {"dtype": "float32", "shape": (6,), "names": JOINT_NAMES}
    return feats


class EpisodeWriter:
    """Streams (obs, action) frames into a new LeRobotDataset at `root` (deleted first if it exists)."""

    def __init__(self, root: Path, repo_id: str, image_size=(240, 320)):
        from lerobot.datasets import LeRobotDataset

        root = Path(root)
        if root.exists():
            shutil.rmtree(root)
        self.root, self.repo_id = root, repo_id
        self.ds = LeRobotDataset.create(repo_id=repo_id, fps=FPS, features=build_features(*image_size),
                                        root=root, robot_type=ROBOT_TYPE, use_videos=True)
        self.frames = 0
        self.episodes = 0

    def add(self, obs: dict, action: np.ndarray) -> None:
        self.ds.add_frame({
            "observation.images.overhead": obs["overhead"],
            "observation.images.wrist": obs["wrist"],
            "observation.state": np.asarray(obs["state"], dtype=np.float32),
            "action": np.asarray(action, dtype=np.float32),
            "task": TASK,
        })
        self.frames += 1

    def end_episode(self) -> None:
        self.ds.save_episode()
        self.episodes += 1

    def discard_episode(self) -> None:
        self.ds.clear_episode_buffer()

    def finalize(self) -> None:
        self.ds.finalize()


def dataset_counts(root: Path, repo_id: str) -> tuple[int, int]:
    from lerobot.datasets import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(repo_id, root=root)
    return int(meta.total_episodes), int(meta.total_frames)


def aggregate(parts: list[tuple[str, Path]], out_repo_id: str, out_root: Path) -> None:
    """Concatenate datasets (base first) into a new one at out_root. Inputs are left untouched."""
    from lerobot.datasets.aggregate import aggregate_datasets

    out_root = Path(out_root)
    if out_root.exists():
        shutil.rmtree(out_root)
    aggregate_datasets(repo_ids=[r for r, _ in parts], aggr_repo_id=out_repo_id,
                       roots=[Path(p) for _, p in parts], aggr_root=out_root)
