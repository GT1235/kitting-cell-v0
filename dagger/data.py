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
    """Same features as expert.generate writes, so the datasets aggregate with the base."""
    from expert.generate import features

    return features(height, width)


class EpisodeWriter:
    """Streams (obs, action) frames into a new LeRobotDataset at `root` (deleted first if it exists)."""

    def __init__(self, root: Path, repo_id: str, image_size=(240, 320), vcodec: str = "h264"):
        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets import LeRobotDataset

        root = Path(root)
        if root.exists():
            shutil.rmtree(root)
        self.root, self.repo_id = root, repo_id
        self.ds = LeRobotDataset.create(repo_id=repo_id, fps=FPS, features=build_features(*image_size),
                                        root=root, robot_type=ROBOT_TYPE, use_videos=True,
                                        rgb_encoder=RGBEncoderConfig(vcodec=vcodec))  # = expert.generate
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


def read_generation_log(root: Path) -> list[dict]:
    """episodes[] of a dataset's generation_log.json (expert.generate writes one), [] if there is none."""
    import json

    p = Path(root) / "generation_log.json"
    if not p.exists():
        return []
    eps = json.loads(p.read_text()).get("episodes", [])
    return [{**e, "seed": e.get("seed", e.get("demo"))} for e in eps]


def write_generation_log(root: Path, episodes: list[dict], source: str) -> None:
    """Every seed used to make this dataset, under episodes[].seed (eval/splits.py checks it)."""
    import json

    eps = [{k: v for k, v in e.items() if k != "relabel_stats"} | {"seed": int(e["seed"])} for e in episodes]
    (Path(root) / "generation_log.json").write_text(json.dumps(
        {"summary": {"source": source, "episodes": len(eps)}, "episodes": eps}, indent=1, default=float))
