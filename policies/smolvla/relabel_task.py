"""Copy a LeRobotDataset and replace its task (language instruction) string.

expert/ labels every frame "kit the parts into the tray". To fine-tune SmolVLA on a more descriptive
instruction without touching expert/, make a relabelled copy; frames keep their `task_index`, only the
text behind it changes (meta/tasks.parquet and the per-episode `tasks` lists).

    python -m policies.smolvla.relabel_task --src datasets/kitting_expert_v0 \
        --dst datasets/kitting_expert_v0_detailed --task-id kit_detailed

Train with `--dataset.root` pointing at the copy, and run the wrapper with the same `task_id`.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from policies.smolvla.instructions import TASKS


def relabel(src: Path, dst: Path, new_task: str) -> None:
    import pandas as pd

    if dst.exists():
        raise FileExistsError(f"{dst} exists; pick a new folder")
    shutil.copytree(src, dst)
    tasks_path = dst / "meta" / "tasks.parquet"
    tasks = pd.read_parquet(tasks_path)
    if len(tasks) != 1:
        raise ValueError(f"expected a single-task dataset, found {len(tasks)} tasks: {list(tasks.index)}")
    old = tasks.index[0]
    tasks.index = pd.Index([new_task], name="task")
    tasks.to_parquet(tasks_path)
    for ep_file in sorted((dst / "meta" / "episodes").rglob("*.parquet")):
        eps = pd.read_parquet(ep_file)
        eps["tasks"] = [[new_task if t == old else t for t in ts] for ts in eps["tasks"]]
        eps.to_parquet(ep_file)
    print(f"relabelled {old!r} -> {new_task!r} in {dst}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--task-id", choices=sorted(TASKS), required=True)
    a = p.parse_args()
    relabel(a.src, a.dst, TASKS[a.task_id])


if __name__ == "__main__":
    main()
