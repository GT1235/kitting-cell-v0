"""Demo-count sweep: fine-tune SmolVLA on 25 / 50 / 100 / 200 expert demos (data-efficiency curve).

Every run gets the same steps, batch size, seed and base model; only the number of episodes changes
(nested subsets, see train_cmd.episode_subset). eval/ then scores each checkpoint, which gives
success-rate-vs-demos for SmolVLA to plot next to ACT.

    python -m policies.smolvla.sweep --dataset-root datasets/kitting_expert_v0 --output-root runs/smolvla \
        [--demos 25 50 100 200] [--steps 20000] [--batch-size 64] [--run]

Without --run it prints the commands and writes `<output-root>/sweep_manifest.json` (what eval/ reads to find
the checkpoints). With --run it trains them one after another, skipping runs that already finished.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path

from policies.smolvla.train_cmd import BASE_MODEL, DEFAULT_BATCH, DEFAULT_STEPS, build_train_cmd

DEFAULT_DEMOS = (25, 50, 100, 200)


def run_name(n: int) -> str:
    return f"smolvla_n{n:03d}"


def plan(
    *,
    dataset_repo_id: str,
    dataset_root: str | None,
    output_root: str,
    demos: tuple[int, ...] = DEFAULT_DEMOS,
    available_episodes: int | None = None,
    **train_kwargs,
) -> list[dict]:
    if available_episodes is not None and max(demos) > available_episodes:
        raise ValueError(f"sweep wants {max(demos)} demos but the dataset has {available_episodes} episodes")
    runs = []
    for n in sorted(demos):
        out = str(Path(output_root) / run_name(n))
        cmd = build_train_cmd(dataset_repo_id=dataset_repo_id, dataset_root=dataset_root, output_dir=out,
                              job_name=run_name(n), num_demos=n, **train_kwargs)
        runs.append({"num_demos": n, "run": run_name(n), "output_dir": out, "cmd": cmd})
    return runs


def is_done(output_dir: str | Path) -> bool:
    return (Path(output_dir) / "checkpoints" / "last" / "pretrained_model" / "model.safetensors").is_file()


def write_manifest(runs: list[dict], output_root: str | Path, meta: dict) -> Path:
    path = Path(output_root) / "sweep_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        **meta,
        "runs": [{k: r[k] for k in ("num_demos", "run", "output_dir")} | {"done": is_done(r["output_dir"])}
                 for r in runs],
    }, indent=2))
    return path


def count_episodes(dataset_repo_id: str, dataset_root: str | None) -> int:
    from lerobot.datasets import LeRobotDatasetMetadata

    return LeRobotDatasetMetadata(dataset_repo_id, root=dataset_root).total_episodes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-repo-id", default="local/kitting_expert_v0")
    p.add_argument("--dataset-root", default=None)
    p.add_argument("--output-root", required=True)
    p.add_argument("--demos", type=int, nargs="+", default=list(DEFAULT_DEMOS))
    p.add_argument("--policy-path", default=BASE_MODEL)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    p.add_argument("--device", default="cuda")
    p.add_argument("--run", action="store_true", help="train the runs (otherwise just print)")
    a = p.parse_args()

    n_eps = count_episodes(a.dataset_repo_id, a.dataset_root)
    runs = plan(dataset_repo_id=a.dataset_repo_id, dataset_root=a.dataset_root, output_root=a.output_root,
                demos=tuple(a.demos), available_episodes=n_eps, policy_path=a.policy_path, steps=a.steps,
                batch_size=a.batch_size, device=a.device)
    meta = {"policy_path": a.policy_path, "steps": a.steps, "batch_size": a.batch_size,
            "dataset_repo_id": a.dataset_repo_id, "dataset_episodes": n_eps}
    for r in runs:
        status = "done" if is_done(r["output_dir"]) else "todo"
        print(f"[{status}] {r['run']}: {shlex.join(r['cmd'])}")
        if a.run and status == "todo":
            subprocess.run(r["cmd"], check=True)
    print("manifest:", write_manifest(runs, a.output_root, meta))


if __name__ == "__main__":
    main()
