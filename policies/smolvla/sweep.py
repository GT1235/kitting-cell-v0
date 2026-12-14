"""Demo-count sweep: fine-tune SmolVLA on 25 / 50 / 100 / 200 expert demos (data-efficiency curve).

Primary target: the DGX Spark (CUDA). Training refuses to start without a CUDA GPU.

Every run gets the same steps, batch size, seed and base model; only the number of episodes changes
(nested subsets, see train_cmd.episode_subset). eval/ then scores each checkpoint, which gives
success-rate-vs-demos for SmolVLA to plot next to ACT.

    python -m policies.smolvla.sweep --dataset-root datasets/kitting_expert_v0 --output-root outputs/smolvla \
        [--demos 25 50 100 200] [--steps 20000] [--batch-size 64] [--run]

Without --run it prints the commands and writes `<output-root>/sweep_manifest.json` (what eval/ reads to find
the checkpoints). With --run it trains them one after another on the GPU: finished runs are skipped and an interrupted run
resumes from its last checkpoint, so after a crash or reboot just run the same command again.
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
    """True once the last checkpoint is at the run's final step (an interrupted run has a checkpoint too)."""
    last = Path(output_dir) / "checkpoints" / "last"
    try:
        step = json.loads((last / "training_state" / "training_step.json").read_text())["step"]
        total = json.loads((last / "pretrained_model" / "train_config.json").read_text())["steps"]
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return False
    return (last / "pretrained_model" / "model.safetensors").is_file() and step >= total


def write_manifest(runs: list[dict], output_root: str | Path, meta: dict) -> Path:
    path = Path(output_root) / "sweep_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        **meta,
        "runs": [{k: r[k] for k in ("num_demos", "run", "output_dir")} | {"done": is_done(r["output_dir"])}
                 for r in runs],
    }, indent=2))
    return path


def resume_cmd(output_dir: str | Path) -> list[str] | None:
    """Command that resumes an interrupted run, or None if there is no checkpoint to resume from."""
    cfg = Path(output_dir) / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    return ["lerobot-train", f"--config_path={cfg}", "--resume=true"] if cfg.is_file() else None


def next_cmd(run: dict) -> list[str] | None:
    """What to run for this sweep point: None if done, resume if interrupted, else the fresh command."""
    if is_done(run["output_dir"]):
        return None
    cmd = resume_cmd(run["output_dir"])
    if cmd:
        return cmd
    if Path(run["output_dir"]).exists():
        raise FileExistsError(f"{run['output_dir']} exists but has no checkpoint to resume; delete it and re-run")
    return run["cmd"]


def require_cuda() -> None:
    """Real training runs only on a CUDA GPU (the DGX Spark). No CPU fallback, on purpose."""
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "No CUDA GPU visible. SmolVLA training runs on the DGX Spark only; see policies/smolvla/README.md "
            "(setup_spark.sh). On the Spark, check `nvidia-smi` and that torch is a CUDA build."
        )
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")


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
    p.add_argument("--num-workers", type=int, default=8, help="dataloader workers (video decoding runs on the CPU cores)")
    p.add_argument("--use-amp", action="store_true", help="mixed precision; try it on the Spark if runs are slow")
    p.add_argument("--run", action="store_true", help="train the runs on the GPU (otherwise just print)")
    a = p.parse_args()

    n_eps = count_episodes(a.dataset_repo_id, a.dataset_root)
    runs = plan(dataset_repo_id=a.dataset_repo_id, dataset_root=a.dataset_root, output_root=a.output_root,
                demos=tuple(a.demos), available_episodes=n_eps, policy_path=a.policy_path, steps=a.steps,
                batch_size=a.batch_size, device="cuda", num_workers=a.num_workers, use_amp=a.use_amp)
    meta = {"policy_path": a.policy_path, "steps": a.steps, "batch_size": a.batch_size, "use_amp": a.use_amp,
            "dataset_repo_id": a.dataset_repo_id, "dataset_episodes": n_eps}
    if a.run:
        require_cuda()
    for r in runs:
        cmd = next_cmd(r)
        status = "done" if cmd is None else ("resume" if cmd is not r["cmd"] else "todo")
        print(f"[{status}] {r['run']}: {shlex.join(cmd or r['cmd'])}")
        if a.run and cmd is not None:
            subprocess.run(cmd, check=True)
            write_manifest(runs, a.output_root, meta)
    print("manifest:", write_manifest(runs, a.output_root, meta))


if __name__ == "__main__":
    main()
