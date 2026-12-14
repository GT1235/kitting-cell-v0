"""Single source of truth for the `lerobot-train` command (LeRobot 0.7.1).

`python -m policies.act.train` (DGX Spark) and the smoke test both build their command here, so the smoke
test exercises the same flags real training uses.

    python -m policies.act.train_cmd --dataset-root datasets/kitting_expert_v0 --output-dir outputs/train/act
prints the full command.

Notes on LeRobot 0.7.x (checked with `lerobot-train --help`):
  - entry point is `lerobot-train` (older `python lerobot/scripts/train.py` is gone),
  - logging moved from wandb to trackio (`--trackio.enable`); there is no `--wandb.*` flag,
  - `--policy.push_to_hub` defaults to true and then needs `--policy.repo_id`; we keep it off,
  - `--env_eval_freq=0` disables in-training sim eval (our env is not a LeRobot env; eval/ does that).
"""

from __future__ import annotations

import argparse
import shlex

# ACT recipe from the paper / LeRobot defaults. The Spark's 128 GB unified memory allows larger batches.
DEFAULT_STEPS = 100_000
DEFAULT_BATCH = 8

TINY_POLICY = {
    # Only for the smoke test: no ImageNet download, very small transformer.
    "policy.pretrained_backbone_weights": "null",
    "policy.dim_model": "64",
    "policy.dim_feedforward": "128",
    "policy.n_encoder_layers": "1",
    "policy.n_vae_encoder_layers": "1",
    "policy.chunk_size": "10",
    "policy.n_action_steps": "10",
}


def build_train_cmd(
    *,
    dataset_repo_id: str,
    dataset_root: str | None,
    output_dir: str,
    job_name: str = "act_kitting",
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH,
    save_freq: int = 20_000,
    log_freq: int = 200,
    device: str = "cuda",
    num_workers: int = 4,
    seed: int = 1000,
    chunk_size: int = 100,
    n_action_steps: int = 100,
    use_amp: bool = False,
    trackio: bool = False,
    tiny: bool = False,
    extra: dict[str, str] | None = None,
) -> list[str]:
    args: dict[str, str] = {
        "dataset.repo_id": dataset_repo_id,
        "policy.type": "act",
        "policy.device": device,
        "policy.push_to_hub": "false",
        "policy.chunk_size": str(chunk_size),
        "policy.n_action_steps": str(n_action_steps),
        "policy.use_amp": str(use_amp).lower(),
        "output_dir": output_dir,
        "job_name": job_name,
        "steps": str(steps),
        "batch_size": str(batch_size),
        "num_workers": str(num_workers),
        "save_freq": str(save_freq),
        "log_freq": str(log_freq),
        "env_eval_freq": "0",
        "seed": str(seed),
        "trackio.enable": str(trackio).lower(),
        "trackio.push_to_hub": "false",
    }
    if dataset_root:
        args["dataset.root"] = dataset_root
    if tiny:
        args.update(TINY_POLICY)
    if extra:
        args.update(extra)
    return ["lerobot-train", *(f"--{k}={v}" for k, v in args.items())]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-repo-id", default="local/kitting_expert_v0")
    p.add_argument("--dataset-root", default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    p.add_argument("--device", default="cuda")
    p.add_argument("--trackio", action="store_true")
    a = p.parse_args()
    cmd = build_train_cmd(
        dataset_repo_id=a.dataset_repo_id,
        dataset_root=a.dataset_root,
        output_dir=a.output_dir,
        steps=a.steps,
        batch_size=a.batch_size,
        device=a.device,
        trackio=a.trackio,
    )
    print(shlex.join(cmd))


if __name__ == "__main__":
    main()
