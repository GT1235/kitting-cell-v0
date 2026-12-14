"""Single source of truth for the SmolVLA `lerobot-train` command (LeRobot 0.7.1).

The DGX Spark sweep (sweep.py), the fallback Colab notebook and the smoke test all build their command
here, so the flags verified by the smoke test are the flags that run on the GPU.

    python -m policies.smolvla.train_cmd --dataset-root datasets/kitting_expert_v0 \
        --output-dir outputs/smolvla/smolvla_n050 --num-demos 50
prints the full command.

What the flags do (checked against lerobot 0.7.1 source and the LeRobot SmolVLA docs):
  --policy.path=lerobot/smolvla_base   start from the pretrained VLA (450M params; ~0.9 GB download).
                                       The vision encoder stays frozen and only the action expert +
                                       projections train (`train_expert_only=true` in the base config).
  --rename_map=...                     the base model's cameras are camera1/2/3; ours are overhead/wrist.
                                       The map is saved into the checkpoint's preprocessor, so inference
                                       (policy.py) feeds our names and LeRobot renames them.
  --policy.empty_cameras=1             base model saw 3 cameras; camera3 is fed as a masked blank image.
  --dataset.episodes=[0..N-1]          demo-count sweep: train on the first N episodes. expert/ writes
                                       seeded i.i.d. episodes, so the first N are a random sample and the
                                       subsets are nested (25 in 50 in 100 in 200).
  --policy.push_to_hub=false           0.7.1 defaults it to true and then demands a repo_id.
  --env_eval_freq=0                    our env is not a LeRobot env; eval/ does evaluation.
  --trackio.*                          0.7.1 replaced wandb with Trackio.
"""

from __future__ import annotations

import argparse
import json
import shlex

BASE_MODEL = "lerobot/smolvla_base"
RENAME_MAP = {
    "observation.images.overhead": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}

# LeRobot's documented fine-tune: 20k steps at batch 64. On a DGX Spark that took ~30 h in Arm's SO-101
# guide; see README for the sweep budget.
DEFAULT_STEPS = 20_000
DEFAULT_BATCH = 64


def episode_subset(num_demos: int | None) -> list[int] | None:
    """Episodes used for a run with `num_demos` demos: the first N, so sweep subsets are nested."""
    if num_demos is None:
        return None
    if num_demos < 1:
        raise ValueError(f"num_demos must be >= 1, got {num_demos}")
    return list(range(num_demos))


def build_train_cmd(
    *,
    dataset_repo_id: str,
    dataset_root: str | None,
    output_dir: str,
    job_name: str = "smolvla_kitting",
    policy_path: str = BASE_MODEL,
    num_demos: int | None = None,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH,
    save_freq: int = 5_000,
    log_freq: int = 200,
    device: str = "cuda",
    num_workers: int = 8,
    seed: int = 1000,
    empty_cameras: int = 1,
    use_amp: bool = False,
    trackio: bool = False,
    extra: dict[str, str] | None = None,
) -> list[str]:
    args: dict[str, str] = {
        "policy.path": policy_path,
        "policy.device": device,
        "policy.push_to_hub": "false",
        "policy.empty_cameras": str(empty_cameras),
        "policy.use_amp": str(use_amp).lower(),
        "rename_map": json.dumps(RENAME_MAP, separators=(",", ":")),
        "dataset.repo_id": dataset_repo_id,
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
    eps = episode_subset(num_demos)
    if eps is not None:
        args["dataset.episodes"] = "[" + ",".join(map(str, eps)) + "]"
    if extra:
        args.update(extra)
    return ["lerobot-train", *(f"--{k}={v}" for k, v in args.items())]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-repo-id", default="local/kitting_expert_v0")
    p.add_argument("--dataset-root", default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--policy-path", default=BASE_MODEL)
    p.add_argument("--num-demos", type=int, default=None)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    p.add_argument("--device", default="cuda")
    p.add_argument("--trackio", action="store_true")
    a = p.parse_args()
    cmd = build_train_cmd(
        dataset_repo_id=a.dataset_repo_id,
        dataset_root=a.dataset_root,
        output_dir=a.output_dir,
        policy_path=a.policy_path,
        num_demos=a.num_demos,
        steps=a.steps,
        batch_size=a.batch_size,
        device=a.device,
        trackio=a.trackio,
    )
    print(shlex.join(cmd))


if __name__ == "__main__":
    main()
