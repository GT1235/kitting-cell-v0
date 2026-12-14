"""Single source of truth for the Diffusion Policy `lerobot-train` command (LeRobot 0.7.1).

train_spark.py (the real training run, on the DGX Spark GPU), the smoke test and the latency benchmark all
build their command here, so the flags the smoke test checks are the flags that train.

    python -m policies.diffusion.train_cmd --dataset-root ~/kitting-cell/datasets/kitting_expert_v0 --output-dir ~/kitting-cell/runs/x

prints the full command. Flags checked with `lerobot-train --policy.type=diffusion --help` on 0.7.1.

Choices for the kitting cell (30 Hz control, two 240x320 cameras):
  - horizon=64, n_action_steps=32, n_obs_steps=2 (LeRobot 0.7.1 defaults): predict 2.1 s, execute 1.07 s,
    condition on the last 2 frames (67 ms of history).
  - drop_n_last_frames = horizon - n_action_steps - n_obs_steps + 1 = 31. LeRobot's default of 7 is
    the formula for the old horizon=16 default, so it is set explicitly.
  - crop_shape=216x288 (90%) with random crop at train time, center crop at eval: the augmentation from
    the Diffusion Policy paper, scaled to our image size.
  - noise_scheduler_type=DDIM, 100 train timesteps, 10 inference steps. The training loss is identical
    to DDPM's; only sampling differs. 10 DDIM steps instead of 100 DDPM steps is what makes CPU
    inference feasible (see README latency table). The wrapper can change num_inference_steps at load.
  - down_dims=[512,1024,2048] (LeRobot default, 278M params). The Spark has the GPU and 128 GB to train and run it.
    "[256,512,1024]" (the original paper's U-Net, 89M) is the cheaper variant for a speed-vs-accuracy comparison.
  - batch 64 (the paper's), use_amp=true (mixed precision on the GPU).
"""

from __future__ import annotations

import argparse
import shlex

DEFAULT_STEPS = 100_000
DEFAULT_BATCH = 64

HORIZON = 64
N_ACTION_STEPS = 32
N_OBS_STEPS = 2
CROP_SHAPE = (216, 288)
NUM_INFERENCE_STEPS = 10
DOWN_DIMS = "[512,1024,2048]"         # LeRobot default
DOWN_DIMS_SMALL = "[256,512,1024]"    # original paper; ~8x cheaper inference

TINY_POLICY = {
    # Only for the smoke test (a software check, not training): no ImageNet download, very small U-Net.
    "policy.pretrained_backbone_weights": "null",
    "policy.down_dims": "[32,64]",
    "policy.diffusion_step_embed_dim": "32",
    "policy.spatial_softmax_num_keypoints": "8",
    "policy.horizon": "16",
    "policy.n_action_steps": "8",
    "policy.drop_n_last_frames": "7",
    "policy.crop_shape": "[96,128]",
    "policy.num_inference_steps": "4",
}


def build_train_cmd(
    *,
    dataset_repo_id: str,
    dataset_root: str | None,
    output_dir: str,
    job_name: str = "diffusion_kitting",
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH,
    save_freq: int = 10_000,
    log_freq: int = 200,
    device: str = "cuda",
    num_workers: int = 8,
    seed: int = 1000,
    horizon: int = HORIZON,
    n_action_steps: int = N_ACTION_STEPS,
    n_obs_steps: int = N_OBS_STEPS,
    crop_shape: tuple[int, int] = CROP_SHAPE,
    noise_scheduler: str = "DDIM",
    num_inference_steps: int = NUM_INFERENCE_STEPS,
    down_dims: str | None = None,
    use_amp: bool = True,
    trackio: bool = False,
    tiny: bool = False,
    extra: dict[str, str] | None = None,
) -> list[str]:
    if not 1 <= n_action_steps <= horizon - n_obs_steps + 1:
        raise ValueError(f"need 1 <= n_action_steps <= horizon - n_obs_steps + 1, got {n_action_steps}")
    args: dict[str, str] = {
        "dataset.repo_id": dataset_repo_id,
        "policy.type": "diffusion",
        "policy.device": device,
        "policy.push_to_hub": "false",
        "policy.n_obs_steps": str(n_obs_steps),
        "policy.horizon": str(horizon),
        "policy.n_action_steps": str(n_action_steps),
        "policy.drop_n_last_frames": str(horizon - n_action_steps - n_obs_steps + 1),
        "policy.crop_shape": f"[{crop_shape[0]},{crop_shape[1]}]",
        "policy.crop_is_random": "true",
        "policy.noise_scheduler_type": noise_scheduler,
        "policy.num_train_timesteps": "100",
        "policy.num_inference_steps": str(num_inference_steps),
        "policy.down_dims": down_dims or DOWN_DIMS,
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
    p.add_argument("--down-dims", default=None, help=f"U-Net widths (default {DOWN_DIMS})")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--trackio", action="store_true")
    a = p.parse_args()
    cmd = build_train_cmd(
        dataset_repo_id=a.dataset_repo_id,
        dataset_root=a.dataset_root,
        output_dir=a.output_dir,
        steps=a.steps,
        batch_size=a.batch_size,
        device=a.device,
        down_dims=a.down_dims,
        use_amp=not a.no_amp,
        trackio=a.trackio,
    )
    print(shlex.join(cmd))


if __name__ == "__main__":
    main()
