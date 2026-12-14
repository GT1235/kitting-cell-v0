"""Train Diffusion Policy on the DGX Spark GPU (the project's training machine). Refuses to run without CUDA.

    python -m policies.diffusion.train_spark --dataset-root ~/kitting-cell/datasets/kitting_expert_v0
    python -m policies.diffusion.train_spark --dataset-root ... --resume          # continue after an interruption
    python -m policies.diffusion.train_spark --dataset-root ... --dry-run         # print the command only

Steps: check_spark (GPU visible, built for its compute capability) -> dataset schema check -> lerobot-train on
cuda -> reload the last checkpoint through DiffusionPolicyWrapper on the GPU and time it. Checkpoints go to
<output-root>/<run-name>/checkpoints/<step>/pretrained_model. Hub upload is off.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from policies.diffusion.train_cmd import DEFAULT_BATCH, DEFAULT_STEPS, DOWN_DIMS, build_train_cmd


def check_dataset(repo_id: str, root: Path) -> None:
    from lerobot.datasets import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=root)
    print(f"dataset: {ds.num_episodes} episodes, {ds.num_frames} frames, fps={ds.fps}")
    for k, f in ds.features.items():
        if k.startswith(("observation", "action")):
            print(f"  {k:32s} {f['dtype']:8s} {tuple(f['shape'])}")
    assert "observation.state" in ds.features and "action" in ds.features, "need observation.state and action"
    assert any(k.startswith("observation.images.") for k in ds.features), "no observation.images.* camera"
    assert ds.fps == 30, f"expected 30 fps (env control rate), got {ds.fps}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--dataset-repo-id", default="local/kitting_expert_v0")
    p.add_argument("--run-name", default="diffusion_kitting_v0")
    p.add_argument("--output-root", type=Path, default=Path("~/kitting-cell/runs").expanduser())
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    p.add_argument("--down-dims", default=DOWN_DIMS, help='U-Net widths; "[256,512,1024]" for the small variant')
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--save-freq", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--trackio", action="store_true", help="log to Trackio (local dashboard; LeRobot 0.7 replaced wandb)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    out_dir = args.output_root.expanduser() / args.run_name
    if args.resume:
        cfg = out_dir / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
        cmd = ["lerobot-train", f"--config_path={cfg}", "--resume=true", f"--steps={args.steps}"]
    else:
        cmd = build_train_cmd(
            dataset_repo_id=args.dataset_repo_id, dataset_root=str(args.dataset_root.expanduser()),
            output_dir=str(out_dir), job_name=args.run_name, steps=args.steps, batch_size=args.batch_size,
            save_freq=args.save_freq, device="cuda", num_workers=args.num_workers, seed=args.seed,
            down_dims=args.down_dims, use_amp=True, trackio=args.trackio,
        )
    print(shlex.join(cmd))
    if args.dry_run:
        return

    if subprocess.run([sys.executable, "-m", "policies.diffusion.check_spark"]).returncode != 0:
        sys.exit("GPU check failed; not training (CPU training is not supported in this project).")
    if args.resume:
        if not cfg.is_file():
            sys.exit(f"nothing to resume at {cfg}")
    else:
        if out_dir.exists():
            sys.exit(f"{out_dir} exists. Use --resume, or a new --run-name.")
        check_dataset(args.dataset_repo_id, args.dataset_root.expanduser())
    subprocess.run(cmd, check=True)

    print("\nchecking the checkpoint through the eval/ wrapper on the GPU")
    subprocess.run(
        [sys.executable, "-m", "policies.diffusion.policy", "--checkpoint", str(out_dir), "--device", "cuda", "--steps", "96"],
        check=True,
    )
    print(f"\ndone. eval: python -m eval.run --policy diffusion --checkpoint {out_dir}")


if __name__ == "__main__":
    main()
