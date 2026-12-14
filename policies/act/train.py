"""Train ACT on the DGX Spark (GPU only).

    python -m policies.act.train --check                        # GPU + video decode sanity check, ~10 s
    python -m policies.act.train                                # train on datasets/kitting_expert_v0
    python -m policies.act.train --resume                       # continue after an interruption
    python -m policies.act.train --dry-run                      # print the lerobot-train command, run nothing

Refuses to run without CUDA: training never falls back to CPU. Checkpoints go to
outputs/train/<run>/checkpoints/<step>/pretrained_model (gitignored).
"""

from __future__ import annotations

import argparse
import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from policies.act.train_cmd import DEFAULT_BATCH, DEFAULT_STEPS, build_train_cmd

DEFAULT_DATASET_ROOT = "datasets/kitting_expert_v0"
DEFAULT_REPO_ID = "local/kitting_expert_v0"


def require_cuda() -> str:
    import torch

    if not torch.cuda.is_available():
        sys.exit(
            "No CUDA GPU visible to PyTorch, refusing to train on CPU.\n"
            f"  torch {torch.__version__}, built for CUDA {torch.version.cuda}, machine {platform.machine()}\n"
            "  If torch.version.cuda is None you have a CPU-only wheel: see policies/act/README.md (DGX Spark setup)."
        )
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    return f"{name} (sm_{cap[0]}{cap[1]}), torch {torch.__version__}, CUDA {torch.version.cuda}"


def gpu_check(dataset_root: str | None, repo_id: str) -> None:
    """Prove the GPU does real work and the dataset's videos decode on this machine."""
    import torch
    import torchvision

    print("GPU:", require_cuda())
    print("arch:", platform.machine(), "| python", platform.python_version())
    x = torch.randn(4096, 4096, device="cuda")
    torch.cuda.synchronize()
    y = (x @ x).sum().item()
    print(f"matmul on GPU: OK ({y:.3e})")
    # ResNet18 forward/backward = the ACT vision backbone at our image size.
    net = torchvision.models.resnet18(weights=None).cuda()
    img = torch.rand(8, 3, 240, 320, device="cuda")
    net(img).sum().backward()
    torch.cuda.synchronize()
    print("resnet18 fwd/bwd at 240x320 on GPU: OK")
    free, total = torch.cuda.mem_get_info()
    print(f"GPU memory visible: {total / 2**30:.0f} GiB total, {free / 2**30:.0f} GiB free (unified on Spark)")
    if dataset_root and Path(dataset_root).is_dir():
        from lerobot.datasets import LeRobotDataset

        ds = LeRobotDataset(repo_id, root=dataset_root)
        item = ds[len(ds) // 2]
        shapes = {k: tuple(v.shape) for k, v in item.items() if hasattr(v, "shape")}
        print(f"dataset: {ds.num_episodes} episodes, {ds.num_frames} frames, fps {ds.fps}; decoded frame: {shapes}")
    else:
        print(f"dataset: {dataset_root} not found, skipped the video-decode check")
    print("CHECK PASSED")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT)
    p.add_argument("--dataset-repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--run", default="act_kitting_v0", help="run name; output goes to outputs/train/<run>")
    p.add_argument("--output-root", default="outputs/train")
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    p.add_argument("--save-freq", type=int, default=10_000)
    p.add_argument("--num-workers", type=int, default=min(8, os.cpu_count() or 4))
    p.add_argument("--amp", action="store_true", help="mixed precision (faster; ACT default is fp32)")
    p.add_argument("--trackio", action="store_true", help="log to Trackio (LeRobot 0.7 replaced wandb)")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true", help="GPU + dataset sanity check, no training")
    p.add_argument("--dry-run", action="store_true", help="print the command only")
    a = p.parse_args()

    if a.check:
        gpu_check(a.dataset_root, a.dataset_repo_id)
        return

    out = Path(a.output_root) / a.run
    if a.resume:
        cfg = out / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
        cmd = ["lerobot-train", f"--config_path={cfg}", "--resume=true", f"--steps={a.steps}"]
    else:
        cmd = build_train_cmd(
            dataset_repo_id=a.dataset_repo_id,
            dataset_root=a.dataset_root,
            output_dir=str(out),
            job_name=a.run,
            steps=a.steps,
            batch_size=a.batch_size,
            save_freq=a.save_freq,
            device="cuda",
            num_workers=a.num_workers,
            seed=a.seed,
            use_amp=a.amp,
            trackio=a.trackio,
        )
    print(shlex.join(cmd))
    if a.dry_run:
        return

    print("GPU:", require_cuda())
    if a.resume and not cfg.is_file():
        sys.exit(f"nothing to resume: {cfg} does not exist")
    if not a.resume:
        if out.exists():
            sys.exit(f"{out} exists. Use --resume to continue it, or pick another --run.")
        if not Path(a.dataset_root).is_dir():
            sys.exit(f"dataset not found at {a.dataset_root}. Generate it with expert/ first (see docs/STATUS.md).")
    # Run the lerobot-train that belongs to this interpreter's venv, so an unactivated venv works too
    # (`.venv/bin/python -m policies.act.train` used to fail with FileNotFoundError: 'lerobot-train').
    cmd[0] = lerobot_train_exe()
    sys.exit(subprocess.run(cmd).returncode)


def lerobot_train_exe() -> str:
    local = Path(sys.executable).parent / "lerobot-train"
    return str(local) if local.is_file() else (shutil.which("lerobot-train") or "lerobot-train")


if __name__ == "__main__":
    main()
