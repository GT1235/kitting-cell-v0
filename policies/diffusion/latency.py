"""Inference latency of Diffusion Policy vs the 30 Hz control budget (33.3 ms/step), on the GPU or CPU.

Deployment cost is part of the policy comparison. Run it on the DGX Spark (GPU, the main number) and, for
reference, on a CPU-only machine (what a station without a GPU would pay).

    python -m policies.diffusion.latency --checkpoint ~/kitting-cell/runs/diffusion_kitting_v0   # trained model
    python -m policies.diffusion.latency                       # no checkpoint yet: random-init model, same speed
    python -m policies.diffusion.latency --down-dims "[256,512,1024]"   # the small U-Net variant

Without --checkpoint it runs 1 lerobot-train step on a synthetic dataset (no ImageNet download) only to get a
loadable checkpoint of the right architecture; latency does not depend on the weights, and nothing is learned.
Each sampler setting is timed over 3 chunks from a fresh reset. Writes results/latency_<device>.csv.
"""

from __future__ import annotations

import argparse
import csv
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

BUDGET_MS = 1000 / 30

# (label, noise_scheduler, num_inference_steps, n_action_steps)
SETTINGS = [
    ("DDIM 10 steps, chunk 32 (trained default)", "DDIM", 10, 32),
    ("DDIM 5 steps, chunk 32", "DDIM", 5, 32),
    ("DDIM 10 steps, chunk 8 (more reactive)", "DDIM", 10, 8),
    ("DDPM 100 steps, chunk 32 (paper sampler)", "DDPM", 100, 32),
]


def make_full_size_checkpoint(work: Path, down_dims: str | None, device: str) -> Path:
    from policies.diffusion.train_cmd import build_train_cmd

    ds_root, out_dir = work / "dataset", work / "train_out"
    subprocess.run(
        [sys.executable, "-m", "policies.diffusion.make_dummy_dataset", "--root", str(ds_root),
         "--episodes", "2", "--frames", "100"],
        check=True,
    )
    cmd = build_train_cmd(
        dataset_repo_id="local/kitting_dummy", dataset_root=str(ds_root), output_dir=str(out_dir),
        job_name="diffusion_latency", steps=1, batch_size=2, save_freq=1, log_freq=1, device=device,
        num_workers=0, use_amp=False, down_dims=down_dims, extra={"policy.pretrained_backbone_weights": "null"},
    )
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--device", default="auto", help="auto (cuda if available) | cuda | cpu")
    p.add_argument("--chunks", type=int, default=3)
    p.add_argument("--down-dims", default=None, help='U-Net widths, e.g. "[512,1024,2048]" (default: train_cmd.DOWN_DIMS)')
    p.add_argument("--threads", type=int, default=None, help="torch.set_num_threads (default: torch's choice)")
    p.add_argument("--out", type=Path, default=None, help="default results/latency_<device>.csv")
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    from policies.diffusion.policy import DiffusionPolicyWrapper, fake_obs, time_steps

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if args.out is None:
        args.out = Path(__file__).parent / "results" / f"latency_{device}.csv"
    work = None
    ckpt = args.checkpoint
    if ckpt is None:
        work = Path(tempfile.mkdtemp(prefix="diffusion_latency_"))
        print("building a full-size random-init checkpoint (1 CPU training step)...")
        ckpt = make_full_size_checkpoint(work, args.down_dims, device)

    hw = torch.cuda.get_device_name(0) if device == "cuda" else (platform.processor() or platform.machine())
    rows = []
    for label, sched, n_inf, n_act in SETTINGS:
        w = DiffusionPolicyWrapper(ckpt, device=device, noise_scheduler=sched, num_inference_steps=n_inf, n_action_steps=n_act)
        w.act(fake_obs(w, np.random.default_rng(0)))  # warm-up: first call pays one-off allocation costs
        t = time_steps(w, args.chunks * n_act, seed=0)
        chunk_ms = t[::n_act]                      # the steps that sampled a new chunk
        other = np.delete(t, np.arange(0, len(t), n_act))
        rows.append({
            "setting": label,
            "down_dims": str(list(w.config.down_dims)).replace(" ", ""),
            "params_M": w.info["params_M"],
            "chunk_ms_mean": round(float(chunk_ms.mean()), 1),
            "queued_step_ms_mean": round(float(other.mean()), 2) if len(other) else float("nan"),
            "step_ms_mean": round(float(t.mean()), 1),
            "chunk_steps_over_budget": f"{int((chunk_ms > BUDGET_MS).sum())}/{len(chunk_ms)}",
            "max_hz_if_replanning_every_step": round(1000 / float(chunk_ms.mean()), 1),
            "device": device,
            "hardware": hw,
            "torch_threads": torch.get_num_threads(),
        })
        print(rows[-1])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nwrote {args.out}\n")
    print(f"| Setting | chunk inference (ms) | per-step mean (ms) | chunk steps over {BUDGET_MS:.1f} ms |")
    print("|---|---|---|---|")
    for r in rows:
        print(f"| {r['setting']} | {r['chunk_ms_mean']} | {r['step_ms_mean']} | {r['chunk_steps_over_budget']} |")
    if work is not None:
        shutil.rmtree(work)


if __name__ == "__main__":
    main()
