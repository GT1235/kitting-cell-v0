"""End-to-end ACT smoke test on CPU (run from repo root):

    python -m policies.act.smoke_test

1. Writes a tiny synthetic LeRobotDataset (v3, lerobot 0.7.1) with the exact schema from docs/STATUS.md
   (fps 30, observation.state (6,), two 240x320 video cameras, action (6,), task string).
2. Trains ACT for a few steps through the same entry point the Colab notebook uses (`lerobot-train`),
   with tiny dims and no pretrained backbone weights (no downloads).
3. Loads the checkpoint through ACTPolicyWrapper and checks act() returns a finite float32[6].
Prints PASS at the end. Use --keep to leave the temp dir for inspection.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

FPS = 30
H, W = 240, 320
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TASK = "kit the parts into the tray"

FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (6,), "names": JOINTS},
    "observation.images.overhead": {
        "dtype": "video",
        "shape": (H, W, 3),
        "names": ["height", "width", "channels"],
    },
    "observation.images.wrist": {
        "dtype": "video",
        "shape": (H, W, 3),
        "names": ["height", "width", "channels"],
    },
    "action": {"dtype": "float32", "shape": (6,), "names": JOINTS},
}

# Tiny ACT so a CPU step takes ~seconds. The real run uses the notebook's hyperparameters.
TINY_ACT_FLAGS = [
    "--policy.dim_model=32",
    "--policy.n_heads=2",
    "--policy.dim_feedforward=64",
    "--policy.n_encoder_layers=1",
    "--policy.n_decoder_layers=1",
    "--policy.n_vae_encoder_layers=1",
    "--policy.latent_dim=8",
    "--policy.chunk_size=10",
    "--policy.n_action_steps=10",
]


def make_dataset(root: Path, n_episodes: int = 2, n_frames: int = 20, seed: int = 0) -> None:
    os.environ.setdefault("SVT_LOG", "1")  # quiet the SVT-AV1 encoder banner (errors only)
    from lerobot.datasets import LeRobotDataset

    rng = np.random.default_rng(seed)
    ds = LeRobotDataset.create(
        repo_id="local/kitting_smoke",
        fps=FPS,
        features=FEATURES,
        root=root,
        robot_type="so101_sim",
        use_videos=True,
    )
    for _ in range(n_episodes):
        q = rng.uniform(-0.5, 0.5, size=6).astype(np.float32)
        for _ in range(n_frames):
            target = (q + rng.normal(0, 0.02, size=6)).astype(np.float32)
            ds.add_frame(
                {
                    "observation.state": q,
                    "observation.images.overhead": rng.integers(0, 256, (H, W, 3), dtype=np.uint8),
                    "observation.images.wrist": rng.integers(0, 256, (H, W, 3), dtype=np.uint8),
                    "action": target,
                    "task": TASK,
                }
            )
            q = target
        ds.save_episode()
    ds.finalize()


def train_cmd(dataset_root: Path, output_dir: Path, steps: int) -> list[str]:
    """Same entry point + flag names as train_colab.ipynb, only sizes differ."""
    exe = shutil.which("lerobot-train") or str(Path(sys.executable).parent / "lerobot-train")
    return [
        exe,
        "--dataset.repo_id=local/kitting_smoke",
        f"--dataset.root={dataset_root}",
        "--policy.type=act",
        "--policy.device=cpu",
        "--policy.push_to_hub=false",
        "--policy.pretrained_backbone_weights=null",
        *TINY_ACT_FLAGS,
        f"--output_dir={output_dir}",
        "--job_name=act_smoke",
        f"--steps={steps}",
        "--batch_size=2",
        "--num_workers=0",
        f"--save_freq={steps}",
        "--log_freq=1",
        "--trackio.enable=false",
        "--seed=0",
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--keep", action="store_true", help="keep the temp dir")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="act_smoke_"))
    ds_root = tmp / "kitting_smoke"
    out_dir = tmp / "train"
    t0 = time.time()
    try:
        print(f"[1/3] writing synthetic dataset -> {ds_root}")
        make_dataset(ds_root)
        from lerobot.datasets import LeRobotDataset

        ds = LeRobotDataset("local/kitting_smoke", root=ds_root)
        print(f"      episodes={ds.num_episodes} frames={ds.num_frames} fps={ds.fps}")
        assert ds.fps == FPS and ds.num_episodes == 2
        for k, f in FEATURES.items():
            assert tuple(ds.features[k]["shape"]) == tuple(f["shape"]), (k, ds.features[k]["shape"])
            assert ds.features[k]["dtype"] == f["dtype"], (k, ds.features[k]["dtype"])

        cmd = train_cmd(ds_root, out_dir, args.steps)
        print("[2/3] training:", " ".join(cmd))
        env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-4000:])
            print(res.stderr[-8000:])
            raise RuntimeError(f"lerobot-train exited with {res.returncode}")
        loss_lines = [ln for ln in (res.stdout + res.stderr).splitlines() if "loss" in ln and "step" in ln]
        for ln in loss_lines[-3:]:
            print("      " + ln.strip()[-160:])

        ckpt = out_dir / "checkpoints" / "last" / "pretrained_model"
        print(f"[3/3] loading {ckpt} through ACTPolicyWrapper")
        for name in ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
            assert (ckpt / name).is_file(), f"missing {ckpt / name}"

        from policies.act.policy import ACTPolicyWrapper

        pol = ACTPolicyWrapper(out_dir, device="cpu")  # run dir resolves to checkpoints/last/pretrained_model
        rng = np.random.default_rng(1)
        obs = {
            "state": rng.uniform(-0.5, 0.5, 6).astype(np.float32),
            "overhead": rng.integers(0, 256, (H, W, 3), dtype=np.uint8),
            "wrist": rng.integers(0, 256, (H, W, 3), dtype=np.uint8),
        }
        pol.reset(seed=0)
        a = pol.act(obs, info={"ignored": True})
        print(f"      action={np.array2string(a, precision=3)} dtype={a.dtype} shape={a.shape}")
        assert isinstance(a, np.ndarray) and a.shape == (6,) and a.dtype == np.float32
        assert np.all(np.isfinite(a))
        # queue: with n_action_steps=10 the next 9 calls come from the queue; reset() must clear it
        assert len(pol.policy._action_queue) == 9, len(pol.policy._action_queue)
        pol.reset()
        assert len(pol.policy._action_queue) == 0
        for _ in range(12):  # crosses a chunk boundary
            a = pol.act(obs)
            assert a.shape == (6,) and np.all(np.isfinite(a))
        print(f"PASS ({time.time() - t0:.1f}s)")
        return 0
    finally:
        if args.keep:
            print(f"kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
