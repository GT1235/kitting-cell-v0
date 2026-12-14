"""End-to-end smoke test for policies/act/ on the GPU (DGX Spark), no downloads, ~30 s.

    python -m policies.act.smoke_test

1. Builds a tiny synthetic LeRobotDataset with the kitting-cell feature layout.
2. Trains a tiny ACT for 20 steps on CUDA with the same `lerobot-train` builder that real training uses.
3. Loads the checkpoint with ACTPolicyWrapper and checks:
   - act() returns finite float32[6] for 2 episodes (reset between them),
   - wrapper output == LeRobot's own preprocessor -> policy -> postprocessor path on a dataset frame,
   - same seed + same obs -> same actions (deterministic at eval time).

Needs a CUDA GPU. `--device cpu` exists only to check the code plumbing on a machine without a GPU
(20 steps of a tiny model on noise); it is not a way to train.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from policies.act.train_cmd import build_train_cmd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", type=Path, default=Path(tempfile.gettempdir()) / "act_smoke")
    p.add_argument("--keep", action="store_true")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = p.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit(
            "No CUDA GPU visible to PyTorch. Run this on the DGX Spark (see policies/act/README.md).\n"
            "Plumbing check without a GPU: python -m policies.act.smoke_test --device cpu"
        )

    work = args.workdir
    if work.exists():
        shutil.rmtree(work)
    ds_root, out_dir = work / "dataset", work / "train_out"

    print("[1/3] building dummy dataset")
    subprocess.run(
        [sys.executable, "-m", "policies.act.make_dummy_dataset", "--root", str(ds_root)],
        check=True,
    )

    print(f"[2/3] training tiny ACT for 20 steps on {args.device}")
    cmd = build_train_cmd(
        dataset_repo_id="local/kitting_dummy",
        dataset_root=str(ds_root),
        output_dir=str(out_dir),
        job_name="act_smoke",
        steps=20,
        batch_size=4,
        save_freq=20,
        device=args.device,
        num_workers=0,
        log_freq=10,
        tiny=True,
    )
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)

    print("[3/3] checking ACTPolicyWrapper")
    from lerobot.datasets import LeRobotDataset

    from policies.act.policy import ACTPolicyWrapper

    torch.manual_seed(0)
    w = ACTPolicyWrapper(out_dir, device=args.device)
    print(w.info)
    ds = LeRobotDataset("local/kitting_dummy", root=ds_root)

    def frame_to_obs(i: int) -> dict:
        item = ds[i]
        obs = {}
        for k in w.input_features:
            v = item[k]
            if v.ndim == 3:  # float CHW [0,1] -> uint8 HWC, as the env renders it
                obs[k] = (v.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            else:
                obs[k] = v.numpy()
        return obs, item

    # eval/ imports it under this name.
    from policies.act import ACTPolicy
    assert ACTPolicy is ACTPolicyWrapper

    # 2 episodes with reset in between; nested / short-key obs exercise the key lookup.
    for ep in range(2):
        w.reset(seed=ep)
        for i in range(25):
            obs, _ = frame_to_obs(ep * 40 + i)
            if ep == 1:  # the env's obs layout (docs/STATUS.md): state / overhead / wrist
                obs = {
                    "overhead": obs["observation.images.overhead"],
                    "wrist": obs["observation.images.wrist"],
                    "state": obs["observation.state"],
                }
            if i == 12:
                w.on_respawn()
            a = w.act(obs, info={"privileged": True})
            assert a.shape == (6,) and a.dtype == np.float32 and np.isfinite(a).all(), a
    print("  act(): OK over 2 episodes, both obs layouts")

    # Wrapper vs LeRobot's own path on the same (uint8-quantized) frame.
    obs, item = frame_to_obs(5)
    w.reset()
    torch.manual_seed(1)
    a_wrap = w.act(obs)
    ref = {k: torch.from_numpy(obs[k]).permute(2, 0, 1).float().div(255).unsqueeze(0)
           if obs[k].ndim == 3 else torch.from_numpy(obs[k]).unsqueeze(0) for k in obs}
    ref["task"] = [""]
    w.policy.reset()
    torch.manual_seed(1)
    with torch.no_grad():
        a_ref = w.postprocessor(w.policy.select_action(w.preprocessor(ref))).squeeze(0).numpy()
    np.testing.assert_allclose(a_wrap, a_ref, atol=1e-4)
    print(f"  matches LeRobot pipeline: max |diff| = {np.abs(a_wrap - a_ref).max():.2e}")

    # Determinism: two fresh resets on the same obs give the same first action.
    w.reset()
    a1 = w.act(obs)
    w.reset()
    a2 = w.act(obs)
    np.testing.assert_allclose(a1, a2, atol=1e-6)
    print("  deterministic after reset: OK")

    if not args.keep:
        shutil.rmtree(work)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
