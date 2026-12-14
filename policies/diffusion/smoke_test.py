"""End-to-end software check for policies/diffusion/ (no downloads, under a minute). Not a training run.

    python -m policies.diffusion.smoke_test

Runs on the GPU when there is one (the DGX Spark); falls back to CPU only so the code can be checked on
machines without a GPU. Real training is train_spark.py, GPU only.

1. Builds a tiny synthetic LeRobotDataset with the kitting-cell feature layout (docs/STATUS.md).
2. Runs 20 lerobot-train steps of a tiny model through the same command builder train_spark.py uses.
3. Loads the checkpoint with DiffusionPolicyWrapper and checks:
   - act() returns finite float32[6] over 2 episodes, both obs layouts, with a respawn mid-episode,
   - a new chunk is sampled exactly every n_action_steps steps,
   - wrapper output == LeRobot's own preprocessor -> policy -> postprocessor path given the same noise,
   - same seed -> same actions; different seed -> different actions (sampling really is stochastic),
   - the DDPM / num_inference_steps overrides load and run.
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

from policies.diffusion.train_cmd import build_train_cmd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", type=Path, default=Path(tempfile.gettempdir()) / "diffusion_smoke")
    p.add_argument("--keep", action="store_true")
    args = p.parse_args()

    work = args.workdir
    if work.exists():
        shutil.rmtree(work)
    ds_root, out_dir = work / "dataset", work / "train_out"

    print("[1/3] building dummy dataset")
    subprocess.run(
        [sys.executable, "-m", "policies.diffusion.make_dummy_dataset", "--root", str(ds_root)], check=True
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[2/3] 20 lerobot-train steps of a tiny model on {device} (pipeline check, not training)")
    cmd = build_train_cmd(
        dataset_repo_id="local/kitting_dummy",
        dataset_root=str(ds_root),
        output_dir=str(out_dir),
        job_name="diffusion_smoke",
        steps=20,
        batch_size=4,
        save_freq=20,
        log_freq=10,
        device=device,
        num_workers=0,
        use_amp=device == "cuda",
        tiny=True,
    )
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)

    print("[3/3] checking DiffusionPolicyWrapper")
    from lerobot.datasets import LeRobotDataset

    from policies.diffusion import DiffusionPolicy
    from policies.diffusion.policy import DiffusionPolicyWrapper

    assert DiffusionPolicy is DiffusionPolicyWrapper  # eval/ imports it under this name
    w = DiffusionPolicyWrapper(out_dir)
    print(" ", w.info)
    ds = LeRobotDataset("local/kitting_dummy", root=ds_root)

    def frame_obs(i: int, env_layout: bool = False) -> dict:
        item = ds[i]
        obs = {}
        for k in w.input_features:
            v = item[k]
            if v.ndim == 4:  # (n_obs_steps, C, H, W) because of delta_timestamps? take the current frame
                v = v[-1]
            if v.ndim == 3:  # float CHW [0,1] -> uint8 HWC, as the env renders it
                obs[k] = (v.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            else:
                obs[k] = v.numpy()
        if env_layout:
            obs = {k.rsplit(".", 1)[-1]: v for k, v in obs.items()}
        return obs

    # Count chunk inferences.
    calls = {"n": 0}
    orig = w.policy.predict_action_chunk

    def counting(*a, **kw):
        calls["n"] += 1
        return orig(*a, **kw)

    w.policy.predict_action_chunk = counting

    k = w.config.n_action_steps
    for ep in range(2):
        w.reset(seed=ep)
        calls["n"] = 0
        n = 2 * k + 1
        for i in range(n):
            obs = frame_obs(ep * 40 + (i % 40), env_layout=(ep == 1))
            a = w.act(obs, info={"privileged": True})
            assert a.shape == (6,) and a.dtype == np.float32 and np.isfinite(a).all(), a
        assert calls["n"] == 3, f"expected 3 chunk inferences in {n} steps (n_action_steps={k}), got {calls['n']}"
    w.on_respawn()
    w.act(frame_obs(0, env_layout=True))
    print(f"  act(): OK over 2 episodes, both obs layouts; 1 chunk per {k} steps; on_respawn OK")
    w.policy.predict_action_chunk = orig

    # Wrapper vs LeRobot's own path, same obs, same initial noise.
    obs = frame_obs(5)
    w.reset(seed=7)
    a_wrap = w.act(obs)
    g = torch.Generator().manual_seed(7)
    noise = torch.randn((1, w.config.horizon, w.action_dim), generator=g)
    ref = {
        kk: torch.from_numpy(v).permute(2, 0, 1).float().div(255).unsqueeze(0)
        if v.ndim == 3
        else torch.from_numpy(v).unsqueeze(0)
        for kk, v in obs.items()
    }
    ref["task"] = [""]
    w.policy.reset()
    torch.manual_seed(7)
    with torch.no_grad():
        a_ref = w.postprocessor(w.policy.select_action(w.preprocessor(ref), noise=noise)).squeeze(0).numpy()
    np.testing.assert_allclose(a_wrap, a_ref, atol=1e-5)
    print(f"  matches LeRobot pipeline: max |diff| = {np.abs(a_wrap - a_ref).max():.2e}")

    # Seeding.
    def first_actions(seed: int) -> np.ndarray:
        w.reset(seed=seed)
        return np.stack([w.act(frame_obs(i)) for i in range(3)])

    a1, a2, a3 = first_actions(3), first_actions(3), first_actions(4)
    np.testing.assert_allclose(a1, a2, atol=1e-6)
    assert not np.allclose(a1, a3), "different seeds gave identical actions; noise is not being used"
    print("  same seed -> same actions, different seed -> different actions: OK")

    # Sampler overrides.
    for sched, steps in (("DDPM", 8), ("DDIM", 2)):
        w2 = DiffusionPolicyWrapper(out_dir, noise_scheduler=sched, num_inference_steps=steps, n_action_steps=4)
        assert w2.info["noise_scheduler"] == sched and w2.info["num_inference_steps"] == steps
        w2.reset(seed=0)
        a = w2.act(frame_obs(0, env_layout=True))
        assert np.isfinite(a).all()
    print("  DDPM / DDIM / n_action_steps overrides: OK")

    if not args.keep:
        shutil.rmtree(work)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
