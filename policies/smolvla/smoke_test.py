"""End-to-end code check for policies/smolvla/ (no network, under a minute). Not training.

    python -m policies.smolvla.smoke_test

Run it on the DGX Spark before the real sweep: it uses the GPU when one is visible. It also runs without a
GPU, because the model is a 0.3M-parameter random stand-in trained for 6 steps: it checks code paths and
produces no usable policy. Real training is GPU-only (sweep.py refuses to start without CUDA).

The real run fine-tunes `lerobot/smolvla_base` (a Hub download). This test swaps in a tiny random-weight
stand-in with the same structure (make_tiny_vlm.py + make_tiny_base.py) and runs the *same* commands:

1. dummy dataset in the docs/STATUS.md schema (8 episodes), plus a relabelled copy (relabel_task.py),
2. the demo-count sweep (sweep.py) with 2 and 4 demos, through `lerobot-train --policy.path=<base>
   --rename_map=... --dataset.episodes=[...]`, 6 steps each (GPU if visible),
3. checks on the result:
   - each run trained on exactly its N episodes, and the sweep manifest lists both runs as done,
   - the checkpoint normalizes with the dataset's stats, not the base model's,
   - SmolVLAPolicyWrapper: act() gives finite float32[6] over 2 episodes and both obs layouts,
   - wrapper output == LeRobot's own preprocessor -> policy -> postprocessor path (same seed),
   - same seed -> same actions; the instruction reaches the tokenizer (probe strings tokenize differently),
   - the relabelled dataset loads and serves the new instruction.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # nothing here may touch the network


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", type=Path, default=Path(tempfile.gettempdir()) / "smolvla_smoke")
    p.add_argument("--keep", action="store_true")
    a = p.parse_args()

    from policies.smolvla import make_dummy_dataset, make_tiny_base, relabel_task, sweep
    from policies.smolvla.instructions import PROBES, TASKS

    work = a.workdir
    if work.exists():
        shutil.rmtree(work)
    ds_root, base_dir, runs_root = work / "dataset", work / "tiny_smolvla_base", work / "runs"

    print("[1/4] tiny SmolVLA base stand-in + dummy dataset")
    make_tiny_base.build(base_dir, work / "tiny_smolvlm")
    make_dummy_dataset.build(ds_root, "local/smolvla_dummy", episodes=8, frames=20, height=240, width=320,
                             seed=0, task=TASKS["kit"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  device: {device}")
    print("[2/4] demo-count sweep (2 and 4 demos), same lerobot-train command as the Spark run")
    runs = sweep.plan(dataset_repo_id="local/smolvla_dummy", dataset_root=str(ds_root), output_root=str(runs_root),
                      demos=(2, 4), available_episodes=sweep.count_episodes("local/smolvla_dummy", str(ds_root)),
                      policy_path=str(base_dir), steps=6, batch_size=2, save_freq=6, log_freq=3,
                      device=device, num_workers=0)
    import subprocess

    for r in runs:
        print(" ".join(r["cmd"]))
        subprocess.run(r["cmd"], check=True)
        assert sweep.next_cmd(r) is None, "finished run should be skipped on re-run"
    # An interrupted run (checkpoint before the final step) must resume, not be skipped.
    step_file = Path(runs[0]["output_dir"]) / "checkpoints/last/training_state/training_step.json"
    st = json.loads(step_file.read_text())
    step_file.write_text(json.dumps(st | {"step": 3}))
    assert sweep.next_cmd(runs[0])[-1] == "--resume=true", sweep.next_cmd(runs[0])
    step_file.write_text(json.dumps(st))
    manifest = json.loads(sweep.write_manifest(runs, runs_root, {"smoke": True}).read_text())
    assert all(r["done"] for r in manifest["runs"]), manifest
    for r in runs:
        tc = json.loads((Path(r["output_dir"]) / "checkpoints/last/pretrained_model/train_config.json").read_text())
        assert tc["dataset"]["episodes"] == list(range(r["num_demos"])), tc["dataset"]["episodes"]
        assert tc["rename_map"]["observation.images.overhead"] == "observation.images.camera1"
    print("  sweep: each run used exactly its N episodes; manifest OK")

    print("[3/4] SmolVLAPolicyWrapper on the 4-demo checkpoint")
    from lerobot.datasets import LeRobotDataset

    from policies.smolvla import SmolVLAPolicy
    from policies.smolvla.policy import SmolVLAPolicyWrapper

    assert SmolVLAPolicy is SmolVLAPolicyWrapper
    w = SmolVLAPolicyWrapper(runs[-1]["output_dir"], device=device)
    print(" ", w.info)
    norm = next(s for s in w.preprocessor.steps if hasattr(s, "stats") and s.stats)
    mean = np.asarray(norm.stats["observation.state"]["mean"])
    assert np.abs(mean).max() < 1.0, f"state mean {mean} looks like the base model's stats (5.0), not the dataset's"
    print("  normalizer uses dataset stats, not the base model's: OK")

    ds = LeRobotDataset("local/smolvla_dummy", root=ds_root)

    def frame_obs(i: int, layout: str) -> dict:
        item = ds[i]
        img = {k: (item[f"observation.images.{k}"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
               for k in ("overhead", "wrist")}
        state = item["observation.state"].numpy()
        if layout == "env":  # docs/STATUS.md env obs
            return {"overhead": img["overhead"], "wrist": img["wrist"], "state": state}
        return {f"observation.images.{k}": v for k, v in img.items()} | {"observation.state": state}

    for ep, layout in enumerate(("env", "lerobot")):
        w.reset(seed=ep)
        for i in range(15):
            if i == 7:
                w.on_respawn()
            act = w.act(frame_obs(ep * 20 + i, layout), info={"privileged": True})
            assert act.shape == (6,) and act.dtype == np.float32 and np.isfinite(act).all(), act
    print("  act(): OK over 2 episodes, both obs layouts")

    obs = frame_obs(3, "env")
    w.reset(seed=1)
    a_wrap = w.act(obs)
    ref = {f"observation.images.{k}": torch.from_numpy(obs[k]).permute(2, 0, 1).float().div(255).unsqueeze(0)
           for k in ("overhead", "wrist")}
    ref["observation.state"] = torch.from_numpy(obs["state"]).unsqueeze(0)
    # (the preprocessor moves the batch to the wrapper's device)
    ref["task"] = [TASKS["kit"]]
    w.policy.reset()
    torch.manual_seed(1)
    with torch.no_grad():
        a_ref = w.postprocessor(w.policy.select_action(w.preprocessor(ref))).squeeze(0).numpy()
    np.testing.assert_allclose(a_wrap, a_ref, atol=1e-4)
    print(f"  matches LeRobot pipeline: max |diff| = {np.abs(a_wrap - a_ref).max():.2e}")

    w.reset(seed=7)
    a1 = w.act(obs)
    w.reset(seed=7)
    a2 = w.act(obs)
    np.testing.assert_allclose(a1, a2, atol=1e-6)
    print("  same seed -> same action: OK")

    def tokens(text: str):
        return w.preprocessor(w.obs_to_batch(obs | {"task": text}))["observation.language.tokens"]

    assert not torch.equal(tokens(TASKS["kit"]), tokens(PROBES["unrelated"]))
    print("  instruction reaches the tokenizer: OK")

    print("[4/4] relabelled dataset")
    relabel_task.relabel(ds_root, work / "dataset_detailed", TASKS["kit_detailed"])
    ds2 = LeRobotDataset("local/smolvla_dummy", root=work / "dataset_detailed")
    assert ds2[0]["task"] == TASKS["kit_detailed"], ds2[0]["task"]
    assert ds2.num_episodes == ds.num_episodes
    print("  relabelled copy loads with the new instruction: OK")

    if not a.keep:
        shutil.rmtree(work)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
