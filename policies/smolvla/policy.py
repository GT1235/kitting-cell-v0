"""Run a fine-tuned LeRobot SmolVLA checkpoint one env step at a time, for eval/ (GPU if present, else CPU).

    from policies.smolvla import SmolVLAPolicy

    pol = SmolVLAPolicy("policies/smolvla/checkpoints/smolvla_n50")   # run dir, checkpoints/<step>, or pretrained_model
    obs, info = env.reset(seed=s); pol.reset(seed=s)
    action = pol.act(obs)          # np.float32[6] joint targets (rad); info is ignored (privileged)

Observation mapping. The checkpoint's preprocessor holds the `--rename_map` used in training
(overhead -> camera1, wrist -> camera2). The wrapper looks up each *dataset* camera in `obs` by its short
name (`obs["overhead"]`, `obs["wrist"]`) or full name (`obs["observation.images.overhead"]`), plus
`obs["state"]` / `obs["observation.state"]`, and LeRobot's own preprocessor renames, tokenizes the
instruction and normalizes. Images: uint8 HxWx3, as rendered. SmolVLA resizes them to 512x512 with padding
itself, but feed the training resolution (240x320) so the comparison with ACT is like for like.

Language. SmolVLA is conditioned on a task string; the wrapper sends `instructions.TASKS[task_id]` (the
string the dataset was labelled with) unless `obs["task"]` or `instruction=` overrides it. `PROBES` in
instructions.py are for a language ablation.

Inference is stochastic (flow matching starts from Gaussian noise). `reset(seed)` seeds torch so a seeded
episode is reproducible on the same machine.

    python -m policies.smolvla.policy --checkpoint <ckpt> --steps 60 [--device cpu]   # latency check, fake obs
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from policies.smolvla.instructions import DEFAULT_TASK_ID, instruction as task_instruction

STATE_KEYS = ("observation.state", "state", "agent_pos", "qpos", "joint_pos")
NESTED_IMAGE_KEYS = ("pixels", "images", "cameras")


def resolve_checkpoint_dir(path: str | Path) -> Path:
    """Accept a training output_dir, a checkpoints/<step> dir, or the pretrained_model dir itself."""
    p = Path(path).expanduser()
    candidates = [p, p / "pretrained_model", p / "checkpoints" / "last" / "pretrained_model"]
    for c in candidates:
        if (c / "config.json").is_file() and (c / "model.safetensors").is_file():
            return c
    raise FileNotFoundError(
        f"No SmolVLA checkpoint under {p}. Expected config.json + model.safetensors in one of: "
        + ", ".join(str(c) for c in candidates)
    )


class SmolVLAPolicyWrapper:
    """Stateful single-env wrapper around a LeRobot SmolVLA checkpoint (docs/STATUS.md Policy interface).

    Args:
        checkpoint: training output_dir, checkpoints/<step>, or pretrained_model dir.
        device: "auto" (CUDA if present, e.g. on the DGX Spark, else CPU). Pass "cpu" to measure the
            deployment-style CPU latency for the report.
        task_id / instruction: language instruction; `instruction` wins if both are given.
        n_action_steps: actions executed per inference call (<= chunk_size, default 50). Lower = re-plan
            more often, more CPU per second of control.
        num_denoise_steps: flow-matching integration steps (trained default 10). The main CPU latency knob.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "auto",
        task_id: str = DEFAULT_TASK_ID,
        instruction: str | None = None,
        n_action_steps: int | None = None,
        num_denoise_steps: int | None = None,
    ) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.checkpoint_dir = resolve_checkpoint_dir(checkpoint)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.instruction = instruction if instruction is not None else task_instruction(task_id)

        cfg = PreTrainedConfig.from_pretrained(self.checkpoint_dir)
        if cfg.type != "smolvla":
            raise ValueError(f"{self.checkpoint_dir} is a '{cfg.type}' checkpoint, not 'smolvla'")
        cfg.device = str(self.device)
        # The checkpoint holds every weight (VLM included); don't fetch SmolVLM2 weights from the Hub first.
        # The VLM's config + tokenizer are still read from `vlm_model_name` (Hub cache on first use).
        cfg.load_vlm_weights = False
        if n_action_steps is not None:
            if not 1 <= n_action_steps <= cfg.chunk_size:
                raise ValueError(f"n_action_steps must be in [1, {cfg.chunk_size}], got {n_action_steps}")
            cfg.n_action_steps = n_action_steps
        if num_denoise_steps is not None:
            cfg.num_steps = int(num_denoise_steps)

        self.policy = SmolVLAPolicy.from_pretrained(self.checkpoint_dir, config=cfg)
        self.policy.to(self.device).eval()
        self.config = self.policy.config
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=self.config,
            pretrained_path=str(self.checkpoint_dir),
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        self.rename_map = self._saved_rename_map()
        self.camera_keys = self._dataset_camera_keys()
        self.action_dim = int(self.config.output_features["action"].shape[0])
        self.reset()

    # ------------------------------------------------------------------ public API
    def reset(self, seed: int | None = None) -> None:
        """Call at every env.reset(): clears the action queue. `seed` pins the flow-matching noise."""
        if seed is not None:
            torch.manual_seed(seed)
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()

    def on_respawn(self) -> None:
        """eval/ long run: parts respawned mid-episode, so drop the stale action chunk."""
        self.policy.reset()

    @torch.no_grad()
    def act(self, obs: Mapping[str, Any], info: Mapping[str, Any] | None = None) -> np.ndarray:
        """One env observation -> one action (np.float32[action_dim]). `info` is ignored (privileged)."""
        batch = self.obs_to_batch(obs)
        batch = self.preprocessor(batch)
        action = self.policy.select_action(batch)
        action = self.postprocessor(action)
        return action.squeeze(0).to("cpu", torch.float32).numpy()

    @property
    def info(self) -> dict[str, Any]:
        return {
            "checkpoint": str(self.checkpoint_dir),
            "cameras (dataset -> policy)": {k: self.rename_map.get(k, k) for k in self.camera_keys},
            "instruction": self.instruction,
            "action_dim": self.action_dim,
            "chunk_size": self.config.chunk_size,
            "n_action_steps": self.config.n_action_steps,
            "num_denoise_steps": self.config.num_steps,
            "device": str(self.device),
            "params_M": round(sum(p.numel() for p in self.policy.parameters()) / 1e6, 1),
        }

    # ------------------------------------------------------------------ obs mapping
    def obs_to_batch(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        batch: dict[str, Any] = {}
        for key in self.camera_keys:
            batch[key] = self._image_to_tensor(key, self._lookup_image(obs, key))
        state = next((obs[k] for k in STATE_KEYS if k in obs), None)
        if state is None:
            raise KeyError(f"no joint state in obs (tried {STATE_KEYS}; obs keys: {list(obs)})")
        st = torch.as_tensor(np.asarray(state, dtype=np.float32)).reshape(-1)
        want = tuple(self.config.input_features["observation.state"].shape)
        if tuple(st.shape) != want:
            raise ValueError(f"observation.state: expected shape {want}, got {tuple(st.shape)}")
        batch["observation.state"] = st.unsqueeze(0)
        task = obs.get("task") if isinstance(obs.get("task"), str) else self.instruction
        batch["task"] = [task]
        return batch

    def _saved_rename_map(self) -> dict[str, str]:
        for step in self.preprocessor.steps:
            if hasattr(step, "rename_map"):
                return dict(step.rename_map)
        return {}

    def _dataset_camera_keys(self) -> list[str]:
        """Camera keys the obs must provide, in dataset naming (inverse of the training rename map)."""
        inverse = {v: k for k, v in self.rename_map.items()}
        keys = []
        for name in self.config.image_features:
            if name in inverse:
                keys.append(inverse[name])
            elif not self.rename_map:  # trained without renaming: policy keys are dataset keys
                keys.append(name)
            # else: a base-model camera we never fed (camera3 / empty_camera_*): SmolVLA pads it.
        if not keys:
            raise ValueError(f"no camera inputs resolved from {list(self.config.image_features)} / {self.rename_map}")
        return keys

    @staticmethod
    def _lookup_image(obs: Mapping[str, Any], key: str) -> Any:
        short = key.rsplit(".", 1)[-1]
        for k in (key, short):
            if k in obs:
                return obs[k]
        for nest in NESTED_IMAGE_KEYS:
            if isinstance(obs.get(nest), Mapping) and short in obs[nest]:
                return obs[nest][short]
        raise KeyError(f"camera '{key}' not in obs (tried '{key}', '{short}'; obs keys: {list(obs)})")

    @staticmethod
    def _image_to_tensor(name: str, img: Any) -> torch.Tensor:
        arr = np.asarray(img)
        if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"{name}: expected uint8 HxWx3 image, got {arr.dtype} {arr.shape}")
        t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float().div_(255.0)
        return t.unsqueeze(0)


def fake_obs(wrapper: SmolVLAPolicyWrapper, rng: np.random.Generator, hw=(240, 320)) -> dict[str, Any]:
    obs: dict[str, Any] = {k.rsplit(".", 1)[-1]: rng.integers(0, 256, (*hw, 3), dtype=np.uint8) for k in wrapper.camera_keys}
    obs["state"] = rng.normal(0, 0.3, 6).astype(np.float32)
    return obs


def main() -> None:
    p = argparse.ArgumentParser(description="Latency check for a SmolVLA checkpoint (fake observations)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="auto", help="auto | cuda | cpu (cpu = station-style deployment cost)")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--n-action-steps", type=int, default=None)
    p.add_argument("--num-denoise-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    w = SmolVLAPolicyWrapper(a.checkpoint, device=a.device, n_action_steps=a.n_action_steps, num_denoise_steps=a.num_denoise_steps)
    print(w.info)
    rng = np.random.default_rng(a.seed)
    w.reset(seed=a.seed)
    times = []
    for _ in range(a.steps):
        obs = fake_obs(w, rng)
        t0 = time.perf_counter()
        act = w.act(obs)
        times.append(time.perf_counter() - t0)
        assert act.shape == (w.action_dim,) and act.dtype == np.float32 and np.isfinite(act).all(), act
    t = np.array(times) * 1000
    chunk = t.max()
    print(
        f"OK: {a.steps} steps | per-step mean {t.mean():.1f} ms | chunk inference (max) {chunk:.0f} ms | "
        f"30 Hz budget 33 ms -> {'fits' if chunk <= 33.3 else 'overruns one step per chunk'}"
    )


if __name__ == "__main__":
    main()
