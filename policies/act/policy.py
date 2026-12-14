"""Run a LeRobot ACT checkpoint one env step at a time, for eval/ (GPU on the DGX Spark, CPU also works).

Usage from eval/:

    from policies.act.policy import ACTPolicyWrapper

    policy = ACTPolicyWrapper("policies/act/checkpoints/act_kitting")   # run dir or pretrained_model dir
    obs, _ = env.reset(seed=s)
    policy.reset()
    while not done:
        action = policy.act(obs)          # np.float32[6] joint targets in radians, like the dataset's `action`
        obs, r, term, trunc, info = env.step(action)

Observation mapping. ACT was trained on LeRobotDataset keys such as `observation.images.overhead`,
`observation.images.wrist` and `observation.state`; the env (docs/STATUS.md) emits `overhead`, `wrist`, `state`, which match by short name.
For each policy input the wrapper looks in `obs` for:
  1. `key_map[feature]` if you pass a key_map,
  2. the feature name itself (`obs["observation.images.overhead"]`),
  3. the short name (`obs["overhead"]`, `obs["state"]`), or `obs["pixels"]["overhead"]` / `obs["images"]["overhead"]`,
  4. for state only: `obs["agent_pos"]`, `obs["qpos"]`, `obs["joint_pos"]`.
Images must be uint8 HxWx3 (channel-last, as rendered) at the same size as training. They are converted
exactly like LeRobot's own eval path: CHW float32 in [0, 1], then the checkpoint's saved normalizer.

Inference check with random observations (no downloads):

    python -m policies.act.policy --checkpoint /path/to/checkpoint --steps 50
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

STATE_FALLBACK_KEYS = ("agent_pos", "qpos", "joint_pos", "joint_positions")
NESTED_IMAGE_KEYS = ("pixels", "images", "cameras")


def resolve_checkpoint_dir(path: str | Path) -> Path:
    """Accept a training output_dir, a checkpoints/<step> dir, or the pretrained_model dir itself."""
    p = Path(path).expanduser()
    candidates = [
        p,
        p / "pretrained_model",
        p / "checkpoints" / "last" / "pretrained_model",
    ]
    for c in candidates:
        if (c / "config.json").is_file() and (c / "model.safetensors").is_file():
            return c
    raise FileNotFoundError(
        f"No ACT checkpoint under {p}. Expected config.json + model.safetensors in one of: "
        + ", ".join(str(c) for c in candidates)
    )


class ACTPolicyWrapper:
    """Stateful single-env wrapper around a LeRobot ACT checkpoint.

    Implements the Policy interface in docs/STATUS.md: reset(seed=None), act(obs, info=None) -> float32[6],
    plus on_respawn() for eval/'s long run.

    Args:
        checkpoint: training output_dir, checkpoints/<step>, or pretrained_model dir.
        device: "auto" (default) = CUDA if available, else CPU. Inference only; training is GPU-only.
        key_map: optional {policy_feature_name: obs_key} overrides.
        n_action_steps: actions executed per inference call (<= chunk_size). None keeps the trained value.
        temporal_ensemble_coeff: if set (ACT paper uses 0.01), re-plan every step and blend chunks.
            Forces n_action_steps=1. Slower on CPU but usually smoother.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "auto",
        key_map: Mapping[str, str] | None = None,
        n_action_steps: int | None = None,
        temporal_ensemble_coeff: float | None = None,
    ) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.act.modeling_act import ACTPolicy

        self.checkpoint_dir = resolve_checkpoint_dir(checkpoint)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.key_map = dict(key_map or {})

        cfg = PreTrainedConfig.from_pretrained(self.checkpoint_dir)
        if cfg.type != "act":
            raise ValueError(f"{self.checkpoint_dir} is a '{cfg.type}' checkpoint, not 'act'")
        cfg.device = str(self.device)
        # Backbone weights come from model.safetensors; skip torchvision's ImageNet download.
        cfg.pretrained_backbone_weights = None
        if temporal_ensemble_coeff is not None:
            cfg.temporal_ensemble_coeff = temporal_ensemble_coeff
            cfg.n_action_steps = 1
        elif n_action_steps is not None:
            if not 1 <= n_action_steps <= cfg.chunk_size:
                raise ValueError(f"n_action_steps must be in [1, {cfg.chunk_size}], got {n_action_steps}")
            cfg.n_action_steps = n_action_steps

        self.policy = ACTPolicy.from_pretrained(self.checkpoint_dir, config=cfg)
        self.policy.to(self.device).eval()
        self.config = self.policy.config
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=self.config,
            pretrained_path=str(self.checkpoint_dir),
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        self.input_features = dict(self.config.input_features)
        self.action_dim = int(self.config.output_features["action"].shape[0])
        self.reset()

    # ------------------------------------------------------------------ public API
    def reset(self, seed: int | None = None) -> None:
        """Call at every env.reset(): clears the action queue / temporal ensembler.

        ACT is deterministic at inference (VAE latent = 0, no dropout); the seed only pins torch's RNG.
        """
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
        """Map one env observation to one action (np.float32[action_dim]).

        `info` is accepted for the shared Policy interface and ignored: it is privileged sim state.
        """
        batch = self.obs_to_batch(obs)
        batch = self.preprocessor(batch)
        action = self.policy.select_action(batch)
        action = self.postprocessor(action)
        return action.squeeze(0).to("cpu", torch.float32).numpy()

    @property
    def info(self) -> dict[str, Any]:
        return {
            "checkpoint": str(self.checkpoint_dir),
            "input_features": {k: list(v.shape) for k, v in self.input_features.items()},
            "action_dim": self.action_dim,
            "chunk_size": self.config.chunk_size,
            "n_action_steps": self.config.n_action_steps,
            "temporal_ensemble_coeff": self.config.temporal_ensemble_coeff,
            "device": str(self.device),
        }

    # ------------------------------------------------------------------ obs mapping
    def obs_to_batch(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        batch: dict[str, Any] = {}
        for name, feat in self.input_features.items():
            value = self._lookup(obs, name)
            kind = getattr(feat.type, "value", str(feat.type))
            if kind == "VISUAL":
                batch[name] = self._image_to_tensor(name, value, tuple(feat.shape))
            else:
                t = torch.as_tensor(np.asarray(value, dtype=np.float32)).reshape(-1)
                if tuple(t.shape) != tuple(feat.shape):
                    raise ValueError(f"{name}: expected shape {tuple(feat.shape)}, got {tuple(t.shape)}")
                batch[name] = t.unsqueeze(0)
        batch["task"] = [obs.get("task", "")] if isinstance(obs, Mapping) else [""]
        return batch

    def _lookup(self, obs: Mapping[str, Any], name: str) -> Any:
        short = name.rsplit(".", 1)[-1]
        tried = []
        keys = [self.key_map[name]] if name in self.key_map else []
        keys += [name, short]
        for k in keys:
            tried.append(k)
            if k in obs:
                return obs[k]
        for nest in NESTED_IMAGE_KEYS:
            if isinstance(obs.get(nest), Mapping) and short in obs[nest]:
                return obs[nest][short]
            tried.append(f"{nest}.{short}")
        if name == "observation.state":
            for k in STATE_FALLBACK_KEYS:
                tried.append(k)
                if k in obs:
                    return obs[k]
        raise KeyError(
            f"Policy input '{name}' not found in obs (tried {tried}; obs keys: {list(obs)}). "
            "Pass key_map={'" + name + "': '<your obs key>'}."
        )

    @staticmethod
    def _image_to_tensor(name: str, img: Any, chw: tuple[int, ...]) -> torch.Tensor:
        arr = np.asarray(img)
        if arr.dtype != np.uint8:
            raise ValueError(f"{name}: expected uint8 image, got {arr.dtype}")
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"{name}: expected HxWx3 image, got shape {arr.shape}")
        if (3, arr.shape[0], arr.shape[1]) != chw:
            raise ValueError(
                f"{name}: policy was trained on {chw[1]}x{chw[2]} images, env gave {arr.shape[0]}x{arr.shape[1]}. "
                "Render the env camera at the training resolution."
            )
        t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float().div_(255.0)
        return t.unsqueeze(0)


def _fake_obs(wrapper: ACTPolicyWrapper, rng: np.random.Generator) -> dict[str, Any]:
    obs: dict[str, Any] = {}
    for name, feat in wrapper.input_features.items():
        shape = tuple(feat.shape)
        if len(shape) == 3:
            obs[name] = rng.integers(0, 256, (shape[1], shape[2], shape[0]), dtype=np.uint8)
        else:
            obs[name] = rng.normal(0, 0.3, shape).astype(np.float32)
    return obs


def main() -> None:
    p = argparse.ArgumentParser(description="Inference check for an ACT checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--n-action-steps", type=int, default=None)
    p.add_argument("--temporal-ensemble", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    w = ACTPolicyWrapper(args.checkpoint, device=args.device, n_action_steps=args.n_action_steps, temporal_ensemble_coeff=args.temporal_ensemble)
    print(w.info)
    rng = np.random.default_rng(args.seed)
    w.reset()
    times = []
    for _ in range(args.steps):
        obs = _fake_obs(w, rng)
        t0 = time.perf_counter()
        a = w.act(obs)
        if w.device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        assert a.shape == (w.action_dim,) and a.dtype == np.float32 and np.all(np.isfinite(a)), a
    t = np.array(times) * 1000
    print(
        f"OK: {args.steps} steps, action_dim={w.action_dim}, "
        f"latency ms mean={t.mean():.1f} p95={np.percentile(t, 95):.1f} max={t.max():.1f} "
        f"(max = a fresh chunk inference)"
    )


if __name__ == "__main__":
    main()
