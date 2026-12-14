"""Run a LeRobot Diffusion Policy checkpoint on CPU, one env step at a time, for eval/.

    from policies.diffusion import DiffusionPolicy

    pol = DiffusionPolicy("policies/diffusion/checkpoints/diffusion_kitting_v0")
    obs, info = env.reset(seed=s); pol.reset(seed=s)
    action = pol.act(obs)       # np.float32[6] joint targets in radians; info is ignored

Implements the Policy interface in docs/STATUS.md (reset / act) plus on_respawn() for eval/'s long run.

How it differs from ACT at run time:
  - It keeps the last `n_obs_steps` (2) observations, so the first step after reset() repeats the first
    observation to fill the history. Call reset() at every env.reset() and on_respawn() after a respawn.
  - Every `n_action_steps` (32) steps it runs `num_inference_steps` denoising passes of the U-Net to sample
    a new action chunk. That one step is the expensive one; the other 31 just pop the queue.
  - Sampling is stochastic. reset(seed) seeds the initial noise (own generator) and torch's global RNG
    (DDPM adds fresh noise each step), so a seeded episode is reproducible.

Observation mapping: the env (docs/STATUS.md) emits `state`, `overhead`, `wrist`; the checkpoint expects
`observation.state`, `observation.images.overhead`, `observation.images.wrist`. For each policy input the
wrapper looks for key_map[feature], then the full name, then the short name, then obs["pixels"|"images"][short].
Images must be uint8 HxWx3 at the training size (240x320). They are converted like LeRobot's own eval path
(CHW float32 in [0, 1]); the checkpoint's saved processors then normalize them.

Smoke / latency check on a checkpoint (GPU if there is one, e.g. on the DGX Spark):

    python -m policies.diffusion.policy --checkpoint <dir> --steps 96 [--device cuda|cpu]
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
    candidates = [p, p / "pretrained_model", p / "checkpoints" / "last" / "pretrained_model"]
    for c in candidates:
        if (c / "config.json").is_file() and (c / "model.safetensors").is_file():
            return c
    raise FileNotFoundError(
        f"No Diffusion Policy checkpoint under {p}. Expected config.json + model.safetensors in one of: "
        + ", ".join(str(c) for c in candidates)
    )


class DiffusionPolicyWrapper:
    """Stateful single-env wrapper around a LeRobot Diffusion Policy checkpoint.

    Args:
        checkpoint: training output_dir, checkpoints/<step>, or pretrained_model dir.
        device: "auto" (default) = "cuda" if available (DGX Spark), else "cpu".
        key_map: optional {policy_feature_name: obs_key} overrides.
        n_action_steps: actions executed per chunk (1 .. horizon - n_obs_steps + 1). None keeps the trained value.
            Smaller = more reactive, but more chunk inferences per second.
        num_inference_steps: denoising steps per chunk. None keeps the trained value (10). Fewer = faster.
        noise_scheduler: "DDIM" or "DDPM" to override the sampler. DDIM is deterministic given the
            initial noise and works with few steps; DDPM needs ~100 steps.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "auto",
        key_map: Mapping[str, str] | None = None,
        n_action_steps: int | None = None,
        num_inference_steps: int | None = None,
        noise_scheduler: str | None = None,
    ) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

        self.checkpoint_dir = resolve_checkpoint_dir(checkpoint)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.key_map = dict(key_map or {})

        cfg = PreTrainedConfig.from_pretrained(self.checkpoint_dir)
        if cfg.type != "diffusion":
            raise ValueError(f"{self.checkpoint_dir} is a '{cfg.type}' checkpoint, not 'diffusion'")
        cfg.device = str(self.device)
        # Backbone weights come from model.safetensors; skip torchvision's ImageNet download.
        cfg.pretrained_backbone_weights = None
        if noise_scheduler is not None:
            cfg.noise_scheduler_type = noise_scheduler
        if num_inference_steps is not None:
            cfg.num_inference_steps = num_inference_steps
        if n_action_steps is not None:
            hi = cfg.horizon - cfg.n_obs_steps + 1
            if not 1 <= n_action_steps <= hi:
                raise ValueError(f"n_action_steps must be in [1, {hi}], got {n_action_steps}")
            cfg.n_action_steps = n_action_steps

        self.policy = DiffusionPolicy.from_pretrained(self.checkpoint_dir, config=cfg)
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
        self._gen = torch.Generator(device="cpu")
        self.reset()

    # ------------------------------------------------------------------ public API
    def reset(self, seed: int | None = None) -> None:
        """Call at every env.reset(): clears the observation history and action queue, reseeds sampling."""
        if seed is not None:
            torch.manual_seed(seed)
            self._gen.manual_seed(seed)
        else:
            self._gen.seed()
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()

    def on_respawn(self) -> None:
        """eval/ long run: parts respawned mid-episode, so drop the stale chunk and observation history."""
        self.policy.reset()

    @torch.no_grad()
    def act(self, obs: Mapping[str, Any], info: Mapping[str, Any] | None = None) -> np.ndarray:
        """Map one env observation to one action (np.float32[action_dim]).

        `info` is accepted for the shared Policy interface and ignored: it is privileged sim state.
        """
        batch = self.preprocessor(self.obs_to_batch(obs))
        # Initial noise from our own generator, so seeding is per-policy. Only used when a new chunk is sampled.
        noise = torch.randn(
            (1, self.config.horizon, self.action_dim), generator=self._gen, dtype=torch.float32
        ).to(self.device)
        action = self.policy.select_action(batch, noise=noise)
        action = self.postprocessor(action)
        return action.squeeze(0).to("cpu", torch.float32).numpy()

    @property
    def info(self) -> dict[str, Any]:
        c = self.config
        return {
            "checkpoint": str(self.checkpoint_dir),
            "input_features": {k: list(v.shape) for k, v in self.input_features.items()},
            "action_dim": self.action_dim,
            "n_obs_steps": c.n_obs_steps,
            "horizon": c.horizon,
            "n_action_steps": c.n_action_steps,
            "noise_scheduler": c.noise_scheduler_type,
            "num_inference_steps": self.policy.diffusion.num_inference_steps,
            "params_M": round(sum(p.numel() for p in self.policy.parameters()) / 1e6, 1),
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
        batch["task"] = [obs.get("task", "")]
        return batch

    def _lookup(self, obs: Mapping[str, Any], name: str) -> Any:
        short = name.rsplit(".", 1)[-1]
        keys = ([self.key_map[name]] if name in self.key_map else []) + [name, short]
        tried = list(keys)
        for k in keys:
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


def fake_obs(wrapper: DiffusionPolicyWrapper, rng: np.random.Generator) -> dict[str, Any]:
    """Random obs in the env's layout (short keys), at the checkpoint's input shapes."""
    obs: dict[str, Any] = {}
    for name, feat in wrapper.input_features.items():
        shape = tuple(feat.shape)
        short = name.rsplit(".", 1)[-1]
        if len(shape) == 3:
            obs[short] = rng.integers(0, 256, (shape[1], shape[2], shape[0]), dtype=np.uint8)
        else:
            obs[short] = rng.normal(0, 0.3, shape).astype(np.float32)
    return obs


def time_steps(wrapper: DiffusionPolicyWrapper, steps: int, seed: int = 0) -> np.ndarray:
    """Per-step act() wall time in ms over `steps` steps from a fresh reset."""
    rng = np.random.default_rng(seed)
    wrapper.reset(seed=seed)
    times = []
    for _ in range(steps):
        obs = fake_obs(wrapper, rng)
        t0 = time.perf_counter()
        a = wrapper.act(obs)
        times.append(time.perf_counter() - t0)
        assert a.shape == (wrapper.action_dim,) and a.dtype == np.float32 and np.all(np.isfinite(a)), a
    return np.array(times) * 1000


def main() -> None:
    p = argparse.ArgumentParser(description="Smoke test + latency for a Diffusion Policy checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--steps", type=int, default=96)
    p.add_argument("--n-action-steps", type=int, default=None)
    p.add_argument("--num-inference-steps", type=int, default=None)
    p.add_argument("--noise-scheduler", choices=["DDIM", "DDPM"], default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    w = DiffusionPolicyWrapper(
        args.checkpoint,
        device=args.device,
        n_action_steps=args.n_action_steps,
        num_inference_steps=args.num_inference_steps,
        noise_scheduler=args.noise_scheduler,
    )
    print(w.info)
    t = time_steps(w, args.steps, args.seed)
    print(
        f"OK: {args.steps} steps, action_dim={w.action_dim}, latency ms mean={t.mean():.1f} "
        f"p95={np.percentile(t, 95):.1f} max={t.max():.1f} (max = a fresh chunk inference)"
    )


if __name__ == "__main__":
    main()
