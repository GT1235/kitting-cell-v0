"""ACT policy wrapper implementing the shared Policy interface (docs/STATUS.md).

Loads a checkpoint written by `lerobot-train --policy.type=act` (lerobot 0.7.1) together with the
pre/post processor pipelines saved next to it (normalization stats live there, not in the model),
and turns the env's observation dict into one absolute joint-position action.

    from policies.act.policy import ACTPolicyWrapper
    pol = ACTPolicyWrapper("outputs/train/act_kitting")   # run dir, checkpoints/<step>, or pretrained_model/
    pol.reset(seed=0)
    action = pol.act(obs)                                   # np.float32[6]
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

TASK = "kit the parts into the tray"
ROBOT_TYPE = "so101_sim"

# env obs key -> LeRobot dataset/policy feature key
OBS_KEY_MAP = {
    "state": "observation.state",
    "overhead": "observation.images.overhead",
    "wrist": "observation.images.wrist",
}


def resolve_pretrained_dir(checkpoint_path: str | Path) -> Path:
    """Accept a training output dir, a checkpoints/<step> dir, or the pretrained_model dir itself."""
    p = Path(checkpoint_path).expanduser()
    candidates = [
        p,
        p / "pretrained_model",
        p / "checkpoints" / "last" / "pretrained_model",
    ]
    for c in candidates:
        if (c / "config.json").is_file() and (c / "model.safetensors").is_file():
            return c
    raise FileNotFoundError(
        f"No ACT checkpoint found at {p}. Expected config.json + model.safetensors in one of: "
        + ", ".join(str(c) for c in candidates)
    )


class ACTPolicyWrapper:
    """Policy interface: reset(seed=None), act(obs, info=None) -> np.float32[6]. Ignores `info`."""

    def __init__(self, checkpoint_path: str | Path, device: str = "cpu"):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.act.modeling_act import ACTPolicy

        self.pretrained_dir = resolve_pretrained_dir(checkpoint_path)
        cfg = PreTrainedConfig.from_pretrained(self.pretrained_dir)
        if cfg.type != "act":
            raise ValueError(f"{self.pretrained_dir} holds a '{cfg.type}' policy, not 'act'.")
        cfg.device = device
        # The saved weights overwrite the backbone anyway; don't let model construction try to
        # download ImageNet weights from torchvision (offline machines, eval speed).
        cfg.pretrained_backbone_weights = None

        self.device = torch.device(device)
        self.policy = ACTPolicy.from_pretrained(self.pretrained_dir, config=cfg)
        self.policy.to(self.device)
        self.policy.eval()

        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=self.pretrained_dir,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )
        self.config = cfg
        self.image_keys = list(cfg.image_features.keys())
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        """Clear the ACT action queue (and temporal ensembler if used). Call at every env reset."""
        if seed is not None:
            torch.manual_seed(seed)
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()

    def _to_batch(self, obs: dict) -> dict:
        batch: dict = {}
        for env_key, feat_key in OBS_KEY_MAP.items():
            if env_key not in obs:
                continue
            arr = np.asarray(obs[env_key])
            if env_key == "state":
                t = torch.from_numpy(arr.astype(np.float32, copy=False))
            else:
                # uint8 HxWx3 -> float32 3xHxW in [0, 1] (same as lerobot's prepare_observation_for_inference)
                t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float() / 255.0
            batch[feat_key] = t.unsqueeze(0).to(self.device)
        missing = [k for k in self.image_keys + ["observation.state"] if k not in batch]
        if missing:
            raise KeyError(f"obs is missing inputs the checkpoint needs: {missing}")
        batch["task"] = TASK
        batch["robot_type"] = ROBOT_TYPE
        return batch

    @torch.no_grad()
    def act(self, obs: dict, info: dict | None = None) -> np.ndarray:
        del info  # privileged sim state is not allowed for learned policies
        batch = self.preprocessor(self._to_batch(obs))
        action = self.policy.select_action(batch)
        action = self.postprocessor(action)
        action = action.detach().to("cpu").numpy().reshape(-1).astype(np.float32)
        return action
