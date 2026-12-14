"""Write a tiny stand-in for `lerobot/smolvla_base` to a local folder (testing only, no downloads).

The real fine-tune starts from the pretrained checkpoint with `--policy.path=lerobot/smolvla_base` and maps
our camera names onto the base model's (`camera1`, `camera2`, `camera3`) with `--rename_map`. This script
writes a checkpoint with the same *shape*: SmolVLA config, three `camera*` inputs, state/action of 6, saved
pre/post-processors, but built on the tiny random VLM from `make_tiny_vlm.py`. Fine-tuning from it runs the
exact code path the Colab run takes (from_pretrained, rename map, dataset stats override), on CPU in seconds.

    python -m policies.smolvla.make_tiny_base --out /tmp/tiny_smolvla_base [--vlm /tmp/tiny_smolvlm]
"""

from __future__ import annotations

import argparse
from pathlib import Path

BASE_CAMERAS = ("camera1", "camera2", "camera3")
# Small enough to train a few CPU steps; same structure as the base model.
TINY_POLICY = dict(
    chunk_size=10,
    n_action_steps=10,
    num_steps=2,  # flow-matching denoising steps at inference (base: 10)
    num_vlm_layers=2,
    num_expert_layers=2,
    self_attn_every_n_layers=2,
    expert_width_multiplier=0.5,
    tokenizer_max_length=16,
    scheduler_warmup_steps=2,
    scheduler_decay_steps=20,
)


def build(out: Path, vlm_dir: Path) -> Path:
    import numpy as np
    import torch

    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    if not (vlm_dir / "config.json").is_file():
        from policies.smolvla.make_tiny_vlm import build as build_vlm

        build_vlm(vlm_dir)

    torch.manual_seed(0)
    inputs = {f"observation.images.{c}": PolicyFeature(FeatureType.VISUAL, (3, 256, 256)) for c in BASE_CAMERAS}
    inputs["observation.state"] = PolicyFeature(FeatureType.STATE, (6,))
    cfg = SmolVLAConfig(
        device="cpu",
        vlm_model_name=str(vlm_dir),
        load_vlm_weights=False,  # tiny VLM has no weights file; its random init is saved below
        push_to_hub=False,
        input_features=inputs,
        output_features={"action": PolicyFeature(FeatureType.ACTION, (6,))},
        **TINY_POLICY,
    )
    policy = SmolVLAPolicy(cfg)
    # "Pretraining" stats in a different scale from our dataset, so the smoke test can check that
    # fine-tuning replaces them with the dataset's (as lerobot-train does for the real base model).
    stats = {
        k: {"mean": np.full(6, 5.0, np.float32), "std": np.full(6, 2.0, np.float32),
            "min": np.full(6, -1.0, np.float32), "max": np.full(6, 11.0, np.float32)}
        for k in ("observation.state", "action")
    }
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
    out.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(out)
    pre.save_pretrained(out)
    post.save_pretrained(out)
    n = sum(p.numel() for p in policy.parameters())
    print(f"wrote tiny SmolVLA base ({n/1e6:.2f}M params) to {out}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--vlm", type=Path, default=None, help="tiny VLM folder (made if missing); default <out>_vlm")
    a = p.parse_args()
    build(a.out, a.vlm or a.out.with_name(a.out.name + "_vlm"))


if __name__ == "__main__":
    main()
