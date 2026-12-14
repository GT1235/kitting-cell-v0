"""Write a tiny, random-weight stand-in for SmolVLM2 to a local folder (testing only, no downloads).

SmolVLA builds its backbone from `vlm_model_name` (default `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`):
it reads the VLM's config, processor and tokenizer from the Hugging Face Hub even when it is not loading
weights. That makes every SmolVLA code path need the network. This script writes a folder with the same
*structure* (SmolVLM config, SmolVLM processor, a tokenizer with SmolVLM's special image tokens) but a few
thousand parameters, so the smoke test can run the real LeRobot SmolVLA code on CPU, offline:

    python -m policies.smolvla.make_tiny_vlm --out /tmp/tiny_smolvlm
    lerobot-train --policy.type=smolvla --policy.vlm_model_name=/tmp/tiny_smolvlm --policy.load_vlm_weights=false ...

The tokenizer is a word-level vocabulary built from the instruction strings in `instructions.py` plus a
fallback `[UNK]`. It exercises the tokenize -> pad -> attention-mask path, not language understanding.
Never use this folder for a real run; on Colab the real SmolVLA base checkpoint is used.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# SmolVLM's special tokens. SmolVLA reads `tokenizer.fake_image_token_id` and `tokenizer.global_image_token_id`.
IMAGE_TOKENS = {
    "fake_image_token": "<fake_token_around_image>",
    "image_token": "<image>",
    "global_image_token": "<global-img>",
    "end_of_utterance_token": "<end_of_utterance>",
}
BASE_SPECIAL = ["[PAD]", "[UNK]", "<|im_start|>", "<|im_end|>"]

TINY_TEXT = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    max_position_embeddings=2048,
    rms_norm_eps=1e-5,
)
# SigLIP-style encoder. 512 px / 32 px patches = 16x16 patches, pixel-shuffled by 4 -> 16 tokens per image.
# (The real SmolVLM2 uses 512 px, 16 px patches, scale 4 -> 64 tokens.)
TINY_VISION = dict(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=1,
    num_attention_heads=2,
    image_size=512,
    patch_size=32,
)


def _vocab_words() -> list[str]:
    from policies.smolvla.instructions import all_instructions

    words: set[str] = set()
    for text in all_instructions():
        words.update(re.findall(r"\w+|[^\w\s]", text.lower()))
    words.update(["\n", "pick", "place", "the", "a", "and", "into", "in", "slot", "tray", "part", "parts"])
    return sorted(words)


def build_tokenizer(out: Path):
    from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {}
    for tok in BASE_SPECIAL + list(IMAGE_TOKENS.values()):
        vocab[tok] = len(vocab)
    for w in _vocab_words():
        vocab.setdefault(w, len(vocab))
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tk.normalizer = normalizers.Lowercase()
    tk.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split(Regex(r"\w+|[^\w\s]|\n"), behavior="isolated"), pre_tokenizers.WhitespaceSplit()]
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="<|im_start|>",
        eos_token="<|im_end|>",
        additional_special_tokens=list(IMAGE_TOKENS.values()),
        extra_special_tokens=dict(IMAGE_TOKENS),
        model_max_length=2048,
    )
    fast.save_pretrained(out)
    return fast


def build(out: Path) -> Path:
    from transformers import SmolVLMConfig, SmolVLMImageProcessor, SmolVLMProcessor, SmolVLMVideoProcessor

    out.mkdir(parents=True, exist_ok=True)
    tok = build_tokenizer(out)
    cfg = SmolVLMConfig(
        text_config=dict(model_type="llama", vocab_size=len(tok), pad_token_id=tok.pad_token_id, **TINY_TEXT),
        vision_config=TINY_VISION,
        scale_factor=4,
        image_token_id=tok.convert_tokens_to_ids(IMAGE_TOKENS["image_token"]),
        pad_token_id=tok.pad_token_id,
    )
    cfg.save_pretrained(out)
    image_processor = SmolVLMImageProcessor(
        size={"longest_edge": TINY_VISION["image_size"]},
        max_image_size={"longest_edge": TINY_VISION["image_size"]},
        do_image_splitting=False,
    )
    seq_len = (TINY_VISION["image_size"] // TINY_VISION["patch_size"]) ** 2 // cfg.scale_factor**2
    SmolVLMProcessor(
        image_processor=image_processor,
        tokenizer=tok,
        video_processor=SmolVLMVideoProcessor(),
        image_seq_len=seq_len,
    ).save_pretrained(out)
    (out / "TINY_TEST_MODEL.txt").write_text(
        "Random-weight stand-in for SmolVLM2, written by policies/smolvla/make_tiny_vlm.py. Testing only.\n"
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = build(args.out)
    print(f"wrote tiny SmolVLM stand-in to {out}")
    print(json.dumps({k: v for k, v in TINY_TEXT.items() if k != "max_position_embeddings"}))


if __name__ == "__main__":
    main()
