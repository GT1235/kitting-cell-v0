"""Frozen evaluation splits and seed ranges. Owned by eval/; do not tune against these.

Seed ranges (disjoint by construction):
    [0, TRAIN_SEED_MAX]            training: expert demos, DAgger rollouts, validation, tuning
    dev split                      DEV_SEED_BASE + 10_000 * condition_index + episode
    hard split                     HARD_SEED_BASE + 10_000 * condition_index + episode
    heldout split                  HELDOUT_SEED_BASE + 10_000 * condition_index + episode
    long run                       LONG_RUN_SEED

dev      the five conditions everyone develops against (env/ CONDITIONS).
hard     env/ HARD_CONDITIONS (clutter, part variants, sensor noise): harder, but tunable like dev.
heldout  stress conditions frozen before any results exist, aimed at what breaks programs as much as
         what breaks learned policies (docs/CRITIQUE.md finding 3). Nobody tunes a policy, a config or
         the coded baseline while looking at heldout results; run it once per frozen policy and report
         it next to dev. env/ implements the conditions; eval refuses to run a split whose definition
         changed (see SPLIT_HASH and eval/tests/test_splits.py).
"""
from __future__ import annotations

import hashlib
import json

TRAIN_SEED_MAX = 999_999
DEV_SEED_BASE = 1_000_000
HARD_SEED_BASE = 1_500_000
HELDOUT_SEED_BASE = 2_000_000
LONG_RUN_SEED = 3_000_000
SEEDS_PER_CONDITION = 10_000

SPLITS: dict[str, dict] = {
    "dev": {
        "seed_base": DEV_SEED_BASE,
        "conditions": ("nominal", "new_positions", "distractor", "lighting_camera", "tray_offset"),
    },
    "hard": {
        "seed_base": HARD_SEED_BASE,
        "conditions": ("clutter", "part_variants", "sensor_noise"),  # env/ HARD_CONDITIONS; tunable like dev
    },
    "heldout": {
        "seed_base": HELDOUT_SEED_BASE,
        "conditions": (
            "depth_noise",             # depth noise growing with range, holes at edges, dropout on dark parts
            "same_color_distractor",   # distractor with a target's colour but a different shape
            "touching_parts",          # target parts spawned touching or nearly touching
            "lying_cylinder",          # cylinder on its side
            "size_variation",          # every part scaled by U(0.8, 1.2)
            "color_shift",             # part hue/texture shifted away from the nominal colours
            "tray_rotated",            # tray offset and rotated up to +-15 deg
        ),
    },
}

# Frozen 2026-12-14. Changing the split definition changes this hash and fails eval/tests/test_splits.py:
# that is deliberate. Bump SPLIT_VERSION, update the test, and say why in docs/WHAT_BROKE.md.
SPLIT_VERSION = 1
SPLIT_HASH = "2c6d5034cc66c66c"


def split_hash() -> str:
    blob = json.dumps({"v": SPLIT_VERSION, "train_max": TRAIN_SEED_MAX, "long": LONG_RUN_SEED,
                       "splits": {k: {"seed_base": v["seed_base"], "conditions": list(v["conditions"])}
                                  for k, v in SPLITS.items()}}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def all_conditions() -> tuple[str, ...]:
    return tuple(c for s in SPLITS.values() for c in s["conditions"])


def split_of(condition: str) -> str:
    for name, s in SPLITS.items():
        if condition in s["conditions"]:
            return name
    raise KeyError(condition)


def episode_seed(condition: str, ep: int) -> int:
    """Same seeds for every policy, so cells are paired across policies."""
    s = SPLITS[split_of(condition)]
    if not 0 <= ep < SEEDS_PER_CONDITION:
        raise ValueError(f"episode index {ep} out of range")
    return s["seed_base"] + SEEDS_PER_CONDITION * s["conditions"].index(condition) + ep


def check_disjoint_from_training(seeds, generation_logs=()) -> None:
    """Refuse eval seeds in the training range or used by any dataset's generation_log.json."""
    seeds = set(int(s) for s in seeds)
    bad = sorted(s for s in seeds if s <= TRAIN_SEED_MAX)
    if bad:
        raise SystemExit(f"eval seeds {bad[:5]}... fall in the training range [0, {TRAIN_SEED_MAX}]")
    for path in generation_logs:
        with open(path) as fh:
            log = json.load(fh)
        used = {int(e.get("seed", e.get("demo"))) for e in log.get("episodes", [])
                if e.get("seed", e.get("demo")) is not None}
        clash = sorted(seeds & used)
        if clash:
            raise SystemExit(f"eval seeds {clash[:5]} were used to generate training data ({path})")
