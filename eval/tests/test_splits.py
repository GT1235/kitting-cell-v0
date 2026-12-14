"""Seed ranges and the frozen held-out split.  python -m pytest eval/tests -q"""
import json

import pytest

from eval import splits
from eval.run import main


def test_split_definition_is_frozen():
    # Fails if anyone edits a split. Deliberate: bump SPLIT_VERSION + SPLIT_HASH and log why.
    assert splits.split_hash() == splits.SPLIT_HASH == "2c6d5034cc66c66c"


def test_seed_ranges_are_disjoint():
    dev = {splits.episode_seed(c, e) for c in splits.SPLITS["dev"]["conditions"] for e in range(200)}
    held = {splits.episode_seed(c, e) for c in splits.SPLITS["heldout"]["conditions"] for e in range(200)}
    assert min(dev) > splits.TRAIN_SEED_MAX and min(held) > splits.TRAIN_SEED_MAX
    assert not dev & held and splits.LONG_RUN_SEED not in dev | held
    hard = {splits.episode_seed(c, e) for c in splits.SPLITS["hard"]["conditions"] for e in range(200)}
    assert not hard & (dev | held) and max(dev) < splits.HARD_SEED_BASE
    assert max(hard) < splits.HELDOUT_SEED_BASE and max(held) < splits.LONG_RUN_SEED
    assert len(dev) == 5 * 200 and len(held) == 7 * 200


def test_refuses_training_seeds(tmp_path):
    with pytest.raises(SystemExit):
        splits.check_disjoint_from_training([5])
    log = tmp_path / "generation_log.json"
    log.write_text(json.dumps({"episodes": [{"demo": 1_000_003}, {"demo": 7}]}))
    with pytest.raises(SystemExit):
        splits.check_disjoint_from_training([1_000_003], [log])
    splits.check_disjoint_from_training([1_000_004], [log])


def test_heldout_split_runs_on_stub_and_writes_separate_files(tmp_path):
    main(["--policy", "expert", "--stub", "--split", "heldout", "--conditions", "tray_rotated",
          "--episodes", "2", "--videos", "0", "--dataset-log", "--out", str(tmp_path)])
    assert (tmp_path / "results/summary_expert_heldout.csv").exists()
    assert not (tmp_path / "results/long_run_expert.csv").exists()
    assert (tmp_path / "plots/success_rate_heldout.png").exists()


def test_condition_must_belong_to_split(tmp_path):
    with pytest.raises(SystemExit):
        main(["--policy", "expert", "--stub", "--conditions", "tray_rotated", "--episodes", "1",
              "--out", str(tmp_path)])
