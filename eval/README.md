# eval/ — evaluation harness

Runs a policy across every condition with seeded episodes and reports results the way a factory customer would judge a station.

```bash
python -m eval.run --policy expert                    # done-when command (real env/ + expert/)
python -m eval.run --policy expert --stub             # harness test on eval's stub env
python -m eval.run --policy act --checkpoint PATH     # ACT on CPU (also smolvla, diffusion, *_dagger)
python -m eval.run --policy coded
python -m pytest eval/tests -q
```

Useful flags: `--split dev|hard|heldout`, `--episodes 50` (default), `--conditions nominal distractor`, `--long-run-minutes 30` (0 skips),
`--latency-steps K` (delay actions K control steps to match hardware), `--videos N` (N successes + N failures),
`--workers 4` (parallel episodes), `--max-episode-seconds 60`.

## What it measures

| Metric | How |
|---|---|
| Success rate | Every target part seated in a correct slot, nothing off the table, gripper empty. Wilson 95% CI. |
| Per-part placement rate | Correctly seated parts / target parts, overall and per part type, Wilson 95% CI. |
| Cycle time | Sim seconds per correctly seated part, and parts per hour. Failed episodes count their full time. |
| Failure taxonomy | One primary label per failed episode, auto-labelled from sim state (below). Event counts are kept too. |
| Long run | 30 sim-minutes on `nominal`, parts respawn after each completed tray. Stalls, recoveries, mean parts between failures. |
| Videos | Overhead + wrist side by side, chosen successes and failures replayed from their seed. |

Failure labels, in priority order for the primary label:

- **collision**: arm touched something it shouldn't (`info["collision"]` rising edge)
- **drop**: a held part was let go and is not in a slot 0.5 s later, or left the table
- **wrong_slot**: part (or the distractor) ends up in a slot not assigned to it
- **misaligned**: correct slot, not seated
- **missed_grasp**: gripper closed and no part was held within 0.5 s
- **timeout**: anything else at the time limit (parts untouched, part still in hand)

Long run: a **stall** is no new correct placement for `--stall-seconds` (30); it counts as an operator intervention and the parts respawn.
A **recovery** is a drop or missed grasp whose part the policy later seats on its own. Mean parts between failures = parts placed / (failure events + stalls).

## Splits and seeds (`eval/splits.py`, frozen)

| range | used by |
|---|---|
| `0 – 999,999` | training only: expert demos, DAgger rollouts, validation, tuning |
| `1,000,000 + 10,000·i + ep` | **dev** split: the 5 env conditions (`nominal`, `new_positions`, `distractor`, `lighting_camera`, `tray_offset`) |
| `1,500,000 + 10,000·i + ep` | **hard** split: env's `clutter`, `part_variants`, `sensor_noise` (tunable like dev) |
| `2,000,000 + 10,000·i + ep` | **heldout** split: 7 stress conditions nobody tunes against |
| `3,000,000` | the 30-minute long run |

Before running, eval refuses any seed in the training range or listed in a `datasets/*/generation_log.json`
(override the files with `--dataset-log`). Seeds are identical for every policy, so cells are paired.

The heldout split (`python -m eval.run --policy X --split heldout`) is frozen: `depth_noise`, `same_color_distractor`,
`touching_parts`, `lying_cylinder`, `size_variation`, `color_shift`, `tray_rotated`. Run it once per frozen policy and
report it next to dev. Never tune against it. Its results go to `*_heldout.csv` / `*_heldout.png` (hard: `*_hard.*`). Pixel policies also get `obs["overhead_depth"]`, where `depth_noise` acts. Editing the split
fails `eval/tests/test_splits.py` on purpose. env/ implements the conditions; until it does, eval says which one is missing.
Videos replay the chosen seeds and warn if the replay outcome differs (a determinism check).

## Outputs

- `eval/results/episodes_<policy>.csv`: one row per episode with label, events and per-part outcome
- `eval/results/summary_<policy>.csv`: one row per condition
- `eval/results/long_run_<policy>.csv`
- `eval/results/table.md`: markdown table for `docs/REPORT.md` (all policies run so far)
- `eval/plots/`: success rate, failure taxonomy, parts/hour, per-part rate (all policies run so far)
- `eval/videos/<policy>_<condition>_seed<N>_<label>.mp4` (gitignored)

With the stub env everything goes to `eval/stub_out/` instead (gitignored), so stub numbers never mix with real ones.

## Interface to other workstreams

`eval/contract.py` documents what eval needs from `env/` and from policies; `eval/adapter.py` is the only file that imports
other workstreams. The stub (`eval/stub_env.py`) is a kinematic stand-in that follows the contract, used to build and test
the harness before env/ existed. Its numbers mean nothing about the real task.
