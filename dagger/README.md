# dagger/ — one DAgger round + a matched plain-demo control

Question: given a trained ACT policy, is it better to spend N more frames of data on **DAgger** (expert labels
on the states ACT itself visits) or on **N more plain expert demos**? This folder builds both datasets so they
can be retrained with identical settings and compared in `eval/`.

**Where things run.** Rollouts, relabeling and real retraining run on the **DGX Spark** (GPU). Nothing here
trains on CPU or Colab. The only CPU training is a 20-step tiny model inside the smoke test, to have a
checkpoint to roll out; it is a code test, not a result.

## Done when

```bash
python -m dagger.smoke_test        # CPU code test, ~3 min, ends with SMOKE TEST PASSED
python -m dagger.check_relabel --episodes 30 --bursts 3   # relabeler sanity numbers (no cameras, ~1.5 min)
```

## The real round (on the DGX Spark)

Needs: the base dataset from `expert.generate` (`datasets/kitting_expert_v0`) and an ACT checkpoint trained
on it (`policies/act/`). From the repo root:

```bash
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"

# 1) roll out ACT (GPU inference), relabel, build the matched control, aggregate (~sim-bound, minutes)
python -m dagger.run_round --checkpoint policies/act/checkpoints/act_kitting_v0 \
    --base-dataset datasets/kitting_expert_v0 --episodes 50 --device cuda

# 2) it prints two lerobot-train commands (identical flags and seed, only the dataset differs). Run both
#    on the Spark GPU, e.g. one after the other:
#      lerobot-train --dataset.repo_id=local/kitting_r1_dagger  ... --policy.device=cuda ...
#      lerobot-train --dataset.repo_id=local/kitting_r1_control ... --policy.device=cuda ...
#    They are also saved in datasets/kitting_r1_manifest.json under "train_commands".

# 3) evaluate both checkpoints with eval/ (same seeds as every other policy)
python -m eval.run --policy act --checkpoint runs/act_kitting_r1_dagger
python -m eval.run --policy act --checkpoint runs/act_kitting_r1_control
```

`--train-steps` (default 100k, the base ACT default) and `--runs-root` set what the printed commands use; keep
them equal to the base ACT run so the only difference between the three checkpoints is the data.

Outputs (all under `--out-root`, default `datasets/`, gitignored):

| Path | What |
|---|---|
| `kitting_r1_dagger_new/` | ACT-visited states with expert labels only |
| `kitting_r1_control_new/` | plain expert demos with the same number of frames (`--match episodes` to match episodes instead), made with `expert.generate`'s recipe (`episode_plan`: waypoint + correlated action noise, 30% recovery episodes, clean labels, 15 tail frames, h264) |
| `kitting_r1_dagger/` | base + dagger_new (LeRobotDataset, same schema as the base) |
| `kitting_r1_control/` | base + control_new |
| `kitting_r1_manifest.json` | counts, seeds, per-episode ACT outcomes, policy-vs-expert action gap, relabeler stats, train commands |

## How relabeling works (`relabel.py`)

The scripted expert is stateful (a waypoint plan + a commanded joint vector that leads the measured joints),
so it cannot simply be queried on an arbitrary state. `RelabelingExpert` runs a shadow expert next to ACT and,
every step, before asking it for a label:

- **arm resync**: if the shadow's commanded joints are > 0.15 rad from the measured joints (expert's own
  command lag is < 0.09 rad on 99% of steps), the command is reset to the measured joints;
- **re-plan from the current state** when the plan no longer matches reality: holding a part but the plan is
  still a pick (a fresh pick plan would open the gripper and drop it) -> new carry/place plan for that part;
  holding the distractor -> release; pick target moved > 1 cm, already placed, or arm resynced -> new pick plan
  (these forced re-plans don't count against the expert's 5-attempts-per-part budget). The carry re-plan goes
  through a joint-space pre-place pose, so it also works from odd arm configurations a bad policy leaves behind.
- **stall escape**: the expert servos in Cartesian space with IK seeded from its last command, which can stall
  in odd arm poses (TCP stops short of the waypoint; the expert would wait 10 s and retry the same thing). If the
  TCP moved < 5 mm in 1 s while > 2 cm from its waypoint, the relabeler goes through joint space instead: to a
  pre-place pose when holding a part, otherwise home and re-plan.
  Missed grasps and drops are handled by the expert's own monitor.

ACT never sees the label or `info`; the env is stepped with ACT's action (or the expert's with probability
`--beta`, default 0 = pure on-policy states, the usual first DAgger round).

Measured with `python -m dagger.check_relabel --episodes 30 --bursts 3` (nominal, seeds 70,000+, main @ a5f77ab):

| Check | Result |
|---|---|
| Expert alone, unperturbed | 29/30 success |
| Shadow vs expert, expert driving | identical label on the median step; differs by > 0.05 rad on 4.7% of steps |
| Same seeds + same three 1–2 s random bad-policy bursts per episode, **plain expert** driving between bursts (reference) | 23/30 success, 2.7/3 parts placed |
| Same seeds + same bursts, **relabeler labels** driving between bursts | 27/30 success, 2.9/3 parts placed |

So the DAgger labels recover from off-nominal states at least as well as the expert itself does. Before the stall
escape (below) this was 14/30, i.e. worse than the expert; the reference row is what caught it.

## Seeds

All dagger/ seeds are in the training range of `eval/splits.py` (0–999,999) and below `expert.generate`'s
demos (100,000+): DAgger rollouts 50,000+, control demos 60,000+, relabel checks 70,000+, smoke test 80,000+.
Every dataset `run_round` writes gets a `generation_log.json` with `episodes[].seed` (the aggregated ones also
carry the base dataset's seeds), so eval's training-overlap check covers DAgger data too.

## Files

| File | What |
|---|---|
| `run_round.py` | CLI for the whole round |
| `relabel.py` | `RelabelingExpert` (shadow expert, resync + re-plan) |
| `collect.py` | `collect_dagger` (policy drives, expert labels) and `collect_expert` (matched control) |
| `data.py` | LeRobotDataset schema (docs/STATUS.md), streaming writer, aggregation via `lerobot.datasets.aggregate` |
| `check_relabel.py` | relabeler calibration and sanity checks |
| `smoke_test.py` | end-to-end code test |

Known limits: the control matches frames by truncating its last expert episode; DAgger rollouts run to eval's
60 s horizon (a stuck policy contributes up to 1,800 frames, all with expert labels); a held distractor is released
where it is (the expert never grasps one, so there is no better reference); `--condition` other than nominal
works but the round is meant for the training distribution.
