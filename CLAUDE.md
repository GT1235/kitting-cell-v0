# Kitting Cell v0

A mini industrial kitting station in simulation, built to answer one question:
**for a manufacturing pick-and-place task, should you train a policy or write a program, and how reliable is each?**

Context: this is a prep project for SF Robotics, a startup that builds AI-enabled robotic stations for
pick/pack/kit, machine tending, and inspection in manufacturing and warehousing. Their stack is custom
hardware + robot learning + simulation and evaluation. Results should be reported the way a factory
customer would judge a station, not just as a success rate.

## The task

- Arm: SO-101 (6-DoF incl. gripper). Same arm I own physically, so sim work can transfer later.
  - Prefer the SO-101 MJCF from TheRobotStudio's SO-ARM100 GitHub repo. Fallback: MuJoCo Menagerie's
    SO-ARM100 model. Verify the model loads and the gripper can actually grasp before building on it.
- Scene: a table, a source area where 2–3 part types (distinct colors/shapes, e.g. red cube, blue cylinder,
  green small block) spawn at random positions, and a 2×3 kitting tray with slots assigned per part type.
- Episode success: every part is seated in a correct slot, nothing dropped off the table, gripper empty.
- Cameras: one overhead (fixed) + one wrist camera, rendered at 30 Hz.

## Pipeline

1. `env/` — MuJoCo scene + Gymnasium-style env. Randomization knobs: part positions, distractor part on/off,
   lighting, camera pose jitter, tray offset. All seeded.
2. `expert/` — scripted expert that reads true sim state, plans grasps with IK + waypoints, and generates demos.
   Inject small noise and include recovery episodes so the policy sees off-nominal states.
   Save as a LeRobotDataset (images + joint state -> joint position actions).
3. `policies/act/` — ACT training config and a training script/notebook for the **DGX Spark** (NVIDIA GB10, ARM64/aarch64, CUDA).
   All training runs on the Spark GPU. **No CPU training, no Colab.** Only use models/policies that run on the Spark.
   Check which training CLI the installed LeRobot version uses before writing commands.
4. `policies/coded/` — non-learned baseline in the spirit of Code as Policies / CoPa: perception from the
   overhead camera (color segmentation + depth -> part pose), IK, scripted place. **No privileged sim state at
   test time**, so the comparison with ACT is fair.
5. `dagger/` — one DAgger round: run the ACT policy, let the scripted expert relabel the states it visits,
   aggregate, retrain. Compare against adding the same number of plain expert demos.
6. `eval/` — the eval harness (see below).
7. `hardware/` — SO-101 bus diagnostics and a debug log for my real arm (shoulder servo failed).
8. `docs/` — `REPORT.md`, `WHAT_BROKE.md`, `STATUS.md`.

## Evaluation protocol

For each policy (scripted expert as upper bound, ACT, ACT+DAgger, coded baseline) and each condition
(nominal, new positions, distractor part, lighting/camera jitter, tray offset):

- 50 seeded episodes per cell. Report success rate with **Wilson 95% confidence intervals**.
- Per-part placement rate.
- Cycle time: sim seconds per part placed, converted to parts per hour.
- Failure taxonomy, auto-labeled from sim state: missed grasp, drop, wrong slot, misaligned/not seated,
  stall/timeout, collision.
- Long-run test: 30 sim-minutes of continuous operation with parts respawning. Count stalls, recoveries,
  and mean parts between failures.
- Save a few rollout videos per policy (successes and failures).
- Evaluate through the same observation/control path the policy would use on hardware (same rate, same latency).

Outputs: `eval/results/*.csv`, plots in `eval/plots/`, a results table in `docs/REPORT.md`.

## Rules for agents

- Each workstream owns its own folder. Do not edit another workstream's folder; if you need something from it,
  note it in `docs/STATUS.md`.
- Python 3.10+, MuJoCo, Gymnasium, LeRobot, numpy, matplotlib. Log training to wandb if available (note: LeRobot 0.7.1 replaced wandb with Trackio).
- Everything seeded and reproducible. Every module gets a short README with the exact command to run it.
- Each workstream has a "done when" command (in `docs/STATUS.md`) that runs end to end.
- Prefer small, working, verified steps over big untested code. Run what you write.
- Hardware scripts must never command motion without an explicit confirmation flag. Read-only by default.
- Keep `docs/WHAT_BROKE.md` updated with every real problem hit and how it was fixed. This is part of the deliverable.
- Environment: Windows laptop (Git Bash available) for editing/sim; **all training on the DGX Spark** (aarch64 Linux,
  CUDA GPU, added as a remote session). Never train on CPU. CPU is fine for sim, demo generation and policy inference
  smoke tests. Install wheels for aarch64 on the Spark (PyTorch CUDA build for ARM64; check MuJoCo/torchcodec aarch64 wheels).
