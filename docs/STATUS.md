# STATUS

Coordination file for all workstreams. Each workstream owns its folder; requests to another
workstream go in the "Requests" section at the bottom.

Legend: ✅ done (done-when command was run and passed) · 🟡 in progress · ⬜ not started

| # | Workstream | Owner folder | Status | Done when (run from repo root) |
|---|---|---|---|---|
| 1 | Env | `env/` | ✅ | `python -m env.smoke_test` loads the scene, steps 200 random actions, saves `env/smoke_out/overhead.png` + `wrist.png` |
| 1b | Industrial parts (`part_set="industrial"`) | `env/assets/parts/` | ✅ | `python -m env.assets.parts.grasp_check --trials 20` prints PASS (each part picked, carried and seated ≥ 90%) |
| 2 | Hardware diagnostic | `hardware/` | ⛔ dropped (Gauri already diagnosed the arm: shoulder servo is broken) | n/a, `hardware/` is a placeholder |
| 3 | Docs + repo | `docs/`, root | ✅ | `ls docs/STATUS.md docs/WHAT_BROKE.md README.md .gitignore` |
| 4 | Expert + demos | `expert/` | ✅ expert 50/50 nominal; 200 demos (90,734 frames, 38 recovery episodes) load in LeRobot | `python -m expert.evaluate --episodes 50` prints success ≥ 90% on nominal; `python -m expert.generate --num-demos 200` writes a LeRobotDataset that `python -m expert.check_dataset` loads |
| 5 | Eval harness | `eval/` | 🟡 (PR #3) | `python -m eval.run --policy expert` writes `eval/results/*.csv`, `eval/plots/*.png`, and ≥2 videos in `eval/videos/` |
| 6 | ACT (DGX Spark training + local wrapper) | `policies/act/` | 🟡 (merged; retargeting Colab → DGX Spark) | `python -m policies.act.smoke_test` (wrapper/CLI plumbing check only) and a real `lerobot-train` run **on the DGX Spark GPU**. No CPU or Colab training. |
| 7 | Coded baseline | `policies/coded/` | ✅ 250/250 on all 5 conditions (50 eps each), ~800 parts/h | `python -m eval.run --policy coded --conditions nominal` prints a success rate |
| 8 | DAgger round | `dagger/` | 🟡 code done, smoke test passes; real round waits for the ACT checkpoint (runs on the DGX Spark) | `python -m dagger.smoke_test` (code test); real: `python -m dagger.run_round --checkpoint <ckpt> --device cuda` writes an aggregated dataset + a matched-control dataset |

## Shared interface contract (everyone codes against this)

### Env (`env/`)
```python
from env import make_env, CONDITIONS
env = make_env(condition="nominal", seed=None, image_size=(240, 320), render_mode="rgb_array")  # gymnasium.Env
obs, info = env.reset(seed=123)
obs, reward, terminated, truncated, info = env.step(action)
frame = env.render()   # overhead RGB frame
```
- `CONDITIONS = ["nominal", "new_positions", "distractor", "lighting_camera", "tray_offset"]` (the spec's five)
- `HARD_CONDITIONS = ["clutter", "part_variants", "sensor_noise"]`, `ALL_CONDITIONS = CONDITIONS + HARD_CONDITIONS`:
  clutter = parts 3.0-3.6 cm apart in a tight cluster; part_variants = each part scaled 0.85-1.15x + colour shift
  (use `env.part_size(i)` / `env.part_half_height(i)`, not PartType.size); sensor_noise = RGB noise + gain jitter,
  depth noise 2 mm + 1% dropouts, joint encoder noise 0.003 rad.
- `HELDOUT_CONDITIONS` (frozen in eval/splits.py, implemented in env/): depth_noise, same_color_distractor,
  touching_parts, lying_cylinder, size_variation, color_shift, tray_rotated. `env.part_shape(i)` gives the current
  shape and `env.tray_yaw` the tray rotation (slot positions and seating already account for it).
- `make_env(..., overhead_depth=True)` adds `obs["overhead_depth"]`: float32 (H, W), metres along the optical axis.
  (nominal = training distribution; new_positions = part spawn region shifted/widened; distractor = extra
  non-target part on the table; lighting_camera = light + camera pose jitter; tray_offset = tray shifted).
- Control rate **30 Hz** (one `step` = 1/30 s of sim). Cameras render at the same 30 Hz.
- **Action**: `np.float32[6]` absolute joint position targets in **radians**, order
  `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper` (gripper: larger = more open).
  Clipped to the actuator ctrl ranges.
- **Observation** (dict):
  - `state`: `float32[6]` measured joint positions (rad), same order as the action.
  - `overhead`: `uint8[H, W, 3]` fixed overhead camera (default 240×320).
  - `wrist`: `uint8[H, W, 3]` wrist camera.
- **info** (privileged; for the expert, eval auto-labeling and DAgger relabeling, NOT for policies), every step:
  - `sim_time` (s), `success` (bool), `parts_placed` (int), `gripper_holding` (part id or None)
  - `parts`: list of `{id, name, type, pos (3,), quat (4,), held, slot (int|None, slot it sits in),
    correct_slot (bool), seated (bool), on_table (bool), is_distractor (bool)}`
  - `slots`: list of `{index, type, pos (3,)}`
  - `collision` (bool: arm touched table/tray/a part other than the grasped one this step),
    `grasp_attempted` (bool: gripper command went from open to closed this step)
- `terminated` = success; `truncated` = time limit (60 sim-s).
- `env.unwrapped.respawn_parts()` respawns the target parts in the source area without resetting the arm
  (for the 30-sim-minute long run). `env.unwrapped.model` / `.data` expose MuJoCo.

### Seed ranges (disjoint; eval/splits.py is the source of truth)
- training (expert demos, DAgger rollouts, tuning): 0-999,999. Expert demos default to 100,000+
  (`expert.generate --start-id`). DAgger uses 50,000-89,999 (`dagger/collect.py`) and writes its seeds to
  each dataset's `generation_log.json`.
- eval: dev 1,000,000+, heldout 2,000,000+, long run 3,000,000.

### Dataset (`expert/` writes, `policies/act/` + `dagger/` read)
LeRobotDataset v3 (lerobot 0.7.1), fps 30, robot_type `so101_sim`:
- `observation.state`: float32 (6,)  names = joint order above
- `observation.images.overhead`: video (240, 320, 3)
- `observation.images.wrist`: video (240, 320, 3)
- `action`: float32 (6,)
- task string: `"kit the parts into the tray"`
Default local root: `datasets/kitting_expert_v0` (gitignored). Built: 200 episodes / 90,734 frames / 262 MB, seeds
100,000-100,273 (`generation_log.json` lists every attempted seed). **The ACT/DAgger training set is the DGX Spark build: `python -m expert.generate --num-demos 200 --workers 16`**
(seeds from 100,000; the kept set depends on `--workers`, so use 16 to reproduce it). The cloud build with
`--workers 4` (tarball in project files, `kitting-cell/kitting_expert_v0.tar`) is a cross-check only.

**Industrial set (ready, not yet used for training):** `datasets/kitting_expert_industrial_v0`, repo id
`local/kitting_expert_industrial_v0`, same schema. 200 episodes / 112,460 frames / 338 MB, seeds 200,000-200,303
(304 attempted, 24 recovery episodes kept), bolt / nut / coupler parts. Build:
`python -m expert.generate --num-demos 200 --workers 4 --part-set industrial --start-id 200000 --max-steps 1500 --root datasets/kitting_expert_industrial_v0`
(tarball: `kitting-cell/kitting_expert_industrial_v0.tar` in project files). Check: `python -m expert.check_dataset --root datasets/kitting_expert_industrial_v0`.

### Policy interface (`eval/` calls, every policy implements)
```python
class Policy:
    def reset(self, seed: int | None = None) -> None: ...
    def act(self, obs: dict, info: dict | None = None) -> np.ndarray:  # float32[6]
```
Learned/coded policies must ignore `info` (privileged). Only the expert may use it.
Expert: `from expert import ScriptedExpert; pol = ScriptedExpert(env)` (reads privileged state via `env.unwrapped`).

## Compute
- Training: **DGX Spark only** (aarch64, CUDA). No CPU training, no Colab.
- Sim, demo generation, eval and the CPU inference wrapper run anywhere (laptop or Spark).

### Seed ranges (frozen in `eval/splits.py`; everyone must respect them)
- `0 – 999,999`: training only (expert demos, DAgger rollouts, validation, tuning). **Never generate data at seeds ≥ 1,000,000.**
- `1,000,000+`: eval dev split · `1,500,000+`: eval hard split · `2,000,000+`: eval heldout split · `3,000,000`: eval long run.
- `eval/` refuses to run if an eval seed is in the training range or in any `datasets/*/generation_log.json`.

### Eval splits
- **dev**: the 5 `CONDITIONS` above. Tune against these.
- **hard**: env's `HARD_CONDITIONS` (`clutter`, `part_variants`, `sensor_noise`). Tunable like dev.
- **heldout** (frozen 2026-12-14, nobody tunes against it): `depth_noise`, `same_color_distractor`, `touching_parts`,
  `lying_cylinder`, `size_variation`, `color_shift`, `tray_rotated`. Definitions in `eval/splits.py`.

## Requests between workstreams
- **parts -> sim/expert** (2026-12-14): `make_env(..., part_set="industrial")` swaps the blocks for an ISO M10x30 bolt,
  M16 nut and 8 mm shaft coupler (M12 nut distractor) with fitted tray pockets. Per-part grasp metadata is in
  `env/scene.py` `INDUSTRIAL_PARTS[*].grasp` (width, close_axis, sym_deg, offset, pad_z, rest_z, pocket_yaw), documented
  in `env/assets/parts/README.md`. A reference pick-and-place that uses only that metadata seats every part
  (`python -m env.assets.parts.grasp_check`). For expert/ to use it: grasp across `close_axis` (bolt: across the shank,
  not along it), place at `pocket_yaw` mod `sym_deg` (the nut's hex pocket rejects a nut rotated >~15 deg), and pads at
  `pad_z`. `part_variants` only varies mass for mesh parts. The heldout conditions run with `part_set="industrial"`
  but `size_variation`, `color_shift` and `same_color_distractor` only change the invisible proxy geom of a mesh
  part (no visible or physical effect), so for now treat them as blocks-only conditions.
- **coded → env**: please add the overhead depth image to the observation as `obs["overhead_depth"]` (float32 (H, W),
  metres along the optical axis, same camera/resolution as `overhead`). `policies/coded` renders it itself through
  `policies/coded/camera.py:DepthSensor` until then, and switches automatically when the key exists.
- **coded → expert**: the open moving jaw can knock a neighbouring part over during the descent (e.g. `nominal`
  seed 6: picking the red cube tips the blue cylinder). The 20× clearance weight in `_grasp_yaw` loses to wrist
  roll travel; `policies/coded` fixed the same issue with a jaw-footprint check and a 1000× weight.
- ~~eval → env: implement the 7 heldout conditions~~ done (main 23bd6d9).
- **eval → expert / dagger**: keep every training seed below 1,000,000 (expert `--start-id` help updated). DAgger:
  record rollout seeds in your dataset's `generation_log.json` (`episodes[].seed`) so eval's overlap check covers them.
