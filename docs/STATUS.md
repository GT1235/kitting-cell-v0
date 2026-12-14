# STATUS

Coordination file for all workstreams. Each workstream owns its folder; requests to another
workstream go in the "Requests" section at the bottom.

Legend: ✅ done (done-when command was run and passed) · 🟡 in progress · ⬜ not started

| # | Workstream | Owner folder | Status | Done when (run from repo root) |
|---|---|---|---|---|
| 1 | Env | `env/` | 🟡 | `python -m env.smoke_test` loads the scene, steps 200 random actions, saves `env/smoke_out/overhead.png` + `wrist.png` |
| 2 | Hardware diagnostic | `hardware/` | ⛔ dropped (Gauri already diagnosed the arm: shoulder servo is broken) | n/a, `hardware/` is a placeholder |
| 3 | Docs + repo | `docs/`, root | ✅ | `ls docs/STATUS.md docs/WHAT_BROKE.md README.md .gitignore` |
| 4 | Expert + demos | `expert/` | ⬜ | `python -m expert.evaluate --episodes 50` prints success ≥ 90% on nominal; `python -m expert.generate --num-demos 200` writes a LeRobotDataset that `python -m expert.check_dataset` loads |
| 5 | Eval harness | `eval/` | ⬜ | `python -m eval.run --policy expert` writes `eval/results/*.csv`, `eval/plots/*.png`, and ≥2 videos in `eval/videos/` |
| 6 | ACT (Colab + local wrapper) | `policies/act/` | ⬜ | `python -m policies.act.smoke_test` builds a tiny ACT from the dataset schema, trains a few CPU steps, saves, reloads through the wrapper and produces a valid action |
| 7 | Coded baseline | `policies/coded/` | ✅ 250/250 on all 5 conditions (50 eps each), ~800 parts/h | `python -m eval.run --policy coded --conditions nominal` prints a success rate |
| 8 | DAgger round | `dagger/` | ⬜ (Phase 3) | `python -m dagger.run_round --checkpoint <ckpt>` writes an aggregated dataset + a matched-control dataset |

## Shared interface contract (everyone codes against this)

### Env (`env/`)
```python
from env import make_env, CONDITIONS
env = make_env(condition="nominal", seed=None, image_size=(240, 320), render_mode="rgb_array")  # gymnasium.Env
obs, info = env.reset(seed=123)
obs, reward, terminated, truncated, info = env.step(action)
frame = env.render()   # overhead RGB frame
```
- `CONDITIONS = ["nominal", "new_positions", "distractor", "lighting_camera", "tray_offset"]`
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

### Dataset (`expert/` writes, `policies/act/` + `dagger/` read)
LeRobotDataset v3 (lerobot 0.7.1), fps 30, robot_type `so101_sim`:
- `observation.state`: float32 (6,)  names = joint order above
- `observation.images.overhead`: video (240, 320, 3)
- `observation.images.wrist`: video (240, 320, 3)
- `action`: float32 (6,)
- task string: `"kit the parts into the tray"`
Default local root: `datasets/kitting_expert_v0` (gitignored).

### Policy interface (`eval/` calls, every policy implements)
```python
class Policy:
    def reset(self, seed: int | None = None) -> None: ...
    def act(self, obs: dict, info: dict | None = None) -> np.ndarray:  # float32[6]
```
Learned/coded policies must ignore `info` (privileged). Only the expert may use it.
Expert: `from expert import ScriptedExpert; pol = ScriptedExpert(env)` (reads privileged state via `env.unwrapped`).

## Requests between workstreams
- **coded → env**: please add the overhead depth image to the observation as `obs["overhead_depth"]` (float32 (H, W),
  metres along the optical axis, same camera/resolution as `overhead`). `policies/coded` renders it itself through
  `policies/coded/camera.py:DepthSensor` until then, and switches automatically when the key exists.
- **coded → eval**: event counts are inflated for any policy that grasps and places slowly: every part logs one
  `missed_grasp` (env `held` needs the part lifted 3 mm, which takes longer than the 0.5 s settle window after the
  close command) and one `misaligned` (a part entering a slot while still being lowered isn't seated yet). Both are
  then counted as `recoveries` when the part is seated (coded: 6 "recoveries" per clean episode). Primary labels
  and success rates are unaffected, but long-run `failure_events` / mean parts between failures are wrong.
- **coded → expert**: the open moving jaw can knock a neighbouring part over during the descent (e.g. `nominal`
  seed 6: picking the red cube tips the blue cylinder). The 20× clearance weight in `_grasp_yaw` loses to wrist
  roll travel; `policies/coded` fixed the same issue with a jaw-footprint check and a 1000× weight.
