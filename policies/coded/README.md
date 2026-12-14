# policies/coded/ — coded (non-learned) baseline

A hand-written program over perception primitives, in the spirit of Code as Policies / CoPa:
overhead RGB-D → colour segmentation → part pose → top-down IK pick → place in the column for its type.
**No privileged sim state at test time**, so the comparison with ACT is fair.

```bash
python -m eval.run --policy coded --conditions nominal          # done-when: prints a success rate
python -m eval.run --policy coded --long-run-minutes 0          # all five conditions, no long run
python -m policies.coded.check_perception --episodes 10         # perception error vs ground truth, per condition
```

```python
from policies.coded import CodedPolicy
pol = CodedPolicy(env)            # env is used only for the simulated depth channel (see below)
pol.reset(seed)
action = pol.act(obs)             # info is ignored
```

## What it sees (and what it does not)

| Input | Source | Hardware equivalent |
|---|---|---|
| `obs["state"]` | measured joint positions | servo encoders |
| `obs["overhead"]` | overhead RGB | RGB-D camera, colour stream |
| overhead depth | `camera.DepthSensor` renders depth from the live scene through the *actual* camera | RGB-D camera, depth stream |
| camera intrinsics/extrinsics | the **nominal** scene definition (`env.scene.build_model()`), never the live env | factory calibration |
| part colours and sizes, tray footprint, 2×3 slot layout, table height | `env/scene.py` constants | station config file |
| grasp constants (`FIXED_FACE`, `PAD_BELOW_TCP`, `GRIP_DEPTH`, gripper values, speeds) | imported from `expert/scripted_expert.py` | gripper spec |

It never reads `info`, `env.data` object poses, `env.model` (which carries the jittered camera and the shifted tray),
or `env.slot_positions`. `DepthSensor` is the single place that touches the live sim, and it only returns a depth
image. If env/ ever puts depth in the observation as `obs["overhead_depth"]`, the policy uses that instead.

## Pipeline

1. **Camera self-calibration, once per episode** (`camera.self_calibrate`). The first frame is taken with the arm
   at home. A robust plane fit to the table gives the camera's tilt and height (table = plane z = 0). Then the arm
   points in the depth image are registered (2-D ICP: x, y, yaw) to the arm points the camera *should* see, rendered
   from the nominal robot model at the measured joint state. That fixes the in-plane offset. This is what makes the
   `lighting_camera` condition work: with the factory calibration a ±2 cm / ±3° camera bump moves part estimates by
   20–250 mm; after self-calibration the error is ~1 mm. On nominal the correction is ~0.
2. **Perception** (`perception.py`). HSV thresholds per target colour (red / blue / green; yellow is the distractor
   and the arm, never a target) plus a height window from depth (rejects the tray's translucent slot markers and
   anything in the air). Largest blob per colour. Position = centre of the top face; box yaw = minimum-area
   rectangle of the top face (mod 90°). The tray is the largest unsaturated blob 2–20 mm above the table; its
   centre is the middle of its extent, checked against the known footprint. Slots = tray centre + known layout.
   A blob that touches the arm in the image is flagged `occluded`.
3. **Plan** (each time the hand is free). Parts seen in their correct slot at the right height are done. The
   nearest remaining part is picked; if a part may be hidden under the arm, the arm goes home and looks again.
   Grasp yaw: perpendicular to a box face (any for the cylinder), chosen among 4 candidates for IK reachability,
   wrist-roll travel and clearance of the moving jaw from other parts and obstacles (distractor).
4. **Execute**: hover → descend → close → lift → carry → lower into the slot → open → retreat, Cartesian
   waypoints through damped-least-squares IK (`env.kinematics.IKSolver` on the nominal model). The in-hand offset
   is the *expected* one (part pushed onto the fixed pad), not a measured one.
5. **Feedback**: the gripper joint tells closed-on-a-part from closed-on-nothing, so a missed grasp or a drop
   during carry triggers a re-look and re-plan. After each place the next look verifies it; a part that is in its
   slot but not seated is picked again (up to 4 attempts per part).

## Files

- `camera.py` — `Calibration` (pinhole model from the nominal scene), `DepthSensor`, `ArmRenderer`, `self_calibrate`
- `perception.py` — colour + depth segmentation, part and tray poses
- `policy.py` — `CodedPolicy` (planner + waypoint executor)
- `check_perception.py` — offline perception check against ground truth (scoring only)

## Results (2026-12-14, 50 seeded episodes per condition, `--long-run-minutes 0`)

| condition | success (Wilson 95% CI) | parts placed | parts/hour |
|---|---|---|---|
| nominal | 100% [93%, 100%] | 150/150 | 806 |
| new_positions | 100% [93%, 100%] | 150/150 | 812 |
| distractor | 100% [93%, 100%] | 150/150 | 799 |
| lighting_camera | 100% [93%, 100%] | 150/150 | 800 |
| tray_offset | 100% [93%, 100%] | 150/150 | 802 |

Perception (`check_perception --episodes 10`): mean part position error 0.3–0.7 mm in every condition with
self-calibration; without it, `lighting_camera` is 32 mm mean / 256 mm max. The few 5–8 mm maxima are parts partly
under the arm at home, which the policy flags as `occluded` and re-looks at before picking.

The sim is clean (perfect depth, no sensor noise, rigid known parts), so a coded pipeline saturates it. To separate
coded from learned policies, the conditions would need what breaks hand-written perception on real cells: depth
noise and dropouts, specular/transparent parts, unknown part variants, clutter and touching parts.
