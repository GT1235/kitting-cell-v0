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

## Results (eval split v1, 50 seeded episodes per condition, blocks part set, code at 7d80d7d)

Full table with the expert alongside: `eval/results/table.md`; plots: `eval/plots/coded/`.

| split | condition | success (Wilson 95% CI) | parts/hour | main failure |
|---|---|---|---|---|
| dev | nominal, new_positions, distractor, lighting_camera, tray_offset | 100% [93%, 100%] each | ~800 | none |
| hard | clutter | 100% [93%, 100%] | 806 | none |
| hard | part_variants | 96% [87%, 99%] | 690 | timeout (2) |
| hard | sensor_noise | 0% [0%, 7%] | 40 | timeout (49) |
| heldout | size_variation | 100% [93%, 100%] | 795 | none |
| heldout | touching_parts | 94% [84%, 98%] | 648 | misaligned (3) |
| heldout | tray_rotated | 94% [84%, 98%] | 642 | misaligned (3) |
| heldout | same_color_distractor | 38% [26%, 52%] | 204 | wrong_slot (25) |
| heldout | color_shift | 18% [10%, 31%] | 131 | timeout (38) |
| heldout | lying_cylinder | 10% [4%, 21%] | 135 | misaligned (40) |
| heldout | depth_noise | 0% [0%, 7%] | 0 | timeout (50) |

Long run (30 sim-min, nominal): 360 parts, 120 trays, 0 stalls, 0 failure events, 720 parts/h.

On clean inputs the program is perfect and slightly faster than the expert. It breaks exactly where hand-written
perception breaks on real cells: noisy depth (the 10–40 mm height window and table-plane fit stop finding parts, so it
idles to the timeout), shifted colours (fixed HSV windows), a look-alike distractor (it can't tell which red thing is
the part), and a lying cylinder (top-down grasps can't stand it up; the expert fails this too). None of these were
tuned on: the held-out split was run once.
