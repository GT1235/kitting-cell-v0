# WHAT_BROKE

Every real problem hit while building Kitting Cell v0, and how it was fixed. Newest first.

## Template

```
### <short title>  (YYYY-MM-DD, workstream)
- Symptom: what we saw (error text, numbers, video)
- Cause: what was actually wrong
- Fix: what changed (file/commit)
- Verified by: the command that now passes
```

---

### Bolt rolled off-axis or landed on the pocket lip  (2026-12-14, env/assets/parts)
- Symptom: grasp check, bolt seated 18/20. In the failures the bolt either sat 8.5 mm high and tilted 11 deg (one end
  on the lip) or rolled 32 deg onto a head corner after release.
- Cause: (1) the grip point was 6.8 mm from the bolt's centre of mass (the head is heavy), so the bolt pivoted
  between the pads; (2) the pocket left only 1.8 mm at each end; (3) releasing 3 mm above the floor let a lying,
  rollable part drop and roll.
- Fix: grip at `offset=(-2.5 mm, 0)` (close to the CoM, still clear of the head); bolt pocket 43 mm long (3.3 mm per end);
  release 1 mm above the resting height. The expert's 3 mm release height will hit the same rolling problem.
- Verified by: `python -m env.assets.parts.grasp_check --trials 20`: bolt 19/20 seated, M16 nut 20/20, coupler 20/20,
  M12 nut grasped+carried 20/20. The remaining bolt miss (seed 501) rolled ~9 deg in the grip and was dragged by a pad
  on retreat, the same failure as "Part dragged out of the tray after release" above.

### Industrial parts: holes and concave shapes aren't physical as one mesh  (2026-12-14, env/assets/parts)
- Symptom: MuJoCo collides every mesh geom as its convex hull, so a nut or coupler mesh would behave as a solid
  puck and an L-bracket as a wedge.
- Fix: `env/assets/parts/generate.py` builds each part as a union of convex pieces (12 wedges around a bore,
  head + shank for the bolt). Collision volume is within 1–3% of the visual mesh, so CoACD isn't needed.
- Verified by: `python -m env.assets.parts.generate` asserts every piece is convex and prints the volume ratio.

### Metal friction was silently ignored  (2026-12-14, env)
- Symptom: setting the parts' sliding friction to steel values (0.35–0.45) changed nothing.
- Cause: MuJoCo combines two geoms' friction with max(), so the table (1.0) and pads (1.5) always won.
- Fix: industrial part collision geoms get `priority=1` (their friction wins against table/tray) and the pads
  get `priority=2` in that part set (the grasp still uses pad friction). The blocks set is unchanged.
- Verified by: `python -m env.assets.parts.grasp_check --trials 20`.

### Held-part and collision detection assumed one geom per part  (2026-12-14, env)
- Symptom (caught while wiring the mesh parts in, before any run): `_held_part`/`_arm_collision` looked up the single
  `<name>_geom`, which for mesh parts is a non-colliding proxy. Also, the two pads can touch *different* convex pieces
  of a nut, so even per-piece lookup would never see "both pads on one geom".
- Fix: `KittingEnv.geom_part` maps every colliding geom to its part; `_held_part` counts pads per part, not per geom.
- Verified by: grasp_check reports grasped/carried from `info["gripper_holding"]`.

### A nut rotated 30 deg off its hex pocket still counted as seated  (2026-12-14, env)
- Symptom: dropping the M16 nut into its hex pocket at 20–30 deg yaw: it rested 2–3 mm high on the lip's corners
  (the nut's chamfer lets it sink partway) and the 4 mm seating tolerance accepted it.
- Fix: hex pocket tightened to 26 mm across flats (1 mm clearance). Pocketed parts use a 1.5 mm height tolerance
  against a measured resting height (`grasp["rest_z"]`; the bolt rests tilted ~5 deg on its head).
- Verified by: drop test, 0/10 deg -> seated, 20/30 deg -> not seated.

### Round coupler stalled mid-carry with wrist_roll at its limit  (2026-12-14, env/assets/parts grasp check)
- Symptom: the check's carry move stopped 12 cm short of the slot, wrist_roll pinned at 2.84 rad.
- Cause: the place yaw was taken from the pocket yaw only; a round part fits the pocket at any yaw, so the
  check should have searched all yaws for a reachable wrist roll.
- Fix: `sym_deg=0` parts search 12 yaws for the place. Same issue applies to any expert using the grasp metadata.
- Verified by: coupler 20/20 seated.

### DAgger: the scripted expert can't be queried on arbitrary states  (2026-12-14, dagger)
- Symptom: the expert keeps a waypoint plan and a commanded joint vector that leads the measured joints, so on ACT-visited states a fresh expert would e.g. re-plan a pick while holding a part (opening the gripper and dropping it), and a shadow expert drifts away from the real arm.
- Cause: stateful expert; labels depend on its plan phase, not only on sim state.
- Fix: `dagger/relabel.py` shadow expert: resync the command when it is > 0.15 rad off the measured joints (expert's own lag is < 0.09 rad on 99% of steps; a one-off IK branch jump at the first move reaches 0.6 rad), and re-plan from the current state when the plan phase contradicts what is held / where the part is.
- Follow-up: after the expert gained a 5-attempts-per-part budget, the relabeler's forced re-plans used it up (shadow disagreed on 17% of steps, recovery 4/10). Fix: forced re-plans give the attempt back. A carry re-plan from a weird arm pose (part lifted to 34 cm) stalled the Cartesian servo; fix: go through a joint-space pre-place pose.
- Follow-up 2: comparing against the plain expert driven through the *same* random bursts showed the relabeler was worse (14/30 vs 23/30). Cause: Cartesian IK servoing seeded from the last command stalls in odd arm poses (TCP parked 2+ cm short of a waypoint for 10 s, then the same retry). Fix: stall escape through joint space (pre-place pose when holding, else home + re-plan).
- Verified by: `python -m dagger.check_relabel --episodes 30 --bursts 3` (seeds 70,000+): relabeler 27/30 vs plain expert 23/30 through the same bursts; shadow differs from the expert by > 0.05 rad on 4.7% of steps; expert alone 29/30.

### MuJoCo EGL rendering needs libegl1 on a bare Linux box  (2026-12-14, dagger)
- Symptom: `ImportError: ... PyOpenGL found no EGL library` from `python -m env.smoke_test` in a fresh Linux container.
- Fix: `apt-get install libegl1 libgl1`. The DGX Spark's NVIDIA driver ships EGL, so it should not need this.
- Verified by: `python -m env.smoke_test` prints PASS.
### Open jaw knocks the neighbouring cylinder over  (2026-12-14, policies/coded)
- Symptom: first 50-episode nominal eval of the coded baseline: 88% [76%, 94%]. All 6 failures were the blue
  cylinder (missed grasps, misaligned, wrong slot), always after a *different* part was picked next to it.
- Cause: the moving jaw opens ~6 cm along the closing axis. The grasp-yaw cost (copied from the expert) penalised
  clearance violations with weight 20, which lost to the wrist-roll travel term, so the jaw swept through the
  cylinder and tipped it onto its side, where a top-down grasp can't stand it back up. The expert has the same
  failure on nominal seed 6.
- Fix: `policies/coded/policy.py` checks the open-jaw footprint (moving pad 1.5–6 cm, fixed pad 1–2 cm from the
  grasp point) against every other perceived object and weights violations ×1000.
- Verified by: the failing seeds (6, 9, 22) pass; `python -m eval.run --policy coded --long-run-minutes 0` gives
  250/250 across all conditions.

### A bumped overhead camera moves part estimates by 2–25 cm  (2026-12-14, policies/coded)
- Symptom: `python -m policies.coded.check_perception` on `lighting_camera`: mean part error 44 mm, max 237 mm,
  tray estimate off by up to 266 mm, 9 parts missed.
- Cause: the policy uses the factory (nominal) calibration, as it must: the jittered camera pose is privileged.
  A 3° tilt at 0.42 m is ~2 cm on the table, and the tilt also pushes the table out of the tray's height band.
- Fix: per-episode self-calibration in `policies/coded/camera.py`: robust table-plane fit (tilt + height), then
  2-D ICP of the observed arm points against the arm depth rendered from the nominal robot model at the measured
  joint state (x, y, yaw). Uses only the RGB-D frame, proprioception and the robot model.
- Verified by: max part error ≤ 1.1 mm on `lighting_camera`; coded baseline 50/50 on that condition.

### The arm is the same yellow as the distractor; slot markers are part-coloured  (2026-12-14, policies/coded)
- Symptom: colour-only segmentation would see the arm as a big distractor and the tray's red/blue/green slot
  markers as parts.
- Fix: yellow is never a target; the arm is found by depth (> 45 mm above the table) and part blobs must sit
  10–40 mm above the table, which rejects the 4.5 mm high markers.
- Verified by: `python -m policies.coded.check_perception` (0 missed parts on nominal / distractor / tray_offset).

### Expert dragged parts out of fitted pockets on release  (2026-12-14, expert, industrial parts)
- Symptom: the bolt was seated at release, then got pulled 6 mm sideways and lifted as the arm retreated.
- Cause: the retreat started when the gripper *command* reached open. The real jaw lags, so the pads
  still held the part.
- Fix: the release segment waits until the measured jaw angle is within 0.06 rad of the command (1.5 s cap). The
  expert also reads `PartType.grasp` (close axis + symmetry, grasp offset, pad height, rest height,
  pocket yaw mod symmetry, rotated by the tray yaw).
- Verified by: industrial nominal 28/30 (was 12/20 before the metadata, 18/20 before the jaw wait); blocks 30/30.
  The remaining failures are the coupler tipping onto its side.

### Recovery demos labelled the injected mistake as the expert's action  (2026-12-14, expert, found by critic)
- Symptom: in recovery episodes the deliberate 2 cm offset grasp and mid-carry drop were planned by the expert,
  so the recorded actions taught the mistake itself. Waypoint noise had the same problem.
- Fix: perturbations now act only on the executed action (a wrist-pan offset during the grasp phase; the gripper
  forced open for 12 frames mid-carry). The recorded action is always the expert's clean intent. Waypoint noise is
  off; the only noise is correlated execution noise during free-space moves (DART-style). The partial 200-demo run
  (168 demos) was discarded and regenerated.
- Verified by: `expert.evaluate --recovery-prob 0.6 --action-noise 0.02`: 23/25, with longer episodes (16.6 s vs 13.6 s)
  showing recoveries.

### Demo seeds overlapped eval seeds  (2026-12-14, expert, found by critic)
- Fix: demos use seeds from 100,000 (`expert.generate --start-id`). Eval uses < 50,000 and DAgger 1M-4M (STATUS.md).

### Open jaw knocked neighbouring parts over  (2026-12-14, expert, found by coded-baseline thread)
- Fix: the neighbour-clearance weight in `_grasp_yaw` went from 20 to 1000, so it beats wrist-roll travel.
- Verified by: `python -m expert.evaluate --episodes 50`: 50/50 (was 48/50).

### Decimated meshes made the arm not look like an SO-101  (2026-12-14, env)
- Symptom: Gauri: "nothing looks like a so101". The upper arm, base and wrist looked smeared and broken in renders.
- Cause: to speed up CPU rendering, the visual meshes were decimated ~85% with fast-simplification. Anything past
  ~50% reduction collapses thin features (upper-arm volume -10%, bounding boxes off by 6 mm).
- Fix: `env/tools/decimate_meshes.py` now uses 50% reduction and keeps the original mesh when the volume changes
  >2%. Collision is unaffected (it never used those meshes). The first 200-demo run was stopped and restarted.
- Verified by: side-by-side render, original vs new low-poly (matches); render 0.064 s vs 0.088 s per 240×320 frame.

### Expert looped forever on a cylinder tipped onto its side  (2026-12-14, expert, found by eval long run)
- Symptom: 30-min long run: the expert re-picked and re-placed the blue cylinder for minutes (seed 999999).
- Cause: a cylinder lying on its side can't be stood back up with a top-down pinch grasp, so "seated" never held.
- Fix: per-part attempt budget (`MAX_ATTEMPTS=5`, reset when the part is respawned or moves >6 cm). The expert
  then gives up on that part and parks, which shows up as a clean stall in eval.
- Verified by: `/tmp/longrun.py 999999 5`: one stall at step 6057, plan empty, arm parked; 432 parts/h.

### Part dragged out of the tray after release  (2026-12-14, expert)
- Symptom: a cube seated in its slot got carried out of the tray when the arm moved to the next part.
- Cause 1: the position servos lag the command. The expert treated a waypoint as reached when the *command* got
  there, then moved sideways while the real fingers were still inside the cell.
  Cause 2: the pads were inside the cell (below the 14 mm walls) and wedged against the wall when opening.
- Fix: waypoints wait for the real TCP (within 6 mm, or the arm stopped). Parts are grasped from the top
  (pads cover the top 14 mm), so pads stay above the walls, which were lowered to 10 mm.
- Verified by: `python -m expert.evaluate --episodes 50`: 48/50.

### Cylinders tipped over / rolled away  (2026-12-14, env + expert)
- Symptom: the blue cylinder fell over when a neighbouring part was grasped, then rolled across the table.
- Cause: the open moving jaw swings ~4 cm along the closing axis and hit neighbours 4.5–5 cm away. Lying cylinders
  had no rolling resistance.
- Fix: spawn spacing 5.5 cm; the grasp yaw is chosen to keep the moving-jaw side clear of other parts; gripper
  opens to 0.5 rad instead of 0.7; condim 6 on parts (rolling friction); cylinder 23 mm wide × 28 mm tall.
- Verified by: 59/60 seeds in the development run.

### Wrist roll hit its joint limit while carrying  (2026-12-14, expert)
- Symptom: the arm froze mid-carry with an IK error of 8 mm; wrist_roll was pinned at +2.84 rad.
- Cause: the place yaw was chosen as the multiple of π/2 nearest the current yaw, ignoring wrist_roll limits.
- Fix: `_pick_yaw` IK-checks every candidate yaw and picks the reachable one with the least wrist-roll travel.
- Verified by: 10-seed run went from 2 stalls to 0.

### The stock SO-101 gripper can't hold small parts in MuJoCo  (2026-12-14, env)
- Symptom: the jaw meshes collide as convex hulls. The fixed jaw's hull fills the space between the fingers.
- Fix: thin box pads on each finger's inner face do the grasping (`scene.py`, `fixed_pad`/`moving_pad`). The
  jaw hulls no longer collide. Elliptic cones, impratio 10, 3 noslip iterations, torsional friction 0.05.
  A `tcp` site sits between the fingertips.
- Verified by: expert lift-and-carry of all 3 part types; 96% end-to-end success on 50 seeded nominal episodes.

### CPU rendering too slow for demo generation  (2026-12-14, env)
- Symptom: 0.21 s per 240×320 frame (two cameras → ~2 steps/s).
- Cause: Mesa llvmpipe software GL; 322k-triangle meshes; shadow maps.
- Fix: shadows off, 50% decimated visual meshes, one llvmpipe thread per demo worker, 4 parallel workers.
  On the DGX Spark, EGL rendering on the GPU makes this a non-issue.
- Verified by: ~15 env steps/s per worker with both cameras.

### `mujoco.Renderer` failed: "OpenGL platform library has not been loaded"  (2026-12-14, env)
- Cause: `MUJOCO_GL=egl` must be set before `mujoco` is first imported. libegl1 also had to be installed.
- Fix: `env/__init__.py` sets it on Linux, so import `env` before `mujoco`.

### LeRobot 0.7.1 requires Python ≥ 3.12  (2026-12-14, repo)
- Symptom: CLAUDE.md says Python 3.10+, but `lerobot==0.7.1` metadata says `Requires-Python: >=3.12`.
- Cause: recent LeRobot releases dropped 3.10/3.11.
- Fix: repo targets Python 3.12 (`requirements.txt`). On Windows, install Python 3.12 and make the venv with it.
- Verified by: `uv venv -p 3.12 && uv pip install "lerobot[dataset]==0.7.1"` installs and imports.

### download.pytorch.org blocked in the build sandbox  (2026-12-14, repo)
- Symptom: CPU-only torch index unreachable (proxy 403).
- Cause: sandbox network allowlist.
- Fix: installed torch from PyPI (CUDA build, runs fine on CPU). Not an issue on your laptop or Colab.
- Verified by: `python -c "import torch, lerobot"`.

### lerobot-train needs `accelerate`; wandb replaced by Trackio  (2026-12-14, policies/act)
- Symptom: `lerobot-train` aborts with only `lerobot[dataset]` installed; no `--wandb.*` flags exist.
- Cause: 0.7.1 `train()` requires `accelerate` (the `training` extra) and replaced wandb with Trackio.
- Fix: `accelerate>=1.14,<2` added to `requirements.txt`; use `--trackio.enable` instead of wandb.
- Verified by: a 4-step CPU ACT training run on a synthetic dataset in the schema below, reloaded and acted.

### `policies.act.train` crashed when the venv was not activated  (2026-12-14, DGX Spark)
- Symptom: `.venv/bin/python -m policies.act.train` died with `FileNotFoundError: 'lerobot-train'`.
- Cause: the script ran `lerobot-train` from `PATH`, which only has the venv's `bin/` after `source .venv/bin/activate`.
- Fix: `train.py` now runs the `lerobot-train` next to `sys.executable` (falls back to `PATH`).
- Verified by: a 5-step run with `PATH=/usr/bin:/bin` and no `VIRTUAL_ENV` on the Spark finished training.

### Industrial recovery demos timed out at the 900-step cap  (2026-12-14, expert/generate)
- Symptom: generating `kitting_expert_industrial_v0`, 21 of 24 recovery demos failed (noisy demos: 43/50 fine).
- Cause: after a deliberate mid-carry drop the bolt rolls and re-grasping takes ~500-800 steps; with up to one sabotage per grasp the episode ran past `--max-steps 900`. Offset-grasp recovery was fine (8/8).
- Fix: industrial set generated with `--max-steps 1500`. Recovery demos still succeed less often than on blocks (~30%), so the industrial set holds fewer recovery episodes; failed attempts are discarded, never saved.
- Verified by: forcing one sabotage per episode on 8 seeds without the cap issue: drop 5/8, offset 8/8 (1800-step limit).
