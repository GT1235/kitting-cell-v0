# env/ — SO-101 kitting scene + seeded Gymnasium env

```bash
python -m env.smoke_test          # done-when: 200 random steps, saves env/smoke_out/{overhead,wrist}.png
```

```python
from env import make_env, CONDITIONS
env = make_env("nominal", image_size=(240, 320))      # see docs/STATUS.md for the full contract
obs, info = env.reset(seed=0)
obs, r, terminated, truncated, info = env.step(env.action_space.sample())
```

Part sets: `make_env(..., part_set="blocks")` (default, coloured primitives) or `part_set="industrial"` (ISO M10x30 bolt,
M16 nut, 8 mm shaft coupler, M12 nut distractor, fitted tray pockets). See `assets/parts/README.md`;
`python -m env.assets.parts.grasp_check --trials 20` is that set's done-when check.

Files
- `scene.py` – builds the MuJoCo model with MjSpec: SO-101 (unmodified MJCF from TheRobotStudio/SO-ARM100,
  `assets/so101/`, Apache-2.0) + table, 3 part types (red cube, blue cylinder, green block) + a yellow distractor,
  a 2×3 tray (column c holds part type c), an overhead camera and a wrist camera, finger pads and a `tcp` site.
- `kitting_env.py` – Gymnasium env, 30 Hz control (20 physics substeps at 600 Hz), conditions:
  `nominal`, `new_positions`, `distractor`, `lighting_camera`, `tray_offset`. All randomisation uses the reset seed.
- `kinematics.py` – damped-least-squares IK for the TCP (used by the expert and the coded baseline).
- `tools/decimate_meshes.py` – regenerates `assets/so101/assets_lowpoly/` (visual-only low-poly meshes).

Sim changes to the stock SO-101 model (all in `scene.py`; see docs/WHAT_BROKE.md for why)
- Box finger pads on both jaws do the grasping; the jaw meshes' convex hulls no longer collide.
- Visual meshes swapped for decimated copies, shadows off (CPU rendering ~8x faster).
- Elliptic friction cones, `impratio=10`, `noslip_iterations=3`, part/pad torsional friction 0.05.

Rendering: on Linux the package sets `MUJOCO_GL=egl` (needs `libegl1`; must happen before `mujoco` is imported,
so import `env` first). On Windows the default WGL backend is used.
