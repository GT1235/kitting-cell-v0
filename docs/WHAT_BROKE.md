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
