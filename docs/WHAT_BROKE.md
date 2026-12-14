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

### DAgger: the scripted expert can't be queried on arbitrary states  (2026-12-14, dagger)
- Symptom: the expert keeps a waypoint plan and a commanded joint vector that leads the measured joints, so on ACT-visited states a fresh expert would e.g. re-plan a pick while holding a part (opening the gripper and dropping it), and a shadow expert drifts away from the real arm.
- Cause: stateful expert; labels depend on its plan phase, not only on sim state.
- Fix: `dagger/relabel.py` shadow expert: resync the command when it is > 0.15 rad off the measured joints (expert's own lag is < 0.09 rad on 99% of steps; a one-off IK branch jump at the first move reaches 0.6 rad), and re-plan from the current state when the plan phase contradicts what is held / where the part is.
- Verified by: `python -m dagger.check_relabel --episodes 8`: shadow labels equal the expert's on the median step; driving on the labels after random bad-policy bursts succeeds 6/8 (expert alone 6/8).

### MuJoCo EGL rendering needs libegl1 on a bare Linux box  (2026-12-14, dagger)
- Symptom: `ImportError: ... PyOpenGL found no EGL library` from `python -m env.smoke_test` in a fresh Linux container.
- Fix: `apt-get install libegl1 libgl1`. The DGX Spark's NVIDIA driver ships EGL, so it should not need this.
- Verified by: `python -m env.smoke_test` prints PASS.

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
