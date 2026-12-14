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
