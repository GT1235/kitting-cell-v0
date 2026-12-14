# Kitting Cell v0

A mini industrial kitting station in MuJoCo simulation with the SO-101 arm, built to answer:
**for a manufacturing pick-and-place task, should you train a policy or write a program, and how reliable is each?**

See `CLAUDE.md` for the full spec and `docs/STATUS.md` for what works right now.

## Setup (Python 3.12)

```bash
python -m venv .venv            # must be Python 3.12+ (LeRobot 0.7.1)
source .venv/bin/activate       # Git Bash on Windows: source .venv/Scripts/activate
pip install -r requirements.txt
```

## Layout

| Folder | What |
|---|---|
| `env/` | SO-101 kitting scene + seeded Gymnasium env (model from TheRobotStudio/SO-ARM100, Apache-2.0) |
| `expert/` | Scripted IK/waypoint expert + LeRobotDataset demo generation |
| `eval/` | Eval harness: conditions × policies, Wilson CIs, failure taxonomy, long run, videos |
| `policies/act/` | ACT training notebook (Colab) + local CPU policy wrapper |
| `policies/coded/` | Non-learned perception → IK baseline (Phase 3) |
| `dagger/` | One DAgger round + matched control (Phase 3) |
| `hardware/` | Read-only SO-101 Feetech bus diagnostic |
| `docs/` | `STATUS.md`, `WHAT_BROKE.md`, `REPORT.md` |

Each module has its own README with the exact command to run it.
