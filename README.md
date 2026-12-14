# Kitting Cell v0

**For a manufacturing pick-and-place task, should you train a policy or write a program, and how reliable is each?**

Kitting Cell v0 is a small industrial kitting station in MuJoCo simulation, built around the SO-101 arm. An SO-101
arm picks parts of different types off a table and seats each one in its assigned slot of a 2×3 kitting tray. Learned
policies (ACT, Diffusion Policy, SmolVLA, ACT + DAgger) and a hand-written vision program are all run through the same
evaluation harness. Results are reported the way a factory customer would judge a station: success rate with confidence
intervals, parts per hour, failure types, and how long it runs unattended. Raw success rate alone is not the result.

<p align="center">
  <img src="docs/img/expert_rollout.gif" alt="Scripted expert kitting three parts in simulation, with overhead and wrist camera views" width="720"><br>
  <sub>The scripted expert (privileged sim state) kitting all three parts, nominal condition, seed 0. Left: free
  viewer camera. Right: the two cameras policies actually see: fixed overhead and wrist, 30 Hz.
  Rendered by <code>docs/img/render_readme_media.py</code>.</sub>
</p>

> **Status (Dec 2026):** the simulation environment and scripted expert run end to end. Demo generation, the eval
> harness, ACT training and the other policies are in progress. **No evaluation results are in this README yet.** Every
> results cell below is a placeholder until it comes from `eval/results/`. See [`docs/STATUS.md`](docs/STATUS.md) for
> what works right now.

---

## The task

| | |
|---|---|
| **Arm** | SO-101, 6-DoF incl. gripper ([TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) MJCF, Apache-2.0). Same arm as my physical one, so sim work can transfer later. |
| **Parts** | Red cube, blue cylinder, green block, spawned at random positions in a source area. A yellow distractor part sometimes appears. |
| **Tray** | 2×3 kitting tray, one column per part type. |
| **Cameras** | Fixed overhead + wrist camera, 30 Hz, 240×320. |
| **Control** | 30 Hz absolute joint-position targets (6 floats, radians). |
| **Success** | Every part seated in a correct slot, nothing dropped off the table, gripper empty. |

Every policy is tested under five seeded conditions. The images show the overhead camera at reset, one per condition:

![The five evaluation conditions seen from the overhead camera](docs/img/conditions.png)

| Condition | What changes |
|---|---|
| `nominal` | Training distribution |
| `new_positions` | Part spawn region shifted and widened |
| `distractor` | Extra non-target part on the table |
| `lighting_camera` | Light and camera-pose jitter |
| `tray_offset` | Tray shifted on the table |

---

## Workflow

```mermaid
flowchart LR
    subgraph SIM["1 · Simulation"]
        ENV["env/<br/>MuJoCo scene + Gym env<br/>5 seeded conditions"]
    end

    subgraph DATA["2 · Demonstrations"]
        EXP["expert/<br/>Scripted IK expert<br/>(privileged sim state)"]
        DS[("LeRobotDataset<br/>images + joints → actions<br/>noise + recovery episodes")]
        EXP --> DS
    end

    subgraph TRAIN["3 · Learned policies (DGX Spark GPU)"]
        ACT["ACT"]
        DP["Diffusion Policy"]
        VLA["SmolVLA<br/>(fine-tuned VLA)"]
        DAG["ACT + DAgger<br/>expert relabels ACT's states"]
    end

    subgraph CODE["4 · Written program"]
        CODED["policies/coded/<br/>colour seg + depth → pose<br/>→ IK → scripted place<br/>(no privileged state)"]
    end

    subgraph EVAL["5 · Same harness for everyone"]
        HARN["eval/<br/>50 seeded eps × 5 conditions<br/>same obs path, rate, latency"]
        OUT["Wilson CIs · parts/hour<br/>failure taxonomy · 30-min long run<br/>data efficiency · inference cost"]
        HARN --> OUT
    end

    ENV --> EXP
    DS --> ACT & DP & VLA
    ACT --> DAG
    EXP -. relabel .-> DAG
    ENV --> CODED
    EXP -->|upper bound| HARN
    ACT & DP & VLA & DAG & CODED --> HARN
    OUT --> REPORT["docs/REPORT.md<br/>train or program?"]
```

### Steps

| # | Step | Folder | What it produces | Status |
|---|---|---|---|---|
| 1 | **Simulation environment** | `env/` | SO-101 kitting scene, seeded Gymnasium env, IK, five conditions | ✅ smoke test passes |
| 2 | **Scripted expert + demos** | `expert/` | IK/waypoint expert from true sim state; noisy and recovery demos saved as a LeRobotDataset | 🟡 expert runs, dataset generation in progress |
| 3 | **Eval harness** | `eval/` | Conditions × policies, Wilson CIs, failure taxonomy, long run, videos | 🟡 built and tested on a stub env, waiting to be wired to `env/` |
| 4 | **ACT** | `policies/act/` | ACT trained on the DGX Spark GPU, wrapper loads it for eval | 🟡 wrapper done, training moving from Colab to the Spark |
| 5 | **Diffusion Policy** | `policies/diffusion/` | Same dataset, LeRobot's built-in Diffusion Policy | 🟡 in progress |
| 6 | **SmolVLA** | `policies/smolvla/` | Fine-tuned pretrained VLA plus a demo-count sweep | 🟡 in progress |
| 7 | **Coded baseline** | `policies/coded/` | Code-as-Policies / CoPa-style program: overhead colour segmentation + depth → part pose → IK → place | ⬜ not started |
| 8 | **DAgger round** | `dagger/` | One round: run ACT, expert relabels visited states, retrain. Compared against the same number of extra plain expert demos | ⬜ not started |
| 9 | **Report** | `docs/` | `REPORT.md` results and verdict, `WHAT_BROKE.md`, `STATUS.md` | 🟡 STATUS and WHAT_BROKE live |

The hardware bus diagnostic was dropped: the real arm's shoulder servo is already known to be broken. A real-arm clip
is the planned sim-to-real follow-up once it is replaced.

---

## Policies compared

All policies implement the same interface (`reset(seed)`, `act(obs) -> float32[6]`) and see only the two camera images
and joint state. Only the expert reads privileged sim state.

| Policy | Type | Why it's in the comparison |
|---|---|---|
| Scripted expert | Program with privileged state | Upper bound: what a perfect perception stack would allow |
| ACT | Imitation learning (action chunking transformer) | The standard LeRobot imitation-learning baseline |
| Diffusion Policy | Imitation learning (diffusion) | Cheap second learned baseline on the same data |
| SmolVLA | Pretrained vision-language-action model, fine-tuned | Does pretraining cut the number of demos needed? |
| ACT + DAgger | Imitation + on-policy expert relabelling | Does fixing ACT's off-nominal states beat simply collecting more demos? |
| Coded baseline | Written program, no privileged state | The "just program it" answer, judged fairly from cameras only |

---

## How it's evaluated

For each policy × condition: **50 seeded episodes**, with seeds shared across policies so the comparisons are paired.
Policies run through the same observation and control path they would use on hardware (30 Hz, configurable action
latency).

| Metric | What a factory customer learns from it |
|---|---|
| Success rate, **Wilson 95% CI** | How often a full kit is right, and how sure we are about it at n = 50 |
| Per-part placement rate | Which part types are the problem |
| Cycle time → **parts per hour** | Throughput, with failed episodes counted at their full time |
| **Failure taxonomy**, auto-labelled from sim state | *missed grasp · drop · wrong slot · misaligned · stall/timeout · collision*: what to fix, and what an operator will see |
| **Long run**, 30 sim-minutes with respawning parts | Stalls, self-recoveries, mean parts between failures: how often someone has to walk over |
| Rollout videos | Successes and failures per policy |

Analysis across policies:

- **Data efficiency:** success vs. number of demos for each learned method (SmolVLA sweep, ACT, Diffusion).
- **Robustness:** which method breaks under which condition.
- **Deployment cost:** inference latency per policy, measured on the Spark GPU and on CPU, since stations may run on modest compute.
- **DAgger vs. more demos:** at a matched data budget.

### Results

> ⚠️ **Placeholder.** No real evaluation numbers exist yet. This table is filled from `eval/results/table.md` once the
> harness has run each policy on the real env.

| Policy | Nominal | New positions | Distractor | Lighting / camera | Tray offset | Parts/hour (nominal) | Top failure |
|---|---|---|---|---|---|---|---|
| Scripted expert | — | — | — | — | — | — | — |
| ACT | — | — | — | — | — | — | — |
| Diffusion Policy | — | — | — | — | — | — | — |
| SmolVLA | — | — | — | — | — | — | — |
| ACT + DAgger | — | — | — | — | — | — | — |
| Coded baseline | — | — | — | — | — | — | — |

Plots (success rate with CIs, failure taxonomy, parts/hour, data-efficiency curves) will appear in `eval/plots/` and be
linked here.

---

## Compute

All training runs on an **NVIDIA DGX Spark** (GB10 Grace Blackwell GPU, 128 GB unified memory, ARM64). Nothing is
trained on a CPU. Every learned policy here (ACT, Diffusion Policy, SmolVLA, ACT + DAgger) is chosen to fit and train
on that one box. The laptop (Windows, no GPU) is only for editing code, running the sim and quick smoke tests.

## Quick start

Python 3.12+ (LeRobot 0.7.1).

```bash
python -m venv .venv
source .venv/bin/activate          # Git Bash on Windows: source .venv/Scripts/activate
pip install -r requirements.txt

python -m env.smoke_test           # loads the scene, 200 random steps, saves env/smoke_out/{overhead,wrist}.png
python docs/img/render_readme_media.py   # re-renders the expert GIF and condition images in this README
```

On Linux, rendering uses EGL (`MUJOCO_GL=egl`, needs `libegl1`). On Windows the default WGL backend is used.
Each module's README has its exact run command. The "done when" command for each workstream is in
[`docs/STATUS.md`](docs/STATUS.md).

## Repo layout

| Folder | What |
|---|---|
| `env/` | SO-101 kitting scene + seeded Gymnasium env |
| `expert/` | Scripted IK/waypoint expert + LeRobotDataset demo generation |
| `policies/act/` | ACT training (DGX Spark) + policy wrapper for eval |
| `policies/diffusion/`, `policies/smolvla/` | Diffusion Policy and SmolVLA (in progress) |
| `policies/coded/` | Non-learned perception → IK baseline |
| `dagger/` | One DAgger round + matched control |
| `eval/` | Eval harness, `results/`, `plots/` |
| `docs/` | `STATUS.md`, `WHAT_BROKE.md`, `REPORT.md`, README images in `docs/img/` |

[`docs/WHAT_BROKE.md`](docs/WHAT_BROKE.md) logs every real problem hit along the way and how it was fixed.

## Credits

SO-101 model: [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0).
Training: [LeRobot](https://github.com/huggingface/lerobot). Simulation: [MuJoCo](https://mujoco.org).
