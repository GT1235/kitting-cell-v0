# Kitting Cell v0

**For a manufacturing pick-and-place task, should you train a policy or write a program, and how reliable is each?**

Kitting Cell v0 is a small industrial kitting station in MuJoCo simulation, built around the SO-101 arm. An SO-101
arm picks parts of different types off a table and seats each one in its assigned slot of a 2×3 kitting tray. Learned
policies (ACT, Diffusion Policy, SmolVLA, ACT + DAgger) and a hand-written vision program are all run through the same
evaluation harness. Results are reported the way a factory customer would judge a station: success rate with confidence
intervals, parts per hour, failure types, and how long it runs unattended. Raw success rate alone is not the result.

<p align="center">
  <img src="docs/img/expert_rollout.gif" alt="Scripted expert kitting an M10 bolt, M16 nut and shaft coupler into fitted tray pockets, with overhead and wrist camera views" width="720"><br>
  <sub>The scripted expert (privileged sim state) kitting the industrial parts (M10 bolt, M16 nut, shaft coupler) into
  fitted pockets, nominal condition, seed 2. The expert isn't tuned for this set yet: it fully kits about 12 of 20
  episodes, and this is one that succeeds. Left: free viewer camera. Right: the two cameras policies actually see,
  fixed overhead and wrist, at 30 Hz. Rendered by <code>docs/img/render_readme_media.py</code>.</sub>
</p>

## Status (Dec 14, 2026)

- **Simulation:** SO-101 kitting cell in MuJoCo with the real SO-101 meshes, a seeded Gymnasium env and 15 test
  conditions: 5 dev, 3 hard and 7 held-out.
- **Industrial parts (new):** `part_set="industrial"` swaps the coloured blocks for real kitting hardware: an ISO M10×30
  bolt, an M16 nut and an 8 mm shaft coupler, with an M12 nut as a look-alike distractor and a tray with fitted
  pockets. A reference pick-and-place seats each part 19–20/20. The scripted expert hasn't been adapted yet and
  scores 12/20 on this set. All results below are still on the blocks.
- **Scripted expert (upper bound):** 100% on nominal and 88–100% on 14 of the 15 conditions, at about 800 parts/hour
  when nothing goes wrong. It scores 0% when the cylinder lies on its side, and the harness caught that.
  The 30-sim-minute long run gives 87 parts between failures.
- **Eval harness:** 50 seeded episodes per cell with Wilson 95% CIs, parts per hour, an auto-labelled failure
  taxonomy and a long run. Eval seeds are disjoint from demo seeds, and the held-out split is frozen.
- **Coded vision baseline (no privileged state):** RGB-D colour segmentation → part pose → IK. It scores 100% on all
  five dev conditions at about 800 parts/hour, 50 episodes each.
- **Learned policies:** all training runs on an NVIDIA DGX Spark. **ACT is training now.** The overnight Spark queue is
  ACT → eval → DAgger round + matched plain-demo control → Diffusion Policy. SmolVLA (with a demo-count sweep) has code
  and a smoke test but hasn't started training. The DAgger round code is merged.
- **Self-critique:** [`docs/CRITIQUE.md`](docs/CRITIQUE.md) is an adversarial review of the eval's validity and fairness,
  and lists the fixes it drives.

Live per-workstream status: [`docs/STATUS.md`](docs/STATUS.md). Problems hit and fixes: [`docs/WHAT_BROKE.md`](docs/WHAT_BROKE.md).

---

## The task

| | |
|---|---|
| **Arm** | SO-101, 6-DoF incl. gripper ([TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) MJCF, Apache-2.0). Same arm as my physical one, so sim work can transfer later. |
| **Parts** | Default `blocks`: red cube, blue cylinder, green block, spawned at random positions in a source area. A yellow distractor part sometimes appears. `industrial`: M10×30 hex bolt, M16 hex nut, 8 mm aluminium shaft coupler (ISO dimensions, catalogue masses, metal friction), with an M12 nut as the distractor. All grey metal, so colour alone can't tell them apart. See [`env/assets/parts/`](env/assets/parts/README.md). |
| **Tray** | 2×3 kitting tray, one column per part type. With `industrial`, each cell has a fitted pocket (4 mm locating lip): a rectangle for the bolt, a hexagon for the nut (which must be rotated to fit), and a circle for the coupler. |
| **Cameras** | Fixed overhead + wrist camera, 30 Hz, 240×320. |
| **Control** | 30 Hz absolute joint-position targets (6 floats, radians). |
| **Success** | Every part seated in a correct slot, nothing dropped off the table, gripper empty. |

Every policy is tested under seeded conditions in three splits. The images show the overhead camera at reset for the
five dev conditions, with the industrial part set:

![The five evaluation conditions seen from the overhead camera](docs/img/conditions.png)

| Condition | What changes |
|---|---|
| `nominal` | Training distribution |
| `new_positions` | Part spawn region shifted and widened |
| `distractor` | Extra non-target part on the table |
| `lighting_camera` | Light and camera-pose jitter |
| `tray_offset` | Tray shifted on the table |
| *hard:* `clutter`, `part_variants`, `sensor_noise` | Parts packed 3 cm apart; part size and colour variation; RGB, depth and encoder noise |
| *held-out (frozen, never tuned on):* `depth_noise`, `same_color_distractor`, `touching_parts`, `lying_cylinder`, `size_variation`, `color_shift`, `tray_rotated` | Stress cases kept out of all development |

The industrial part set (`part_set="industrial"`): an M10 bolt, an M16 nut, a shaft coupler and an M12 nut distractor,
beside the tray with fitted pockets.

![Industrial part set: bolt, nuts and coupler beside a tray with fitted pockets, and the overhead camera view](docs/img/industrial_parts.png)

**All results below so far use the coloured-block set** (`part_set="blocks"`, the default), shown here after the
expert completes a kit:

![Scripted expert after kitting the coloured-block set: red cube, blue cylinder, green block in the tray](docs/img/blocks_success.png)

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
| 1 | **Simulation environment** | `env/` | SO-101 kitting scene, seeded Gymnasium env, IK, five conditions | ✅ 15 conditions, real SO-101 meshes |
| 2 | **Scripted expert + demos** | `expert/` | IK/waypoint expert from true sim state; noisy and recovery demos saved as a LeRobotDataset | ✅ expert 100% nominal · 🟡 200-demo dataset |
| 3 | **Eval harness** | `eval/` | Conditions × policies, Wilson CIs, failure taxonomy, long run, videos | ✅ expert evaluated on all 3 splits |
| 4 | **ACT** | `policies/act/` | ACT trained on the DGX Spark GPU, wrapper loads it for eval | 🟡 training on the Spark |
| 5 | **Diffusion Policy** | `policies/diffusion/` | Same dataset, LeRobot's built-in Diffusion Policy, plus CPU latency benchmark | 🟡 code ready, queued on the Spark after DAgger |
| 6 | **SmolVLA** | `policies/smolvla/` | Fine-tuned pretrained VLA plus a demo-count sweep | ⬜ code ready, training not started |
| 7 | **Coded baseline** | `policies/coded/` | Code-as-Policies / CoPa-style program: overhead colour segmentation + depth → part pose → IK → place | ✅ 100% on the 5 dev conditions |
| 8 | **DAgger round** | `dagger/` | One round: run ACT, expert relabels visited states, retrain. Compared against the same number of extra plain expert demos | 🟡 code merged, queued on the Spark after ACT |
| 9 | **Report** | `docs/` | `REPORT.md` results and verdict, `WHAT_BROKE.md`, `STATUS.md` | 🟡 STATUS, WHAT_BROKE and CRITIQUE live |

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

Real numbers, 50 episodes per cell, Wilson 95% CI. Expert: [`eval/results/table.md`](eval/results/table.md). Coded
baseline: [`policies/coded/README.md`](policies/coded/README.md).
Learned-policy rows appear here as each policy is trained and evaluated. Nothing in this table is a stand-in.

| Policy | Nominal | New positions | Distractor | Lighting / camera | Tray offset | Parts/hour (nominal) | Top failure |
|---|---|---|---|---|---|---|---|
| Scripted expert (privileged) | 100% [93, 100] | 100% [93, 100] | 88% [76, 94] | 96% [87, 99] | 100% [93, 100] | 795 | timeout (distractor) |
| Coded baseline (cameras only) | 100% [93, 100] | 100% [93, 100] | 100% [93, 100] | 100% [93, 100] | 100% [93, 100] | 806 | none |
| ACT | pending | | | | | | |
| Diffusion Policy | pending | | | | | | |
| SmolVLA | pending | | | | | | |
| ACT + DAgger | pending | | | | | | |

The expert scores 100% on the hard split and 90–100% on six of the seven held-out conditions. On `lying_cylinder` it
scores **0% [0, 7]**: it can't pick up a cylinder lying on its side and leaves it misaligned. That is exactly the kind
of gap the harness is meant to find.

<p align="center">
  <img src="eval/plots/success_rate.png" alt="Expert success rate by dev condition with Wilson 95% CIs" width="49%">
  <img src="eval/plots/success_rate_heldout.png" alt="Expert success rate on the held-out split" width="49%">
</p>

More plots in [`eval/plots/`](eval/plots/): failure taxonomy, parts/hour and per-part placement rate for each split.

---

## Compute

All training runs on an **NVIDIA DGX Spark** (GB10 Grace Blackwell GPU, 128 GB unified memory, ARM64). Nothing is
trained on a CPU. Every learned policy here (ACT, Diffusion Policy, SmolVLA, ACT + DAgger) is chosen to fit and train
on that one box. The laptop (Windows, no GPU) is only for editing code, running the sim and quick smoke tests.

Overnight Spark queue: **ACT train → ACT eval → DAgger round + matched plain-demo control (both retrained) → Diffusion
Policy.** SmolVLA comes after that.

## Quick start

Python 3.12+ (LeRobot 0.7.1).

```bash
python -m venv .venv
source .venv/bin/activate          # Git Bash on Windows: source .venv/Scripts/activate
pip install -r requirements.txt

python -m env.smoke_test           # loads the scene, 200 random steps, saves env/smoke_out/{overhead,wrist}.png
python docs/img/render_readme_media.py   # re-renders the expert GIF, condition strip and industrial render in this README
python -m env.assets.parts.grasp_check --trials 20   # industrial parts: pick, carry and seat each part type
```

```python
from env import make_env
env = make_env("nominal", part_set="industrial")   # default part_set="blocks"
```

On Linux, rendering uses EGL (`MUJOCO_GL=egl`, needs `libegl1`). On Windows the default WGL backend is used.
Each module's README has its exact run command. The "done when" command for each workstream is in
[`docs/STATUS.md`](docs/STATUS.md).

## Repo layout

| Folder | What |
|---|---|
| `env/` | SO-101 kitting scene + seeded Gymnasium env; `env/assets/parts/` has the generated industrial parts (ISO bolt, nuts, coupler, bearing, washer, standoff, bracket) |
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
Industrial parts: generated in this repo from ISO 4017 / 4032 / 7089 / 15 dimensions (no third-party CAD).
Training: [LeRobot](https://github.com/huggingface/lerobot). Simulation: [MuJoCo](https://mujoco.org).
