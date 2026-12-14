# CRITIQUE

An adversarial review of Kitting Cell v0, written the way SF Robotics' hiring team would read it: people who
ship pick/pack/kit stations, train robot policies, and live or die by sim and eval quality. Each finding says
what is wrong, the evidence, why it matters, a concrete fix, and which workstream owns the fix.

Reviewed: `main` at `96dc062`, open PRs #7–#10 (README visuals, coded baseline, SmolVLA, Diffusion Policy), and the
results in the project folder (`eval/expert_results/`, `coded_baseline/`). Date: 2026-12-14. Re-review when ACT,
DAgger or the harder sim conditions produce numbers.

## Verdict in one paragraph

The engineering is solid and unusually honest (Wilson CIs, paired seeds, failure taxonomy, `WHAT_BROKE.md`, a coded
baseline that self-calibrates a bumped camera). But as built, **the headline question cannot be answered yet,
and two bugs would quietly corrupt the learned-policy numbers**: evaluation seeds overlap training seeds on
`nominal`, and the "recovery" demos teach the policy to make the very mistakes they were meant to recover from. On top
of that, the comparison is tilted toward the program: the sim is clean, the coded baseline gets a depth sensor the
learned policies don't, it was tuned while looking at the test conditions, and the learned policies are trained
only on `nominal`. Today the answer to "train or program?" is fixed by how the sim was designed, before any policy
runs. The fixes are cheap compared with what has already been built, and doing them is what makes this a strong
application.

## Findings, ranked by impact

### 1. Nominal eval episodes reuse the training demos' seeds (critical, cheap)

- **Evidence.** `eval/run.py:episode_seed` returns `base + 10_000 * cond_idx + ep`, and `nominal` is condition 0,
  so nominal eval uses seeds 0–49. `expert/generate.py` uses demo index `k` as the env seed, starting at
  `--start-id 0`, so demos cover seeds 0 to about 260. Its help text says "eval uses >= 10000", but that is only true
  for `expert/evaluate.py`, not for `eval/`.
- **Why it matters.** Every learned policy's nominal score would be measured on part layouts it was trained on.
  That is test-on-train, and nominal is the column a reader looks at first.
- **Fix.** Make evaluation seeds disjoint by construction: `episode_seed = 1_000_000 + 10_000 * cond_idx + ep`
  (and the long-run seed likewise), plus an assert in `eval/` that refuses seeds that appear in the dataset's
  `generation_log.json`. Re-run the expert row afterwards so all rows share seeds.
- **Owner.** `eval/` (seed function and the assert). `expert/` only needs to keep its help text honest.

### 2. Recovery demos label the deliberate mistakes as the correct action (critical for every learned policy)

- **Evidence.** In `expert/scripted_expert.py`, the `offset_grasp` sabotage adds a 2 cm offset to the *planned*
  grasp point, and the `drop` sabotage replaces the plan with `release` (gripper open) mid-carry. Both happen
  before `last_clean_action` is recorded, so `expert/generate.py` stores the sabotaged action as the label.
  With `--recovery-frac 0.3` and `recovery_prob 0.6`, about 9% of grasps in the dataset are deliberate mid-carry drops
  and about 9% are deliberately offset grasps, all labelled as expert behaviour. The 4 mm waypoint `noise` is also
  baked into the label, not only the execution.
- **Why it matters.** Behaviour cloning copies labels. ACT, Diffusion and SmolVLA will learn to open the gripper
  mid-carry and to grasp off-centre some of the time. That will appear in the results as "drops" and "missed
  grasps" and will be blamed on the learning method. DART works because the *executed* action is perturbed
  while the *label* stays clean; this code perturbs the label too.
- **Fix.** Put every perturbation on the execution side only. Offset grasp: keep the clean plan, add the offset to
  the executed command for those frames, and let the closed-loop expert correct. Drop: make it a physical event
  (briefly zero the pad friction or apply an `xfrc_applied` impulse to the part) while the label stays
  "gripper closed, keep carrying". Then the frames after the disturbance teach the recovery. Add a dataset check
  that no frame mid-carry has a gripper-open label. The 200-demo dataset has not been generated yet, so this is
  the moment to fix it.
- **Owner.** `expert/`.

### 3. The comparison is tilted toward the program, so the headline question has a built-in answer

- **Evidence.**
  - Coded baseline: 100% [93%, 100%] in all five conditions, 250/250 kits. Its own README says the sim is clean
    enough that "a coded pipeline saturates it."
  - **Different sensors.** The coded policy reads a perfect overhead depth image (`policies/coded/camera.py`,
    `DepthSensor` renders depth from the live sim). ACT, Diffusion and SmolVLA get RGB and joint state only.
  - **Tuned on the test set.** Self-calibration was added after seeing `lighting_camera` fail (README: "this is
    what makes the `lighting_camera` condition work"). The program was iterated against the exact conditions it is
    scored on; the learned policies never see them.
  - **Mild conditions.** The distractor is yellow, a colour the coded baseline simply ignores. Tray offset is
    1–2.5 cm. Parts are rigid, uniformly coloured, never touching, and come from a fixed catalogue of three.
- **Why it matters.** A team that builds stations knows the hard part of "just program it" is the long tail:
  depth noise, new part variants, clutter, reflections, parts touching or lying on their side. None of that is
  in the sim, so the program wins by design and the report cannot tell them anything they don't already know.
- **Fix.**
  1. **Same sensors.** Either give learned policies the same depth channel (a third image key, or depth
     stacked as a fourth channel on the overhead camera), or take perfect depth away from the coded baseline and
     give it a realistic depth model (noise that grows with distance, holes at edges, missing returns on dark or
     shiny parts). Do both if possible, and report which.
  2. **Freeze, then test on held-out conditions.** Tag the coded baseline and every training config before
     eval. Add a second set of *stress* conditions that nobody tunes against, aimed at what breaks programs as much
     as what breaks learned policies: depth noise and dropout, a distractor the **same colour** as a target with a
     different shape, touching or stacked parts, a cylinder lying on its side, ±10–20% part size variation,
     colour or texture shifts, and a tray that is also rotated. The sim thread is already adding sensor noise;
     this turns that into a held-out split.
  3. **Measure the cost of change, not only the success rate.** This is the question a pick/pack/kit startup
     actually faces (see "What would most impress" below).
- **Owner.** `env/` (conditions, depth in the obs, noise models); `policies/coded/` (freeze, realistic depth);
  `eval/` (held-out split, report both splits).

### 4. The "upper bound" expert is worse than the coded baseline, and every learned policy inherits its ceiling

- **Evidence.** The expert, with privileged state, gets 90% [79%, 96%] on nominal at 547 parts/hour. The coded
  baseline, with cameras only, gets 100% [93%, 100%] at 806 parts/hour. In the 30-minute long run the expert logged
  126 missed grasps and 135 misaligned placements for 241 parts placed. The expert's failures are its own
  planning and grasping weaknesses, not perception.
- **Why it matters.** Imitation learning approaches its teacher from below. A teacher that fails 10% of kits and runs
  at two-thirds of the coded program's speed caps ACT before training starts, which again makes "program"
  look better for a reason unrelated to learning. Calling it the "upper bound" in the README is currently false.
- **Fix.** Two options, either is fine:
  - **(a)** Bring the coded baseline's verify-and-retry loop and its grasp choices into the expert, until the
    expert is at least as good as the coded baseline on nominal (target ≥ 98%, ≥ 750 parts/hour).
  - **(b, more interesting)** Use the **coded policy as the demonstrator**. It uses no privileged state, so these
    are demos you could also collect on a real cell without teleoperation. It turns the project into "program
    bootstraps the learner, and here is where the learner then beats the program", which is a stronger story than
    "program vs learner". Keep the privileged expert only for DAgger relabelling and as an oracle.
  - Either way, rename the expert row to "privileged expert (demonstrator)" and stop calling it an upper bound
    unless it really is one.
- **Owner.** `expert/` (a), or `expert/` plus `policies/coded/` (b). The direction is Gauri's call.

### 5. Learned policies are trained on nominal only, while the program was engineered for every condition

- **Evidence.** `expert/generate.py` calls `make_env("nominal", ...)` for every demo. No lighting, camera,
  tray, distractor or position randomisation appears in the training data.
- **Why it matters.** Four of the five eval columns are out of distribution for the learned policies by
  construction. A low ACT score under `lighting_camera` would say "you didn't randomise", which every reviewer
  already knows, not "learning is brittle".
- **Fix.** Generate demos with domain randomisation over *training ranges* of every knob (lighting, camera
  jitter, tray offset, distractor on in some demos, wider spawn region), and evaluate on *disjoint or wider* test
  ranges. Keep a nominal-only ACT as an ablation: "what randomisation buys" is itself a good plot.
- **Owner.** `env/` (separate train and test ranges per knob), `expert/` (randomised generation).

### 6. Latency and inference time are not on the control path

- **Evidence.** `eval/run.py --latency-steps` defaults to 0, and the sim waits for `policy.act()` however long it
  takes. The Diffusion PR measured 2152 ms per chunk on CPU (279 ms with the small U-Net) and ACT 77 ms.
  ACT is configured with `chunk_size=100, n_action_steps=100`, i.e. 3.3 s of open-loop motion at 30 Hz, without
  temporal ensembling.
- **Why it matters.** CLAUDE.md requires "same rate, same latency" as hardware. A policy that needs 300 ms to
  think either stalls the arm or acts on stale images on a real cell. Free thinking time favours the slowest
  model, and 3.3 s open-loop chunks hide how poorly the policy reacts to a slipping part.
- **Fix.** Default `--latency-steps 2` (about 66 ms camera plus transport) for every policy, and add a mode
  that charges measured inference time: the next chunk becomes available only after `ceil(inference_ms / 33)`
  steps, with the previous chunk still executing (the asynchronous inference LeRobot uses on real robots).
  Report results at the inference speed of the Spark *and* of a modest CPU, since a station may not have a GPU.
  For ACT, evaluate `n_action_steps` ∈ {10, 25, 100} and temporal ensembling, and report the best one, set on
  validation seeds.
- **Owner.** `eval/` (latency model), `policies/act/`, `policies/diffusion/`, `policies/smolvla/` (chunk settings).

### 7. Statistical power: n = 50 per cell cannot separate most of the differences you care about, and there is one training run per method

- **Evidence.** The expert does not look at images, so `lighting_camera` cannot affect it. Its score there is
  84% vs 90% on nominal. That 6-point gap is just seed noise, and it is about the size of the differences
  the report will want to claim between ACT and ACT+DAgger. At p ≈ 0.85 and n = 50 the Wilson interval is about
  ±10 points. Each learned method is trained once (single `--seed 1000`).
- **Why it matters.** The variance between training runs of ACT and Diffusion is often larger than the
  difference between methods. One run per method is n = 1 at the level that matters.
- **Fix.**
  - Three training seeds per learned configuration (the Spark makes this affordable). Report the mean across
    seeds with a bootstrap CI over seeds and episodes.
  - For paired comparisons on shared seeds, use **McNemar's test** (or a paired bootstrap) rather than
    overlapping Wilson intervals, which is much more powerful.
  - Write the 3–4 comparisons the report will make *before* running them (e.g. ACT vs coded on held-out stress;
    DAgger vs more demos; with vs without randomisation), and raise n to 100–200 for those cells only.
  - Add a per-part success rate with episodes as the unit (parts within one episode are not independent).
- **Owner.** `eval/` (tests, bootstrap, n per cell), each `policies/*` (training seeds).

### 8. DAgger: the relabelling expert is stateful, and the control is easy to make unfair

- **Evidence.** `ScriptedExpert` keeps an internal plan, a `mode`, an active part and an integrated `q_cmd`
  (commanded, not measured, joint positions). Its action at a state depends on that history. `dagger/` has not
  been started.
- **Why it matters.** DAgger needs `label = expert(state)`. If the expert is stepped alongside an ACT rollout,
  its `q_cmd` and plan drift from what ACT actually did, and the labels become "where the expert would have been",
  not "what to do from here". That gives junk labels and a null DAgger result that says nothing about DAgger.
- **Fix.**
  - Add an expert method `relabel(state, info)` that re-syncs `q_cmd` to the measured joints and re-plans from the
    current sim state every call. Unit-test it: starting from a random mid-episode state, the relabel-driven
    rollout must still succeed ≥ 90%.
  - Match the control on **frames**, not episodes, and on **gradient steps** (retrain both from the same init
    for the same steps), with fresh seeds for the extra plain demos. Add a third arm: the same number of DART-noised
    demos, since that is the cheap rival to DAgger.
  - Ask the expert to relabel only states from which it can still succeed. Log the fraction it gives up on.
- **Owner.** `expert/` (`relabel()`), `dagger/`.

### 9. The long-run metric counts self-recovered hiccups as failures, so the headline number means nothing to a customer

- **Evidence.** Expert long run: 241 parts, 280 "failure events", **0.9 mean parts between failures**, yet only 8
  stalls. `failure_events` adds up every missed grasp and misaligned release, including the 108 the expert fixed by
  itself.
- **Why it matters.** A plant manager cares how often a person has to walk over. That is 8 times in 30 minutes,
  or about 30 parts between interventions, not 0.9. Also, 135 "misaligned" events from a careful expert are
  suspicious: they may be real (worth knowing) or the 0.5 s settle window may be judging a part that is still
  being nudged.
- **Fix.** Report **mean parts between interventions** (stalls plus drops off the table) as the headline, and
  self-recoveries separately as a "retry rate". Watch 5 videos of "misaligned" events to check the label, and
  record what you find in `WHAT_BROKE.md`. Also report the 30-minute run for more than one seed (failures are rare
  events, so one seed is anecdotal).
- **Owner.** `eval/`.

### 10. The sim-to-real gap is large and not measured

- **Evidence.** Grasping uses added box pads (not the real jaw geometry), `impratio 10` and noslip
  iterations, which make grasping easier than reality. Joint encoders are perfect, servos have no deadband or
  backlash, and the STS3215 is modelled as an ideal position actuator. Depth is perfect. The real arm has a failed
  shoulder servo and the hardware workstream was dropped, so nothing in the project touches reality.
- **Why it matters.** SF Robotics builds custom hardware. A sim-only project with no account of what would
  break on the arm reads as a student project. One real clip, even an imperfect one, changes that.
- **Fix.** In order of cost:
  1. Actuator realism in `env/`: encoder quantisation (4096 steps/rev on the STS3215), a deadband and some
     backlash, velocity and torque limits from the servo datasheet, and joint-state noise. Retrain and re-eval;
     the drop in each policy *is* a sim-to-real result.
  2. A "sim-to-real gap" section in the report listing each idealisation and which policy should suffer most.
  3. Replace the shoulder servo (an STS3215 is cheap) and record the coded baseline and ACT replaying on the
     real arm with one part type. Even a 3/10 success clip plus an honest failure analysis is worth more to this
     team than another sim column.
- **Owner.** `env/` (1), `docs/` (2), Gauri (3; `hardware/` would come back for this).

### 11. Breadth before depth

- **Evidence.** Five learned variants are planned (ACT, ACT+DAgger, Diffusion, SmolVLA with a 4-point sweep, and
  `*_dagger` variants in the eval registry) plus the coded baseline. No learned policy has been trained or
  evaluated yet, and the dataset is not generated.
- **Why it matters.** One learned policy that is fully evaluated, with the bugs above fixed, beats five half-done
  ones. Reviewers will look for depth of analysis on at least one method.
- **Fix.** Order: fix findings 1, 2 and 5 → generate data → ACT through the whole harness → Diffusion (same data,
  cheap) → DAgger → SmolVLA sweep. Cut the `*_dagger` variants for Diffusion and SmolVLA unless there's time.
- **Owner.** Coordinator (sequencing).

### 12. Throughput is reported but not judged

- **Evidence.** Parts/hour is computed (expert 547, coded about 806), but nothing compares it with a target.
- **Fix.** State a takt target for a 3-part kit up front (for example "a kit every N seconds"), and report
  each policy as "% of takt". Report throughput *and* success together as "good kits per hour", which is the one
  number a customer would multiply by their shift length.
- **Owner.** `eval/`, `docs/`.

## What would most impress SF Robotics

They sell stations, so their customers ask "how fast can you get a new part running, and how often will it
stop?". The project already has the harness to answer that. Three additions turn it from "I compared
policies" into "I understand your business":

1. **A changeover experiment (new part number).** Add a fourth part the station has never seen: an
   irregular shape, such as an L-bracket or a part with a hole, in a colour close to an existing one.
   - Coded: log the engineer time and the lines changed to support it, and its success rate afterwards.
   - Learned: the number of new demos (10 / 25 / 50) and the Spark fine-tuning minutes to reach the same success.
   - The plot "success vs adaptation effort" for program vs learner is the real answer to "train or program?".
2. **A hybrid that a real station would ship.** For example, coded perception and placement with a learned
   grasp, or a learned policy with a coded verifier that re-tries or flags the operator when the overhead
   check fails. Show that the hybrid beats both pure approaches on the stress split. This is the "Code as Policies /
   CoPa" idea taken seriously, and it is what most production cells look like.
3. **One real-arm clip** (finding 10). Even a short, imperfect one.

On Gauri's question about exploring different kinds of policies: the current set is three flavours of
imitation learning plus a program. To show range without losing focus, pick at most one of these after ACT
works: **residual RL** (a small RL policy that corrects ACT's or the coded baseline's actions, trained in
MuJoCo on the Spark, aimed at the "misaligned" failures), or the hybrid above. Either shows a different tool than
behaviour cloning, aimed at a measured failure mode, which is how this team will expect you to choose methods.
Before committing to GPU-batched sim (MJX or MuJoCo Playground), check that JAX's CUDA wheels support the Spark's
aarch64 GB10.

## Directional changes and owners

Nothing here has been changed in other folders. Each item needs Gauri's OK before it is routed.

| # | Change | Owner | Effort | Blocks |
|---|---|---|---|---|
| 1 | Disjoint eval seeds and a leakage assert | `eval/` | < 1 h | every learned result |
| 2 | Perturb execution only; clean labels in recovery demos | `expert/` | half a day | dataset generation |
| 3 | Same sensors for all policies; frozen code; held-out stress conditions | `env/`, `policies/coded/`, `eval/` | 1–2 days | the headline answer |
| 4 | Expert at least as good as coded, or coded as demonstrator | `expert/` (± `policies/coded/`) | half to 1 day | ACT's ceiling |
| 5 | Domain-randomised demos; train and test ranges disjoint | `env/`, `expert/` | half a day | non-nominal columns |
| 6 | Latency and inference time on the control path; chunk-size sweep | `eval/`, `policies/*` | half a day | fair learned results |
| 7 | 3 training seeds, McNemar or paired bootstrap, pre-registered comparisons | `eval/`, `policies/*` | Spark time | any claim in the report |
| 8 | Stateless `relabel()`; frame- and step-matched control; DART arm | `expert/`, `dagger/` | 1 day | DAgger result |
| 9 | Mean parts between interventions; check misaligned labels | `eval/` | 2 h | long-run headline |
| 10 | Actuator realism; sim-to-real section; real-arm clip | `env/`, `docs/`, Gauri | days | credibility |
| 11 | Sequence: ACT end to end before more methods | coordinator | none | focus |
| 12 | Takt target; good kits per hour | `eval/`, `docs/` | 1 h | report |
| + | Changeover experiment; hybrid policy | new workstream | 2–3 days | the strongest story |
