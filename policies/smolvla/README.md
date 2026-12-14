# policies/smolvla: fine-tune a pretrained VLA (SmolVLA) on the DGX Spark

The ACT workstream trains a policy from scratch. This one starts from a **pretrained vision-language-action
model**, [SmolVLA](https://huggingface.co/docs/lerobot/smolvla) (`lerobot/smolvla_base`, 450M params,
pretrained on community SO-100/101 data), and fine-tunes it on the expert demos. The question it answers for
the report: *how many demos does a pretrained VLA need compared with ACT from scratch, and what does it cost to
run on a station?*

**Training runs on the DGX Spark** (GB10, ARM64 Ubuntu, CUDA, 128 GB unified memory). SmolVLA fits with room
to spare. There is no CPU training path: `sweep.py --run` refuses to start without a CUDA GPU.

Pinned to **LeRobot 0.7.1** (Python >= 3.12). Flags checked against the 0.7.1 source and the LeRobot SmolVLA docs.

| File | What |
|---|---|
| `setup_spark.sh` | One-time Spark setup: uv venv (Python 3.12), LeRobot 0.7.1 + SmolVLA extras, CUDA torch check, bf16 matmul, code check |
| `sweep.py` | Demo-count sweep (default 25/50/100/200 demos, nested subsets, same steps/batch/seed). Resumable. Writes `sweep_manifest.json` |
| `train_cmd.py` | Builds the `lerobot-train` command (base model, `--rename_map`, episode subset). Used by everything else |
| `policy.py` | `SmolVLAPolicyWrapper` (alias `policies.smolvla.SmolVLAPolicy`): `reset(seed=None)`, `act(obs, info=None) -> np.float32[6]`, `on_respawn()`. Also a latency check |
| `instructions.py` | Language instruction per task (`kit` = what expert/ writes, `kit_detailed`), plus probe strings for a language ablation |
| `relabel_task.py` | Copies a dataset with a different instruction string (to train on `kit_detailed` without touching expert/) |
| `make_tiny_vlm.py`, `make_tiny_base.py` | Tiny random-weight stand-ins for SmolVLM2 and `smolvla_base`, so the code check needs no download |
| `make_dummy_dataset.py` | Synthetic dataset in the docs/STATUS.md schema (noise, testing only) |
| `smoke_test.py` | Done-when command (code check, not training) |
| `train_smolvla_colab.ipynb` | Fallback only, if the Spark is unavailable. Same commands |

## Done when

```bash
bash policies/smolvla/setup_spark.sh      # on the Spark; ends with SMOKE TEST PASSED and "Spark ready"
python -m policies.smolvla.smoke_test     # the code check on its own (< 1 min, no network)
```

The code check runs the real LeRobot SmolVLA code with a 0.3M-parameter random stand-in for the base model,
6 steps per sweep point, through the **same** `lerobot-train` command as the real sweep. It uses the GPU when
one is visible. It produces no usable policy; it checks that: each sweep run trains on exactly its N episodes;
finished runs are skipped and interrupted runs resume; the checkpoint normalizes with the dataset's stats (not
the base model's); `act()` returns finite float32[6] over two episodes in both obs layouts (env's
`overhead`/`wrist`/`state` and LeRobot keys); the wrapper matches LeRobot's own preprocessor -> policy ->
postprocessor path exactly; same seed gives the same action; the instruction reaches the tokenizer; a
relabelled dataset loads with the new instruction.

**Verified so far:** the code check passes (in the x86 build sandbox, which has no GPU). **Not yet run:**
`setup_spark.sh` on the Spark, and anything with the real `lerobot/smolvla_base` weights.

## Train on the Spark

1. Setup (once): `bash policies/smolvla/setup_spark.sh --prefetch`. `--prefetch` downloads the base model now
   (~1-2 GB) instead of at the first run.
2. Put the expert dataset at `datasets/kitting_expert_v0` (gitignored). The full sweep needs >= 200 episodes.
3. **Time it first** (a few minutes): one short run, then read `step_s` (seconds per step) in the log.
   ```bash
   source .venv/bin/activate
   python -m policies.smolvla.sweep --dataset-root datasets/kitting_expert_v0 --output-root outputs/smolvla_timing \
       --demos 50 --steps 300 --run
   ```
   Run time for a sweep point is about `step_s x STEPS`. Pick `--steps` from that (see the budget below).
4. The sweep, in tmux so it survives a dropped SSH session:
   ```bash
   tmux new -s smolvla
   python -m policies.smolvla.sweep --dataset-root datasets/kitting_expert_v0 --output-root outputs/smolvla \
       --demos 25 50 100 200 --steps 10000 --batch-size 64 --run 2>&1 | tee -a outputs/smolvla_sweep.log
   ```
   If it stops (crash, reboot), run the same command again: finished runs are skipped and the interrupted run
   resumes from its last checkpoint (every 5k steps). Without `--run` it only prints the plan.
5. Checkpoints: `outputs/smolvla/smolvla_nXXX/checkpoints/last/pretrained_model/`. Copy that folder to the eval
   machine as `policies/smolvla/checkpoints/smolvla_nXXX/` (gitignored).

One sweep point, as `sweep.py` runs it:

```bash
lerobot-train --policy.path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false \
  --policy.empty_cameras=1 --policy.use_amp=false \
  --rename_map='{"observation.images.overhead":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}' \
  --dataset.repo_id=local/kitting_expert_v0 --dataset.root=datasets/kitting_expert_v0 \
  --dataset.episodes='[0,1,...,49]' \
  --output_dir=outputs/smolvla/smolvla_n050 --job_name=smolvla_n050 --steps=10000 --batch_size=64 \
  --num_workers=8 --save_freq=5000 --log_freq=200 --env_eval_freq=0 --seed=1000 \
  --trackio.enable=false --trackio.push_to_hub=false
```

Why these flags: the base model's cameras are `camera1/2/3`, so `--rename_map` maps ours onto them (it is saved
in the checkpoint's preprocessor, so inference uses our names); the base was trained with 3 cameras, so
`--policy.empty_cameras=1` feeds a masked blank third view; the base config freezes the vision encoder and trains
only the action expert and projections; `--dataset.episodes` picks the first N demos; `--num_workers=8` because
video decoding runs on the Spark's CPU cores and can be the bottleneck.

### Spark budget (estimate, not measured on our data)

The only published Spark number: Arm's SO-101 guide fine-tuned SmolVLA for **20k steps at batch 64 in about
30 hours**. Scaling that linearly with steps:

| Steps per run (batch 64) | Per run | Sweep (4 runs) |
|---|---|---|
| 20,000 (LeRobot's reference) | ~30 h | ~5 days |
| 10,000 | ~15 h | ~2.5 days |
| 5,000 | ~7.5 h | ~30 h |

Our frames are 240x320 (smaller than a typical SO-101 dataset), so decoding is cheaper and the real numbers may
be lower; the timing run in step 3 replaces this table. Plan: time it, run the 50-demo point first, score it in
eval/, then run the rest. `--use-amp` (bf16 mixed precision) may speed it up on the GB10; compare `step_s` in
the timing run before using it for the sweep, and use the same setting for every sweep point.

## Run a checkpoint in eval/

```python
from policies.smolvla import SmolVLAPolicy
pol = SmolVLAPolicy("policies/smolvla/checkpoints/smolvla_n050")    # run dir, checkpoints/<step>, or pretrained_model
obs, info = env.reset(seed=s); pol.reset(seed=s)
action = pol.act(obs)                                                # float32[6], radians; info is ignored
```

- eval/adapter.py needs a `smolvla` entry (requested from the eval workstream; eval/ is its folder).
- `device="auto"` (default) uses the GPU when present, so the 50-episode eval cells run fast on the Spark.
- First load on a new machine reads the SmolVLM2 config + tokenizer from the Hub (small files; the weights all
  come from the checkpoint, `load_vlm_weights` is forced off).
- Options: `n_action_steps=` (re-plan more often than the 50-step chunk), `num_denoise_steps=` (flow-matching
  steps, default 10; fewer is faster), `task_id=` / `instruction=` (must match training unless you are probing).
- Inference is stochastic (flow matching from noise); `reset(seed)` makes a seeded episode reproducible.

## Analysis this enables

- **Data efficiency:** success rate (Wilson CI) vs. number of demos for SmolVLA, next to ACT on the same subsets.
- **Deployment cost:** `python -m policies.smolvla.policy --checkpoint <ckpt> --device cuda` and `--device cpu`
  print per-step and per-chunk latency against the 33 ms budget at 30 Hz. GPU (Spark) vs CPU (a station
  without a GPU) is the comparison a factory buyer cares about; expect SmolVLA to be far slower than ACT on CPU
  (450M vs 52M params, 10 denoising steps). Report it at `num_denoise_steps` 10 vs 5. This is inference only.
- **Language:** run eval with `instruction=PROBES["unrelated"]`. On a single-task dataset the policy will most
  likely ignore language; that is worth one line in the report, and a reason to add per-part instructions to
  expert/ later.

## What broke (to merge into docs/WHAT_BROKE.md)

- **SmolVLA needs the Hub even without pretrained weights.** `SmolVLMWithExpertModel` always calls
  `AutoConfig/AutoProcessor.from_pretrained(vlm_model_name)`, so a "tiny config" test still downloads, and the
  build sandbox blocks huggingface.co. Fix: `make_tiny_vlm.py` writes a local SmolVLM-shaped config +
  processor + word-level tokenizer with SmolVLM's image tokens; `vlm_model_name` points at it. Verified by the
  smoke test with `HF_HUB_OFFLINE=1`.
- **SmolVLMProcessor in transformers 5 requires a `video_processor`.** Fix: pass `SmolVLMVideoProcessor()`.
- **`tokenizers.pre_tokenizers.Split` takes a literal string, not a regex.** The first tiny tokenizer mapped
  every instruction to one `[UNK]`. Fix: wrap the pattern in `tokenizers.Regex`.
- **An interrupted run looks finished if you only check for a checkpoint.** Every 5k-step save writes a full
  `pretrained_model/`. Fix: `sweep.is_done` compares `training_state/training_step.json` with the run's
  `steps`; the smoke test fakes an interrupted run and checks it resumes.
- **`--dataset.episodes` does not recompute normalization stats.** Every sweep run normalizes with the stats of
  the whole dataset, not its N-episode subset (the saved normalizer's `episode_index.mean` covers all
  episodes). Left as is: it is identical across sweep points, so the comparison stays controlled, and expert
  episodes are i.i.d. Use the same rule for ACT's sweep.
