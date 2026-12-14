# policies/smolvla: fine-tune a pretrained VLA (SmolVLA) + CPU wrapper for eval/

The ACT workstream trains a policy from scratch. This one starts from a **pretrained vision-language-action
model**, [SmolVLA](https://huggingface.co/docs/lerobot/smolvla) (`lerobot/smolvla_base`, 450M params,
pretrained on community SO-100/101 data), and fine-tunes it on the expert demos. The question it answers for
the report: *how many demos does a pretrained VLA need, compared with ACT from scratch, and what does it cost to
run on a station CPU?*

Pinned to **LeRobot 0.7.1** (Python >= 3.12). Flags checked against the 0.7.1 source and the LeRobot SmolVLA docs.

| File | What |
|---|---|
| `train_smolvla_colab.ipynb` | Colab notebook: install, load the dataset, run the demo-count sweep (resumable), check each checkpoint with the CPU wrapper, zip for the laptop |
| `train_cmd.py` | Builds the `lerobot-train` command (base model, `--rename_map`, episode subset). Used by the notebook, the sweep and the smoke test |
| `sweep.py` | Demo-count sweep (default 25/50/100/200 demos, nested subsets, same steps/batch/seed). Writes `sweep_manifest.json` |
| `policy.py` | `SmolVLAPolicyWrapper` (alias `policies.smolvla.SmolVLAPolicy`): `reset(seed=None)`, `act(obs, info=None) -> np.float32[6]`, `on_respawn()`. Also a CPU latency check |
| `instructions.py` | Language instruction per task (`kit` = what expert/ writes, `kit_detailed`), plus probe strings for a language ablation |
| `relabel_task.py` | Copies a dataset with a different instruction string (to train on `kit_detailed` without touching expert/) |
| `make_tiny_vlm.py`, `make_tiny_base.py` | Tiny random-weight stand-ins for SmolVLM2 and `smolvla_base`, so everything above runs on CPU with no download |
| `make_dummy_dataset.py` | Synthetic dataset in the docs/STATUS.md schema (noise, testing only) |
| `smoke_test.py` | Done-when command |

## Done when (CPU, ~40 s, no network, no pretrained download)

```bash
pip install "lerobot[training,smolvla]==0.7.1"
python -m policies.smolvla.smoke_test          # ends with SMOKE TEST PASSED
```

It runs the real LeRobot SmolVLA code with a tiny stand-in base model through the **same** `lerobot-train`
command the GPU run uses, for a 2-demo and a 4-demo sweep point, then checks: each run trained on exactly its N
episodes; the checkpoint normalizes with the dataset's stats (not the base model's); `act()` returns finite
float32[6] over two episodes in both obs layouts (env's `overhead`/`wrist`/`state` and LeRobot keys); the
wrapper matches LeRobot's own preprocessor -> policy -> postprocessor path exactly; same seed gives the same
action; the instruction reaches the tokenizer; a relabelled dataset loads with the new instruction.
The notebook was also dry-run end to end on CPU with `SMOKE = True`, and resuming an interrupted run was tested.

**Not yet run:** anything with the real `lerobot/smolvla_base` weights or a GPU.

## Train on Colab (or a DGX Spark)

1. Zip the expert dataset: `cd datasets && zip -r kitting_expert_v0.zip kitting_expert_v0`, put it in Drive at
   `MyDrive/kitting-cell/kitting_expert_v0.zip` (or use `DATASET_SOURCE = "hub"`). It needs >= 200 episodes for
   the full sweep; sweep points larger than the dataset are dropped with a warning.
2. Open `policies/smolvla/train_smolvla_colab.ipynb` in Colab, pick a GPU runtime, Run all. After a disconnect,
   Run all again: finished runs are skipped, an interrupted one resumes.
3. Unzip each `smolvla_nXXX_pretrained_model.zip` into `policies/smolvla/checkpoints/smolvla_nXXX/` (gitignored).

One sweep point (printed by `python -m policies.smolvla.train_cmd --dataset-root ... --output-dir ... --num-demos 50`):

```bash
lerobot-train --policy.path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false \
  --policy.empty_cameras=1 --policy.use_amp=false \
  --rename_map='{"observation.images.overhead":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}' \
  --dataset.repo_id=local/kitting_expert_v0 --dataset.root=/content/datasets/kitting_expert_v0 \
  --dataset.episodes='[0,1,...,49]' \
  --output_dir=.../smolvla_n050 --job_name=smolvla_n050 --steps=20000 --batch_size=64 \
  --num_workers=2 --save_freq=5000 --log_freq=200 --env_eval_freq=0 --seed=1000 \
  --trackio.enable=false --trackio.push_to_hub=false
```

Why these flags: the base model's cameras are `camera1/2/3`, so `--rename_map` maps ours onto them (it is saved
in the checkpoint's preprocessor, so inference uses our names); the base was trained with 3 cameras, so
`--policy.empty_cameras=1` feeds a masked blank third view; the base config freezes the vision encoder and trains
only the action expert (~100M trainable params); `--dataset.episodes` picks the first N demos.

### GPU budget (estimate, from LeRobot's published numbers; not measured here)

LeRobot reports ~4 h for 20k steps at batch 64 on one A100. An Arm guide reports ~30 h for the same on a DGX
Spark. The full sweep is 4 runs:

| Setting | Per run | Sweep (4 runs) |
|---|---|---|
| 20k steps, batch 64, A100 | ~4 h | ~16 h |
| 10k steps, batch 64, A100 | ~2 h | ~8 h |
| T4 (batch 16-32) | several times slower | not practical for the full sweep |

Cheapest useful first step: `SWEEP_DEMOS = [50]`, `STEPS = 10_000` (one run, ~2 A100-hours), check it in eval/,
then decide on the rest.

## Run a checkpoint in eval/

```python
from policies.smolvla import SmolVLAPolicy
pol = SmolVLAPolicy("policies/smolvla/checkpoints/smolvla_n050")    # run dir, checkpoints/<step>, or pretrained_model
obs, info = env.reset(seed=s); pol.reset(seed=s)
action = pol.act(obs)                                                # float32[6], radians; info is ignored
```

- eval/adapter.py needs a `smolvla` entry (requested in the PR description; eval/ is another workstream's folder).
- First load on a new machine reads the SmolVLM2 config + tokenizer from the Hub (small files; the weights all
  come from the checkpoint, `load_vlm_weights` is forced off).
- Options: `n_action_steps=` (re-plan more often than the 50-step chunk), `num_denoise_steps=` (flow-matching
  steps, default 10; fewer is faster), `task_id=` / `instruction=` (must match training unless you are probing).
- Inference is stochastic (flow matching from noise); `reset(seed)` makes a seeded episode reproducible.

## Analysis this enables

- **Data efficiency:** success rate (Wilson CI) vs. number of demos for SmolVLA, next to ACT trained on the same
  subsets.
- **Deployment cost:** `python -m policies.smolvla.policy --checkpoint <ckpt>` prints per-step and per-chunk CPU
  latency against the 33 ms budget at 30 Hz. Expect SmolVLA to be far slower than ACT on CPU (450M vs 52M
  params, 10 denoising steps); report it with `num_denoise_steps` 10 vs 5 and chunked execution.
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
- **`--dataset.episodes` does not recompute normalization stats.** Every sweep run normalizes with the stats of
  the whole dataset, not its N-episode subset (seen in the saved normalizer: `episode_index.mean` covers all
  episodes). Left as is: it is identical across sweep points, so the comparison stays controlled, and expert
  episodes are i.i.d. Use the same rule for ACT's sweep.
