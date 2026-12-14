# policies/diffusion: Diffusion Policy on Colab + CPU wrapper for eval/

Same pipeline as `policies/act/`: same dataset (`kitting_expert_v0`), same `lerobot-train` CLI, same Policy
interface, so eval/ can compare the two head to head. Pinned to **LeRobot 0.7.1** (Python >= 3.12).

| File | What |
|---|---|
| `train_diffusion_colab.ipynb` | Colab notebook: install, load the expert dataset (Drive zip, HF Hub, or local), train, check the checkpoint with the CPU wrapper, zip it for the laptop |
| `train_cmd.py` | Builds the `lerobot-train` command. Used by the notebook, the smoke test and the latency benchmark |
| `policy.py` | `DiffusionPolicyWrapper` (alias `policies.diffusion.DiffusionPolicy`): `reset(seed=None)`, `act(obs, info=None) -> np.float32[6]`, `on_respawn()` |
| `latency.py` | CPU latency of the full-size model vs the 30 Hz budget, writes `results/latency_cpu.csv` |
| `make_dummy_dataset.py` | Tiny synthetic LeRobotDataset in the docs/STATUS.md schema (copied from `policies/act/` to keep folders independent) |
| `smoke_test.py` | Done-when command |

## Done when (CPU, about 40 s, no downloads)

```bash
pip install "lerobot[training,diffusion]==0.7.1"   # [diffusion] adds diffusers; without it the policy fails to build
python -m policies.diffusion.smoke_test             # ends with SMOKE TEST PASSED
```

It trains a tiny Diffusion Policy for 20 CPU steps with the notebook's own command, reloads it through the wrapper,
and checks: finite float32[6] actions over 2 episodes and both obs layouts (LeRobot keys and the env's
`state`/`overhead`/`wrist`), exactly one chunk sampled every `n_action_steps` steps, output identical to LeRobot's
preprocessor -> policy -> postprocessor path given the same noise, same seed -> same actions and different seed ->
different actions, and that the DDPM / step-count / chunk-length overrides load.

## Train on Colab

1. Zip the expert dataset (same zip as ACT): `cd datasets && zip -r kitting_expert_v0.zip kitting_expert_v0`, put it at
   `MyDrive/kitting-cell/kitting_expert_v0.zip` (or use the HF Hub, `DATASET_SOURCE = "hub"`).
2. Open `policies/diffusion/train_diffusion_colab.ipynb` in Colab (File > Open notebook > GitHub), GPU runtime, Run all.
3. Checkpoints go to `MyDrive/kitting-cell/runs/diffusion_kitting_v0/`. After a disconnect set `RESUME = True` and Run all.
4. Unzip the downloaded `diffusion_kitting_v0_pretrained_model.zip` into `policies/diffusion/checkpoints/diffusion_kitting_v0/` (gitignored).

The command the notebook runs (`python -m policies.diffusion.train_cmd --dataset-root ... --output-dir ...` prints it):

```bash
lerobot-train --dataset.repo_id=local/kitting_expert_v0 --dataset.root=/content/datasets/kitting_expert_v0 \
  --policy.type=diffusion --policy.device=cuda --policy.push_to_hub=false \
  --policy.n_obs_steps=2 --policy.horizon=64 --policy.n_action_steps=32 --policy.drop_n_last_frames=31 \
  --policy.crop_shape=[216,288] --policy.crop_is_random=true \
  --policy.noise_scheduler_type=DDIM --policy.num_train_timesteps=100 --policy.num_inference_steps=10 \
  --policy.down_dims=[256,512,1024] --policy.use_amp=true \
  --output_dir=/content/drive/MyDrive/kitting-cell/runs/diffusion_kitting_v0 --job_name=diffusion_kitting_v0 \
  --steps=60000 --batch_size=32 --num_workers=2 --save_freq=10000 --log_freq=200 \
  --env_eval_freq=0 --seed=1000 --trackio.enable=false --trackio.push_to_hub=false
```

Why these settings:
- **horizon 64 / execute 32 / 2 obs frames**: at 30 Hz the model predicts 2.1 s and re-plans every 1.07 s.
  `drop_n_last_frames` is set to `horizon - n_action_steps - n_obs_steps + 1 = 31`; LeRobot's default (7) is the value
  for its old horizon of 16.
- **Random 90% crop** (216x288) at train time, center crop at eval: the paper's main image augmentation.
- **DDIM, 10 inference steps**: training is identical to DDPM (same 100 noise levels, same loss); only sampling
  changes. It is 8.5x faster than 100-step DDPM at inference (table below).
- **U-Net `[256,512,1024]`** (the paper's) instead of LeRobot's `[512,1024,2048]`: 89M vs 278M params and 8x faster
  on CPU. If it underfits, retrain with `down_dims="[512,1024,2048]"`; that is a real accuracy-vs-cost trade to report.
- **60k steps, batch 32, AMP**: not run on GPU yet. Read `step_s` in the first log lines and adjust `STEPS` to fit
  the Colab session.

## Run a checkpoint in eval/

```python
from policies.diffusion import DiffusionPolicy
pol = DiffusionPolicy("policies/diffusion/checkpoints/diffusion_kitting_v0")   # output_dir, checkpoints/<step>, or pretrained_model
obs, info = env.reset(seed=s); pol.reset(seed=s)    # seed makes the sampled noise reproducible
action = pol.act(obs)                               # float32[6], radians; info is ignored
pol.on_respawn()                                    # long run: after env.unwrapped.respawn_parts()
```

Options: `num_inference_steps=`, `noise_scheduler="DDIM"|"DDPM"`, `n_action_steps=` (re-plan more often).
Images must be uint8 HxWx3 at 240x320; a size mismatch raises instead of silently resizing. Loading never downloads
ResNet weights (they are in `model.safetensors`).

Request for eval/: register `--policy diffusion` -> `policies.diffusion.DiffusionPolicy(checkpoint)`, calling
`reset(seed=episode_seed)` per episode and `on_respawn()` after respawns, like ACT.

## CPU latency (deployment cost)

`python -m policies.diffusion.latency [--down-dims "[512,1024,2048]"]`, random weights (speed does not depend on
them), two 240x320 cameras, 4-core cloud CPU, torch 2.15. Raw numbers in `results/latency_cpu.csv`.

| U-Net | Sampler, chunk | chunk inference | per-step mean |
|---|---|---|---|
| `[256,512,1024]` (89M, default) | DDIM 10, 32 | **279 ms** | 9.8 ms |
| `[256,512,1024]` | DDIM 5, 32 | 178 ms | 6.6 ms |
| `[256,512,1024]` | DDIM 10, 8 | 272 ms | 34.8 ms |
| `[256,512,1024]` | DDPM 100, 32 | 2385 ms | 75.6 ms |
| `[512,1024,2048]` (278M, LeRobot default) | DDIM 10, 32 | 2152 ms | 68.2 ms |
| `[512,1024,2048]` | DDPM 100, 32 | 11480 ms | 360 ms |
| ACT (52M, from `policies/act/` README) | chunk 100 | 77 ms | 1.4 ms |

The 30 Hz budget is 33.3 ms per step. Every chunk inference blows it: the default model stalls the control loop for
~8 steps (279 ms) once every 32 steps, so it averages 9.8 ms/step but cannot run synchronously in real time on this
CPU. ACT's chunk costs 3.6x less. On a real station this means either a GPU, running inference asynchronously
(start the next chunk while the current one executes; 279 ms fits inside a 1.07 s chunk easily), or fewer
DDIM steps. Numbers will differ on the laptop; rerun `latency.py` there for the report.
