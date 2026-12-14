# policies/diffusion: Diffusion Policy, trained on the DGX Spark

Same dataset (`kitting_expert_v0`), same `lerobot-train` CLI and same Policy interface as `policies/act/`, so
eval/ compares the two head to head. Pinned to **LeRobot 0.7.1** (Python >= 3.12).

**Training runs only on the DGX Spark GPU** (GB10, ARM64 Ubuntu, CUDA, 128 GB unified memory). There is no CPU
training path: `train_spark.py` refuses to start without CUDA. CPU appears only in the smoke test (a software check
that runs anywhere) and as a reference column in the latency table.

| File | What |
|---|---|
| `train_spark.py` | The training run: GPU check -> dataset check -> `lerobot-train` on cuda -> reload + time the checkpoint on the GPU |
| `check_spark.py` | Read-only check that PyTorch sees the Spark GPU, was built for its compute capability, and runs bf16 |
| `train_cmd.py` | Builds the `lerobot-train` command. Used by train_spark, the smoke test and the latency benchmark |
| `policy.py` | `DiffusionPolicyWrapper` (alias `policies.diffusion.DiffusionPolicy`): `reset(seed=None)`, `act(obs, info=None) -> np.float32[6]`, `on_respawn()`. Uses the GPU when present |
| `latency.py` | Inference latency vs the 30 Hz budget on the GPU or CPU, writes `results/latency_<device>.csv` |
| `make_dummy_dataset.py` | Tiny synthetic LeRobotDataset in the docs/STATUS.md schema (copied from `policies/act/` to keep folders independent) |
| `smoke_test.py` | Done-when command |

## Set up the Spark (once)

Not run on the Spark yet; these are the steps to try, in order.

1. **NVIDIA's NGC PyTorch container** (recommended on the Spark: its PyTorch is built for the GB10's sm_121; some pip
   wheels stop at sm_120, warn, and run slower):
   ```bash
   docker run --gpus all -it --ipc=host -v ~/kitting-cell:/root/kitting-cell -v ~/kitting-cell-v0:/workspace/kitting-cell-v0 \
     nvcr.io/nvidia/pytorch:<latest>-py3      # pick the newest tag on catalog.ngc.nvidia.com
   cd /workspace/kitting-cell-v0
   pip install "lerobot[training,diffusion]==0.7.1"   # keeps the container's torch (lerobot needs torch>=2.7,<2.16)
   apt-get update && apt-get install -y ffmpeg        # torchcodec on ARM64 needs system ffmpeg to decode the dataset videos
   ```
2. **Plain venv** (if you would rather not use Docker): `uv venv -p 3.12 && uv pip install "lerobot[training,diffusion]==0.7.1"`.
   PyPI's torch 2.15 ships an aarch64 CUDA 13 wheel, so this should get a GPU build.

Then: `python -m policies.diffusion.check_spark` must end with `SPARK CHECK PASSED` and should not print a
compute-capability warning. `[diffusion]` matters: without it (no `diffusers`), LeRobot fails when it builds the model.

## Done when

```bash
python -m policies.diffusion.smoke_test     # ends with SMOKE TEST PASSED; under a minute, no downloads
```

20 `lerobot-train` steps of a tiny model on a synthetic dataset (GPU if present), then reloads it through the wrapper
and checks: finite float32[6] actions over 2 episodes and both obs layouts (LeRobot keys and the env's
`state`/`overhead`/`wrist`), one chunk sampled every `n_action_steps` steps, output identical to LeRobot's
preprocessor -> policy -> postprocessor path given the same noise, same seed -> same actions and different seed ->
different actions, and that the sampler / chunk-length overrides load. Passed in the cloud sandbox (CPU); not yet on the Spark.

## Train on the Spark

```bash
# put the expert dataset at ~/kitting-cell/datasets/kitting_expert_v0 (expert/ writes it)
python -m policies.diffusion.train_spark --dataset-root ~/kitting-cell/datasets/kitting_expert_v0
python -m policies.diffusion.train_spark --dataset-root ... --resume                         # after an interruption
python -m policies.diffusion.train_spark --dataset-root ... --down-dims "[256,512,1024]" --run-name diffusion_small_v0
```

Checkpoints: `~/kitting-cell/runs/<run-name>/checkpoints/<step>/pretrained_model`. The first run downloads ImageNet
ResNet18 weights (~45 MB) from torchvision for the image encoders. Hub upload is off. `--trackio` logs to a local
Trackio dashboard (LeRobot 0.7 replaced wandb). `--dry-run` prints the command:

```bash
lerobot-train --dataset.repo_id=local/kitting_expert_v0 --dataset.root=~/kitting-cell/datasets/kitting_expert_v0 \
  --policy.type=diffusion --policy.device=cuda --policy.push_to_hub=false \
  --policy.n_obs_steps=2 --policy.horizon=64 --policy.n_action_steps=32 --policy.drop_n_last_frames=31 \
  --policy.crop_shape=[216,288] --policy.crop_is_random=true \
  --policy.noise_scheduler_type=DDIM --policy.num_train_timesteps=100 --policy.num_inference_steps=10 \
  --policy.down_dims=[512,1024,2048] --policy.use_amp=true \
  --output_dir=~/kitting-cell/runs/diffusion_kitting_v0 --job_name=diffusion_kitting_v0 \
  --steps=100000 --batch_size=64 --num_workers=8 --save_freq=10000 --log_freq=200 \
  --env_eval_freq=0 --seed=1000 --trackio.enable=false --trackio.push_to_hub=false
```

Why these settings:
- **LeRobot's default U-Net `[512,1024,2048]`** (278M params): the Spark has the GPU and memory for it. The paper's
  smaller `[256,512,1024]` (89M) is one flag away, for a size-vs-accuracy-vs-latency comparison.
- **horizon 64 / execute 32 / 2 obs frames**: at 30 Hz the model predicts 2.1 s and re-plans every 1.07 s.
  `drop_n_last_frames = horizon - n_action_steps - n_obs_steps + 1 = 31`; LeRobot's default (7) is for its old horizon of 16.
- **Random 90% crop** (216x288) at train time, center crop at eval: the paper's main image augmentation.
- **DDIM, 10 inference steps**: training is identical to DDPM (same 100 noise levels, same loss); only sampling
  changes, and it is ~8x faster than 100-step DDPM.
- **100k steps, batch 64 (the paper's), mixed precision**: Spark throughput is not measured yet. Read `step_s` in the
  first log lines and set `--steps` to fit the time you have.

## Run a checkpoint in eval/

```python
from policies.diffusion import DiffusionPolicy
pol = DiffusionPolicy("~/kitting-cell/runs/diffusion_kitting_v0")   # output_dir, checkpoints/<step>, or pretrained_model
obs, info = env.reset(seed=s); pol.reset(seed=s)    # seed makes the sampled noise reproducible
action = pol.act(obs)                               # float32[6], radians; info is ignored
pol.on_respawn()                                    # long run: after env.unwrapped.respawn_parts()
```

`device="auto"` (default) uses the GPU when present. Options: `num_inference_steps=`, `noise_scheduler="DDIM"|"DDPM"`,
`n_action_steps=` (re-plan more often). Images must be uint8 HxWx3 at 240x320; a size mismatch raises instead of
silently resizing. Loading never downloads ResNet weights (they are in `model.safetensors`).

Request for eval/: register `--policy diffusion` -> `policies.diffusion.DiffusionPolicy(checkpoint)`, calling
`reset(seed=episode_seed)` per episode and `on_respawn()` after respawns, like ACT.

## Inference latency (deployment cost)

```bash
python -m policies.diffusion.latency --checkpoint ~/kitting-cell/runs/diffusion_kitting_v0      # on the Spark: GPU numbers
python -m policies.diffusion.latency --down-dims "[256,512,1024]"                                # small variant, random weights
```

**Spark GPU: not measured yet** (this is the main number for the report; run the commands above on the Spark).

CPU reference (no GPU; what a station without a GPU would pay), random weights (speed does not depend on them), two
240x320 cameras, 4-core cloud x86 CPU, torch 2.15. Raw numbers in `results/latency_cpu.csv`.

| U-Net | Sampler, chunk | chunk inference | per-step mean |
|---|---|---|---|
| `[512,1024,2048]` (278M, default) | DDIM 10, 32 | 2152 ms | 68.2 ms |
| `[512,1024,2048]` | DDPM 100, 32 | 11480 ms | 360 ms |
| `[256,512,1024]` (89M, small) | DDIM 10, 32 | 279 ms | 9.8 ms |
| `[256,512,1024]` | DDIM 5, 32 | 178 ms | 6.6 ms |
| `[256,512,1024]` | DDPM 100, 32 | 2385 ms | 75.6 ms |
| ACT (52M, from `policies/act/` README) | chunk 100 | 77 ms | 1.4 ms |

The 30 Hz budget is 33.3 ms per step. On CPU, every chunk inference overruns it, and the default model stalls the
loop for ~2 s once a second, so it cannot run in real time without a GPU. The small U-Net fits if inference runs
asynchronously (279 ms fits inside a 1.07 s chunk).
