# policies/act: ACT training on the DGX Spark + policy wrapper for eval/

**Training runs on the DGX Spark GPU only (GB10, ARM64 Ubuntu, CUDA, 128 GB unified memory). Never on CPU.**
`python -m policies.act.train` refuses to start without CUDA. Pinned to **LeRobot 0.7.1** (Python >= 3.12).

ACT (LeRobot `act`, ResNet18 backbone + transformer, ~52M params) is the only model trained here. It fits the
Spark easily: no flash-attention or custom CUDA kernels, plain PyTorch ops.

| File | What |
|---|---|
| `train.py` | **Main entry point.** `--check` (GPU sanity), train, `--resume`, `--dry-run`. GPU only |
| `train_cmd.py` | Builds the `lerobot-train` command; shared by `train.py`, the smoke test and the notebook |
| `policy.py` | `ACTPolicyWrapper` (alias `policies.act.ACTPolicy`): `reset(seed=None)`, `act(obs, info=None) -> np.float32[6]`, `on_respawn()`. Uses CUDA when available |
| `smoke_test.py` | Done-when command: tiny synthetic dataset -> 20 GPU training steps -> reload through the wrapper -> checks |
| `make_dummy_dataset.py` | Tiny synthetic LeRobotDataset with the exact docs/STATUS.md schema (noise, testing only) |

## 1. DGX Spark setup (once)

DGX OS is Ubuntu 24.04 on ARM64 (aarch64) with Python 3.12 and the NVIDIA driver preinstalled.

```bash
sudo apt-get install -y ffmpeg python3.12-venv      # ffmpeg libs are needed by torchcodec to decode dataset videos
cd kitting-cell-v0
python3.12 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install "lerobot[training]==0.7.1"               # also pulls torch, torchvision, torchcodec, accelerate, trackio
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

Expect `True`, `NVIDIA GB10` and capability `(12, 1)`.

ARM64 notes:
- PyTorch's Linux aarch64 wheels on PyPI are CUDA builds (they depend on the `nvidia-*-cu13` packages), so the plain
  `pip install` above gets a GPU torch. PyTorch states its ARM binaries built with CUDA >= 12.8 support the Spark
  (sm_121 is binary-compatible with sm_120).
- If `torch.version.cuda` prints `None` you got a CPU-only wheel, and if `is_available()` is `False` with a CUDA
  version printed, the wheel's CUDA is newer than the driver. Either way, reinstall torch from PyTorch's CUDA 13.0
  index, which matches DGX OS's driver:
  `pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu130`
  (keep the versions inside LeRobot 0.7.1's pins: `torch<2.16`, `torchvision<0.30`).
- torchcodec ships aarch64 wheels (LeRobot needs >= 0.11 on ARM). It needs the system ffmpeg libraries from apt.
- Alternative if pip fights you: NVIDIA's NGC PyTorch container (`nvcr.io/nvidia/pytorch:25.12-py3` or newer)
  supports the GB10; `pip install "lerobot[training]==0.7.1"` inside it, without letting pip replace its torch.

Then check the GPU and the dataset:

```bash
python -m policies.act.train --check      # GPU matmul + ResNet18 fwd/bwd, memory, decodes one dataset frame
python -m policies.act.smoke_test         # done-when: ends with SMOKE TEST PASSED
```

## 2. Train

The dataset comes from expert/ at `datasets/kitting_expert_v0` (repo id `local/kitting_expert_v0`, docs/STATUS.md).
It is too big for git (~700 MB). Either regenerate it on the Spark with `python -m expert.generate --num-demos 200`
(deterministic seeds) or copy the folder over, e.g. `rsync -a datasets/kitting_expert_v0 spark:kitting-cell-v0/datasets/`.

```bash
python -m policies.act.train                         # 100k steps, batch 8, checkpoint every 10k
python -m policies.act.train --resume                # continue outputs/train/act_kitting_v0 after an interruption
python -m policies.act.train --run act_bs32 --batch-size 32 --amp   # bigger batch + mixed precision
```

Run long jobs inside `tmux` so they survive a dropped SSH session. Output:
`outputs/train/<run>/checkpoints/<step>/pretrained_model` (gitignored).

The exact command `train.py` runs (`--dry-run` prints it):

```bash
lerobot-train --dataset.repo_id=local/kitting_expert_v0 --dataset.root=datasets/kitting_expert_v0 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --policy.use_amp=false \
  --output_dir=outputs/train/act_kitting_v0 --job_name=act_kitting_v0 \
  --steps=100000 --batch_size=8 --num_workers=8 --save_freq=10000 --log_freq=200 \
  --env_eval_freq=0 --seed=1000 --trackio.enable=false --trackio.push_to_hub=false
```

LeRobot 0.7 differences from older tutorials: the entry point is `lerobot-train`. Training logs go to Trackio
(`--trackio` flag) instead of wandb, and there is no `--wandb.*` flag. `--policy.push_to_hub` defaults to true and
then demands a `repo_id`, so it is set false. `--env_eval_freq=0` because our env is not a LeRobot env, so eval/
does the evaluation.

Batch size: 8 is the ACT recipe. The Spark's 128 GB unified memory fits much larger batches. If you raise it, also
consider raising `--policy.optimizer_lr` (pass through `train_cmd.build_train_cmd(extra=...)`) and compare runs.

## 3. Run a checkpoint in eval/

```bash
python -m eval.run --policy act --checkpoint outputs/train/act_kitting_v0
```

```python
from policies.act import ACTPolicy
pol = ACTPolicy("outputs/train/act_kitting_v0")    # output_dir, checkpoints/<step>, or pretrained_model; CUDA if available
obs, info = env.reset(seed=s); pol.reset(seed=s)
action = pol.act(obs)                               # float32[6], radians; info is ignored (privileged)
```

- Images must be uint8 HxWx3 at the training size (240x320). A size mismatch raises an error instead of
  silently resizing.
- The wrapper sets `pretrained_backbone_weights=None` before building the model, so loading never downloads ResNet.
- Options: `n_action_steps=` (re-plan more often than the chunk) and `temporal_ensemble_coeff=0.01` (the ACT
  paper's smoothing, which forces re-planning every step).
- Inference check with random inputs: `python -m policies.act.policy --checkpoint outputs/train/act_kitting_v0`.

Inference latency on the GB10 is not measured yet. On a 4-core CPU, full-size ACT took ~77 ms per chunk
inference, too slow for temporal ensembling at 30 Hz. Re-measure on the Spark with the command above.

## What has been verified

- LeRobot 0.7.1 CLI flags checked with `lerobot-train --help`.
- `train.py --dry-run` prints the command above. Without a GPU, `train.py` and `--check` exit with the
  "refusing to train on CPU" message.
- The smoke-test pipeline passes in a cloud container with no GPU (`--device cpu`, which exists only to check
  that the code runs end to end; it trains nothing useful). The wrapper's actions match LeRobot's own
  preprocessor -> policy -> postprocessor path exactly.
- **Not yet run on the Spark.** The ARM64 install and the GPU paths will be verified once the Spark is attached.
