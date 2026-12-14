# DGX Spark setup (training machine)

All training runs on the DGX Spark. Never on CPU, never on Colab.

Machine as verified on 2026-12-13: NVIDIA GB10 (sm_121), driver 580.95.05, CUDA 13.0, Ubuntu 24.04.3 ARM64
(aarch64), Python 3.12.3, 128 GB unified memory (~120 GiB visible to torch), 3.1 TB free disk.

## 1. Environment (user space only, once)

The venv lives in the main checkout, `~/kitting-cell-v0/.venv`, so every worktree can share it.

```bash
cd ~/kitting-cell-v0
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
# CUDA 13 ARM64 torch from PyTorch's own index first...
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
# ...then pin it so LeRobot cannot swap it for another build
.venv/bin/pip freeze | grep -iE '^torch' > /tmp/torch-constraints.txt
.venv/bin/pip install -c /tmp/torch-constraints.txt \
  "lerobot[training,diffusion,smolvla]==0.7.1" "mujoco>=3.3" "gymnasium>=1.1" \
  matplotlib imageio imageio-ffmpeg scipy "accelerate>=1.14,<2" pytest
source .venv/bin/activate
export MUJOCO_GL=egl          # headless MuJoCo rendering on the GPU (osmesa is not installed)
```

Resulting versions: torch 2.14.1+cu130, torchvision 0.29.1+cu130, torchcodec 0.17.0+cu130, lerobot 0.7.1,
mujoco 4.1.0, gymnasium 1.4.0. The `smolvla` extra only installs Python packages; SmolVLA weights
(~1 GB from the Hugging Face Hub) download on first use.

## 2. Checks (all passed on 2026-12-13)

| Check | Command | Result |
|---|---|---|
| CUDA torch | `python -c "import torch; print(torch.cuda.is_available())"` | `True`, NVIDIA GB10 |
| GPU matmul 8192² | (inline benchmark) | fp32 19.5 TFLOPS, bf16 94.9 TFLOPS |
| MuJoCo rendering | `MUJOCO_GL=egl` Renderer | OK (glfw also OK, osmesa missing) |
| ACT GPU check | `python -m policies.act.train --check` (PR 5 branch) | CHECK PASSED (dataset decode skipped: no dataset yet) |
| Env smoke | `python -m env.smoke_test` | PASS, 909 steps/s with 2 cameras, all 5 conditions reproducible |
| ACT smoke | `python -m policies.act.smoke_test` | SMOKE TEST PASSED on cuda, wrapper matches LeRobot exactly |

## 3. Measured training speed

Synthetic dataset in the real schema (20 episodes x 300 frames, two 240x320 cameras, 6-D state/action),
`lerobot-train`, 300 steps, `num_workers=8`. Data loading is not the bottleneck (data_s <= 0.04 s/step).

| Model | Batch | s/step | GPU mem | 100k steps | Typical budget |
|---|---|---|---|---|---|
| ACT (default, ResNet18) | 8 | 0.093 | 1.5 GB | ~2.6 h | 100k steps ~2.6 h |
| ACT, AMP | 32 | 0.26 | 4.0 GB | ~7.2 h | 25k steps (same samples as 100k@8) ~1.8 h |
| Diffusion Policy (default) | 64 | 0.83 | 12.9 GB | ~23 h | 30-50k steps ~7-12 h |
| SmolVLA (450M) | 64 | not measured | - | - | needs the ~1 GB weight download first |

Diffusion Policy at full 240x320 with two cameras is the slow one. Cropping/resizing images (its default
recipe is 96x96) would cut that a lot; decide when its thread starts.

## 4. Known issues

- **torchcodec cannot find FFmpeg.** Ubuntu on this Spark has no FFmpeg shared libraries (`libavcodec`,
  `libavutil`), so LeRobot prints "TorchCodec could not load the FFmpeg libraries" and falls back to PyAV.
  Training works (the numbers above were measured with PyAV). Fix needs a system package:
  `sudo apt install ffmpeg` (not done: system-level change, waiting for Gauri's OK).
