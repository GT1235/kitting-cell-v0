#!/usr/bin/env bash
# Set up the SmolVLA training environment on the DGX Spark (GB10, ARM64 Ubuntu, CUDA).
#
#   bash policies/smolvla/setup_spark.sh            # venv + LeRobot 0.7.1 + checks
#   bash policies/smolvla/setup_spark.sh --prefetch # also download lerobot/smolvla_base (~1-2 GB) now
#
# Run from the repo root. Safe to re-run. Creates .venv/ (already gitignored).
# Needs: uv (https://docs.astral.sh/uv/), git, ffmpeg (LeRobot decodes the dataset's videos with it).
set -euo pipefail

VENV="${VENV:-.venv}"
# GB10 (Blackwell) needs a CUDA 12.8+ PyTorch build. Arm's SmolVLA-on-Spark guide used torch 2.11.0+cu128.
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
PREFETCH=0
[[ "${1:-}" == "--prefetch" ]] && PREFETCH=1

echo "== machine"
uname -m
if [[ "$(uname -m)" != "aarch64" ]]; then echo "note: not ARM64; this script targets the DGX Spark but should still work"; fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || { echo "nvidia-smi failed: no GPU visible"; exit 1; }
command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
command -v ffmpeg >/dev/null || { echo "ffmpeg not found: sudo apt install ffmpeg"; exit 1; }

echo "== venv ($VENV, Python 3.12)"
[[ -d "$VENV" ]] || uv venv --python 3.12 "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
uv pip install "lerobot[training,smolvla]==0.7.1"

cuda_ok() { python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; }
if ! cuda_ok; then
  echo "== torch from PyPI has no CUDA on this machine; reinstalling from $TORCH_INDEX"
  torch_ver=$(python -c "import torch; print(torch.__version__.split('+')[0])")
  uv pip install --reinstall "torch==${torch_ver}" torchvision --index-url "$TORCH_INDEX" \
    || uv pip install --reinstall torch torchvision --index-url "$TORCH_INDEX"
fi

echo "== checks"
python - <<'EOF'
import platform, torch
from importlib.metadata import version
assert torch.cuda.is_available(), "CUDA still not available: check the driver and TORCH_INDEX"
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
(x @ x).sum().item()
print({"python": platform.python_version(), "lerobot": version("lerobot"), "torch": torch.__version__,
       "gpu": torch.cuda.get_device_name(0), "capability": torch.cuda.get_device_capability(0),
       "bf16_matmul": "ok"})
EOF
lerobot-train --help >/dev/null && echo "lerobot-train OK"

echo "== code check (tiny stand-in model on the GPU, no download, < 1 min)"
python -m policies.smolvla.smoke_test

if [[ $PREFETCH == 1 ]]; then
  echo "== downloading lerobot/smolvla_base + SmolVLM2 config/tokenizer"
  hf download lerobot/smolvla_base
  hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --include "*.json" "*.txt" "*.jinja"
fi
echo "Spark ready. Activate with: source $VENV/bin/activate"
