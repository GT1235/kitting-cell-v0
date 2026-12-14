"""Check that this machine (the DGX Spark) can train Diffusion Policy on its GPU. Read-only, takes ~10 s.

    python -m policies.diffusion.check_spark

Checks: LeRobot 0.7.1 + diffusers import, CUDA is visible, PyTorch was built for the GPU's compute capability
(GB10 is sm_121; some PyTorch wheels only go to sm_120 and then warn and run slowly), and a conv + matmul runs on
the GPU in bf16. Exits non-zero on any failure, so train_spark.py refuses to start on a CPU-only setup.
"""

from __future__ import annotations

import importlib.metadata as md
import platform
import sys
import time
import warnings


def main() -> int:
    ok = True
    print(f"python {sys.version.split()[0]} | {platform.machine()} | {platform.platform()}")
    for pkg in ("lerobot", "torch", "torchvision", "diffusers", "torchcodec"):
        try:
            print(f"  {pkg:12s} {md.version(pkg)}")
        except md.PackageNotFoundError:
            print(f"  {pkg:12s} MISSING")
            ok = ok and pkg == "torchcodec"  # pyav fallback exists for video decode
    if md.version("lerobot") != "0.7.1":
        print("FAIL: expected lerobot 0.7.1")
        ok = False

    import torch

    if not torch.cuda.is_available():
        print("FAIL: torch.cuda.is_available() is False. This PyTorch build has no CUDA or cannot see the GPU.")
        return 1
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    archs = torch.cuda.get_arch_list()
    print(f"  GPU {name}, compute capability sm_{cap[0]}{cap[1]}, torch CUDA {torch.version.cuda}, built for {archs}")
    if f"sm_{cap[0]}{cap[1]}" not in archs:
        print(
            f"WARN: torch was not built for sm_{cap[0]}{cap[1]}. It may still run via PTX JIT but slower. "
            "On the Spark prefer NVIDIA's NGC PyTorch container (see README)."
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        conv = torch.nn.Conv2d(3, 64, 7, stride=2).cuda()
        x = torch.randn(64, 3, 216, 288, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(3):
                y = conv(x)
                z = torch.randn(4096, 4096, device="cuda") @ torch.randn(4096, 4096, device="cuda")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                z = torch.randn(4096, 4096, device="cuda") @ torch.randn(4096, 4096, device="cuda")
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 10
        print(f"  bf16 4096^3 matmul: {2 * 4096**3 / dt / 1e12:.1f} TFLOP/s; conv out {tuple(y.shape)}")
    for w in caught:
        if "capability" in str(w.message):
            print(f"WARN: {w.message}")

    try:
        from lerobot.policies.diffusion.modeling_diffusion import _make_noise_scheduler

        _make_noise_scheduler("DDIM", num_train_timesteps=100)
    except Exception as e:  # noqa: BLE001
        print(f"FAIL: diffusion scheduler: {e}. Install with: pip install 'lerobot[training,diffusion]==0.7.1'")
        ok = False

    print("SPARK CHECK PASSED" if ok else "SPARK CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
