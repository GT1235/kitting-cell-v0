import os as _os
import sys as _sys

if _sys.platform.startswith("linux"):
    # headless rendering on Linux/Colab (must be set before mujoco is first imported); Windows uses wgl
    _os.environ.setdefault("MUJOCO_GL", "egl")

from env.kitting_env import CONDITIONS, CONTROL_HZ, TASK, KittingEnv, make_env  # noqa: E402

__all__ = ["CONDITIONS", "CONTROL_HZ", "TASK", "KittingEnv", "make_env"]
