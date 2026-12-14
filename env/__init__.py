import os as _os
import sys as _sys

if _sys.platform.startswith("linux"):
    # headless rendering on Linux/Colab (must be set before mujoco is first imported); Windows uses wgl
    _os.environ.setdefault("MUJOCO_GL", "egl")

from env.kitting_env import (  # noqa: E402
    ALL_CONDITIONS, CONDITIONS, CONTROL_HZ, HARD_CONDITIONS, TASK, KittingEnv, make_env)

__all__ = ["ALL_CONDITIONS", "CONDITIONS", "CONTROL_HZ", "HARD_CONDITIONS", "TASK", "KittingEnv", "make_env"]
