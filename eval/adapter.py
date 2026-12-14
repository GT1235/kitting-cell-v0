"""The only place eval/ imports other workstreams. Edit here when their APIs change.

Env:     env.make_env(condition=..., seed=..., render_mode="rgb_array")  (see contract.py)
Policies:
  expert  expert.ScriptedExpert(env), act(obs, info) — the only policy that sees info
  act       policies.act.ACTPolicy(checkpoint=...)          (CPU wrapper from workstream 6)
  smolvla   policies.smolvla.SmolVLAPolicy(checkpoint=...)
  diffusion policies.diffusion.DiffusionPolicy(checkpoint=...)
  coded   policies.coded.CodedPolicy(env_spec=...)      (no privileged state)
  random  uniform random actions, sanity check only
With --stub (or when env/ is not importable) the stub env and stub expert are used.
"""
from __future__ import annotations

import importlib
import warnings

import numpy as np


class RandomPolicy:
    def __init__(self, env):
        self.space = env.action_space

    def reset(self, seed=None):
        self.space.seed(seed)

    def act(self, obs, info=None):
        return self.space.sample()


def real_env_available() -> bool:
    try:
        importlib.import_module("env")
        return hasattr(importlib.import_module("env"), "make_env")
    except ImportError:
        return False


# Learned policies: name -> (module, class); each is built as cls(checkpoint=...) and never sees info.
LEARNED = {
    "act": ("policies.act", "ACTPolicy"),
    "smolvla": ("policies.smolvla", "SmolVLAPolicy"),
    "diffusion": ("policies.diffusion", "DiffusionPolicy"),
}
NEEDS_IMAGES = set(LEARNED) | {"coded"}  # expert/random read no pixels, so their env skips rendering (~20x faster)


def make_env(condition: str, seed: int, stub: bool, max_sim_seconds: float, images_in_obs: bool = False,
             render_cameras: bool = True):
    if stub:
        from .stub_env import StubKittingEnv
        return StubKittingEnv(condition, max_sim_seconds=max_sim_seconds, images_in_obs=images_in_obs)
    envpkg = importlib.import_module("env")
    known = getattr(envpkg, "ALL_CONDITIONS", None) or getattr(envpkg, "CONDITIONS", [condition])
    if condition not in known:
        raise SystemExit(f"env/ does not implement condition '{condition}' yet "
                         f"(frozen in eval/splits.py; requested from env/ in docs/STATUS.md)")
    try:
        # Pixel policies also get obs["overhead_depth"] (where depth_noise acts); the expert needs neither.
        return envpkg.make_env(condition=condition, seed=seed, render_mode="rgb_array",
                               max_sim_seconds=max_sim_seconds, render_cameras=render_cameras,
                               overhead_depth=render_cameras)
    except TypeError:  # env without a configurable time limit (60 sim-s per docs/STATUS.md)
        return envpkg.make_env(condition=condition, seed=seed, render_mode="rgb_array")


class Privileged:
    """Expert: sees the privileged info dict."""

    def __init__(self, policy):
        self.policy = policy

    def reset(self, seed=None):
        self.policy.reset(seed)

    def act(self, obs, info):
        return self.policy.act(obs, info)

    def on_respawn(self):
        getattr(self.policy, "on_respawn", lambda: None)()


class ObsOnly(Privileged):
    """Learned / coded policies: info is withheld so they cannot cheat."""

    def act(self, obs, info):
        return self.policy.act(obs)


def make_policy(name: str, env, stub: bool, checkpoint: str | None = None):
    pol = _load_policy(name, env, stub, checkpoint)
    return Privileged(pol) if name == "expert" else ObsOnly(pol)


def _load_policy(name: str, env, stub: bool, checkpoint: str | None = None):
    if name == "random":
        return RandomPolicy(env)
    if name == "expert":
        if stub:
            from .stub_env import StubExpert
            return StubExpert(env)
        return importlib.import_module("expert").ScriptedExpert(env)
    if stub:
        raise SystemExit(f"policy '{name}' needs the real env; only expert/random run on the stub")
    if name in LEARNED:
        if not checkpoint:
            raise SystemExit(f"--checkpoint is required for --policy {name}")
        module, cls = LEARNED[name]
        return getattr(importlib.import_module(module), cls)(checkpoint=checkpoint)
    if name == "coded":
        return importlib.import_module("policies.coded").CodedPolicy(env)
    raise SystemExit(f"unknown policy '{name}'")


def resolve_stub(flag: bool) -> bool:
    if flag:
        return True
    if real_env_available():
        return False
    warnings.warn("env/ with make_env() not found; using eval's STUB env. Numbers are not real results.")
    return True


def to_np(action) -> np.ndarray:
    return np.asarray(action, dtype=np.float32)
