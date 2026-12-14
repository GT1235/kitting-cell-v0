"""Roll out one episode / the long run through the policy's own control path."""
from __future__ import annotations

from collections import deque

import numpy as np

from . import adapter
from .contract import CONTROL_HZ, check_info
from .metrics import EpisodeTracker


class LatencyBuffer:
    """Delays actions by k control steps (hardware-like latency). k=0 is a no-op."""

    def __init__(self, k: int, first_action):
        self.q = deque([first_action] * k)

    def __call__(self, action):
        if not self.q:
            return action
        self.q.append(action)
        return self.q.popleft()


def _frame(env, obs):
    over = obs.get("overhead") if isinstance(obs, dict) else None
    over = env.render() if over is None else over
    wrist = obs.get("wrist") if isinstance(obs, dict) else None
    if wrist is None and hasattr(env.unwrapped, "render_wrist"):
        wrist = env.unwrapped.render_wrist()
    if wrist is None:
        return over
    h = over.shape[0]
    idx = np.linspace(0, wrist.shape[0] - 1, h).astype(int)
    w = wrist[idx][:, np.linspace(0, wrist.shape[1] - 1, h).astype(int)]
    return np.concatenate([over, w], axis=1)


def run_episode(env, policy, seed: int, latency_steps: int = 0, record: bool = False):
    obs, info = env.reset(seed=seed)
    check_info(info)
    policy.reset(seed)
    tracker = EpisodeTracker()
    tracker.reset_batch(info)
    frames = [_frame(env, obs)] if record else None
    lat = None
    while True:
        a = adapter.to_np(policy.act(obs))
        lat = lat or LatencyBuffer(latency_steps, a)
        obs, _, terminated, truncated, info = env.step(lat(a))
        tracker.update(info)
        if record:
            frames.append(_frame(env, obs))
        if terminated or truncated:
            break
    # let pending drop / missed-grasp checks resolve on the final state
    tracker.settle_steps = 0
    tracker.update({**info, "grasp_attempted": False})
    out = tracker.summary()
    out["seed"] = seed
    return out, frames


def run_long(env, policy, seed: int, sim_minutes: float, stall_seconds: float = 30.0,
             latency_steps: int = 0):
    """Continuous operation: when a tray is done (or the cell stalls) parts respawn.

    A stall (no new correct placement for stall_seconds) counts as an operator
    intervention: the cell is cleared and respawned. A recovery is a failure event
    (drop, missed grasp) whose part the policy later seats correctly on its own.
    """
    obs, info = env.reset(seed=seed)
    check_info(info)
    policy.reset(seed)
    u = env.unwrapped
    tracker = EpisodeTracker()
    tracker.reset_batch(info)
    total_steps = int(sim_minutes * 60 * CONTROL_HZ)
    placed = stalls = trays = recoveries = 0
    lat = None
    for _ in range(total_steps):
        a = adapter.to_np(policy.act(obs))
        lat = lat or LatencyBuffer(latency_steps, a)
        # truncation is ignored: the long run has its own clock
        obs, _, terminated, _, info = env.step(lat(a))
        tracker.update(info)
        stalled = tracker.sim_time - tracker.last_progress_time > stall_seconds
        if terminated or stalled:
            s = tracker.summary()
            placed += s["n_placed"]
            recoveries += s["recoveries"]
            trays += bool(terminated)
            stalls += bool(stalled and not terminated)
            info = u.respawn_parts()
            check_info(info)
            if hasattr(policy, "on_respawn"):
                policy.on_respawn()
            tracker.reset_batch(info)
    s = tracker.summary()
    placed += s["n_placed"]
    recoveries += s["recoveries"]
    ev = dict(tracker.events)
    failures = sum(ev.values()) + stalls
    sim_s = total_steps / CONTROL_HZ
    return dict(
        seed=seed, sim_minutes=sim_minutes, parts_placed=placed, trays_completed=trays,
        stalls=stalls, recoveries=recoveries, failure_events=failures,
        mean_parts_between_failures=placed / failures if failures else float("inf"),
        parts_per_hour=placed * 3600 / sim_s,
        **{f"events_{k}": v for k, v in ev.items()},
    )
