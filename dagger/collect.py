"""Rollout collection for one DAgger round.

- `collect_dagger`: the learned policy drives (with probability 1 - beta per step; beta = 0 is pure on-policy),
  every visited state is recorded with the RelabelingExpert's action as the label.
- `collect_expert`: plain expert demos (the matched control), made exactly like expert.generate makes the base
  dataset: same per-demo noise/recovery recipe (`expert.generate.episode_plan`), clean action as the label,
  15 tail frames after success, 30 s cap, failures dropped.

Both stop TAIL_FRAMES after success, like the base demos.

Both write straight into an EpisodeWriter and return one summary dict per episode.
"""
from __future__ import annotations

import time

import numpy as np

from env import make_env
from expert import ScriptedExpert
from expert.generate import TAIL_FRAMES, episode_plan
from dagger.data import EpisodeWriter
from dagger.relabel import RelabelingExpert

# Seed ranges (eval/splits.py): 0-999,999 is training only, eval uses 1,000,000+. expert.generate demos start
# at 100,000. dagger/ stays in 50,000-99,999, below the demos: rollouts 50k, control 60k, checks 70k, smoke 80k.
DAGGER_SEED_BASE = 50_000
CONTROL_SEED_BASE = 60_000
CHECK_SEED_BASE = 70_000
SMOKE_SEED_BASE = 80_000


def _make_env(condition: str, image_size, max_s: float):
    return make_env(condition, image_size=tuple(image_size), max_sim_seconds=max_s)


def collect_dagger(policy, writer: EpisodeWriter, episodes: int, condition: str = "nominal",
                   beta: float = 0.0, seed_base: int = DAGGER_SEED_BASE, image_size=(240, 320),
                   max_episode_seconds: float = 60.0, max_frames: int | None = None, log=print) -> list[dict]:
    env = _make_env(condition, image_size, max_episode_seconds)
    out = []
    for k in range(episodes):
        seed = seed_base + k
        rng = np.random.default_rng(seed)
        obs, info = env.reset(seed=seed)
        policy.reset(seed=seed)
        rl = RelabelingExpert(env)
        rl.reset(seed)
        t0, n, n_expert, gaps, collisions, tail = time.time(), 0, 0, [], 0, None
        while True:
            label = rl.label(info)
            a_pol = np.asarray(policy.act(obs), dtype=np.float32)  # policy never sees info
            writer.add(obs, label)
            n += 1
            gaps.append(float(np.max(np.abs(a_pol[:5] - label[:5]))))
            use_expert = beta > 0 and rng.random() < beta
            n_expert += int(use_expert)
            obs, _, term, trunc, info = env.step(label if use_expert else a_pol)
            collisions += int(info["collision"])
            if term and tail is None:
                tail = TAIL_FRAMES
            if tail is not None:
                tail -= 1
            if (tail is not None and tail <= 0) or trunc or (max_frames is not None and n >= max_frames):
                break
        writer.end_episode()
        rec = {"seed": seed, "frames": n, "success": bool(info["success"]), "parts_placed": info["parts_placed"],
               "sim_time": info["sim_time"], "expert_steps": n_expert, "collision_steps": collisions,
               "policy_vs_label_arm_gap_mean": float(np.mean(gaps)),
               "policy_vs_label_arm_gap_p90": float(np.percentile(gaps, 90)),
               "relabel_stats": dict(rl.stats), "wall_s": round(time.time() - t0, 1)}
        out.append(rec)
        log(f"  dagger ep {k + 1}/{episodes} seed={seed} frames={n} placed={rec['parts_placed']} "
            f"success={rec['success']} gap={rec['policy_vs_label_arm_gap_mean']:.3f} "
            f"resyncs={rl.stats['arm_resync']} ({rec['wall_s']} s)")
    env.close()
    return out


def collect_expert(writer: EpisodeWriter, target_frames: int | None, target_episodes: int | None,
                   condition: str = "nominal", seed_base: int = CONTROL_SEED_BASE, recovery_frac: float = 0.3,
                   image_size=(240, 320), max_steps: int = 900, keep_failures: bool = False,
                   log=print) -> list[dict]:
    """Plain expert demos until `target_frames` frames (last episode truncated to match exactly) or
    `target_episodes` episodes are written. Failed episodes are skipped unless keep_failures."""
    assert (target_frames is None) != (target_episodes is None)
    env = _make_env(condition, image_size, max_steps / 30.0)
    out, k = [], 0
    while True:
        if target_frames is not None and writer.frames >= target_frames:
            break
        if target_episodes is not None and writer.episodes >= target_episodes:
            break
        seed = seed_base + k
        k += 1
        plan = episode_plan(seed, recovery_frac)
        obs, info = env.reset(seed=seed)
        ex = ScriptedExpert(env, noise=plan["noise"], action_noise=plan["action_noise"],
                            recovery_prob=plan["recovery_prob"])
        ex.reset(seed)
        buf, tail = [], None
        for _ in range(max_steps):
            a = ex.act(obs, info)
            buf.append((obs, ex.last_clean_action.copy()))
            obs, _, term, trunc, info = env.step(a)
            if term and tail is None:
                tail = TAIL_FRAMES
            if tail is not None:
                tail -= 1
                if tail <= 0:
                    break
            if trunc:
                break
        ok = bool(info["success"])
        rec = {"seed": seed, "frames": len(buf), "success": ok, "parts_placed": info["parts_placed"],
               "sim_time": info["sim_time"], "kept": ok or keep_failures, "kind": plan["kind"],
               "recoveries": ex.recoveries}
        if rec["kept"]:
            if target_frames is not None:
                buf = buf[: target_frames - writer.frames]
                rec["frames_written"] = len(buf)
            for o, lab in buf:
                writer.add(o, lab)
            writer.end_episode()
        out.append(rec)
        log(f"  expert ep seed={seed} frames={rec['frames']} success={ok} kept={rec['kept']} "
            f"(total {writer.frames} frames / {writer.episodes} eps)")
    env.close()
    return out
