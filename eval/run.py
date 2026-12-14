"""Evaluate one policy across all conditions.

    python -m eval.run --policy expert                 # full protocol
    python -m eval.run --policy expert --stub          # force the stub env (harness testing)
    python -m eval.run --policy act --checkpoint PATH  # ACT checkpoint on CPU

Writes eval/results/{episodes,summary,long_run}_<policy>.csv, eval/results/table.md,
eval/plots/*.png and eval/videos/<policy>_*.mp4.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import adapter, plots
from . import splits
from .contract import CONTROL_HZ, FAILURE_LABELS
from .metrics import wilson_ci
from .runner import run_episode, run_long

HERE = Path(__file__).resolve().parent


REPO = HERE.parent


def _run_chunk(job):
    policy, cond, seeds, stub, max_s, latency, ckpt = job
    env = adapter.make_env(cond, seeds[0], stub, max_s, render_cameras=policy in adapter.NEEDS_IMAGES)
    pol = adapter.make_policy(policy, env, stub, ckpt)
    rows = []
    for s in seeds:
        r, _ = run_episode(env, pol, s, latency)
        r["condition"] = cond
        rows.append(r)
    env.close()
    return rows


def summarize(policy: str, cond: str, eps: list[dict]) -> dict:
    n = len(eps)
    k = sum(e["success"] for e in eps)
    lo, hi = wilson_ci(k, n)
    placed = sum(e["n_placed"] for e in eps)
    targets = sum(e["n_target"] for e in eps)
    plo, phi = wilson_ci(placed, targets)
    sim_t = sum(e["sim_time"] for e in eps)
    row = dict(policy=policy, condition=cond, episodes=n, successes=k, success_rate=k / n,
               ci_low=lo, ci_high=hi, parts_placed=placed, parts_total=targets,
               part_rate=placed / targets if targets else 0.0, part_ci_low=plo, part_ci_high=phi,
               sim_seconds=sim_t, sec_per_part=sim_t / placed if placed else float("inf"),
               parts_per_hour=placed * 3600 / sim_t if sim_t else 0.0,
               mean_episode_s=sim_t / n, recoveries=sum(e["recoveries"] for e in eps))
    types = sorted({t for e in eps for t in e["per_type"]})
    for t in types:
        a = sum(e["per_type"].get(t, [0, 0])[0] for e in eps)
        b = sum(e["per_type"].get(t, [0, 0])[1] for e in eps)
        row[f"rate_{t}"] = a / b if b else 0.0
    for l in FAILURE_LABELS:
        row[f"fail_{l}"] = sum(e["label"] == l for e in eps)
    for l in FAILURE_LABELS:
        row[f"events_{l}"] = sum(e["events"][l] for e in eps)
    return row


def write_csv(path: Path, rows: list[dict]):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def record_videos(policy, picks, stub, max_s, latency, ckpt, out_dir: Path):
    import imageio.v2 as imageio
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for cond, ep in picks:
        env = adapter.make_env(cond, ep["seed"], stub, max_s)
        pol = adapter.make_policy(policy, env, stub, ckpt)
        r, frames = run_episode(env, pol, ep["seed"], latency, record=True)
        if r["label"] != ep["label"]:
            print(f"  WARNING: replay of seed {ep['seed']} gave {r['label']}, eval gave {ep['label']} "
                  "(non-deterministic env/policy)")
        p = out_dir / f"{policy}_{cond}_seed{ep['seed']}_{r['label']}.mp4"
        h, w = frames[0].shape[:2]
        frames = [f[: h - h % 2, : w - w % 2] for f in frames]  # even dims for h264
        imageio.mimwrite(p, frames, fps=CONTROL_HZ, macro_block_size=1)
        paths.append(p)
        env.close()
    return paths


def pick_videos(episodes: dict, n_each: int):
    """n_each successes and n_each failures, failures with distinct causes first."""
    succ, fail, seen = [], [], set()
    for cond, eps in episodes.items():
        for e in eps:
            if e["success"] and len(succ) < n_each:
                succ.append((cond, e))
            elif not e["success"] and e["label"] not in seen and len(fail) < n_each:
                fail.append((cond, e))
                seen.add(e["label"])
    for cond, eps in episodes.items():  # top up failures if causes ran out
        for e in eps:
            if not e["success"] and len(fail) < n_each and all(e is not f[1] for f in fail):
                fail.append((cond, e))
    return succ + fail


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, choices=["expert", "act", "act_dagger", "smolvla", "smolvla_dagger",
                                                        "diffusion", "diffusion_dagger", "coded", "random"])
    ap.add_argument("--checkpoint", help="checkpoint for learned policies (act, smolvla, diffusion, *_dagger)")
    ap.add_argument("--split", choices=list(splits.SPLITS), default="dev",
                    help="dev (default) or the frozen heldout stress split; see eval/splits.py")
    ap.add_argument("--conditions", nargs="+", choices=splits.all_conditions(),
                    help="subset of the split's conditions (default: all of them)")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--dataset-log", nargs="*", type=Path, default=None,
                    help="generation_log.json files whose seeds eval must not reuse "
                         "(default: every datasets/*/generation_log.json)")
    ap.add_argument("--max-episode-seconds", type=float, default=60.0, help="sim seconds before timeout")
    ap.add_argument("--latency-steps", type=int, default=0,
                    help="delay actions this many control steps (match hardware latency)")
    ap.add_argument("--long-run-minutes", type=float, default=30.0, help="0 to skip")
    ap.add_argument("--stall-seconds", type=float, default=30.0)
    ap.add_argument("--videos", type=int, default=1, help="successes AND failures to film")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--stub", action="store_true", help="use eval's stub env (harness testing only)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output root (default eval/, or eval/stub_out/ with the stub env)")
    a = ap.parse_args(argv)

    split = splits.SPLITS[a.split]
    a.conditions = a.conditions or list(split["conditions"])
    wrong = [c for c in a.conditions if c not in split["conditions"]]
    if wrong:
        ap.error(f"{wrong} are not in the {a.split} split")
    if splits.split_hash() != splits.SPLIT_HASH:
        raise SystemExit("eval/splits.py changed without bumping SPLIT_VERSION/SPLIT_HASH; see its docstring")
    logs = a.dataset_log if a.dataset_log is not None else sorted(REPO.glob("datasets/*/generation_log.json"))
    stub = adapter.resolve_stub(a.stub)
    a.out = a.out or (HERE / "stub_out" if stub else HERE)
    label = a.policy  # <x>_dagger uses the <x> wrapper with the DAgger checkpoint
    loader = a.policy.removesuffix("_dagger")
    results, plot_dir, vid_dir = a.out / "results", a.out / "plots", a.out / "videos"
    results.mkdir(parents=True, exist_ok=True)
    sfx = "" if a.split == "dev" else f"_{a.split}"
    print(f"policy={label} env={'STUB' if stub else 'env/'} split={a.split} v{splits.SPLIT_VERSION} "
          f"conditions={a.conditions} episodes={a.episodes} latency={a.latency_steps} steps")

    t0 = time.time()
    episodes: dict[str, list] = {}
    jobs = []
    all_seeds = [splits.episode_seed(c, e) for c in a.conditions for e in range(a.episodes)]
    splits.check_disjoint_from_training(all_seeds + [splits.LONG_RUN_SEED], logs)
    print(f"  eval seeds disjoint from training (< {splits.TRAIN_SEED_MAX + 1}) and from {len(logs)} dataset log(s)")
    for cond in a.conditions:
        seeds = [splits.episode_seed(cond, e) for e in range(a.episodes)]
        chunks = np.array_split(seeds, max(1, a.workers)) if a.workers > 1 else [seeds]
        jobs += [(loader, cond, [int(s) for s in c], stub, a.max_episode_seconds, a.latency_steps, a.checkpoint)
                 for c in chunks if len(c)]
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            chunks = list(ex.map(_run_chunk, jobs))
    else:
        chunks = [_run_chunk(j) for j in jobs]
    for rows in chunks:
        for r in rows:
            episodes.setdefault(r["condition"], []).append(r)

    ep_rows, sum_rows = [], []
    for cond in a.conditions:
        eps = sorted(episodes[cond], key=lambda e: e["seed"])
        episodes[cond] = eps
        for e in eps:
            ep_rows.append(dict(policy=label, condition=cond, seed=e["seed"], success=int(e["success"]),
                                label=e["label"], sim_time=round(e["sim_time"], 3), n_placed=e["n_placed"],
                                n_target=e["n_target"], recoveries=e["recoveries"],
                                **{f"events_{k}": v for k, v in e["events"].items()},
                                part_outcomes=json.dumps({str(k): v for k, v in e["outcomes"].items()})))
        s = summarize(label, cond, eps)
        s.update(split=a.split, split_version=splits.SPLIT_VERSION, split_hash=splits.SPLIT_HASH)
        sum_rows.append(s)
        print(f"  {cond:16s} success {s['success_rate']:.0%} [{s['ci_low']:.0%},{s['ci_high']:.0%}]  "
              f"parts {s['part_rate']:.0%}  {s['parts_per_hour']:.0f} parts/h  "
              + " ".join(f"{l}={s[f'fail_{l}']}" for l in FAILURE_LABELS if s[f"fail_{l}"]))
    write_csv(results / f"episodes_{label}{sfx}.csv", ep_rows)
    write_csv(results / f"summary_{label}{sfx}.csv", sum_rows)

    if a.long_run_minutes > 0 and a.split == "dev":
        env = adapter.make_env("nominal", splits.LONG_RUN_SEED, stub, a.long_run_minutes * 60 + 60,
                               render_cameras=loader in adapter.NEEDS_IMAGES)
        pol = adapter.make_policy(loader, env, stub, a.checkpoint)
        lr = run_long(env, pol, splits.LONG_RUN_SEED, a.long_run_minutes, a.stall_seconds, a.latency_steps)
        lr = {"policy": label, **lr}
        write_csv(results / f"long_run_{label}.csv", [lr])
        print(f"  long run {a.long_run_minutes:.0f} sim-min: {lr['parts_placed']} parts, "
              f"{lr['parts_per_hour']:.0f}/h, stalls={lr['stalls']}, recoveries={lr['recoveries']}, "
              f"MPBF={lr['mean_parts_between_failures']:.1f}")
        env.close()

    vids = record_videos(loader, pick_videos(episodes, a.videos), stub, a.max_episode_seconds,
                         a.latency_steps, a.checkpoint, vid_dir) if a.videos else []
    figs = plots.plot_all(results, plot_dir)
    (results / "table.md").write_text(
        ("> STUB ENV: harness test only, not real results.\n\n" if stub else "") + plots.markdown_table(results))
    print(f"wrote {len(ep_rows)} episodes, {len(figs)} plots, {len(vids)} videos in {time.time() - t0:.0f}s")
    for p in [results / f"summary_{label}{sfx}.csv", *figs, *vids]:
        print("  ", p.relative_to(a.out.parent) if a.out.parent in p.parents else p)


if __name__ == "__main__":
    main()
