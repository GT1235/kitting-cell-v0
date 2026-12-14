"""One DAgger round + its matched control.

    python -m dagger.run_round --checkpoint policies/act/checkpoints/act_kitting_v0 \
        --base-dataset datasets/kitting_expert_v0 --episodes 50 --device cuda

1. Roll out the ACT checkpoint (`--episodes` seeded episodes, seeds 50,000+), relabel every visited state
   with the scripted expert -> datasets/<name>_dagger_new
2. Plain expert demos (seeds 60,000+) until the control has the same number of new frames
   (`--match frames`, default) or episodes (`--match episodes`) -> datasets/<name>_control_new
3. Aggregate: base + dagger_new -> datasets/<name>_dagger, base + control_new -> datasets/<name>_control
4. Write generation_log.json (episodes[].seed) into all four datasets, so eval/ can verify its seeds never
   appear in training data, and datasets/<name>_manifest.json and print the two lerobot-train commands (same hyperparameters, same
   seed, only the dataset differs). Training is NOT launched here: it runs on the DGX Spark GPU.
"""
from __future__ import annotations

import argparse
import json
import shlex
import time
from pathlib import Path

from dagger.collect import CONTROL_SEED_BASE, DAGGER_SEED_BASE, collect_dagger, collect_expert
from dagger.data import EpisodeWriter, aggregate, dataset_counts, read_generation_log, write_generation_log


def train_commands(name: str, out_root: Path, runs_root: str, steps: int, device: str, tiny: bool = False,
                   batch_size: int | None = None, extra: dict | None = None) -> dict[str, list[str]]:
    from policies.act.train_cmd import DEFAULT_BATCH, build_train_cmd

    cmds = {}
    for arm in ("dagger", "control"):
        cmds[arm] = build_train_cmd(
            dataset_repo_id=f"local/{name}_{arm}", dataset_root=str(out_root / f"{name}_{arm}"),
            output_dir=f"{runs_root}/act_{name}_{arm}", job_name=f"act_{name}_{arm}", steps=steps,
            batch_size=batch_size or DEFAULT_BATCH, device=device, tiny=tiny, extra=extra,
            num_workers=0 if device == "cpu" else 4, save_freq=steps if tiny else 20_000)
    return cmds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="ACT run dir / checkpoints/<step> / pretrained_model")
    ap.add_argument("--base-dataset", type=Path, default=Path("datasets/kitting_expert_v0"))
    ap.add_argument("--base-repo-id", default="local/kitting_expert_v0")
    ap.add_argument("--out-root", type=Path, default=Path("datasets"))
    ap.add_argument("--name", default="kitting_r1")
    ap.add_argument("--episodes", type=int, default=50, help="DAgger rollouts")
    ap.add_argument("--condition", default="nominal", help="rollout condition (nominal = training distribution)")
    ap.add_argument("--beta", type=float, default=0.0, help="per-step prob. of executing the expert action")
    ap.add_argument("--device", default="cuda", help="ACT inference device (cuda on the Spark, cpu for tests)")
    ap.add_argument("--n-action-steps", type=int, default=None, help="ACT re-plan interval (default: as trained)")
    ap.add_argument("--max-episode-seconds", type=float, default=60.0)
    ap.add_argument("--max-frames-per-episode", type=int, default=None, help="tests only")
    ap.add_argument("--match", choices=["frames", "episodes"], default="frames")
    ap.add_argument("--recovery-frac", type=float, default=0.3,
                    help="control demos: share of recovery episodes (= expert.generate default)")
    ap.add_argument("--train-steps", type=int, default=100_000, help="for the printed retrain commands")
    ap.add_argument("--runs-root", default="runs", help="for the printed retrain commands")
    ap.add_argument("--tiny-train-cmd", action="store_true", help="print tiny-model commands (code tests)")
    args = ap.parse_args()

    from policies.act import ACTPolicy

    out = args.out_root
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base_eps, base_frames = dataset_counts(args.base_dataset, args.base_repo_id)
    print(f"base dataset {args.base_dataset}: {base_eps} episodes, {base_frames} frames")

    print(f"[1/3] DAgger rollouts: {args.episodes} episodes of {args.checkpoint} on '{args.condition}'")
    policy = ACTPolicy(args.checkpoint, device=args.device, n_action_steps=args.n_action_steps)
    w = EpisodeWriter(out / f"{args.name}_dagger_new", f"local/{args.name}_dagger_new")
    dagger_eps = collect_dagger(policy, w, args.episodes, args.condition, beta=args.beta,
                                max_episode_seconds=args.max_episode_seconds,
                                max_frames=args.max_frames_per_episode)
    w.finalize()
    n_frames, n_eps = w.frames, w.episodes
    print(f"  -> {n_eps} episodes, {n_frames} relabeled frames; policy success "
          f"{sum(e['success'] for e in dagger_eps)}/{n_eps}")

    print(f"[2/3] matched control: plain expert demos, match {args.match}")
    wc = EpisodeWriter(out / f"{args.name}_control_new", f"local/{args.name}_control_new")
    control_eps = collect_expert(
        wc, target_frames=n_frames if args.match == "frames" else None,
        target_episodes=n_eps if args.match == "episodes" else None, condition=args.condition,
        recovery_frac=args.recovery_frac)
    wc.finalize()
    print(f"  -> {wc.episodes} episodes, {wc.frames} frames")

    print("[3/3] aggregating with the base dataset")
    aggregate([(args.base_repo_id, args.base_dataset), (f"local/{args.name}_dagger_new", w.root)],
              f"local/{args.name}_dagger", out / f"{args.name}_dagger")
    aggregate([(args.base_repo_id, args.base_dataset), (f"local/{args.name}_control_new", wc.root)],
              f"local/{args.name}_control", out / f"{args.name}_control")
    base_log = read_generation_log(args.base_dataset)
    write_generation_log(w.root, dagger_eps, source="dagger rollouts (ACT drives, expert labels)")
    write_generation_log(wc.root, [e for e in control_eps if e["kept"]], source="dagger matched control")
    write_generation_log(out / f"{args.name}_dagger", base_log + dagger_eps, source="base + dagger rollouts")
    write_generation_log(out / f"{args.name}_control", base_log + [e for e in control_eps if e["kept"]],
                         source="base + matched control")
    counts = {arm: dataset_counts(out / f"{args.name}_{arm}", f"local/{args.name}_{arm}")
              for arm in ("dagger", "control")}
    for arm, (e, f) in counts.items():
        print(f"  {args.name}_{arm}: {e} episodes, {f} frames")
        assert e == base_eps + (n_eps if arm == "dagger" else wc.episodes), (arm, e)
        assert f == base_frames + (n_frames if arm == "dagger" else wc.frames), (arm, f)

    cmds = train_commands(args.name, out, args.runs_root, args.train_steps, "cuda", tiny=args.tiny_train_cmd)
    manifest = {
        "name": args.name, "checkpoint": str(args.checkpoint), "condition": args.condition, "beta": args.beta,
        "base": {"path": str(args.base_dataset), "episodes": base_eps, "frames": base_frames},
        "dagger_new": {"episodes": n_eps, "frames": n_frames, "seed_base": DAGGER_SEED_BASE,
                       "policy_success": sum(e["success"] for e in dagger_eps), "per_episode": dagger_eps},
        "control_new": {"episodes": wc.episodes, "frames": wc.frames, "seed_base": CONTROL_SEED_BASE,
                        "match": args.match, "recipe": "expert.generate.episode_plan",
                        "recovery_frac": args.recovery_frac, "per_episode": control_eps},
        "aggregated": {arm: {"path": str(out / f"{args.name}_{arm}"), "episodes": e, "frames": f}
                       for arm, (e, f) in counts.items()},
        "train_commands": {k: shlex.join(v) for k, v in cmds.items()},
        "wall_s": round(time.time() - t0, 1),
    }
    mpath = out / f"{args.name}_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, default=float))
    print(f"manifest: {mpath}")
    print("Retrain both arms on the DGX Spark (same flags, only the dataset differs):")
    for k, v in cmds.items():
        print(f"  [{k}] {shlex.join(v)}")
    print("ROUND DONE")


if __name__ == "__main__":
    main()
