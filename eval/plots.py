"""Plots and a markdown table from every summary_*.csv in the results folder."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .contract import FAILURE_LABELS  # noqa: E402
from .splits import all_conditions  # noqa: E402

FAIL_COLORS = {"collision": "#7f3c8d", "drop": "#e3732a", "wrong_slot": "#d23c3c",
               "misaligned": "#e8b52e", "missed_grasp": "#3a78c2", "timeout": "#8a8a8a"}


def load_summaries(results: Path) -> list[dict]:
    rows = []
    for f in sorted(results.glob("summary_*.csv")):
        with open(f, newline="") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def _grid(rows):
    policies = list(dict.fromkeys(r["policy"] for r in rows))
    conds = [c for c in all_conditions() if any(r["condition"] == c for r in rows)]
    get = {(r["policy"], r["condition"]): r for r in rows}
    return policies, conds, get


def plot_all(results: Path, plots: Path) -> list[Path]:
    """One set of plots per split: dev -> success_rate.png, heldout -> success_rate_heldout.png, ..."""
    rows = load_summaries(results)
    plots.mkdir(parents=True, exist_ok=True)
    out = []
    for split in dict.fromkeys(r.get("split") or "dev" for r in rows):
        sub = [r for r in rows if (r.get("split") or "dev") == split]
        out += _plot_rows(sub, plots, "" if split == "dev" else f"_{split}")
    return out


def _plot_rows(rows, plots: Path, sfx: str) -> list[Path]:
    policies, conds, get = _grid(rows)
    out = []
    x = np.arange(len(conds))
    w = 0.8 / len(policies)

    # 1. success rate with Wilson 95% CI
    fig, ax = plt.subplots(figsize=(1.6 * len(conds) + 2, 4))
    for i, pol in enumerate(policies):
        r = [get.get((pol, c)) for c in conds]
        y = np.array([float(v["success_rate"]) if v else np.nan for v in r])
        lo = np.array([float(v["ci_low"]) if v else np.nan for v in r])
        hi = np.array([float(v["ci_high"]) if v else np.nan for v in r])
        ax.bar(x + (i - (len(policies) - 1) / 2) * w, y, w, yerr=np.clip([y - lo, hi - y], 0, None), capsize=3, label=pol)
    ax.set_xticks(x, conds, rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("episode success rate")
    ax.set_title("Success rate by condition (Wilson 95% CI)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    out.append(_save(fig, plots / f"success_rate{sfx}.png"))

    # 2. failure taxonomy, one panel per policy
    fig, axes = plt.subplots(1, len(policies), figsize=(1.4 * len(conds) * len(policies) + 2, 4),
                             squeeze=False, sharey=True)
    for ax, pol in zip(axes[0], policies):
        bottom = np.zeros(len(conds))
        for lab in FAILURE_LABELS:
            v = np.array([int(get[(pol, c)][f"fail_{lab}"]) if (pol, c) in get else 0 for c in conds])
            ax.bar(x, v, 0.6, bottom=bottom, label=lab, color=FAIL_COLORS[lab])
            bottom += v
        ax.set_xticks(x, conds, rotation=25)
        ax.set_title(f"{pol}: failed episodes by cause")
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel("episodes")
    axes[0][-1].legend(frameon=False, fontsize=8)
    out.append(_save(fig, plots / f"failure_taxonomy{sfx}.png"))

    # 3. throughput
    fig, ax = plt.subplots(figsize=(1.6 * len(conds) + 2, 4))
    for i, pol in enumerate(policies):
        y = [float(get[(pol, c)]["parts_per_hour"]) if (pol, c) in get else np.nan for c in conds]
        ax.bar(x + (i - (len(policies) - 1) / 2) * w, y, w, label=pol)
    ax.set_xticks(x, conds, rotation=15)
    ax.set_ylabel("parts per hour (sim time)")
    ax.set_title("Throughput: correctly seated parts per sim hour")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    out.append(_save(fig, plots / f"parts_per_hour{sfx}.png"))

    # 4. per-part placement rate
    fig, ax = plt.subplots(figsize=(1.6 * len(conds) + 2, 4))
    for i, pol in enumerate(policies):
        y = [float(get[(pol, c)]["part_rate"]) if (pol, c) in get else np.nan for c in conds]
        lo = [float(get[(pol, c)]["part_ci_low"]) if (pol, c) in get else np.nan for c in conds]
        hi = [float(get[(pol, c)]["part_ci_high"]) if (pol, c) in get else np.nan for c in conds]
        y, lo, hi = map(np.array, (y, lo, hi))
        ax.bar(x + (i - (len(policies) - 1) / 2) * w, y, w, yerr=np.clip([y - lo, hi - y], 0, None), capsize=3, label=pol)
    ax.set_xticks(x, conds, rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("parts correctly seated / parts")
    ax.set_title("Per-part placement rate (Wilson 95% CI)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    out.append(_save(fig, plots / f"part_placement_rate{sfx}.png"))
    return out


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def markdown_table(results: Path) -> str:
    rows = load_summaries(results)
    lines = ["| split | policy | condition | success (95% CI) | per-part rate | parts/hour | s/part | top failure |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        fails = {l: int(r[f"fail_{l}"]) for l in FAILURE_LABELS}
        top = max(fails, key=fails.get)
        top = f"{top} ({fails[top]})" if fails[top] else "none"
        lines.append(
            f"| {r.get('split') or 'dev'} | {r['policy']} | {r['condition']} | {float(r['success_rate']):.0%} "
            f"[{float(r['ci_low']):.0%}, {float(r['ci_high']):.0%}] (n={r['episodes']}) | "
            f"{float(r['part_rate']):.0%} | {float(r['parts_per_hour']):.0f} | "
            f"{float(r['sec_per_part']):.1f} | {top} |")
    longs = sorted(results.glob("long_run_*.csv"))
    if longs:
        lines += ["", "| policy | sim min | parts placed | parts/hour | stalls | recoveries | "
                  "failure events | mean parts between failures |", "|---|---|---|---|---|---|---|---|"]
        for f in longs:
            with open(f, newline="") as fh:
                for r in csv.DictReader(fh):
                    lines.append(f"| {r['policy']} | {float(r['sim_minutes']):.0f} | {r['parts_placed']} | "
                                 f"{float(r['parts_per_hour']):.0f} | {r['stalls']} | {r['recoveries']} | "
                                 f"{r['failure_events']} | {float(r['mean_parts_between_failures']):.1f} |")
    return "\n".join(lines) + "\n"
