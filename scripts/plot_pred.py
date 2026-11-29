"""Predictability experiment: summarize and plot runs trained on the pred_* workloads.

    python -m scripts.plot_pred [--runs-root runs] [--out-dir figures] [--formats pdf png]

Expects train.py runs in {runs-root}/pred_p*/ (train.py --workload pred_pX writes there by default; so
does modal_app.py --workloads). Any arms (standard, privileged, mixed, reverse), cache sizes and seeds
present are used. For each folder it runs `evaluate summary` (writes its summary.csv and baselines.csv,
printing the usual table), then writes:

    pred_effect            vs preview_p (how predictable the next hot set is from the past), one row per C:
                           (a) gap closed (last 3 evals; 0 = LRU, 1 = Belady) per arm, one dot per seed
                           (b) speedup = standard / arm decisions to target (> 1: arm faster than standard)
                               for privileged (total), mixed (privileged baseline only = variance effect),
                               reverse (privileged bootstrap only = better-guess effect)
                           (c) auc = mean eval miss ratio over training (lower = learns faster)
    pred_learning_curves   eval miss ratio vs decisions, one panel per preview_p (one row per C)
    -> runs-root/pred_summary.csv   one row per (workload, arm, C, seed)

Hypothesis: the privileged critic helps most when the future is predictable from the past (p = 1) and
about as much as a standard critic when it is not (p = 0), because a critic that knows the coin flip
cannot teach a past-only actor to predict it. Whatever advantage is left at p = 0 should then come from
variance reduction, i.e. from the baseline (mixed), not from the bootstrap (reverse).
"""
import argparse
import csv
import os

from scripts.plot import INK, MUTED, STYLE, fig_legend, load_all, mean_band, ref_lines, save, stack  # sets Agg

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from agent.config import load_config  # noqa: E402
from scripts.evaluate import (ARM_ORDER, SUMMARY_COLUMNS, find_runs, read_baselines, speedup,  # noqa: E402
                              summarize)
from sim.traces import WORKLOADS  # noqa: E402

PRED = sorted((w for w in WORKLOADS if w.startswith("pred_")), key=lambda w: WORKLOADS[w]["preview_p"])
SPEEDUP_ARMS = {"privileged": "privileged (total)", "mixed": "mixed (baseline only)",
                "reverse": "reverse (bootstrap only)"}


def preview_p(workload: str) -> float:
    return WORKLOADS[workload]["preview_p"]


def collect(runs_root: str, cfg: dict) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    """({workload: summary rows}, {workload: {C: baselines}}) for every pred_* folder with runs, by p."""
    rows, base = {}, {}
    for w in PRED:
        d = os.path.join(runs_root, w)
        if not os.path.isdir(d) or not find_runs(d):
            continue
        print(f"\n=== {w} (preview_p = {preview_p(w)}) ===")
        rows[w] = summarize(d, cfg, os.path.join(d, "baselines.csv"), workload=w)
        base[w] = read_baselines(os.path.join(d, "baselines.csv"))
    if not rows:
        raise SystemExit(f"no runs in {runs_root}/pred_*/ (train with --workload pred_p0 / pred_p05 / ...)")
    return rows, base


def write_pred_summary(path: str, rows: dict[str, list[dict]]) -> None:
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=("workload", "preview_p", *SUMMARY_COLUMNS))
        wr.writeheader()
        for w, rs in rows.items():
            for r in rs:
                wr.writerow({"workload": w, "preview_p": preview_p(w),
                             **{k: ("" if r[k] is None else r[k]) for k in SUMMARY_COLUMNS}})
    print("wrote", path)


def arms_in(rows: dict[str, list[dict]]) -> list[str]:
    have = {r["critic"] for rs in rows.values() for r in rs}
    return [a for a in ARM_ORDER if a in have]


def sizes_in(rows: dict[str, list[dict]]) -> list[int]:
    return sorted({r["cache_size"] for rs in rows.values() for r in rs})


def plot_effect(rows: dict[str, list[dict]]):
    arms, sizes = arms_in(rows), sizes_in(rows)
    fig, axes = plt.subplots(len(sizes), 3, figsize=(10.8, 3.1 * len(sizes)), squeeze=False)
    jit = {a: 0.012 * (i - (len(arms) - 1) / 2) for i, a in enumerate(arms)}
    for row, C in enumerate(sizes):
        ws = [w for w in rows if any(r["cache_size"] == C for r in rows[w])]
        ps = np.array([preview_p(w) for w in ws])
        at = lambda w: [r for r in rows[w] if r["cache_size"] == C]
        for ax, key, ylabel in ((axes[row, 0], "gap_closed", "gap closed (last 3 evals)"),
                                (axes[row, 2], "auc", "auc (mean eval miss ratio)")):
            for a in arms:
                means = []
                for p, w in zip(ps, ws):
                    v = [r[key] for r in at(w) if r["critic"] == a]
                    means.append(np.mean(v) if v else np.nan)
                    ax.scatter(np.full(len(v), p + jit[a]), v, s=11, color=STYLE[a]["color"], alpha=0.55,
                               linewidths=0, zorder=3)
                ax.plot(ps, means, color=STYLE[a]["color"], marker=STYLE[a]["marker"], markersize=5)
            ax.set_ylabel(ylabel)
        axes[row, 0].axhline(0, color=MUTED, lw=0.8, zorder=1)

        ax = axes[row, 1]
        for a in SPEEDUP_ARMS:
            if a not in arms or "standard" not in arms:
                continue
            sp, cens = [], []
            for w in ws:
                s = speedup(at(w), a)
                sp.append(s.get("speedup", np.nan) if s else np.nan)
                cens.append(bool(s) and bool(s["censored_standard"] or s[f"censored_{a}"]))
            sp = np.array(sp, float)
            ax.plot(ps, sp, color=STYLE[a]["color"], marker=STYLE[a]["marker"], markersize=5)
            # hollow marker = bound (some run never reached the target; counted at its full budget)
            ax.scatter(ps[cens], sp[cens], s=46, facecolors="white", edgecolors=STYLE[a]["color"], zorder=4,
                       marker=STYLE[a]["marker"], linewidths=1.3)
        ax.axhline(1, color=MUTED, lw=0.8, ls="--", zorder=1)
        ax.text(ax.get_xlim()[1], 1, " no effect", color=MUTED, fontsize=7, va="center")
        ax.set_ylabel("speedup vs standard\n(decisions to target)")
        axes[row, 0].set_title(f"C = {C}", loc="left", fontsize=9, color=INK)
        for ax in axes[row]:
            ax.set_xticks(sorted(set(ps)))
    for ax in axes[-1]:
        ax.set_xlabel("preview_p (predictability of next hot set)")
    handles = [plt.Line2D([], [], color=STYLE[a]["color"], marker=STYLE[a]["marker"], markersize=5,
                          label=STYLE[a]["label"]) for a in arms]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(arms), frameon=False)
    fig.text(0.5, -0.02, "dot = seed, line = seed mean; hollow speedup marker = bound (a run never reached "
             "the target and counts at its full budget)", ha="center", fontsize=7, color=MUTED)
    fig.tight_layout()
    return fig


def plot_curves(runs_root: str, base: dict[str, dict], ws: list[str]):
    loaded = {w: load_all(os.path.join(runs_root, w)) for w in ws}
    arms = [a for a in ARM_ORDER if any(k[0] == a for r in loaded.values() for k in r)]
    sizes = sorted({k[1] for r in loaded.values() for k in r})
    fig, axes = plt.subplots(len(sizes), len(ws), figsize=(3.2 * len(ws), 2.9 * len(sizes)), sharey="row",
                             squeeze=False)
    for i, C in enumerate(sizes):
        for j, w in enumerate(ws):
            ax = axes[i, j]
            if C not in base[w]:
                ax.set_visible(False)
                continue
            b = base[w][C]
            for a in arms:
                if (a, C) in loaded[w]:
                    x, Y = stack(loaded[w][(a, C)], "eval_miss_ratio")
                    mean_band(ax, x, Y, a)
            ax.set_xlim(left=0)
            ax.set_ylim(b["belady"] - 0.03, b["lru"] + 0.12)
            ref_lines(ax, b)
            ax.set_title(f"p = {preview_p(w)}, C = {C}")
            if i == len(sizes) - 1:
                ax.set_xlabel("decisions (M)")
        axes[i, 0].set_ylabel("eval miss ratio")
    fig_legend(fig, arms)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"])
    args = ap.parse_args()
    rows, base = collect(args.runs_root, load_config(args.config))
    write_pred_summary(os.path.join(args.runs_root, "pred_summary.csv"), rows)
    os.makedirs(args.out_dir, exist_ok=True)
    save(plot_effect(rows), args.out_dir, "pred_effect", args.formats)
    save(plot_curves(args.runs_root, base, list(rows)), args.out_dir, "pred_learning_curves", args.formats)


if __name__ == "__main__":
    main()
