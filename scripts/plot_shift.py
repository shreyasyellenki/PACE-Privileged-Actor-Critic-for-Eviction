"""Figures for the train/test-shift evaluation (run `python -m scripts.evaluate shift` first).

    python -m scripts.plot_shift [--shift runs/shift.csv] [--out-dir figures] [--formats pdf png]

Writes:
    shift_cache_size   train C x test C heatmap of gap closed (seed mean), one panel per critic, on "base"
    shift_workloads    gap closed per test workload (at test C = train C), one panel per C, bars per critic
                       with one dot per seed; "base" (no shift) first for reference
gap closed = (LRU - miss) / (LRU - Belady) on the test trace: 0 = LRU, 1 = Belady, < 0 = worse than LRU.
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from scripts.plot import INK, MUTED, STYLE, save  # noqa: E402  (also applies the shared rcParams)
from sim.traces import WORKLOADS  # noqa: E402

# diverging: warm = worse than LRU, neutral gray = LRU, cool = toward Belady
GAP_CMAP = LinearSegmentedColormap.from_list("gap", ["#b8432f", "#efeeea", "#1f5fa8"])


def load_shift(path: str) -> list[dict]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("train_C", "test_C", "seed", "shifted"):
            r[k] = int(r[k])
        for k in ("miss_ratio", "lru", "arc", "belady", "gap_closed"):
            r[k] = float(r[k])
    return rows


def critics_present(rows) -> list[str]:
    have = {r["critic"] for r in rows}
    return [c for c in ("privileged", "standard", "mixed", "reverse") if c in have]


def plot_cache_size(rows, critics):
    rows = [r for r in rows if r["workload"] == "base"]
    trainC = sorted({r["train_C"] for r in rows})
    testC = sorted({r["test_C"] for r in rows})
    grids = {}
    for c in critics:
        g = np.full((len(trainC), len(testC)), np.nan)
        for i, a in enumerate(trainC):
            for j, b in enumerate(testC):
                v = [r["gap_closed"] for r in rows if r["critic"] == c and r["train_C"] == a and r["test_C"] == b]
                if v:
                    g[i, j] = np.mean(v)
        grids[c] = g
    lo = min(-0.25, np.nanmin([np.nanmin(g) for g in grids.values()]))
    norm = TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=1.0)

    fig, axes = plt.subplots(1, len(critics), figsize=(3.2 * len(critics) + 0.8, 3.0), squeeze=False)
    for ax, c in zip(axes[0], critics):
        g = grids[c]
        im = ax.imshow(g, cmap=GAP_CMAP, norm=norm, aspect="equal")
        for i in range(len(trainC)):
            for j in range(len(testC)):
                if not np.isnan(g[i, j]):
                    ax.text(j, i, f"{g[i, j]:.2f}", ha="center", va="center", fontsize=8, color=INK,
                            fontweight="bold" if trainC[i] == testC[j] else "normal")
        ax.set_xticks(range(len(testC)), testC)
        ax.set_yticks(range(len(trainC)), trainC)
        ax.set_xlabel("test C")
        ax.set_ylabel("train C")
        ax.set_title(STYLE[c]["label"])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.85, pad=0.03)
    cb.set_label("gap closed (0 = LRU, 1 = Belady)")
    cb.outline.set_visible(False)
    fig.text(0.5, -0.04, "seed mean on the base workload; bold diagonal = no shift (the normal eval)",
             ha="center", fontsize=7, color=MUTED)
    return fig


def plot_workloads(rows, critics):
    rows = [r for r in rows if r["test_C"] == r["train_C"]]
    sizes = sorted({r["train_C"] for r in rows})
    wls = [w for w in WORKLOADS if any(r["workload"] == w for r in rows)]
    fig, axes = plt.subplots(len(sizes), 1, figsize=(0.75 * len(wls) * len(critics) + 1.5, 2.4 * len(sizes)),
                             sharex=True, squeeze=False)
    width = 0.8 / len(critics)
    x = np.arange(len(wls))
    for ax, C in zip(axes[:, 0], sizes):
        for k, c in enumerate(critics):
            off = (k - (len(critics) - 1) / 2) * width
            for i, w in enumerate(wls):
                v = [r["gap_closed"] for r in rows if r["critic"] == c and r["train_C"] == C and r["workload"] == w]
                if not v:
                    continue
                ax.bar(x[i] + off, np.mean(v), width * 0.9, color=STYLE[c]["color"], alpha=0.85,
                       edgecolor="white", linewidth=1)
                ax.scatter(np.full(len(v), x[i] + off), v, s=10, color=INK, zorder=3, linewidths=0)
        ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
        ax.axvline(0.5, color=MUTED, lw=0.6, ls=":", zorder=1)       # base | shifted workloads
        ax.set_ylabel(f"C = {C}\ngap closed")
    axes[-1, 0].set_xticks(x, wls, rotation=25, ha="right")
    handles = [plt.Rectangle((0, 0), 1, 1, color=STYLE[c]["color"], label=STYLE[c]["label"]) for c in critics]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(critics), frameon=False)
    fig.text(0.5, -0.02, "bar = seed mean, dot = seed; tested at the training C; 0 = LRU, 1 = Belady on the test trace",
             ha="center", fontsize=7, color=MUTED)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shift", default="runs/shift.csv")
    p.add_argument("--out-dir", default="figures")
    p.add_argument("--formats", nargs="+", default=["pdf", "png"])
    args = p.parse_args()
    rows = load_shift(args.shift)
    if not rows:
        raise SystemExit(f"{args.shift} has no rows")
    critics = critics_present(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    if any(r["workload"] == "base" for r in rows):
        save(plot_cache_size(rows, critics), args.out_dir, "shift_cache_size", args.formats)
    if any(r["test_C"] == r["train_C"] for r in rows):
        save(plot_workloads(rows, critics), args.out_dir, "shift_workloads", args.formats)


if __name__ == "__main__":
    main()
