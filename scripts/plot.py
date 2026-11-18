"""Make figures from run logs.

    python -m scripts.plot [--runs-dir runs] [--out-dir figures] [--formats pdf png] [--smooth 3] [--rule stay]

Reads {runs}/{critic}_c{C}_s{seed}.csv, {runs}/baselines.csv and {runs}/summary.csv
(run `python -m scripts.evaluate summary` first). Writes:

    learning_curves    eval miss ratio vs decisions, one panel per C; seed mean + min-max band;
                       LRU / ARC / Belady and the target as reference lines
    steps_to_target    decisions to target per seed (hollow at the budget = never reached),
                       with the standard / privileged speedup per C (H2, H3)
    factorial          baseline critic x bootstrap critic: last3 and auc per C. standard = (past, past),
                       mixed = (priv, past), reverse = (past, priv), privileged = (priv, priv)
    grad_var           policy-gradient variance over training, log scale (H1)
    explained_var      explained variance over training, baseline critic (top) and bootstrap critic (bottom)
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.evaluate import ARM_ORDER, find_runs, load_run, read_baselines, speedup, target_for  # noqa: E402

# fixed per-arm identity: color + marker (marker is the secondary encoding for the lighter hues)
STYLE = {
    "standard":   {"color": "#2a78d6", "marker": "o", "label": "standard"},
    "privileged": {"color": "#eb6834", "marker": "s", "label": "privileged"},
    "mixed":      {"color": "#1baf7a", "marker": "^", "label": "mixed (priv. baseline only)"},
    "reverse":    {"color": "#eda100", "marker": "D", "label": "reverse (priv. bootstrap only)"},
}
REF = {  # baseline policies drawn as reference lines
    "lru":    {"ls": "-",  "label": "LRU"},
    "arc":    {"ls": "--", "label": "ARC"},
    "belady": {"ls": ":",  "label": "Belady"},
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "figure.dpi": 150, "savefig.bbox": "tight",
})


# ------------------------------------------------------------------ data

def load_all(runs_dir: str) -> dict[tuple[str, int], list[dict[str, np.ndarray]]]:
    """{(critic, C): [run dict per seed, sorted by seed]}."""
    out: dict[tuple[str, int], list] = {}
    for critic, C, _seed, path in find_runs(runs_dir):
        try:
            out.setdefault((critic, C), []).append(load_run(path))
        except ValueError:
            pass
    return out


def load_summary(path: str) -> list[dict]:
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: run `python -m scripts.evaluate summary` first")
    num = lambda v: None if v == "" else float(v)
    with open(path) as f:
        return [{**{k: num(v) for k, v in r.items() if k != "critic"}, "critic": r["critic"],
                 "cache_size": int(r["cache_size"])} for r in csv.DictReader(f)]


def arms_present(runs) -> list[str]:
    return [a for a in ARM_ORDER if any(k[0] == a for k in runs)]


def stack(runs: list[dict], ycol: str, xcol: str = "decisions", every_row: bool = False):
    """(x, Y[seed, point]) for rows where ycol is set, truncated to the shortest seed."""
    xs, ys = [], []
    for r in runs:
        m = np.ones_like(r[ycol], bool) if every_row else ~np.isnan(r[ycol])
        xs.append(r[xcol][m])
        ys.append(r[ycol][m])
    n = min(len(y) for y in ys)
    return xs[0][:n], np.stack([y[:n] for y in ys])


def rolling(y: np.ndarray, w: int) -> np.ndarray:
    """Trailing nan-aware moving average along the last axis."""
    if w <= 1:
        return y
    out = np.full_like(y, np.nan)
    for i in range(y.shape[-1]):
        out[..., i] = np.nanmean(y[..., max(0, i - w + 1):i + 1], axis=-1)
    return out


# ------------------------------------------------------------------ helpers

def mean_band(ax, x, Y, arm, scale=1e6):
    s = STYLE[arm]
    ax.fill_between(x / scale, np.nanmin(Y, 0), np.nanmax(Y, 0), color=s["color"], alpha=0.15, lw=0)
    ax.plot(x / scale, np.nanmean(Y, 0), color=s["color"], label=s["label"],
            marker=s["marker"], markersize=3.5, markevery=max(1, len(x) // 6))


def spread(ys: list[float], gap: float) -> list[float]:
    """Nudge sorted label positions apart so neighbours are at least `gap` apart (keeps their mean)."""
    order = np.argsort(ys)
    pos = np.array(ys, float)[order]
    for _ in range(50):
        moved = False
        for i in range(1, len(pos)):
            d = pos[i] - pos[i - 1]
            if d < gap:
                pos[i - 1] -= (gap - d) / 2
                pos[i] += (gap - d) / 2
                moved = True
        if not moved:
            break
    out = np.empty_like(pos)
    out[order] = pos
    return list(out)


def ref_lines(ax, b: dict[str, float], with_target=True):
    """Gray reference lines, labelled at the right edge (labels nudged apart so they never overlap)."""
    lines = [(b[name], st["ls"], MUTED, st["label"]) for name, st in REF.items()]
    if with_target:
        lines.append((target_for(b), (0, (4, 2)), INK, "target"))
    for y, ls, color, _ in lines:
        ax.axhline(y, color=color, ls=ls, lw=0.9, zorder=1)
    lo, hi = ax.get_ylim()
    x1 = ax.get_xlim()[1]
    for (_, _, color, label), y in zip(lines, spread([l[0] for l in lines], 0.045 * (hi - lo))):
        ax.text(x1, y, " " + label, color=color, fontsize=7, va="center", ha="left")


def fig_legend(fig, arms, ncol=None, y=1.02):
    handles = [plt.Line2D([], [], color=STYLE[a]["color"], marker=STYLE[a]["marker"], markersize=5,
                          label=STYLE[a]["label"]) for a in arms]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol or len(arms), frameon=False)


def save(fig, out_dir, name, formats):
    for ext in formats:
        p = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(p)
        print("wrote", p)
    plt.close(fig)


# ------------------------------------------------------------------ figures

def plot_learning_curves(runs, base, sizes, arms):
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.4 * len(sizes), 3.0), sharey=True)
    for ax, C in zip(np.atleast_1d(axes), sizes):
        for a in arms:
            if (a, C) in runs:
                x, Y = stack(runs[(a, C)], "eval_miss_ratio")
                mean_band(ax, x, Y, a)
        ax.set_xlim(left=0)
        # zoom on the converged region; the first few evals (random-ish policy) go off the top
        ax.set_ylim(min(base[c]["belady"] for c in sizes) - 0.03, max(base[c]["lru"] for c in sizes) + 0.12)
        ref_lines(ax, base[C])
        ax.set_title(f"C = {C}")
        ax.set_xlabel("decisions (M)")
    np.atleast_1d(axes)[0].set_ylabel("eval miss ratio")
    fig_legend(fig, arms)
    fig.tight_layout()
    return fig


def plot_steps_to_target(summary, sizes, arms):
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    width = 0.8 / len(arms)
    budget = max(r["decisions"] for r in summary)
    for i, C in enumerate(sizes):
        rows = [r for r in summary if r["cache_size"] == C]
        for j, a in enumerate(arms):
            rs = [r for r in rows if r["critic"] == a]
            if not rs:
                continue
            s, xc = STYLE[a], i + (j - (len(arms) - 1) / 2) * width
            steps = [r["decisions_to_target"] if r["decisions_to_target"] is not None else r["decisions"] for r in rs]
            jitter = np.linspace(-width * 0.25, width * 0.25, len(rs))
            for dx, r, st in zip(jitter, rs, steps):
                hit = r["decisions_to_target"] is not None
                ax.plot(xc + dx, st / 1e6, ls="none", marker=s["marker"], markersize=5.5,
                        mec=s["color"], mfc=s["color"] if hit else "none", mew=1.2)
            ax.plot([xc - width * 0.4, xc + width * 0.4], [np.mean(steps) / 1e6] * 2, color=s["color"], lw=2)
        sp = speedup(rows, "privileged")
        if sp and not np.isnan(sp["speedup"]):
            bound = "≥ " if sp["censored_standard"] and not sp["censored_privileged"] else ""
            ax.text(i, budget / 1e6 * 1.08, f"std / priv: {bound}{sp['speedup']:.1f}×", ha="center",
                    fontsize=8, color=INK)
    ax.axhline(budget / 1e6, color=MUTED, ls=":", lw=0.9)
    ax.text(len(sizes) - 0.5, budget / 1e6, " budget", color=MUTED, fontsize=7, va="center")
    ax.set_xticks(range(len(sizes)), [f"C = {C}" for C in sizes])
    ax.set_xlim(-0.5, len(sizes) - 0.5)
    ax.set_ylim(0, budget / 1e6 * 1.18)
    ax.set_ylabel("decisions to target (M)")
    ax.grid(axis="x", visible=False)
    fig_legend(fig, arms, ncol=2)
    ax.text(0.0, -0.16, "filled = reached and stayed below target; hollow = never reached (plotted at budget); "
            "bar = mean, censored runs at budget", transform=ax.transAxes, fontsize=7, color=MUTED)
    fig.tight_layout()
    return fig


# (baseline critic, bootstrap critic) for each arm
FACTORS = {"standard": (0, 0), "mixed": (1, 0), "reverse": (0, 1), "privileged": (1, 1)}


def plot_factorial(summary, base, sizes):
    metrics = [("last3", "final miss ratio (last 3 evals)"), ("auc", "AUC (mean eval miss ratio)")]
    fig, axes = plt.subplots(len(metrics), len(sizes), figsize=(3.0 * len(sizes), 2.6 * len(metrics)),
                             squeeze=False)
    for col, C in enumerate(sizes):
        rows = [r for r in summary if r["cache_size"] == C]
        for row, (key, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            for bl, ls, name in ((0, "-", "past-only baseline"), (1, "--", "privileged baseline")):
                pts = []
                for a, (b, boot) in FACTORS.items():
                    vals = [r[key] for r in rows if r["critic"] == a]
                    if b != bl or not vals:
                        continue
                    s = STYLE[a]
                    ax.plot(np.full(len(vals), boot) + np.linspace(-0.04, 0.04, len(vals)), vals, ls="none",
                            marker=s["marker"], markersize=4, color=s["color"], alpha=0.45)
                    pts.append((boot, np.mean(vals), a))
                if len(pts) == 2:
                    pts.sort()
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=MUTED, ls=ls, lw=1.2, zorder=1,
                            label=name)
                for boot, m, a in pts:
                    ax.plot(boot, m, marker=STYLE[a]["marker"], markersize=7, color=STYLE[a]["color"],
                            mec="white", mew=1, ls="none", zorder=3)
            if key == "last3":
                ax.axhline(base[C]["arc"], color=MUTED, ls=":", lw=0.9, zorder=0)
                ax.text(1.25, base[C]["arc"], " ARC", color=MUTED, fontsize=7, va="center")
            ax.set_xticks([0, 1], ["past-only", "privileged"])
            ax.set_xlim(-0.3, 1.3)
            ax.grid(axis="x", visible=False)
            if row == 0:
                ax.set_title(f"C = {C}")
            if row == len(metrics) - 1:
                ax.set_xlabel("bootstrap critic")
            if col == 0:
                ax.set_ylabel(ylabel)
    axes[0, 0].legend(loc="best", frameon=False, fontsize=7)
    fig_legend(fig, [a for a in ARM_ORDER if a in FACTORS], y=1.0)
    fig.tight_layout()
    return fig


def plot_grad_var(runs, sizes, arms):
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.4 * len(sizes), 3.0), sharey=True)
    for ax, C in zip(np.atleast_1d(axes), sizes):
        for a in arms:
            if (a, C) not in runs:
                continue
            x, Y = stack(runs[(a, C)], "grad_var")
            s = STYLE[a]
            for y in Y:
                ax.plot(x / 1e6, y, ls="none", marker=s["marker"], markersize=3, color=s["color"], alpha=0.35)
            ax.plot(x / 1e6, np.exp(np.nanmean(np.log(Y), 0)), color=s["color"], marker=s["marker"],
                    markersize=4, label=s["label"])
        ax.set_yscale("log")
        ax.set_title(f"C = {C}")
        ax.set_xlabel("decisions (M)")
    np.atleast_1d(axes)[0].set_ylabel("policy-gradient variance\n(geometric mean over seeds)")
    fig_legend(fig, arms)
    fig.tight_layout()
    return fig


def plot_explained_var(runs, sizes, arms, window=10):
    rows = [("explained_var", "baseline critic"), ("explained_var_boot", "bootstrap critic")]
    fig, axes = plt.subplots(2, len(sizes), figsize=(3.4 * len(sizes), 5.2), sharex="col", sharey=True,
                             squeeze=False)
    for col, C in enumerate(sizes):
        for row, (key, name) in enumerate(rows):
            ax = axes[row, col]
            for a in arms:
                if (a, C) not in runs:
                    continue
                # standard / privileged have one critic doing both jobs: its explained_var is also the bootstrap's
                k = key if a in ("mixed", "reverse") else "explained_var"
                x, Y = stack(runs[(a, C)], k, every_row=True)
                mean_band(ax, x, rolling(Y, window), a)
            ax.set_ylim(-0.5, 1.0)
            ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
            if row == 0:
                ax.set_title(f"C = {C}")
            if row == 1:
                ax.set_xlabel("decisions (M)")
            if col == 0:
                ax.set_ylabel(f"explained variance\n({name})")
    fig_legend(fig, arms)
    fig.text(0.5, -0.01, f"{window}-update moving average; band = min-max over seeds; clipped below -0.5",
             ha="center", fontsize=7, color=MUTED)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--baselines", default=None, help="default {runs-dir}/baselines.csv")
    p.add_argument("--summary", default=None, help="default {runs-dir}/summary.csv")
    p.add_argument("--out-dir", default="figures")
    p.add_argument("--formats", nargs="+", default=["pdf", "png"])
    args = p.parse_args()

    runs = load_all(args.runs_dir)
    if not runs:
        raise SystemExit(f"no {{critic}}_c{{C}}_s{{seed}}.csv files in {args.runs_dir}")
    base = read_baselines(args.baselines or os.path.join(args.runs_dir, "baselines.csv"))
    summary = load_summary(args.summary or os.path.join(args.runs_dir, "summary.csv"))
    sizes = sorted({C for _, C in runs})
    arms = arms_present(runs)
    os.makedirs(args.out_dir, exist_ok=True)

    save(plot_learning_curves(runs, base, sizes, arms), args.out_dir, "learning_curves", args.formats)
    save(plot_steps_to_target(summary, sizes, arms), args.out_dir, "steps_to_target", args.formats)
    if all(any(r["critic"] == a for r in summary) for a in FACTORS):
        save(plot_factorial(summary, base, sizes), args.out_dir, "factorial", args.formats)
    save(plot_grad_var(runs, sizes, arms), args.out_dir, "grad_var", args.formats)
    save(plot_explained_var(runs, sizes, arms), args.out_dir, "explained_var", args.formats)


if __name__ == "__main__":
    main()
