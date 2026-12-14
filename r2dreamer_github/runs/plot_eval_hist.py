"""Histograms of per-episode eval_corruption.py scores: one figure per trained model, one panel per test case.

Panels in a figure share the x-axis and bins, so the distribution's shift across test cases reads top to bottom.

Usage (from the repo root):
    python runs/plot_eval_hist.py --root logdir/breakout_1m --out eval_50ep
Writes <root>/<out>/hist_<run>.png (and .svg) for every model in results.json.
"""

import argparse
import json
import math
import pathlib
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

from plot_eval_bars import GRID, INK, INK2, MODELS, SURFACE, case_label, case_order  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent
# same model -> color mapping as the bar charts (categorical slots 1-5)
COLORS = {
    "baseline_1m": "#2a78d6",
    "frame_drop_0.1_1m": "#eb6834",
    "input_delay_1_1m": "#1baf7a",
    "baseline_2m": "#eda100",
    "baseline_3m": "#ee7fac",
}
FALLBACK = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#ee7fac"]


def nice_width(span, target_bins=25):
    raw = max(span, 1) / target_bins
    mag = 10 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)


def plot_model(run, results, cases, out_dir, title, color):
    data = [results[c][run] for c in cases]
    hi = max(max(d["scores"]) for d in data)
    w = nice_width(hi)
    bins = [i * w for i in range(int(hi // w) + 2)]
    n_eps = len(data[0]["scores"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(len(cases), 1, figsize=(11, 1.55 * len(cases) + 2.2), sharex=True, facecolor=SURFACE)
    for ax, case, d in zip(axes, cases, data):
        s = d["scores"]
        counts, _, _ = ax.hist(s, bins=bins, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.set_ylim(0, max(counts) * 1.35)  # own scale per panel: one tall bin would flatten the others
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True))
        m = st.mean(s)
        ax.axvline(m, color=INK, linewidth=1.2, linestyle=(0, (4, 3)), zorder=4)
        stalls = sum(length >= d["time_limit_steps"] for length in d["lengths"])
        info = f"mean {m:.1f} · median {st.median(s):g} · max {max(s):g}"
        if stalls:
            info += f" · stalled {stalls}/{len(s)}"
        ax.text(0.995, 0.88, info, transform=ax.transAxes, ha="right", va="top", fontsize=9.5, color=INK2)
        ax.set_ylabel(case_label(case), rotation=0, ha="right", va="center", fontsize=11, fontweight="bold",
                      color=INK, labelpad=10)
        ax.set_facecolor(SURFACE)
        ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
        ax.tick_params(axis="y", colors=INK2, length=0, labelsize=8.5)
        ax.tick_params(axis="x", colors=INK2, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#b5b4ad")
    axes[0].set_xlim(0, bins[-1])
    axes[-1].set_xlabel(f"Episode score (bin width {w:g})", fontsize=11, fontweight="bold", color=INK2)

    fig.text(0.012, 0.985, f"{title}: {MODELS.get(run, run)}", fontsize=20, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.985 - 0.55 / fig.get_figheight(),
             f"Distribution of {n_eps} greedy-episode scores per test condition; dashed line = mean. "
             "Y-axis = number of episodes (own scale per panel).", fontsize=11, color=INK2, va="top")
    fig.text(0.012, 0.008, "D = input delay (decision steps) · F = frame-drop probability · "
             "stalled = episode hit the time limit", fontsize=9.5, color=INK2)
    fig.subplots_adjust(left=0.12, right=0.985, top=1 - 1.25 / fig.get_figheight(),
                        bottom=0.95 / fig.get_figheight(), hspace=0.25)
    paths = []
    for ext in ("png", "svg"):
        path = out_dir / f"hist_{run}.{ext}"
        fig.savefig(path, dpi=150, facecolor=SURFACE)
        paths.append(path)
    plt.close(fig)
    return paths[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="logdir/breakout_1m")
    parser.add_argument("--out", default="eval_50ep")
    parser.add_argument("--title", default="Breakout")
    parser.add_argument("--runs", nargs="*", default=None)
    args = parser.parse_args()
    out_dir = REPO / args.root / args.out
    results = json.loads((out_dir / "results.json").read_text())
    cases = sorted(results, key=case_order)
    runs = args.runs or [r for r in MODELS if all(r in results[c] for c in cases)]
    for i, run in enumerate(runs):
        print(plot_model(run, results, cases, out_dir, args.title, COLORS.get(run, FALLBACK[i % len(FALLBACK)])))


if __name__ == "__main__":
    main()
