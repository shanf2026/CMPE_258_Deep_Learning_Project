"""Grouped bar chart of eval_corruption.py results: one cluster per test case, one bar color per trained model.

Usage (from the repo root):
    python runs/plot_eval_bars.py --root logdir/breakout_corruption --title "Breakout"
Writes <root>/<out>/scores_bar.png (and .svg).
"""

import argparse
import json
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent

# model run name -> legend label (D = input delay steps, F = frame-drop probability used in training)
MODELS = {
    "baseline": "Baseline trained D0 / F0",
    "frame_drop_0.1": "Trained D0 / F0.1",
    "input_delay_1": "Trained D1 / F0",
    "frame_drop_0.1_input_delay_1": "Trained D1 / F0.1",
    # 1M / 2M agent-step runs (logdir/breakout_1m)
    "baseline_1m": "1M baseline D0 / F0",
    "input_delay_1_1m": "1M trained D1 / F0",
    "frame_drop_0.1_1m": "1M trained D0 / F0.1",
    "baseline_2m": "2M baseline D0 / F0",
    "baseline_3m": "3M baseline D0 / F0",
    "baseline_4m": "4M baseline D0 / F0",
    "frame_drop_0.1_input_delay_1_1m": "1M trained D1 / F0.1",
    "frame_drop_0.1_2m": "2M trained D0 / F0.1",
    "input_delay_1_2m": "2M trained D1 / F0",
    "frame_drop_0.1_input_delay_1_2m": "2M trained D1 / F0.1",
}
# validated categorical palette, slots 1-4 in fixed order (blue, orange, aqua, yellow)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def case_label(name):
    fd, d = re.fullmatch(r"fd([0-9.]+)_d([0-9]+)", name).groups()
    return f"D{d} / F{fd}"


GROUPS = ["Baseline", "Frame drop only", "Delay only", "Combined"]


def case_group(name):
    """0: no corruption, 1: frame drop only, 2: input delay only, 3: both."""
    fd, d = re.fullmatch(r"fd([0-9.]+)_d([0-9]+)", name).groups()
    return (float(fd) > 0) + 2 * (int(d) > 0)


def case_order(name):
    fd, d = re.fullmatch(r"fd([0-9.]+)_d([0-9]+)", name).groups()
    return (case_group(name), int(d), float(fd))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="logdir/breakout_corruption")
    parser.add_argument("--out", default="eval_test_cases")
    parser.add_argument("--title", default="Breakout")
    parser.add_argument("--name", default="scores_bar", help="output file name (without extension)")
    parser.add_argument("--episodes-desc", default="greedy episodes", help="subtitle text after the episode count")
    parser.add_argument("--runs", nargs="*", default=None, help="runs to plot, in legend order (default: all in MODELS)")
    args = parser.parse_args()
    out_dir = REPO / args.root / args.out
    results = json.loads((out_dir / "results.json").read_text())
    runs = [r for r in (args.runs or MODELS) if any(r in results[c] for c in results)]
    # test cases every chosen model was evaluated on (a case added later appears once all models have it)
    cases = sorted((c for c in results if all(r in results[c] for r in runs)), key=case_order)

    def stats(scores):
        m = sum(scores) / len(scores)
        se = (sum((x - m) ** 2 for x in scores) / max(1, len(scores) - 1)) ** 0.5 / len(scores) ** 0.5
        return m, se

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(13, 6.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    n = len(runs)
    width = 0.8 / n
    for i, run in enumerate(runs):
        ms, ses = zip(*(stats(results[c][run]["scores"]) for c in cases))
        xs = [k + (i - (n - 1) / 2) * width for k in range(len(cases))]
        ax.bar(xs, ms, width * 0.92, color=COLORS[i], label=MODELS[run], zorder=3)  # gap between adjacent bars
        ax.errorbar(xs, ms, yerr=ses, fmt="none", ecolor=INK2, elinewidth=1, capsize=2.5, zorder=4)
        for x, m, se in zip(xs, ms, ses):  # mean score above each bar (above its error bar)
            ax.annotate(f"{m:.1f}", (x, m + se), xytext=(0, 3), textcoords="offset points", ha="center",
                        va="bottom", fontsize=8, color=INK, zorder=5)

    # vertical separators between the baseline / frame-drop / delay / combined test-case groups, group name on top
    groups = [case_group(c) for c in cases]
    for k in range(1, len(cases)):
        if groups[k] != groups[k - 1]:
            ax.axvline(k - 0.5, color="#b5b4ad", linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    trans = ax.get_xaxis_transform()  # x in data units, y in axes fraction
    for g in sorted(set(groups)):
        ks = [k for k, gk in enumerate(groups) if gk == g]
        ax.text((ks[0] + ks[-1]) / 2, 1.02, GROUPS[g], transform=trans, ha="center", va="bottom",
                fontsize=11, fontweight="bold", color=INK2)
    ax.set_xlim(-0.5, len(cases) - 0.5)
    ax.set_xticks(range(len(cases)))
    ax.set_xticklabels([case_label(c) for c in cases], fontsize=12, fontweight="bold", color=INK)
    ax.set_ylabel("Mean evaluation score", fontsize=12, fontweight="bold", color=INK2)
    ax.set_ylim(bottom=0)
    ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
    ax.tick_params(axis="y", colors=INK2, length=0)
    ax.tick_params(axis="x", length=0, pad=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#b5b4ad")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=n, frameon=False, fontsize=11,
              handlelength=1, handleheight=1, labelcolor=INK)

    fig.text(0.012, 0.965, f"{args.title}: trained-model comparison", fontsize=24, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.885, f"Each group shows mean evaluation score ({len(results[cases[0]][runs[0]]['scores'])} {args.episodes_desc}, error bars = ±1 std. error)\n"
             "under the same delay and frame-drop test condition.", fontsize=12, color=INK2, va="top", linespacing=1.4)
    fig.text(0.012, 0.02, "D = input delay (decision steps) · F = frame-drop probability · "
             "legend = corruption each model was trained with", fontsize=10.5, color=INK2)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.73, bottom=0.2)
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"{args.name}.{ext}", dpi=150, facecolor=SURFACE)
    print(out_dir / f"{args.name}.png")


if __name__ == "__main__":
    main()
