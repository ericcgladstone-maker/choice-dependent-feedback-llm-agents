"""Draw manuscript Figures 1 to 3. Descriptive rendering only (decision log 10.72). No model calls, no estimation.

Figure 1 reads analysis/manuscript_figures/figure1_series.csv (scripts/figure1_series.py).
Figures 2 and 3 plot values printed in analysis/evaluation/x1_x3/RESULTS.md (section 2.1 table "still_under",
section 2.2 learner table) and RESULTS-SUPPLEMENT-X3.md (Haiku chose_F_next rows). The values are transcribed below
with their source, and the final manuscript crosswalk checks them.

Palette: categorical slots 1 and 2 of the dataviz reference palette (#257de0, #f47230), validated for light
surfaces (CVD separation 26.6). Orange is below 3:1 contrast, so every series is also direct-labeled.

Usage: python3 scripts/manuscript_figures.py OUT_DIR
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.4, "savefig.dpi": 600})


def _letters(axes):
    for i, ax in enumerate(axes):
        ax.text(-0.02, 1.13, "ABCDE"[i], transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="right", color=INK)


def figure1(out: Path, csv_path: Path):
    rows = list(csv.DictReader(open(csv_path)))
    panels = [("haiku", "llm", "session", "Claude Haiku 5.5 (157 seeds)"),
              ("terra", "llm", "session", "GPT-6.1 Terra (20 seeds)"),
              ("haiku", "greedy", "both", "Greedy learner (Haiku seeds)"),
              ("haiku", "thompson", "both", "Thompson learner (Haiku seeds)"),
              ("haiku", "change_aware_h20", "both", "Change-aware learner, h = 1/20 (Haiku seeds)")]
    fig, axes = plt.subplots(1, 5, figsize=(11.5, 2.9), sharey=True)
    style = {"W4": (BLUE, "-", "advantage, selective"), "W5": (ORANGE, "-", "advantage, random"),
             "W1": (BLUE, ":", "placebo, selective"), "W2": (ORANGE, ":", "placebo, random")}
    for ax, (fam, ag, ta, title) in zip(axes, panels):
        for cell in ("W1", "W2", "W4", "W5"):
            r = [x for x in rows if x["family"] == fam and x["agent"] == ag and x["tally"] == ta and x["cell"] == cell]
            t = [int(x["round"]) for x in r]
            m = [float(x["mean_excess_share"]) for x in r]
            c, ls, lab = style[cell]
            if ag == "llm":
                ax.fill_between(t, [float(x["pointwise_lo95"]) for x in r], [float(x["pointwise_hi95"]) for x in r],
                                color=c, alpha=0.15, linewidth=0)
            ax.plot(t, m, color=c, linestyle=ls, label=lab, linewidth=1.4 if ls == "-" else 1.2)
        for b in (8.5, 20.5):
            ax.axvline(b, color=INK2, linewidth=0.6, linestyle="--")
        ax.axhline(0, color=INK2, linewidth=0.5)
        ax.axvspan(9.5, 20.5, color=GRID, alpha=0.5, linewidth=0, zorder=0)
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_xticks([1, 9, 21, 36])
        ax.set_xlabel("Round")
        ax.grid(axis="y", color=GRID, linewidth=0.5)
    axes[0].set_ylabel("F's excess consultation share")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _letters(axes)
    for ext in ("pdf", "png", "tif"):
        fig.savefig(out / f"figure1.{ext}", bbox_inches="tight")
    plt.close(fig)


# Figure 2. still_under, S - R pooled over histories, with 95% intervals (Terra: union of bootstrap and t).
# Sources: RESULTS.md section 2.1 (language models) and section 2.2 (learners, pooled S - R).
FIG2 = {
    "Haiku seeds": [("Haiku, cumulative display", 0.257, 0.239, 0.276), ("Haiku, segmented display", 0.287, 0.268, 0.304),
                    ("Greedy learner", 0.137, 0.119, 0.156), ("Thompson learner", 0.128, 0.110, 0.147),
                    ("Change-aware learner", -0.015, -0.040, 0.009)],
    "Terra seeds": [("Terra, cumulative display", 0.291, 0.210, 0.373), ("Terra, segmented display", 0.331, 0.246, 0.415),
                    ("Greedy learner", 0.102, 0.055, 0.150), ("Thompson learner", 0.089, 0.051, 0.127),
                    ("Change-aware learner", 0.032, -0.035, 0.099)],
}


def figure2(out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharex=True)
    for ax, (title, items) in zip(axes, FIG2.items()):
        ys = list(range(len(items)))[::-1]
        for y, (lab, est, lo, hi) in zip(ys, items):
            c = BLUE if "display" in lab else INK2
            ax.plot([lo, hi], [y, y], color=c, linewidth=1.4, solid_capstyle="round")
            ax.plot(est, y, "o", color=c, markersize=5, markeredgecolor="white", markeredgewidth=0.8)
        ax.set_yticks(ys)
        ax.set_yticklabels([x[0] for x in items])
        ax.axvline(0, color=INK2, linewidth=0.6)
        ax.set_title(title, fontsize=9, color=INK)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_xlabel("Still underestimated after round 20, S − R")
    fig.tight_layout()
    _letters(axes)
    for ext in ("pdf", "png", "tif"):
        fig.savefig(out / f"figure2.{ext}", bbox_inches="tight")
    plt.close(fig)


# Figure 3. Haiku, advantage history, round 21. Source: RESULTS.md section 3.1 (F in stated top three, no interval
# printed) and RESULTS-SUPPLEMENT-X3.md (chose_F_next with 95% bootstrap interval, n = 157).
FIG3 = {"Cumulative display": {"S": (0.843, 0.801, 0.881, 0.812), "R": (0.802, 0.762, 0.840, 0.793)},
        "Segmented display": {"S": (0.733, 0.681, 0.783, 0.724), "R": (0.435, 0.404, 0.467, 0.684)}}


def figure3(out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    w = 0.34
    for ax, (title, d) in zip(axes, FIG3.items()):
        for i, reg in enumerate(("S", "R")):
            ch, lo, hi, top = d[reg]
            ax.bar(i - w / 2 - 0.01, top, w, color=ORANGE, label="F in stated top three" if i == 0 else None)
            ax.bar(i + w / 2 + 0.01, ch, w, color=BLUE, label="F chosen" if i == 0 else None)
            ax.plot([i + w / 2 + 0.01] * 2, [lo, hi], color=INK, linewidth=0.9)
            ax.text(i - w / 2 - 0.01, top + 0.015, f"{top:.3f}", ha="center", fontsize=7, color=INK)
            ax.text(i + w / 2 + 0.01, hi + 0.015, f"{ch:.3f}", ha="center", fontsize=7, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Selective feedback", "Random feedback"])
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=9, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Share of analysts, round 21")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _letters(axes)
    for ext in ("pdf", "png", "tif"):
        fig.savefig(out / f"figure3.{ext}", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    figure2(out)
    figure3(out)
    c = out / "figure1_series.csv"
    if c.exists():
        figure1(out, c)
