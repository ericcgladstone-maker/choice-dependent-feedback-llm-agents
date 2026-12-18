"""Draw manuscript Figures 1 to 4, second layout (decision log 10.101). Descriptive rendering only. No model calls,
no estimation. Supersedes the layout of scripts/manuscript_figures.py, whose transcribed values it reuses.

Changes from the first layout, prompted by reader review:
  Figure 1 shows both record displays for both configurations (cumulative and segmented), with the three learners,
           at a type size legible at print width.
  Figure 3 is new: the interaction psi_SR for each configuration and display, with the learners' psi_SR on the same
           seeds. Values are transcribed from the Supplementary Information (Sections S1.1, S2 and S3.2), which reads
           them from analysis/evaluation/haiku_final157.json and terra_20.json.
  Figure 2 is the former Figure 2, unchanged in content.
  Figure 4 is the former Figure 3, drawn in neutral tones so that its two bars do not reuse the regime colors of
           Figure 1.

Usage: python3 scripts/manuscript_figures_v2.py OUT_DIR   (reads analysis/manuscript_figures/figure1_series.csv)
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manuscript_figures import FIG2, FIG3  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
LIGHT, DARK = "#c8c8c8", "#4d4d4d"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 9.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "lines.linewidth": 1.6, "savefig.dpi": 600})


def _letter(ax, ch):
    ax.text(-0.16, 1.04, ch, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="right", color=INK)


def _save(fig, out, name):
    for ext in ("pdf", "png", "tif"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def figure1(out: Path, csv_path: Path):
    rows = list(csv.DictReader(open(csv_path)))
    panels = [("haiku", "llm", "session", "Haiku, cumulative display"),
              ("haiku", "llm", "phase", "Haiku, segmented display"),
              ("terra", "llm", "session", "Terra, cumulative display"),
              ("terra", "llm", "phase", "Terra, segmented display"),
              ("haiku", "greedy", "both", "Greedy learner"),
              ("haiku", "thompson", "both", "Thompson learner"),
              ("haiku", "change_aware_h20", "both", "Change-aware learner")]
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.6), sharey=True)
    axes = list(axs.flat)
    style = {"W4": (BLUE, "-"), "W5": (ORANGE, "-"), "W1": (BLUE, ":"), "W2": (ORANGE, ":")}
    for k, (ax, (fam, ag, ta, title)) in enumerate(zip(axes, panels)):
        for c in ("W1", "W2", "W4", "W5"):
            r = [x for x in rows if x["family"] == fam and x["agent"] == ag and x["tally"] == ta and x["cell"] == c]
            t = [int(x["round"]) for x in r]
            m = [float(x["mean_excess_share"]) for x in r]
            col, ls = style[c]
            if ag == "llm":
                ax.fill_between(t, [float(x["pointwise_lo95"]) for x in r], [float(x["pointwise_hi95"]) for x in r],
                                color=col, alpha=0.12, linewidth=0)
            ax.plot(t, m, color=col, linestyle=ls, linewidth=1.6 if ls == "-" else 1.3)
        for b in (8.5, 20.5):
            ax.axvline(b, color=INK2, linewidth=0.6, linestyle="--")
        ax.axhline(0, color=INK2, linewidth=0.5)
        ax.axvspan(9.5, 20.5, color=GRID, alpha=0.6, linewidth=0, zorder=0)
        ax.set_title(title, color=INK, fontsize=9.5, loc="right")
        ax.set_xticks([1, 9, 21, 36])
        ax.set_xlim(1, 36)
        if k >= 3:
            ax.set_xlabel("Round")
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        _letter(ax, "ABCDEFG"[k])
    for ax in (axs[0, 0], axs[1, 0]):
        ax.set_ylabel("F's excess share")
    leg = axes[7]
    leg.axis("off")
    h = [Line2D([0], [0], color=BLUE, lw=1.6), Line2D([0], [0], color=ORANGE, lw=1.6),
         Line2D([0], [0], color=BLUE, lw=1.3, ls=":"), Line2D([0], [0], color=ORANGE, lw=1.3, ls=":")]
    leg.legend(h, ["Advantage, selective", "Advantage, random", "Placebo, selective", "Placebo, random"],
               loc="center", frameon=False, handlelength=2.4)
    fig.tight_layout(h_pad=1.2, w_pad=0.6)
    _save(fig, out, "figure1")


# Interaction psi_SR. Language models: estimate and interval (Haiku look-adjusted, Terra union of bootstrap and t).
# Learners: psi_SR on the same seeds under the uniform prior, change-aware at h = 1/20 (Tables S2.1 and S2.2).
PSI = {"Haiku seeds (157)": [("Haiku, cumulative display", 0.0033, -0.0049, 0.0112),
                             ("Haiku, segmented display", 0.045, 0.032, 0.057),
                             ("Greedy learner", -0.0151, None, None), ("Thompson learner", -0.0235, None, None),
                             ("Change-aware learner", -0.0168, None, None)],
       "Terra seeds (20)": [("Terra, cumulative display", 0.023, -0.014, 0.060),
                            ("Terra, segmented display", 0.013, -0.017, 0.043),
                            ("Greedy learner", -0.0208, None, None), ("Thompson learner", -0.0189, None, None),
                            ("Change-aware learner", -0.0160, None, None)]}


def figure2(out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharex=True)
    for k, (ax, (title, items)) in enumerate(zip(axes, PSI.items())):
        ys = list(range(len(items)))[::-1]
        for y, (lab, est, lo, hi) in zip(ys, items):
            lm = "display" in lab
            c = BLUE if lm else INK2
            if lo is not None:
                ax.plot([lo, hi], [y, y], color=c, linewidth=1.6, solid_capstyle="round")
            ax.plot(est, y, "o" if lm else "D", color=c, markersize=6 if lm else 5, markeredgecolor="white",
                    markeredgewidth=0.8)
        ax.set_yticks(ys)
        ax.set_yticklabels([x[0] for x in items])
        ax.axvline(0, color=INK2, linewidth=0.6)
        ax.set_title(title, color=INK)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_xlabel("Interaction, ψ$_{SR}$")
        ax.set_xlim(-0.04, 0.07)
        _letter(ax, "AB"[k])
    fig.tight_layout(w_pad=1.5)
    _save(fig, out, "figure3")


def figure3(out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharex=True)
    for k, (ax, (title, items)) in enumerate(zip(axes, FIG2.items())):
        ys = list(range(len(items)))[::-1]
        for y, (lab, est, lo, hi) in zip(ys, items):
            c = BLUE if "display" in lab else INK2
            ax.plot([lo, hi], [y, y], color=c, linewidth=1.6, solid_capstyle="round")
            ax.plot(est, y, "o", color=c, markersize=6, markeredgecolor="white", markeredgewidth=0.8)
        ax.set_yticks(ys)
        ax.set_yticklabels([x[0] for x in items])
        ax.axvline(0, color=INK2, linewidth=0.6)
        ax.set_title(title, color=INK)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_xlabel("Still underestimated, S − R")
        _letter(ax, "AB"[k])
    fig.tight_layout(w_pad=1.5)
    _save(fig, out, "figure2")


def figure4(out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
    w = 0.34
    for k, (ax, (title, d)) in enumerate(zip(axes, FIG3.items())):
        for i, reg in enumerate(("S", "R")):
            ch, lo, hi, top = d[reg]
            ax.bar(i - w / 2 - 0.01, top, w, color=LIGHT, edgecolor=DARK, linewidth=0.6,
                   label="F among stated top three" if i == 0 else None)
            ax.bar(i + w / 2 + 0.01, ch, w, color=DARK, label="F chosen" if i == 0 else None)
            ax.plot([i + w / 2 + 0.01] * 2, [lo, hi], color=INK, linewidth=1.0)
            ax.text(i - w / 2 - 0.01, top + 0.02, f"{top:.3f}", ha="center", fontsize=9, color=INK)
            ax.text(i + w / 2 + 0.01, hi + 0.02, f"{ch:.3f}", ha="center", fontsize=9, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Selective", "Random"])
        ax.set_ylim(0, 1)
        ax.set_title(title, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        _letter(ax, "AB"[k])
    axes[0].set_ylabel("Share of analysts, round 21")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, out, "figure4")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    figure1(out, ROOT / "analysis" / "manuscript_figures" / "figure1_series.csv")
    figure2(out)
    figure3(out)
    figure4(out)
