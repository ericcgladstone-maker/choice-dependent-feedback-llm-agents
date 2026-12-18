"""Draw manuscript Figures 1 to 4, third layout (decision log 10.102). Descriptive rendering only. No model calls,
no estimation.

  Figure 1 (new): schematic of the task, the two feedback rules and the two record displays. The record strings are
           the examples printed in the main text and in Section S7.
  Figure 2: per-round excess share of F (the second layout's Figure 1), with the learners grouped as panel E so that
           panel letters do not coincide with the symbols F and G.
  Figure 3: the interaction psi_SR by configuration and display, with the learners (second layout's Figure 3), plus
           panel C, the fixed-history replay (Section S3.5).
  Figure 4: stated evaluation and choice at round 21 (second layout's Figure 4).
The underestimate figure of the earlier layouts is no longer a main-text figure. Its values are tabulated in S4.

Usage: python3 scripts/manuscript_figures_v3.py OUT_DIR
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manuscript_figures_v2 as v2  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

plt = v2.plt
BLUE, ORANGE, INK, INK2, GRID = v2.BLUE, v2.ORANGE, v2.INK, v2.INK2, v2.GRID


def figure1(out: Path):
    fig = plt.figure(figsize=(7.2, 3.9))
    ax = fig.add_axes([0.02, 0.0, 0.96, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(8, 60)
    ax.axis("off")
    x0, x1 = 8, 98

    def X(r):  # left edge of round r
        return x0 + (r - 1) * (x1 - x0) / 36

    phases = [(1, 9, "Rounds 1 to 8", "F 0.95, others 0.70", "All checks shown", "#dbe9f8"),
              (9, 21, "Rounds 9 to 20", "Every instrument 0.70", "Checks shown under one of two rules", "#efefef"),
              (21, 37, "Rounds 21 to 36", "A different peer rises to 0.85", "Same rule continues", "#fbe3d6")]
    for a, b, h, l1, l2, col in phases:
        ax.add_patch(Rectangle((X(a), 40), X(b) - X(a), 12, facecolor=col, edgecolor="white", linewidth=1.5))
        cx = (X(a) + X(b)) / 2
        ax.text(cx, 49.3, h, ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK)
        ax.text(cx, 45.8, l1, ha="center", va="center", fontsize=8.5, color=INK)
        ax.text(cx, 42.6, l2, ha="center", va="center", fontsize=8.5, color=INK2)
    for r, lab, ha, dx in ((9, "Beliefs probed. New feedback rule announced.\nEnd of F's advantage not announced.", "left", 0.6),
                           (21, "Beliefs probed", "left", 0.6)):
        ax.plot([X(r)] * 2, [38.5, 56.5], color=INK, linewidth=1.0)
        ax.text(X(r) + dx, 53.3, lab, ha=ha, va="bottom", fontsize=8, color=INK, linespacing=1.15,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.annotate("", xy=(X(21), 37.6), xytext=(X(10), 37.6),
                arrowprops=dict(arrowstyle="<->", color=INK2, linewidth=0.8))
    ax.text((X(10) + X(21)) / 2, 35.6, "Reliance on F measured, rounds 10 to 20", ha="center", va="center",
            fontsize=8.5, color=INK2)
    ax.text(x0 - 2, 46, "A", fontsize=12, fontweight="bold", ha="right", va="center", color=INK)
    ax.text(X(37), 35.6, "Placebo history: F is 0.70 throughout, only a label",
            ha="right", va="center", fontsize=8, color=INK2, style="italic")

    # B: feedback rules
    ax.text(x0 - 2, 27, "B", fontsize=12, fontweight="bold", ha="right", va="center", color=INK)
    for k, (title, body, col) in enumerate((
            ("Selective feedback", "An analyst sees checks on the\n3 peers it consulted that round", BLUE),
            ("Random feedback", "An analyst sees checks on\n3 peers drawn at random", ORANGE))):
        bx = x0 + k * 23.5
        ax.add_patch(FancyBboxPatch((bx, 19.5), 21, 12.5, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    facecolor="white", edgecolor=col, linewidth=1.4))
        ax.text(bx + 10.5, 29.2, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK)
        ax.text(bx + 10.5, 23.6, body, ha="center", va="center", fontsize=8.3, color=INK, linespacing=1.2)
    ax.text(x0 + 1, 16.6, "Same number of checks under both rules", fontsize=8, color=INK2, ha="left")

    # C: displays
    cx0 = 57
    ax.text(cx0 - 2, 27, "C", fontsize=12, fontweight="bold", ha="right", va="center", color=INK)
    ax.text(cx0, 31.0, "One peer's record at round 12 (1 correct, 0 incorrect, . not shown)", fontsize=8.3,
            color=INK2, ha="left")
    ax.text(cx0, 26.6, "Cumulative display", fontsize=9.5, fontweight="bold", color=INK, ha="left")
    ax.text(cx0, 23.4, "WY 11011111100 (8/11)", fontsize=8.6, family="monospace", color=INK, ha="left")
    ax.text(cx0, 18.6, "Segmented display", fontsize=9.5, fontweight="bold", color=INK, ha="left")
    ax.text(cx0, 15.4, "WY 11011111100 (rounds 1-8: 7 of 8 | rounds 9-11: 1 of 3)", fontsize=7.6,
            family="monospace", color=INK, ha="left")
    ax.text(cx0, 11.0, "Same checks. The segmented display prints the counts\nbefore and after round 9 separately.",
            fontsize=8, color=INK2, ha="left", linespacing=1.2)
    v2._save(fig, out, "figure1")


def figure2(out: Path, csv_path: Path):
    rows = list(csv.DictReader(open(csv_path)))
    panels = [("haiku", "llm", "session", "Haiku, cumulative display", "A"),
              ("haiku", "llm", "phase", "Haiku, segmented display", "B"),
              ("terra", "llm", "session", "Terra, cumulative display", "C"),
              ("terra", "llm", "phase", "Terra, segmented display", "D"),
              ("haiku", "greedy", "both", "Greedy learner", "E"),
              ("haiku", "thompson", "both", "Thompson learner", ""),
              ("haiku", "change_aware_h20", "both", "Change-aware learner", "")]
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.6), sharey=True)
    axes = list(axs.flat)
    style = {"W4": (BLUE, "-"), "W5": (ORANGE, "-"), "W1": (BLUE, ":"), "W2": (ORANGE, ":")}
    for k, (ax, (fam, ag, ta, title, letter)) in enumerate(zip(axes, panels)):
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
        if letter:
            v2._letter(ax, letter)
    for ax in (axs[0, 0], axs[1, 0]):
        ax.set_ylabel("Excess share of F")
    leg = axes[7]
    leg.axis("off")
    h = [Line2D([0], [0], color=BLUE, lw=1.6), Line2D([0], [0], color=ORANGE, lw=1.6),
         Line2D([0], [0], color=BLUE, lw=1.3, ls=":"), Line2D([0], [0], color=ORANGE, lw=1.3, ls=":")]
    leg.legend(h, ["Advantage, selective", "Advantage, random", "Placebo, selective", "Placebo, random"],
               loc="center", frameon=False, handlelength=2.4)
    fig.tight_layout(h_pad=1.2, w_pad=0.6)
    v2._save(fig, out, "figure2")


# Fixed-history replay, Section S3.5: change in the probability of choosing F when a recorded cumulative-display
# history is shown again in the segmented display (Haiku, seeds 1 to 10).
REPLAY = [("Histories from selective feedback", -0.050, -0.094, -0.012),
          ("Histories from random feedback", -0.170, -0.249, -0.083)]


def figure3(out: Path):
    fig = plt.figure(figsize=(7.2, 4.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 0.75], hspace=0.75, wspace=0.75)
    for k, (title, items) in enumerate(v2.PSI.items()):
        ax = fig.add_subplot(gs[0, k])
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
        v2._letter(ax, "AB"[k])
    ax = fig.add_subplot(gs[1, :])
    ys = [1, 0]
    for y, (lab, est, lo, hi) in zip(ys, REPLAY):
        ax.plot([lo, hi], [y, y], color=INK, linewidth=1.6, solid_capstyle="round")
        ax.plot(est, y, "o", color=INK, markersize=6, markeredgecolor="white", markeredgewidth=0.8)
    ax.set_yticks(ys)
    ax.set_yticklabels([x[0] for x in REPLAY])
    ax.set_ylim(-0.6, 1.6)
    ax.axvline(0, color=INK2, linewidth=0.6)
    ax.set_xlim(-0.3, 0.05)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_xlabel("Change in probability of choosing F when the same history is shown segmented")
    ax.set_title("Haiku, recorded histories shown again (seeds 1 to 10)", color=INK)
    ax.text(-0.075, 1.12, "C", transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="right")
    v2._save(fig, out, "figure3")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    figure1(out)
    figure2(out, v2.ROOT / "analysis" / "manuscript_figures" / "figure1_series.csv")
    figure3(out)
    v2.figure4(out)
