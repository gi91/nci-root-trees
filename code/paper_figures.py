"""Reading figures added to the manuscript (they display numbers already in the result files; no new estimation).

  fig_scheme.png       the two-block example after the exact-copy proposition: exact copies of a weaker predictor and the NCI root
  fig_sim_copies.png   Table 1 as a dot plot (controlled duplication experiment)
  fig_stumps.png       Table 2 by target: distribution across the 125 targets of root changes and relative stump MSE
  fig_fred_copies.png  Table 3 as a dot plot (ten-copy FRED-MD experiments)

Usage: python code/paper_figures.py RESULTS_DIR OUTPUT_DIR
RESULTS_DIR holds redundancy_simulation_summary.csv, stump_by_target.csv and redundancy_summary.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch

INK, GREY, FOC = "#3a3a3a", "#9a9a9a", "#c2410c"
RULES = ["CART", "Marginal", "NCI", "NCI-D", "Filtered", "Filtered-D", "Balanced NCI"]
LABEL = {"CART": "CART", "Marginal": "Marg.", "NCI": "NCI", "NCI-D": "NCI-D", "Filtered": "Filt.",
         "Filtered-D": "Filt.-D", "Balanced NCI": "Bal."}
DESIGN = {"base": ("Original", INK, "o"), "exact": ("Exact copies", FOC, "s"), "near": ("Near copies", "#2563a6", "D")}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})


def letter(ax, s, dx=-0.12, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def fig_scheme(out):
    """Population example: two independent blocks of four predictors, loading 0.75, outcome coefficients 1 and 0.65.
    NCI scores in units of the squared association of a strong-block predictor (exact-copy proposition)."""
    lam2, a1, a2 = 0.75 ** 2, 1.0, 0.65
    s1, s2, add = a1 * 3 * lam2 * a1, a2 * 3 * lam2 * a2, a2 ** 2
    m = np.arange(0, 6)
    fig = plt.figure(figsize=(7.2, 2.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.4, 1.0, 0.95], wspace=0.34)
    ax = fig.add_subplot(gs[0]); ax.axis("off"); ax.set_xlim(-0.3, 4.6); ax.set_ylim(-0.9, 3.6); ax.set_aspect("equal")
    p1 = {i: (0.35 + 1.0 * (i % 2), 2.5 - 1.0 * (i // 2)) for i in range(4)}
    p2 = {i: (2.85 + 1.0 * (i % 2), 2.5 - 1.0 * (i // 2)) for i in range(4)}
    cp = [(2.25, 0.15), (2.85, 0.0), (3.45, 0.15)]
    for P in (p1, p2):
        for i in range(4):
            for j in range(i + 1, 4):
                ax.plot(*zip(P[i], P[j]), color=GREY, lw=1.0, zorder=1)
    for c in cp:
        ax.plot(*zip(p2[2], c), color=FOC, lw=1.4, ls=(0, (2, 1.5)), zorder=1)
    for i in range(4):
        ax.add_patch(Circle(p1[i], 0.3, fc="#e7e5e4", ec=INK, lw=1.0, zorder=3))
        ax.text(*p1[i], f"$x_{i+1}$", ha="center", va="center", fontsize=8, zorder=4)
        ax.add_patch(Circle(p2[i], 0.3, fc="#f4f4f4", ec=INK, lw=1.0, zorder=3))
        ax.text(*p2[i], "$x_{%d}$" % {2: 5, 0: 6, 1: 7, 3: 8}[i], ha="center", va="center", fontsize=8, zorder=4)
    for c in cp:
        ax.add_patch(Circle(c, 0.16, fc="white", ec=FOC, lw=1.2, ls="--", zorder=3))
    ax.text(2.85, -0.55, "three exact copies of $x_5$", ha="center", va="center", fontsize=7, color=FOC)
    ax.text(0.85, 3.2, "$|r_j|=1$", ha="center", fontsize=7.5)
    ax.text(3.35, 3.2, "$|r_j|=0.65$", ha="center", fontsize=7.5)
    ax.set_title("Two blocks of four predictors", pad=6)
    letter(ax, "a", dx=-0.06, dy=1.13)

    b = fig.add_subplot(gs[1])
    b.plot(m, np.full(m.shape, s1), color=INK, lw=1.6, marker="o", ms=3.5, label="NCI score, block 1")
    b.plot(m, s2 + m * add, color=FOC, lw=1.6, marker="s", ms=3.5, label="NCI score, copied $x_5$")
    b.plot(m, np.full(m.shape, s2), color=FOC, lw=1.0, ls=":", label="after deduplication")
    mstar = (s1 - s2) / add
    b.axvline(mstar, color=GREY, lw=0.8, ls="--")
    b.text(mstar + 0.08, 0.35, f"reversal at\n$m>{mstar:.2f}$", fontsize=7, color="#6b6b6b")
    b.set_xlabel("exact copies $m$"); b.set_ylabel("NCI score (units of $a_1^2$)")
    b.set_ylim(0, 3.7); b.set_xticks(m)
    b.legend(loc="upper left", fontsize=7, handlelength=1.6)
    b.set_title("NCI ranking scores", pad=8)
    letter(b, "b", dx=-0.25, dy=1.06)

    c = fig.add_subplot(gs[2]); c.axis("off"); c.set_xlim(0, 1); c.set_ylim(0, 1)
    rows = [("Marginal", "block 1 (|r| unchanged)", INK), ("NCI", "block 2 once $m\\geq3$", FOC),
            ("NCI-D", "block 1 (copies removed)", INK), ("Balanced", "block 1 (copies removed first)", INK)]
    c.text(0.0, 0.95, "Population root with $m=3$ exact copies", fontsize=8, fontweight="bold", va="top")
    for k, (rule, res, col) in enumerate(rows):
        y = 0.76 - 0.19 * k
        c.text(0.0, y, rule, fontsize=8, va="center")
        c.add_patch(FancyArrowPatch((0.41, y), (0.49, y), arrowstyle="-|>", mutation_scale=7, color=GREY, lw=0.8))
        c.text(0.52, y, res, fontsize=7.5, va="center", color=col)
    letter(c, "c", dx=-0.04, dy=1.06)
    fig.savefig(out); plt.close(fig)


def fig_sim_copies(res, out):
    d = pd.read_csv(res / "redundancy_simulation_summary.csv")
    d = d[d.copies.isin([0, 10])]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True, gridspec_kw=dict(wspace=0.08))
    x = np.arange(len(RULES))
    for ax, n in zip(axs, (60, 120)):
        for k, (kind, (lab, col, mk)) in enumerate(DESIGN.items()):
            for serial, fill in ((0.0, True), (0.5, False)):
                g = d[(d.window == n) & (d.kind == kind) & (d.serial == serial)].set_index("method").reindex(RULES)
                off = (k - 1) * 0.22 + (0.07 if serial else -0.07)
                ax.scatter(x + off, g.strong_block, marker=mk, s=22, color=col if fill else "white", edgecolors=col, lw=1.0, zorder=3)
        ax.set_xticks(x); ax.set_xticklabels([LABEL[r] for r in RULES], rotation=0)
        ax.set_ylim(0, 1.04); ax.grid(axis="y", color="#ececec", lw=0.6); ax.set_title(f"$n={n}$ training observations")
        ax.axhline(0.5, color=GREY, lw=0.6, ls=":")
    axs[0].set_ylabel("share selecting the stronger block")
    h = [Line2D([], [], marker=mk, ls="", color=col, label=lab) for lab, col, mk in DESIGN.values()]
    h += [Line2D([], [], marker="o", ls="", color=GREY, label="i.i.d."), Line2D([], [], marker="o", ls="", mfc="white", color=GREY, label="AR(1), 0.5")]
    fig.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07))
    letter(axs[0], "a", dx=-0.14); letter(axs[1], "b", dx=-0.04)
    fig.savefig(out); plt.close(fig)


def fig_stumps(res, out):
    d = pd.read_csv(res / "stump_by_target.csv")
    d = d[d["sample"] == "main"]
    rules = ["CART", "Marginal", "NCI", "Filtered", "Balanced NCI"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.28))
    for ax, col, ylab, ref in ((axs[0], "switch_rate", "share of months the root changes", None),
                               (axs[1], "stump_rel", "stump MSE relative to marginal", 1.0)):
        for k, n in enumerate((60, 120)):
            data = [d[(d.window == n) & (d.method == r)][col].values for r in rules]
            pos = np.arange(len(rules)) + (k - 0.5) * 0.36
            bp = ax.boxplot(data, positions=pos, widths=0.3, whis=(10, 90), showfliers=False, patch_artist=True,
                            medianprops=dict(color="white" if n == 60 else INK, lw=1.4))
            for patch in bp["boxes"]:
                patch.set(facecolor=INK if n == 60 else "#d4d4d4", edgecolor=INK, lw=0.7)
            for w in bp["whiskers"] + bp["caps"]:
                w.set(color=INK, lw=0.7)
        if ref:
            ax.axhline(ref, color=FOC, lw=0.8, ls="--")
        ax.set_xticks(range(len(rules))); ax.set_xticklabels([LABEL[r] for r in rules])
        ax.set_ylabel(ylab); ax.grid(axis="y", color="#ececec", lw=0.6)
    axs[1].set_ylim(0.8, 1.35)
    h = [plt.Rectangle((0, 0), 1, 1, fc=INK, ec=INK, label="60-month windows"),
         plt.Rectangle((0, 0), 1, 1, fc="#d4d4d4", ec=INK, label="120-month windows")]
    fig.legend(handles=h, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    letter(axs[0], "a", dx=-0.2); letter(axs[1], "b", dx=-0.2)
    fig.savefig(out); plt.close(fig)


def fig_fred_copies(res, out):
    d = pd.read_csv(res / "redundancy_summary.csv")
    d = d[(d.copies == 10)]
    designs = [("exact", 1.00, "Exact", FOC, "s"), ("near", 0.99, "Near ($\\rho_0=0.99$)", "#2563a6", "D"),
               ("near", 0.95, "Noisier ($\\rho_0=0.95$)", "#7c9cbf", "^")]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey=True, sharex=True, gridspec_kw=dict(hspace=0.32, wspace=0.06))
    x = np.arange(len(RULES))
    for i, n in enumerate((60, 120)):
        for j, src in enumerate(("PAYEMS", "HOUST")):
            ax = axs[i, j]
            for k, (kind, rho, lab, col, mk) in enumerate(designs):
                g = d[(d.window == n) & (d.source == src) & (d.kind == kind) & (d.nominal_rho == rho)].set_index("method").reindex(RULES)
                ax.scatter(x + (k - 1) * 0.22, 100 * g.group_change, marker=mk, s=22, color=col, zorder=3, label=lab)
            ax.set_title(f"{src}, $n={n}$", pad=8); ax.grid(axis="y", color="#ececec", lw=0.6)
            ax.set_xticks(x); ax.set_xticklabels([LABEL[r] for r in RULES])
            letter(ax, "abcd"[2 * i + j], dx=-0.02, dy=1.08)
        axs[i, 0].set_ylabel("economic-group changes (%)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.savefig(out); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path); ap.add_argument("output", type=Path)
    a = ap.parse_args(); a.output.mkdir(parents=True, exist_ok=True); style()
    fig_scheme(a.output / "fig_scheme.png")
    fig_sim_copies(a.results, a.output / "fig_sim_copies.png")
    fig_stumps(a.results, a.output / "fig_stumps.png")
    fig_fred_copies(a.results, a.output / "fig_fred_copies.png")


if __name__ == "__main__":
    main()
