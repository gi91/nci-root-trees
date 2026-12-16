"""Draw the local separation ratios for the one-factor Pearson theorem."""

import argparse

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination")
    args = parser.parse_args()
    loading = (0.50, 0.70, 0.90)
    colours = ("#245478", "#9b410b", "#26745b")
    kappa = np.linspace(.21, .998, 400)
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "font.family": "DejaVu Serif"})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1), layout="constrained")
    for lam, colour in zip(loading, colours):
        q = 2 * (1 - kappa ** 2) / (kappa ** 2 * (1 - lam ** 2) * (2 - lam ** 2))
        axes[0].plot(kappa, 2 * np.sqrt((1 + q) / (4 + q)), color=colour, lw=2)
        axes[1].plot(kappa, np.sqrt(1 + q), color=colour, lw=2, label=rf"$\lambda={lam:.2f}$")
    for ax, title in zip(axes, ("NCI / marginal", "Filtered / marginal")):
        ax.set_title(title, fontsize=11, loc="left")
        ax.axhline(1, color="#7b7b7b", lw=.8, linestyle="--")
        ax.set_xlabel(r"Outcome–factor correlation $\kappa$")
        ax.set_xlim(.2, 1)
        ax.grid(axis="y", color="#e4e6e9", linewidth=.7)
    axes[0].set_ylabel("Relative local separation")
    axes[0].set_ylim(.98, 2.035)
    axes[1].set_yscale("log")
    axes[1].set_yticks([1, 2, 4, 8, 16], labels=["1", "2", "4", "8", "16"])
    axes[1].legend(frameon=False, loc="upper right")
    fig.savefig(args.destination, format="pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
