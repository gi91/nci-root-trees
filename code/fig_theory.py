"""Figure 1 of the manuscript (fig_theory.png): standardised local separation of the NCI and filtered rules
relative to marginal correlation (Theorem 1), with finite-p delta-method values (Proposition 3).

Curves: closed forms of Theorem 1, ratios 2*sqrt((1+q)/(4+q)) and sqrt(1+q), q = E/B.
Markers: delta-method ratios for p = 20 and p = 80 equally loaded predictors (Proposition 3, part ii):
  e_s = (d/d lambda_a) d_{s,ab} / sqrt(V_{s,ab}), with V from the Gaussian asymptotic covariance of the
  sample correlations (Steiger and Hakstian, 1982); filtered rule with K = 1 and zero residual coefficient.
Usage: python code/fig_theory.py OUTPUT.png
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, FOC = "#3a3a3a", "#c2410c"


def ratios_closed(kappa, lam):
    B = (1 - lam ** 2) ** 2 * (2 - lam ** 2) / lam ** 2
    E = 2 * (1 - kappa ** 2) * (1 - lam ** 2) / (kappa ** 2 * lam ** 2)
    q = E / B
    return 2 * np.sqrt((1 + q) / (4 + q)), np.sqrt(1 + q)


def acov_corr(P, idx):
    """Asymptotic covariance of sqrt(n)(r - rho) for the correlations listed in idx (pairs), Gaussian data."""
    i, j = idx[:, 0][:, None], idx[:, 1][:, None]
    k, l = idx[:, 0][None, :], idx[:, 1][None, :]
    r = P
    return (0.5 * r[i, j] * r[k, l] * (r[i, k] ** 2 + r[i, l] ** 2 + r[j, k] ** 2 + r[j, l] ** 2)
            + r[i, k] * r[j, l] + r[i, l] * r[j, k]
            - r[i, j] * r[i, k] * r[i, l] - r[j, i] * r[j, k] * r[j, l]
            - r[k, i] * r[k, j] * r[k, l] - r[l, i] * r[l, j] * r[l, k])


def scores(P, p):
    """Log-score differences d_{s,ab} for a = 0, b = 1 (marginal, NCI, filtered K = 1, a_hat = 0)."""
    R, ry = P[:p, :p], np.abs(P[:p, p])
    M = np.abs(R.copy()); np.fill_diagonal(M, 0)
    nci = ry * (M @ ry)
    w, V = np.linalg.eigh(R); u = np.abs(V[:, -1])
    return np.array([np.log(ry[0] / ry[1]), np.log(nci[0] / nci[1]), np.log(u[0] / u[1])])


def delta_ratios(kappa, lam, p, h=1e-6):
    m = p + 1
    idx = np.array([(a, b) for a in range(m) for b in range(a + 1, m)])
    load = np.full(p, lam)
    P = np.eye(m)
    P[:p, :p] = np.outer(load, load); np.fill_diagonal(P, 1.0)
    P[:p, p] = P[p, :p] = kappa * load
    G = np.zeros((len(idx), 3))
    for t, (a, b) in enumerate(idx):
        Pp, Pm = P.copy(), P.copy()
        Pp[a, b] = Pp[b, a] = P[a, b] + h; Pm[a, b] = Pm[b, a] = P[a, b] - h
        G[t] = (scores(Pp, p) - scores(Pm, p)) / (2 * h)
    # direction of the local alternative: d rho / d lambda_a for predictor a = 0
    drho = np.zeros(len(idx))
    for t, (a, b) in enumerate(idx):
        if a == 0 and b < p:
            drho[t] = load[b]
        elif a == 0 and b == p:
            drho[t] = kappa
    Om = acov_corr(P, idx)
    sig = G.T @ drho
    var = np.einsum("ts,tu,us->s", G, Om, G)
    e = sig / np.sqrt(var)
    return e[1] / e[0], e[2] / e[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("destination")
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.28))
    kappa = np.linspace(0.05, 0.995, 400)
    styles = {0.6: ":", 0.85: "--", 0.95: "-"}
    for lam, ls in styles.items():
        rn, rf = ratios_closed(kappa, lam)
        axes[0].plot(kappa, rn, ls=ls, color=INK, lw=1.4, label=rf"$\lambda={lam}$")
        axes[1].plot(kappa, rf, ls=ls, color=FOC, lw=1.4)
    for lam in (0.6, 0.85):
        for p, mk in ((20, "o"), (80, "x")):
            pts = np.array([delta_ratios(k, lam, p) for k in (0.3, 0.6, 0.9)])
            kw = dict(color="#9a9a9a", s=26, zorder=4, lw=1.2)
            if mk == "o":
                kw.update(facecolors="none", edgecolors="#9a9a9a")
            lab = f"p = {p} (delta method)" if lam == 0.6 else None
            axes[0].scatter((0.3, 0.6, 0.9), pts[:, 0], marker=mk, label=lab, **kw)
            axes[1].scatter((0.3, 0.6, 0.9), pts[:, 1], marker=mk, **kw)
    for ax, title, letter in ((axes[0], "NCI / marginal", "a"), (axes[1], "Filtered / marginal", "b")):
        ax.axhline(1, color="#9a9a9a", lw=0.8)
        ax.set_xlabel(r"$\kappa=\mathrm{corr}(f,y)$"); ax.set_title(title)
        ax.text(-0.16, 1.03, letter, transform=ax.transAxes, fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Efficiency ratio")
    axes[1].set_yscale("log", base=2)
    axes[1].set_yticks([1, 2, 4, 8, 16, 32]); axes[1].set_yticklabels(["1", "2", "4", "8", "16", "32"])
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.savefig(args.destination)


if __name__ == "__main__":
    main()
