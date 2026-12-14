"""Regenerate Figs. 3-6 of the revised manuscript as PDF files."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import models as m

C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 7, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "pdf.fonttype": 42,
})
W = 2.75


def fig_budget(out: Path) -> None:
    cs = m.cases()
    stages = ["Raw\nsamples", "Edge\nfeatures", "Local\ndecisions", "Fused\nuplink"]
    fig, ax = plt.subplots(figsize=(W, 2.0))
    x = np.arange(4)
    for i, (c, col) in enumerate(zip(cs, (C1, C2, C3))):
        v = [c.raw_Bpd, c.feat_Bpd, c.dec_Bpd, c.uplink_Bpd]
        bars = ax.bar(x + (i - 1) * 0.26, v, 0.26, color=col, label=c.name)
        ax.text(3 + (i - 1) * 0.26, c.uplink_Bpd * 0.55, str(c.messages), ha="center",
                va="top", color="white", fontsize=6, fontweight="bold")
    ax.axhline(24 * m.SBD_MO, color="k", ls="--", lw=0.8,
               label="24 full 340-B SBD messages/day")
    ax.set_yscale("log"); ax.set_ylim(1e2, 1e14)
    ax.set_xticks(x); ax.set_xticklabels(stages)
    ax.set_ylabel("Data volume (bytes/day)")
    ax.legend(loc="upper right", fontsize=6.5)
    fig.tight_layout(pad=0.3); fig.savefig(out / "fig_budget.pdf"); plt.close(fig)


def fig_fusion(out: Path, seed: int = 1) -> None:
    p = np.logspace(-4, -1, 61)
    fig, ax = plt.subplots(figsize=(W, 2.0))
    ax.loglog(p, p, ":", color="0.3", label="Single sensor")
    rng = np.random.default_rng(seed)
    for b, col in ((0.0, C1), (0.05, C2), (0.2, C3)):
        ax.loglog(p, [m.p_kofn_beta(pi, b) for pi in p], color=col, lw=1.6,
                  label=fr"2-of-3, $\beta={b:g}$")
        for pm in (10**-2.5, 1e-2, 10**-1.5):
            n = 4_000_000
            pc = b * pm; q = (1 - b) * pm / (1 - b * pm)
            common = rng.random(n) < pc
            k = (rng.random((n, 3)) < q).sum(1)
            est = np.mean(common | (k >= 2))
            ax.plot(pm, est, "o", ms=3, mfc="white", mec="k", mew=0.6)
    ax.plot([], [], "o", ms=3, mfc="white", mec="k", mew=0.6, label="Monte Carlo")
    ax.set_xlabel(r"Per-sensor false-alarm probability $p$")
    ax.set_ylabel("Fused false-alarm probability")
    ax.set_ylim(1e-8, 2e-1); ax.legend(loc="lower right", fontsize=6.5)
    fig.tight_layout(pad=0.3); fig.savefig(out / "fig_fusion.pdf"); plt.close(fig)


def fig_subset(out: Path) -> None:
    p = np.logspace(-4, -1, 41)
    b = 0.2
    G, M, T, P = "geo", "mic", "therm", "pir"
    rows = [
        ("2-of-3, independent", lambda x: m.SubsetModel({G: x, M: x, T: x}).fused(m.k_of(2)), C1, "-"),
        (r"2-of-3, $\beta$ on all three (Eq. 2)",
         lambda x: m.SubsetModel({G: x, M: x, T: x}, {(G, M, T): b}).fused(m.k_of(2)), C3, "-"),
        ("2-of-3, symmetric pairwise",
         lambda x: m.SubsetModel({G: x, M: x, T: x}, {(G, M): b/2, (G, T): b/2, (M, T): b/2}).fused(m.k_of(2)), C2, "-"),
        ("2-of-4, two clusters",
         lambda x: m.SubsetModel({G: x, M: x, T: x, P: x}, {(G, M): b, (T, P): b}).fused(m.k_of(2)), "0.45", "--"),
        ("Cross-cluster rule, two clusters",
         lambda x: m.SubsetModel({G: x, M: x, T: x, P: x}, {(G, M): b, (T, P): b}).fused(
             m.cross_cluster((G, M), (T, P))), C4, "-."),
    ]
    fig, ax = plt.subplots(figsize=(W, 2.1))
    ax.loglog(p, p, ":", color="0.3", label="Single sensor")
    for lab, f, col, ls in rows:
        ax.loglog(p, [f(x) for x in p], ls, color=col, lw=1.4, label=lab)
    ax.set_xlabel(r"Per-sensor false-alarm probability $p$")
    ax.set_ylabel("Fused false-alarm probability")
    ax.set_ylim(1e-8, 2e-1); ax.legend(loc="lower right", fontsize=6)
    fig.tight_layout(pad=0.3); fig.savefig(out / "fig_subset.pdf"); plt.close(fig)


def fig_energy(out: Path) -> None:
    n = np.logspace(-1, 3, 81)
    fig, ax = plt.subplots(figsize=(W, 2.1))
    for ts, col, lab in ((6.0, C1, "6-s session (mean)"), (25.0, C2, "25-s session (tail)")):
        md = m.ModemEnergy(t_session_s=ts)
        ax.loglog(n, [m.radio_Wh_per_day(m.messages_per_day(x), md) for x in n], color=col,
                  lw=1.6, label=f"Radio energy, {lab}")
    md = m.ModemEnergy()
    ax.axhline(md.standby_Wh_per_day(), color="0.3", ls=":", lw=1,
               label="Modem left in standby")
    for pw, ls in ((2.0, "--"), (10.0, "-.")):
        node = m.SolarNode(panel_W=pw)
        ax.axhline(0.1 * node.harvest_Wh_per_day(), color=C3, ls=ls, lw=1,
                   label=f"10% of {pw:.0f}-W node harvest")
    ax.set_xlabel("Fused nuisance alarms per day")
    ax.set_ylabel("Energy (Wh/day)")
    sec = ax.secondary_xaxis("top", functions=(lambda x: x / (500 * m.DAY),
                                               lambda y: y * 500 * m.DAY))
    sec.set_xlabel(r"Pipeline fused $P_{\mathrm{FA}}$ per 100-m zone per second", fontsize=7)
    ax.spines["top"].set_visible(True)
    ax.set_ylim(5e-2, 300); ax.legend(loc="upper left", fontsize=5.8, ncol=1)
    fig.tight_layout(pad=0.3); fig.savefig(out / "fig_energy.pdf"); plt.close(fig)


def main(out: str = ".") -> None:
    o = Path(out); o.mkdir(parents=True, exist_ok=True)
    fig_budget(o); fig_fusion(o); fig_subset(o); fig_energy(o)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
