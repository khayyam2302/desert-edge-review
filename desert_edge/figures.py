"""Regenerate the analytical figures of the manuscript as PDF (and PNG) files."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patheffects as pe

from . import models as m

# Palette shared with the manuscript schematics (navy, orange, teal, gold).
C1, C2, C3, C4 = "#1f5fa8", "#d2561f", "#13856a", "#b8860b"
GRID = "#d9d9d9"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.which": "major", "grid.color": GRID, "grid.linewidth": 0.4,
    "axes.axisbelow": True, "legend.frameon": False, "xtick.major.width": 0.7,
    "ytick.major.width": 0.7, "xtick.direction": "out", "ytick.direction": "out",
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
W = 3.5


def _logticks(ax, axis="y"):
    from matplotlib.ticker import LogLocator, LogFormatterMathtext
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(LogLocator(base=10, numticks=12))
    a.set_major_formatter(LogFormatterMathtext())
    a.set_minor_locator(LogLocator(base=10, subs=(), numticks=12))


def fig_budget(out: Path) -> None:
    cs = m.cases()
    stages = ["Raw\nsamples", "Edge\nfeatures", "Local\ndecisions", "Fused\nuplink"]
    fig, ax = plt.subplots(figsize=(W, 2.45))
    x = np.arange(4)
    hatches = ("", "////", "....")
    names = ("Pipeline DAS (50 km)", "Perimeter node", "Highway SHM node")
    for i, (c, col, h, nm) in enumerate(zip(cs, (C1, C2, C3), hatches, names)):
        v = [c.raw_Bpd, c.feat_Bpd, c.dec_Bpd, c.uplink_Bpd]
        ax.bar(x + (i - 1) * 0.27, v, 0.25, color=col, edgecolor="white", linewidth=0.4,
               hatch=h, label=nm, zorder=3)
        ax.text(3 + (i - 1) * 0.27, 1.5e2, f"{c.messages}", ha="center",
                va="bottom", color="white", fontsize=7, fontweight="bold", zorder=4,
                path_effects=[pe.withStroke(linewidth=1.6, foreground=col)])
    lim = 24 * m.SBD_MO
    ax.axhline(lim, color="0.25", ls="--", lw=0.9, zorder=2)
    ax.text(3.0, lim * 2.0, "24 SBD\nmessages/day", fontsize=7, color="0.25", va="bottom", ha="center")
    ax.annotate("", xy=(3.62, 1.2e3), xytext=(3.62, 8.6e12),
                arrowprops=dict(arrowstyle="<->", color="0.35", lw=0.7))
    ax.text(3.68, 3e7, "$2.2\\times10^{5}$\nto\n$4.2\\times10^{9}$\nreduction", fontsize=7,
            color="0.25", va="center", ha="left")
    ax.set_yscale("log"); ax.set_ylim(1e2, 1e15); _logticks(ax)
    ax.set_xlim(-0.55, 4.25)
    ax.set_xticks(x); ax.set_xticklabels(stages)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Data volume (bytes/day)")
    ax.legend(loc="upper right", ncol=1, handlelength=1.4, borderaxespad=0.2)
    fig.savefig(out / "fig_budget.pdf"); fig.savefig(out / "fig_budget.png", dpi=300); plt.close(fig)


def fig_fusion(out: Path, seed: int = 1) -> None:
    p = np.logspace(-4, -1, 61)
    fig, ax = plt.subplots(figsize=(W, 2.45))
    ax.loglog(p, p, color="0.45", lw=1.0, ls=(0, (1, 1.5)), label="Single sensor")
    rng = np.random.default_rng(seed)
    styles = ((0.0, C1, "-"), (0.05, C2, "--"), (0.2, C3, "-."))
    curves = {}
    for b, col, ls in styles:
        y = np.array([m.p_kofn_beta(pi, b) for pi in p]); curves[b] = y
        ax.loglog(p, y, ls, color=col, lw=1.6, label=fr"2-of-3 voting, $\beta={b:g}$")
        for pm in (10**-2.5, 1e-2, 10**-1.5):
            n = 4_000_000
            pc = b * pm; q = (1 - b) * pm / (1 - b * pm)
            common = rng.random(n) < pc
            k = (rng.random((n, 3)) < q).sum(1)
            est = np.mean(common | (k >= 2))
            ax.plot(pm, est, "o", ms=3.4, mfc="white", mec="k", mew=0.7, zorder=5)
    ax.fill_between(p, curves[0.0], curves[0.2], color=C3, alpha=0.08, lw=0)
    ax.plot([], [], "o", ms=3.4, mfc="white", mec="k", mew=0.7, label="Monte Carlo check")
    ax.annotate("common-cause floor\n$P \\approx \\beta p$", xy=(2e-4, 0.2 * 2e-4), xytext=(1.3e-4, 2e-3),
                fontsize=7, color=C3, arrowprops=dict(arrowstyle="-|>", color=C3, lw=0.7))
    ax.set_xlabel(r"Per-sensor false alarm probability $p$")
    ax.set_ylabel("Fused false alarm probability")
    ax.set_ylim(1e-8, 3e-1); ax.set_xlim(8e-5, 1.2e-1); _logticks(ax); _logticks(ax, "x")
    ax.legend(loc="lower right", handlelength=2.2)
    fig.savefig(out / "fig_fusion.pdf"); fig.savefig(out / "fig_fusion.png", dpi=300); plt.close(fig)


def fig_subset(out: Path) -> None:
    p = np.logspace(-4, -1, 41)
    b = 0.2
    G, M, T, P = "geo", "mic", "therm", "pir"
    rows = [
        ("2-of-3, independent", lambda x: m.SubsetModel({G: x, M: x, T: x}).fused(m.k_of(2)), C1, "-"),
        (r"2-of-3, $\beta$ on all three",
         lambda x: m.SubsetModel({G: x, M: x, T: x}, {(G, M, T): b}).fused(m.k_of(2)), C3, "-."),
        ("2-of-3, symmetric pairwise",
         lambda x: m.SubsetModel({G: x, M: x, T: x}, {(G, M): b/2, (G, T): b/2, (M, T): b/2}).fused(m.k_of(2)), C2, "--"),
        ("2-of-4, two clusters",
         lambda x: m.SubsetModel({G: x, M: x, T: x, P: x}, {(G, M): b, (T, P): b}).fused(m.k_of(2)), "0.4", (0, (5, 1.5, 1, 1.5, 1, 1.5))),
        ("Cross-cluster rule",
         lambda x: m.SubsetModel({G: x, M: x, T: x, P: x}, {(G, M): b, (T, P): b}).fused(
             m.cross_cluster((G, M), (T, P))), C4, "-"),
    ]
    fig, ax = plt.subplots(figsize=(W, 2.9))
    ax.loglog(p, p, color="0.45", lw=1.0, ls=(0, (1, 1.5)), label="Single sensor")
    for lab, f, col, ls in rows:
        cross = lab.startswith("Cross")
        ax.loglog(p, [f(x) for x in p], ls=ls, color=col, lw=2.6 if cross else 1.2,
                  label=lab, zorder=2 if cross else 3)
    ax.set_xlabel(r"Per-sensor false alarm probability $p$")
    ax.set_ylabel("Fused false alarm probability")
    ax.set_ylim(1e-8, 3e-1); ax.set_xlim(8e-5, 1.2e-1); _logticks(ax); _logticks(ax, "x")
    ax.legend(loc="upper center", ncol=2, handlelength=2.4, fontsize=7, columnspacing=0.8,
              bbox_to_anchor=(0.45, -0.2))
    ax.text(0.09, 1.5e-8, r"all clusters: $\beta=0.2$", fontsize=7, color="0.25", ha="right")
    fig.savefig(out / "fig_subset.pdf"); fig.savefig(out / "fig_subset.png", dpi=300); plt.close(fig)


def fig_energy(out: Path) -> None:
    n = np.logspace(-1, 3, 81)
    fig, ax = plt.subplots(figsize=(W, 2.6))
    md6 = m.ModemEnergy(t_session_s=6.0); md25 = m.ModemEnergy(t_session_s=25.0)
    e6 = np.array([m.radio_Wh_per_day(m.messages_per_day(x), md6) for x in n])
    e25 = np.array([m.radio_Wh_per_day(m.messages_per_day(x), md25) for x in n])
    ax.fill_between(n, e6, e25, color=C1, alpha=0.12, lw=0)
    ax.loglog(n, e6, color=C1, lw=1.6, label="Radio, 6-s sessions (mean)")
    ax.loglog(n, e25, color=C1, lw=1.6, ls="--", label="Radio, 25-s sessions (tail)")
    md = m.ModemEnergy()
    ax.axhline(md.standby_Wh_per_day(), color=C2, ls=(0, (1, 1.2)), lw=1.3)
    ax.text(0.12, md.standby_Wh_per_day() * 1.25, "modem left in standby", fontsize=7, color=C2)
    for pw, ls in ((2.0, "-."), (10.0, (0, (6, 2)))):
        node = m.SolarNode(panel_W=pw)
        h = 0.1 * node.harvest_Wh_per_day()
        ax.axhline(h, color=C3, ls=ls, lw=1.1)
        ax.text(0.12, h * (0.62 if pw > 5 else 1.18), f"10% of {pw:.0f}-W node harvest", fontsize=7, color=C3)
    ax.axvspan(50, 140, color=C4, alpha=0.15, lw=0)
    ax.text(84, 0.075, "2-W node\nlimit", fontsize=7, color="#7a5a00", ha="center", va="bottom")
    ax.set_xlabel("Fused nuisance alarms per day")
    ax.set_ylabel("Energy (Wh/day)")
    sec = ax.secondary_xaxis("top", functions=(lambda x: x / (500 * m.DAY),
                                               lambda y: y * 500 * m.DAY))
    sec.set_xlabel(r"Pipeline fused $P_{\mathrm{FA}}$ per zone and second", fontsize=7)
    sec.tick_params(labelsize=7)
    ax.spines["top"].set_visible(True)
    ax.set_ylim(6e-2, 60); ax.set_xlim(0.1, 1000); _logticks(ax); _logticks(ax, "x")
    ax.legend(loc="upper left", handlelength=2.2)
    fig.savefig(out / "fig_energy.pdf"); fig.savefig(out / "fig_energy.png", dpi=300); plt.close(fig)


def fig_thermal(out: Path) -> None:
    """Enclosure temperature over a summer and a winter day, with charge limits."""
    t = np.arange(0, 24.01, 0.1)
    fig, ax = plt.subplots(figsize=(W, 2.9))
    def prof(season, dT):
        lo, hi = (29.0, 45.0) if season == "summer" else (9.0, 22.0)
        def amb(h):
            if 5 <= h <= 15:
                x = (h - 5) / 10; return lo + (hi - lo) * (1 - np.cos(np.pi * x)) / 2
            x = ((h - 15) % 24) / 14; return hi - (hi - lo) * (1 - np.cos(np.pi * x)) / 2
        G = lambda h: np.sin(np.pi * (h - 6) / 12) if 6 <= h <= 18 else 0.0
        return np.array([amb(h) for h in t]), np.array([amb(h) + dT * G(h) for h in t])
    a_s, e_s = prof("summer", 20.0); _, e_sh = prof("summer", 8.0); a_w, e_w = prof("winter", 20.0)
    ax.axhspan(45, 60, color=C2, alpha=0.08, lw=0)
    ax.axhspan(60, 75, color=C2, alpha=0.16, lw=0)
    ax.axhline(45, color=C2, lw=0.8, ls=(0, (4, 2)))
    ax.axhline(60, color=C2, lw=0.8, ls=(0, (1, 1.2)))
    ax.text(0.3, 46, "Li-ion charge limit, 45 °C", fontsize=7, color="#8a3510", va="bottom")
    ax.text(0.3, 61, "LiFePO$_4$ charge limit, 60 °C", fontsize=7, color="#8a3510", va="bottom")
    ax.plot(t, a_s, color="0.45", lw=1.0, ls=(0, (1, 1.5)), label="Summer ambient air")
    ax.plot(t, e_s, color=C2, lw=1.8, label="Summer enclosure, unshaded")
    ax.plot(t, e_sh, color=C1, lw=1.6, ls="--", label="Summer enclosure, shaded")
    ax.plot(t, e_w, color=C3, lw=1.6, ls="-.", label="Winter enclosure, unshaded")
    ax.set_xlim(0, 24); ax.set_ylim(5, 75)
    ax.set_xticks(range(0, 25, 6)); ax.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "24:00"])
    ax.set_xlabel("Local time"); ax.set_ylabel("Temperature (°C)")
    ax.legend(loc="upper center", ncol=2, fontsize=7, columnspacing=1.0, handlelength=2.0,
              bbox_to_anchor=(0.5, -0.2))
    fig.savefig(out / "fig_thermal.pdf"); fig.savefig(out / "fig_thermal.png", dpi=300); plt.close(fig)


def main(out: str = ".") -> None:
    o = Path(out); o.mkdir(parents=True, exist_ok=True)
    fig_budget(o); fig_fusion(o); fig_subset(o); fig_energy(o); fig_thermal(o)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
