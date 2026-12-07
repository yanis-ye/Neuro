"""Figures for the flow-loading note, drawn from results/*.csv."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import flow_elastica as fe

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
BAND_INJ, BAND_PHYS = "#e4eef9", "#f1f1f1"
INJECTION = (0.02, 0.10)      # m/s, parent-channel estimate (flow_evidence.csv)
PHYSIO = (0.091, 0.246)       # m/s, rat ICA PC-MRI mean-max

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 9.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titlesize": 10.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8,
    "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 1.8,
})


def read(name):
    with (RES / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tidy(ax, logx=True):
    if logx:
        ax.set_xscale("log")
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def bands(ax, label=True, y=0.97):
    ax.axvspan(*INJECTION, color=BAND_INJ, zorder=0, lw=0)
    ax.axvspan(*PHYSIO, color=BAND_PHYS, zorder=0, lw=0, alpha=0.9)
    if label:
        tr = ax.get_xaxis_transform()
        ax.text(math.sqrt(INJECTION[0] * INJECTION[1]) * 0.8, y, "injection\nestimate", transform=tr,
                ha="center", va="top", fontsize=7.5, color=INK2)
        ax.text(math.sqrt(PHYSIO[0] * PHYSIO[1]) * 1.25, y, "rat ICA\nblood flow", transform=tr,
                ha="center", va="top", fontsize=7.5, color=INK2)


def fig_regime():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.1), layout="constrained")
    speeds = np.geomspace(1e-3, 1, 200)
    for c, color in (("25", BLUE), ("75", ORANGE)):
        for drag, ls in (("guidewire", "-"), ("mesh", "--")):
            st = fe.make_strip(c, c, drag)
            lev = [st.elastoviscous_length(u, fe.SALINE_37C) * 1e3 for u in speeds]
            a.plot(speeds, lev, color=color, ls=ls,
                   label=f"{c} µm design, {'guidewire drag' if drag == 'guidewire' else 'mesh-bundle drag'}")
    for h, txt in ((1, "d = 1 mm"), (2, "d = 2 mm"), (18, "device region 18 mm")):
        a.axhline(h, color=INK2, lw=0.8, ls=":")
        a.text(1.05e-3, h * 1.06, txt, fontsize=7.5, color=INK2, va="bottom")
    bands(a, y=0.12)
    a.axvline(4e-3, color=INK2, lw=0.8)
    a.text(4.4e-3, 28, "Movie S2\nprobe advance", fontsize=7.5, color=INK2, va="center")
    a.set(yscale="log", xlim=(1e-3, 1), ylim=(0.3, 40), xlabel="Stream speed U (m/s)",
          ylabel="Elastoviscous length ℓ$_{EV}$ (mm)", title="A   Where flow outweighs bending (η = 1)")
    a.text(0.42, 5.0, "flow-aligned\n(η > 1)", fontsize=8, color=INK, ha="center")
    a.text(4.6e-3, 0.42, "keeps its free\ncurvature (η < 1)", fontsize=8, color=INK)
    tidy(a)
    a.legend(loc="upper left", bbox_to_anchor=(0.0, -0.16), ncol=2, fontsize=7.5)

    etas = np.geomspace(1e-2, 1e4, 60)
    for r, ls, lab in ((0.5, "-", "held (tension, r = 0.5)"), (0.0, "--", "co-moving (r = 0)")):
        th, yy = [], []
        for e in etas:
            s, t, y = fe.linear_response(e, r=r, k0=1.0, n=160)
            th.append(t[-1]); yy.append(y[-1] / 0.5)
        b.plot(etas, th, color=BLUE, ls=ls, label=f"tip heading, {lab}")
        b.plot(etas, np.clip(yy, 1e-4, None), color=ORANGE, ls=ls, label=f"tip position, {lab}")
    b.plot(etas[etas > 30], etas[etas > 30] ** (-1 / 3), color=INK2, lw=0.9)
    b.text(1.2e3, 0.16, "η$^{-1/3}$", color=INK2, fontsize=8.5)
    b.set(xscale="log", yscale="log", ylim=(1e-3, 1.4), xlim=(1e-2, 1e4),
          xlabel="Cauchy number η = F$_n$(U) ℓ$^3$ / B",
          ylabel="Fraction of still-fluid value",
          title="B   Universal attenuation (small angles)")
    b.axvspan(0.007, 3.7, color=BAND_INJ, lw=0, zorder=0)
    b.text(0.16, 1.6e-3, "d = 1–2 mm\nat 2–10 cm/s", fontsize=7.5, color=INK2, ha="center")
    tidy(b)
    b.legend(loc="upper left", bbox_to_anchor=(0.0, -0.16), ncol=2, fontsize=7.5)
    fig.savefig(RES / "fig1_regime.png", dpi=200)
    plt.close(fig)


def fig_decomposition():
    dec = [r for r in read("decomposition.csv") if r["variant"] == "baseline"]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.6), layout="constrained", sharex=True)
    for j, drag in enumerate(("guidewire", "mesh")):
        for i, (metric, name) in enumerate((("y_um", "tip lateral position y(d)"),
                                            ("theta_deg", "tip heading θ(d)"))):
            ax = axes[i, j]
            bands(ax, label=(i == 0), y=0.13)
            for plane, ls in ((1.0, "-"), (2.0, "--")):
                rows = sorted((r for r in dec if r["drag"] == drag and r["metric"] == metric
                               and float(r["plane_mm"]) == plane and float(r["U_m_s"]) > 0),
                              key=lambda r: float(r["U_m_s"]))
                u = [float(r["U_m_s"]) for r in rows]
                for key, color, lab in (("curvature_norm", BLUE, "curvature part"),
                                        ("guidewire_norm", ORANGE, "guidewire part (B and drag)"),
                                        ("retained", INK, "total narrow − wide")):
                    ax.plot(u, [float(r[key]) for r in rows], color=color, ls=ls,
                            lw=1.9 if key != "retained" else 1.5,
                            label=f"{lab}, d = {plane:g} mm")
            ax.axhline(0, color=AXIS, lw=0.9)
            ax.set(ylim=(-0.75, 1.1), xlim=(1e-3, 1))
            title = {"guidewire": "drag on guidewire only", "mesh": "drag on 200 µm mesh bundle"}[drag]
            ax.set_title(f"{'AB'[j] if i == 0 else 'CD'[j]}   {name}: {title}")
            if j == 0:
                ax.set_ylabel("Share of still-fluid difference")
            if i == 1:
                ax.set_xlabel("Stream speed U (m/s)")
            tidy(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = [0, 3, 1, 4, 2, 5]          # columns: curvature, guidewire, total; rows: d
    fig.legend([handles[k] for k in order], [labels[k] for k in order],
               loc="outside lower center", ncol=3, fontsize=8)
    fig.savefig(RES / "fig2_decomposition.png", dpi=200)
    plt.close(fig)


def fig_device():
    dev = read("device_18mm.csv")
    shapes = np.load(RES / "device_shapes.npz")
    pairs = read("specimen_pairs_flow.csv")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12.6, 4.0), layout="constrained",
                                  gridspec_kw={"width_ratios": [1.05, 1.15, 1.0]})
    alphas = {0.0: 1.0, 1e-3: 0.75, 1e-2: 0.5, 1e-1: 0.3}
    for cc, color in (("25", BLUE), ("75", ORANGE)):
        for u, al in alphas.items():
            xs, ys = shapes[f"guidewire|{cc}|{cc}|{u:g}"]
            a.plot(xs, ys, color=color, alpha=al, lw=2.0 if u == 0 else 1.5)
            if cc == "25":
                lab = "still" if u == 0 else f"{u*1e3:g} mm/s"
                a.text(xs[-1] + 0.3, ys[-1], lab, fontsize=7.5, color=INK2, va="center")
    a.plot([], [], color=BLUE, label="25 µm design"); a.plot([], [], color=ORANGE, label="75 µm design")
    a.set(xlim=(-0.5, 21.5), ylim=(-0.5, 14), aspect="equal", xlabel="x along catheter (mm)",
          ylabel="y (mm)", title="A   18 mm device region in a stream")
    a.text(21.3, 13.6, "drag on guidewire only\nlighter = faster stream", fontsize=7.5, color=INK2, ha="right", va="top")
    tidy(a, logx=False)
    a.legend(loc="upper left", fontsize=7.5)

    b.axhspan(108 - 7, 108 + 7, color="#eef3f9", lw=0); b.text(1.15e-4, 103, "MCA 108 ± 7°", fontsize=7.5, color=INK2)
    b.axhspan(153 - 12, 153 + 12, color="#f6f1ec", lw=0); b.text(1.15e-4, 142.5, "ACA 153 ± 12°", fontsize=7.5, color=INK2)
    for (cc, gg), color, ls, lab in ((("25", "25"), BLUE, "-", "25 µm design"),
                                     (("75", "75"), ORANGE, "-", "75 µm design"),
                                     (("25", "75"), AQUA, "--", "25 µm curvature, 75 µm guidewire"),
                                     (("75", "25"), YELLOW, "--", "75 µm curvature, 25 µm guidewire")):
        rows = sorted((r for r in dev if r["drag"] == "guidewire" and r["curvature_of"] == cc
                       and r["guidewire_of"] == gg and float(r["U_m_s"]) > 0),
                      key=lambda r: float(r["U_m_s"]))
        b.plot([float(r["U_m_s"]) for r in rows], [float(r["bending_angle_deg"]) for r in rows],
               color=color, ls=ls, label=lab)
    b.set(xlim=(1e-4, 1), ylim=(95, 182), xlabel="Stream speed U (m/s)",
          ylabel="Bending angle 180° − Φ/2 (°)", title="B   Paper's bending angle under flow")
    b.axvspan(*INJECTION, color=BAND_INJ, zorder=0, lw=0, alpha=0.6)
    tidy(b)
    b.legend(loc="lower right", fontsize=7.5)

    bands(c, y=0.12)
    for drag, ls in (("guidewire", "-"), ("mesh", "--")):
        rows = sorted((r for r in pairs if r["drag"] == drag and float(r["plane_mm"]) == 2.0
                       and float(r["U_m_s"]) > 0), key=lambda r: float(r["U_m_s"]))
        u = [float(r["U_m_s"]) for r in rows]
        tag = "guidewire drag" if drag == "guidewire" else "mesh-bundle drag"
        c.plot(u, [int(r["y_order_kept"]) / int(r["pairs"]) for r in rows], color=ORANGE, ls=ls,
               label=f"position order, {tag}")
        c.plot(u, [int(r["theta_order_kept"]) / int(r["pairs"]) for r in rows], color=BLUE, ls=ls,
               label=f"heading order, {tag}")
    c.set(xlim=(1e-3, 1), ylim=(0, 1.08), xlabel="Stream speed U (m/s)",
          ylabel="Fraction of the 400 S6 pairs", title="C   Pairs where 25 µm stays ahead, d = 2 mm")
    c.text(1.1e-3, 1.025, "guidewire drag: 400/400 for both", fontsize=7.5, color=INK2)
    tidy(c)
    c.legend(loc="center left", bbox_to_anchor=(0.0, 0.55), fontsize=7.5)
    fig.savefig(RES / "fig3_device_and_pairs.png", dpi=200)
    plt.close(fig)


def main():
    fig_regime()
    fig_decomposition()
    fig_device()
    print("figures written")


if __name__ == "__main__":
    main()
