"""Figures and tables of the branch-selection model.

    python make_figures.py      # about 2 min on 4 cores

Reads results/solver_boundaries.csv (map_boundaries.py) and
results/check_catheter.csv (validate_solver.py catheter) when present, and
writes to results/:

  fig1_mechanism.png     solver snapshots for six representative exits
  fig2_phase_maps.png    branch in the (e, alpha) plane, roll 0/90/180, D = 0/0.5/1 mm
  fig3_roll_setback.png  catheter-consistent exits: branch vs (D, roll), P(MCA) vs D
  roll_boundaries.csv    boundary roll vs setback for those exits, mean radii
  fig2e_scenarios.csv    P(MCA) of T and M under roll scenarios, against Fig. 2E
"""

import csv
import math
import os
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import distance_transform_edt
from scipy.stats import norm

from branch_rules import (boundary_offset, carina_clearance, catheter_boundary_roll,
                          catheter_state, loose_offset)
from contact_elastica import ContactElastica
from validate_solver import design_radii
from y_channel import YChannel, free_arc

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"

INK, INK2, GRID, AXES = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MCA, ACA, DIFF = "#f47230", "#00b894", "#6a4ce2"
WALL, SNAP = "#ececec", "#bdbdbd"


def tint(hex_color, strength):
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)
    return tuple((strength * c + (1 - strength) * 255) / 255)


MCA_FILL, ACA_FILL, DIFF_FILL = tint(MCA, 0.28), tint(ACA, 0.28), tint(DIFF, 0.30)
BRANCH = {"MCA": MCA, "ACA": ACA, "jam": INK}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": AXES,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlesize": 9, "axes.titlecolor": INK, "axes.linewidth": 0.8,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "legend.frameon": False,
})

# Fig. 2E counts (Zhang et al. 2023): probes in the MCA out of all probes.
OBSERVED = {"phantom": {"T": (4, 5), "M": (0, 11)}, "in vivo": {"T": (13, 18), "M": (1, 8)}}


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(c - h, 0.0), min(c + h, 1.0)


def s6_radii():
    """Per-strip radii (um) of the retained Fig. S6 fits, by design."""
    with (HERE.parent / "figureS6" / "fits.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["include"].strip() == "1"]
    return {name: np.array([1000 * float(r["radius_mm"]) for r in rows
                            if int(r["width_um"]) == w]) for w, name in ((25, "T"), (75, "M"))}


def label_region(ax, X, Y, mask, text, min_cells=10, **kw):
    """Write text at the point of a region farthest from its edge, if it fits."""
    if not mask.any():
        return
    d = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    if d.max() < min_cells:
        return
    i, j = np.unravel_index(np.argmax(d), d.shape)
    ax.text(X[i, j], Y[i, j], text, ha="center", va="center", color=INK, **kw)


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# ---------------------------------------------------------------- Fig. 1
FIG1_CASES = [
    # label, design, roll, setback, exit ('loose', 'centred' or (e, alpha_deg))
    ("a", "T", 0, 0.0, "loose"),
    ("b", "T", 0, 0.0, "centred"),
    ("c", "M", 0, 0.0, "loose"),
    ("d", "T", 0, 1000.0, "centred"),
    ("e", "M", 0, 1000.0, "centred"),
    ("f", "T", 180, 2000.0, (95.0, 9.0)),
]


def _fig1_run(case):
    label, design, roll, setback, exit_ = case
    k0 = 1 / design_radii()[design]
    if isinstance(exit_, str):
        e, a = catheter_state(k0, roll, exit_rho(exit_, design))
    else:
        e, a = exit_[0], math.radians(exit_[1])
    kappa = k0 * math.cos(math.radians(roll))
    g = YChannel(setback=setback)
    sim = ContactElastica(g, kappa, e=e, alpha=a, ds=5.0 if setback <= 500 else 10.0)
    res = sim.feed(snapshot_every=1)
    after = [k for k, (length, _) in enumerate(res.shapes)
             if not length < res.first_contact_length]
    keep = sorted(set(np.linspace(after[0], len(res.shapes) - 1, 6).round().astype(int)))
    clr = float(carina_clearance(g, e, a, kappa))
    return dict(case=case, e=e, a=a, kappa=kappa, outcome=res.outcome,
                shapes=[res.shapes[k] for k in keep], clearance=clr, channel=sim.g)


def fig1(pool):
    runs = pool.map(_fig1_run, FIG1_CASES)
    fig = plt.figure(figsize=(11.5, 9.6))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.25, 0.9, 0.95], hspace=0.42, wspace=0.6)
    slots = [gs[0, 0:2], gs[0, 2:4], gs[0, 4:6], gs[1, 0:3], gs[1, 3:6], gs[2, :]]
    for run, slot in zip(runs, slots):
        label, design, roll, setback, exit_ = run["case"]
        g = run["channel"]
        ax = fig.add_subplot(slot)
        ax.set_facecolor(WALL)
        v = g.vertices
        ax.fill(v[:, 0], v[:, 1], color="white", ec=AXES, lw=0.8, zorder=0)
        s = np.linspace(0, g.carina_distance() + 700, 800)
        arc = free_arc(s, g.x_exit, run["e"], run["a"], run["kappa"])
        arc = arc[arc[:, 0] <= g.carina[0] + 200]
        ax.plot(arc[:, 0], arc[:, 1], ls=(0, (3, 2)), color=INK2, lw=0.9, zorder=2)
        for _, r in run["shapes"][:-1]:
            ax.plot(r[:, 0], r[:, 1], color=SNAP, lw=0.8, zorder=1)
        r = run["shapes"][-1][1]
        ax.plot(r[:, 0], r[:, 1], color=BRANCH[run["outcome"]], lw=2.0, zorder=3,
                solid_capstyle="round")
        ax.plot(*g.carina, marker="o", ms=4, color=INK, zorder=4)
        ax.plot([g.x_exit, g.x_exit], [-100, 100], color=INK, lw=2.2, zorder=4)
        ax.set_aspect("equal")
        ax.set_xlim(g.x_exit - 60, 520)
        ax.set_ylim(-250, 470 if setback < 500 else 330)
        if isinstance(exit_, str):
            ex = f"{exit_} exit (e = {run['e']:.0f} µm, α = {math.degrees(run['a']):.1f}°)"
        else:
            ex = f"e = {exit_[0]:.0f} µm, α = {exit_[1]:.0f}°"
        ax.set_title(f"({label}) {design}, roll {roll}°, setback {setback / 1000:g} mm\n{ex}",
                     loc="left")
        note = f"→ {run['outcome']}"
        ax.text(0.98, 0.04, note, transform=ax.transAxes, ha="right", va="bottom",
                color=INK, fontsize=9, fontweight="bold")
        if label == "f":
            ax.text(0.98, 0.20, f"free arc clears the apex by +{run['clearance']:.0f} µm (rule: MCA)",
                    transform=ax.transAxes, ha="right", va="bottom", color=INK2, fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.set_xlabel("x (µm)", fontsize=8)
        ax.set_ylabel("y (µm)", fontsize=8)
    handles = [Line2D([], [], color=MCA, lw=2, label="final shape, MCA"),
               Line2D([], [], color=ACA, lw=2, label="final shape, ACA"),
               Line2D([], [], color=SNAP, lw=1, label="shapes from first contact on"),
               Line2D([], [], color=INK2, lw=1, ls=(0, (3, 2)), label="unloaded arc from the exit"),
               Line2D([], [], color=INK, lw=2.2, label="catheter exit (lumen ±100 µm)"),
               Line2D([], [], color=INK, marker="o", ls="", ms=4, label="carina apex")]
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.995),
               fontsize=8, handlelength=2.2)
    fig.suptitle("Quasi-static feeding into the 400/200/200 µm Y channel (planar, frictionless)",
                 y=1.025, fontsize=10.5, color=INK)
    fig.savefig(OUT / "fig1_mechanism.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return runs


# ---------------------------------------------------------------- Fig. 2
ROLLS = (0, 90, 180)
SETBACKS = (0.0, 500.0, 1000.0)
E_LIM, A_LIM = 95.0, 15.0


def load_solver_switches():
    """{(design, roll, setback): array of (alpha_deg, e_switch_um)} from map_boundaries.py."""
    path = OUT / "solver_boundaries.csv"
    if not path.exists():
        return {}
    table = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["kind"] != "switch":
                continue
            key = (r["design"], int(r["roll_deg"]), float(r["setback_um"]))
            table.setdefault(key, []).append((float(r["alpha_deg"]), float(r["e_solver_um"])))
    return {k: np.array(sorted(v)) for k, v in table.items()}


def rule_boundary(design, roll, setback, alphas):
    kappa = math.cos(math.radians(roll)) / design_radii()[design]
    return np.array([boundary_offset(setback, kappa, math.radians(a)) for a in alphas])


def fig2():
    switches = load_solver_switches()
    alphas = np.linspace(-A_LIM, A_LIM, 241)
    es = np.linspace(-E_LIM - 5, E_LIM + 5, 401)
    E, A = np.meshgrid(es, alphas)
    radii = design_radii()
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.4), sharex=True, sharey=True)
    for i, roll in enumerate(ROLLS):
        for j, setback in enumerate(SETBACKS):
            ax = axes[i, j]
            eT = rule_boundary("T", roll, setback, alphas)
            eM = rule_boundary("M", roll, setback, alphas)
            mT = E > np.nan_to_num(eT, nan=1e3)[:, None]
            mM = E > np.nan_to_num(eM, nan=1e3)[:, None]
            code = np.where(mT & mM, 2, np.where(~mT & ~mM, 0, 1))
            ax.contourf(E, A, code, levels=[-0.5, 0.5, 1.5, 2.5],
                        colors=[ACA_FILL, DIFF_FILL, MCA_FILL])
            ax.plot(eT, alphas, color=INK, lw=1.2)
            if roll != 90:
                ax.plot(eM, alphas, color=INK, lw=1.2, ls=(0, (4, 2)))
            # Solver switch points (bisection along e at fixed alpha).
            for d, mk, fill in (("T", "o", INK), ("M", "s", "white")):
                pts = switches.get((d, roll, setback))
                if pts is None or (roll == 90 and d == "M"):
                    continue
                ok = np.abs(pts[:, 1]) <= E_LIM
                ax.plot(pts[ok, 1], pts[ok, 0], ls="", marker=mk, ms=3.4, mfc=fill, mec=INK,
                        mew=0.8, zorder=6)
            # Exit states the catheter produces: rod on the lumen wall, or centred.
            for d, mk in (("T", "o"), ("M", "s")):
                e, a = catheter_state(1 / radii[d], roll, loose_offset(d))
                ax.plot(e, math.degrees(a), marker=mk, ms=6, color=INK, mec="white", mew=0.8,
                        ls="", zorder=7)
            ax.plot(0, 0, marker="D", ms=5.5, mfc="white", mec=INK, mew=1.1, ls="", zorder=8)
            # Branch names in the corners; the corner regions hold in every panel.
            if code[-10, -10] == 2:
                ax.text(E_LIM + 3, A_LIM - 0.8, "MCA", ha="right", va="top", fontsize=8,
                        fontweight="bold", color=INK)
            if code[10, 10] == 0:
                ax.text(-E_LIM - 3, -A_LIM + 0.8, "ACA", ha="left", va="bottom", fontsize=8,
                        fontweight="bold", color=INK)
            band = code == 1
            if band.mean() > 0.004:
                rows = np.nonzero(band.any(1))[0]
                centres = np.array([E[r][band[r]].mean() for r in rows])
                k = rows[np.argmin(np.abs(centres + 10))]
                ex, ay = E[k][band[k]].mean(), A[k, 0]
                ax.annotate("T → MCA, M → ACA" if roll == 0 else "M → MCA, T → ACA",
                            (ex, ay), xytext=(float(np.clip(ex - 15, -50, 50)), max(ay - 9, -10.5)),
                            fontsize=7, color=INK, ha="center", va="top",
                            arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
            ax.set_xlim(-E_LIM - 5, E_LIM + 5)
            ax.set_ylim(-A_LIM, A_LIM)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            g = YChannel(setback=setback)
            if i == 0:
                ax.set_title(f"setback D = {setback / 1000:g} mm  (d_C = {g.carina_distance():.0f} µm)")
            if j == 0:
                ax.set_ylabel(f"roll {roll}°\nexit angle α (deg)")
            if i == 2:
                ax.set_xlabel("exit offset e (µm), + toward MCA")
    handles = [Patch(color=MCA_FILL, label="both designs → MCA"),
               Patch(color=ACA_FILL, label="both → ACA"),
               Patch(color=DIFF_FILL, label="designs differ"),
               Line2D([], [], color=INK, lw=1.2, label="T boundary, carina-clearance rule"),
               Line2D([], [], color=INK, lw=1.2, ls=(0, (4, 2)), label="M boundary, rule"),
               Line2D([], [], color=INK, marker="o", ms=3.4, ls="", label="T switch, full solver"),
               Line2D([], [], color=INK, marker="s", ms=3.4, mfc="white", ls="",
                      label="M switch, full solver"),
               Line2D([], [], color=INK, marker="o", ls="", ms=6, mec="white",
                      label="exit on lumen wall, T"),
               Line2D([], [], color=INK, marker="s", ls="", ms=6, mec="white",
                      label="exit on lumen wall, M"),
               Line2D([], [], color=INK, marker="D", mfc="white", ls="", ms=5.5,
                      label="centred exit")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.045),
               fontsize=8)
    fig.text(0.5, -0.012, "Roll 0°: precurvature toward the MCA; 180°: toward the ACA; 90°: out of "
             "the channel plane (in-plane curvature zero, T = M; both exits sit at the origin).",
             ha="center", color=INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_phase_maps.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 3
D_GRID = np.linspace(0.0, 1600.0, 161)
EXITS = ("loose", "centred")
ROLL_MODELS = (
    # name, roll centre for T, roll centre for M, sd (deg); None = uniform roll
    ("uniform", 0.0, 0.0, None),
    ("common aim at MCA, sd 30", 0.0, 0.0, 30.0),
    ("common aim at MCA, sd 60", 0.0, 0.0, 60.0),
    ("each aimed at its target, sd 30", 0.0, 180.0, 30.0),
    ("each aimed at its target, sd 60", 0.0, 180.0, 60.0),
)
LR95 = math.exp(-5.991 / 2)     # relative likelihood below which 2-dof LR test rejects


def exit_rho(tag, design):
    """Off-axis travel of the probe in the lumen: on the wall, or centred."""
    return loose_offset(design) if tag == "loose" else 0.0


def boundary_rolls(radius, rho, setbacks=D_GRID):
    k0 = 1 / radius
    out = np.array([catheter_boundary_roll(d, k0, rho) for d in setbacks])
    return np.nan_to_num(out, nan=0.0)          # nan: no roll reaches the MCA


def wrapped_mass(phi_star, centre, sigma):
    """Probability that the roll lies within phi_star of 0 deg (MCA-facing).

    sigma None: uniform roll. Otherwise a normal roll about `centre`, wrapped.
    Accepts arrays of phi_star.
    """
    phi_star = np.asarray(phi_star, dtype=float)
    if sigma is None:
        out = phi_star / 180.0
    else:
        x = np.linspace(-180, 180, 7200, endpoint=False) + 0.025
        dens = sum(norm.pdf(x + 360 * k, centre, sigma) for k in range(-3, 4))
        order = np.argsort(np.abs(x))
        cum = np.concatenate([[0.0], np.cumsum(dens[order]) / dens.sum()])
        edges = np.concatenate([[0.0], np.abs(x)[order]])
        out = np.interp(phi_star, edges, cum)
    return float(out) if out.ndim == 0 else out


def p_mca(radii, rho, setback, centre=0.0, sigma=None):
    radii = np.atleast_1d(radii)
    stars = np.array([boundary_rolls(r, rho, [setback])[0] for r in radii])
    return float(np.mean(wrapped_mass(stars, centre, sigma)))


def relative_likelihood(pT, pM, counts):
    """Binomial likelihood of the counts under (pT, pM) over its maximum."""
    def lik(p, k, n):
        return math.comb(n, k) * p**k * (1 - p)**(n - k)
    (kT, nT), (kM, nM) = counts["T"], counts["M"]
    return (lik(pT, kT, nT) * lik(pM, kM, nM)) / (lik(kT / nT, kT, nT) * lik(kM / nM, kM, nM))


def _strip_rolls(job):
    radius, rho = job
    return boundary_rolls(radius, rho)


def strip_tables(pool):
    """Boundary roll (deg) per S6 strip and setback: {(exit, design): (strips, D)}."""
    s6 = s6_radii()
    out = {}
    for tag in EXITS:
        for d in ("T", "M"):
            rho = exit_rho(tag, d)
            out[(tag, d)] = np.array(pool.map(_strip_rolls, [(r, rho) for r in s6[d]]))
    return out


def scenario_p(tables, tag, model):
    name, cT, cM, sd = model
    return (wrapped_mass(tables[(tag, "T")], cT, sd).mean(0),
            wrapped_mass(tables[(tag, "M")], cM, sd).mean(0))


def fig3(pool, tables):
    radii = design_radii()
    stars = {(tag, d): boundary_rolls(radii[d], exit_rho(tag, d))
             for tag in EXITS for d in ("T", "M")}
    uniform = {tag: scenario_p(tables, tag, ROLL_MODELS[0]) for tag in EXITS}
    with (OUT / "roll_boundaries.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setback_um", "carina_distance_um"] +
                   [f"{t}_{d}_boundary_roll_deg_mean_radius" for t in EXITS for d in ("T", "M")] +
                   [f"{t}_{d}_p_mca_uniform_roll_s6" for t in EXITS for d in ("T", "M")])
        d0 = YChannel().carina_distance()
        for k, dd in enumerate(D_GRID):
            w.writerow([round(dd, 1), round(d0 + dd, 1)] +
                       [round(stars[(t, d)][k], 3) for t in EXITS for d in ("T", "M")] +
                       [round(uniform[t][i][k], 4) for t in EXITS for i in (0, 1)])
    checks = []
    path = OUT / "check_catheter.csv"
    if path.exists():
        with path.open(encoding="utf-8") as f:
            checks = list(csv.DictReader(f))

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.8))
    phis = np.linspace(0, 180, 361)
    Dm = D_GRID / 1000
    for j, tag in enumerate(EXITS):
        ax = axes[0, j]
        sT, sM = stars[(tag, "T")], stars[(tag, "M")]
        P, DD = np.meshgrid(phis, Dm)
        mT, mM = P < sT[:, None], P < sM[:, None]
        code = np.where(mT & mM, 2, np.where(~mT & ~mM, 0, 1))
        ax.contourf(DD, P, code, levels=[-0.5, 0.5, 1.5, 2.5],
                    colors=[ACA_FILL, DIFF_FILL, MCA_FILL])
        ax.plot(Dm, np.where(sT > 0, sT, np.nan), color=INK, lw=1.3)
        ax.plot(Dm, np.where(sM > 0, sM, np.nan), color=INK, lw=1.3, ls=(0, (4, 2)))
        for r in checks:
            if r["tag"] != tag:
                continue
            ok = r["rule"] == r["solver"]
            ax.plot(float(r["setback_um"]) / 1000 + (0.013 if r["design"] == "M" else -0.013),
                    float(r["roll_deg"]), ls="", marker="o" if r["design"] == "T" else "s",
                    ms=3.6, mfc=BRANCH.get(r["solver"], INK) if ok else "none",
                    mec="white" if ok else INK, mew=0.5 if ok else 1.1, zorder=5)
        label_region(ax, DD, P, code == 2, "both → MCA", min_cells=12, fontsize=8,
                     fontweight="bold")
        label_region(ax, DD, P, code == 0, "both → ACA", min_cells=12, fontsize=8,
                     fontweight="bold")
        label_region(ax, DD, P, code == 1, "T → MCA\nM → ACA", min_cells=6, fontsize=7.5)
        ax.set_xlim(0, Dm[-1])
        ax.set_ylim(0, 180)
        ax.set_yticks(range(0, 181, 30))
        ax.set_xlabel("catheter setback D from the MCA corner (mm)")
        ax.set_ylabel("roll φ (deg), 0 = curvature toward MCA")
        desc = ("loose exit: guide wire on the lumen wall,\ne = ρ cos φ (ρ: T 94, M 88 µm), "
                "α = α0 cos φ, κ = κ0 cos φ"
                if tag == "loose" else
                "centred exit: probe and rolled mesh fill the lumen,\ne = 0, α = 0, κ = κ0 cos φ")
        ax.set_title(f"({'ab'[j]}) {desc}", loc="left", fontsize=8.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    # (c) P(MCA) under uniform roll against the phantom counts.
    ax = axes[1, 0]
    style(ax)
    lo_t, hi_t = wilson(*OBSERVED["phantom"]["T"])
    lo_m, hi_m = wilson(*OBSERVED["phantom"]["M"])
    ax.axhspan(lo_t, hi_t, color=tint(INK, 0.08), lw=0)
    ax.axhspan(lo_m, hi_m, color=tint(INK, 0.16), lw=0)
    ax.text(0.02, hi_t - 0.02, "phantom T: 4/5 in MCA, 95% CI", va="top", fontsize=7.5,
            color=INK2)
    ax.text(0.02, hi_m - 0.02, "phantom M: 0/11 in MCA, 95% CI", va="top", fontsize=7.5,
            color=INK2)
    for tag, col in (("loose", INK2), ("centred", INK)):
        pT, pM = uniform[tag]
        ax.plot(Dm, pT, color=col, lw=1.5)
        ax.plot(Dm, pM, color=col, lw=1.5, ls=(0, (4, 2)))
        k = len(Dm) - 1
        ax.text(Dm[k] + 0.02, pT[k] + (0.025 if tag == "loose" else -0.0),
                f"T, {tag}", fontsize=7.5, color=col, va="center")
        ax.text(Dm[k] + 0.02, pM[k] - (0.0 if tag == "loose" else 0.03),
                f"M, {tag}", fontsize=7.5, color=col, va="center")
    ax.set_xlim(0, Dm[-1] + 0.33)
    ax.set_xticks(np.arange(0, 1.61, 0.4))
    ax.set_ylim(0, 1)
    ax.set_xlabel("catheter setback D (mm)")
    ax.set_ylabel("P(MCA) under uniform roll")
    ax.set_title("(c) uniform roll: P(MCA) of T (solid) and M (dashed),\naveraged over the 20 "
                 "S6 strips per design", loc="left", fontsize=8.5)

    # (d) Relative likelihood of the phantom counts for each scenario.
    ax = axes[1, 1]
    style(ax)
    shown = (("loose", ROLL_MODELS[0], "loose, uniform roll", INK2, (0, (4, 2))),
             ("centred", ROLL_MODELS[0], "centred, uniform roll", INK, (0, (4, 2))),
             ("centred", ROLL_MODELS[1], "centred, both aimed at MCA (sd 30°)", INK, "-"),
             ("loose", ROLL_MODELS[3], "loose, each aimed at its target (sd 30°)", INK2, "-"))
    for n, (tag, model, text, col, ls) in enumerate(shown):
        pT, pM = scenario_p(tables, tag, model)
        rl = np.array([relative_likelihood(a, b, OBSERVED["phantom"]) for a, b in zip(pT, pM)])
        rl = np.clip(rl, 1e-6, None)
        ax.plot(Dm, rl, color=col, lw=1.5, ls=ls)
        if n == 1:      # below its curve, right of the peak
            k = int(np.argmin(np.abs(Dm - 1.42)))
            ax.text(Dm[k], rl[k] / 2.5, text, ha="center", va="top", fontsize=7.2, color=col)
        elif n == 2:    # above the peak
            k = int(np.argmax(rl))
            ax.text(Dm[k], rl[k] * 1.25, text, ha="center", va="bottom", fontsize=7.2, color=col)
        else:           # above the left end
            ax.text(Dm[0] + 0.02, rl[0] * 1.3, text, ha="left", va="bottom", fontsize=7.2,
                    color=col)
    ax.axhline(LR95, color=INK2, lw=0.8, ls=":")
    ax.text(0.02, LR95 * 0.8, "below: rejected (LR test, 95%)", ha="left", va="top",
            fontsize=7.2, color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 2)
    ax.set_xlim(0, Dm[-1])
    ax.set_xlabel("catheter setback D (mm)")
    ax.set_ylabel("relative likelihood of 4/5 and 0/11")
    ax.set_title("(d) consistency with the phantom counts of Fig. 2E\n(no parameter fitted)",
                 loc="left", fontsize=8.5)

    handles = [Patch(color=MCA_FILL, label="both designs → MCA"),
               Patch(color=ACA_FILL, label="both → ACA"),
               Patch(color=DIFF_FILL, label="designs differ"),
               Line2D([], [], color=INK, lw=1.3, label="T boundary"),
               Line2D([], [], color=INK, lw=1.3, ls=(0, (4, 2)), label="M boundary"),
               Line2D([], [], color=INK2, marker="o", ls="", ms=4, mec="white",
                      label="solver run, T (fill = branch)"),
               Line2D([], [], color=INK2, marker="s", ls="", ms=4, mec="white",
                      label="solver run, M"),
               Line2D([], [], color=INK, marker="o", mfc="none", ls="", ms=4,
                      label=f"solver ≠ rule ({sum(r['rule'] != r['solver'] for r in checks)}"
                            f" of {len(checks)})")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07),
               fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_roll_setback.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 2E scenarios
def scenarios(tables):
    rows = []
    for tag in EXITS:
        for sb in (0.0, 500.0, 1000.0, 1200.0, 1500.0):
            k = int(np.argmin(np.abs(D_GRID - sb)))
            for model in ROLL_MODELS:
                pT, pM = scenario_p(tables, tag, model)
                row = dict(exit=tag, setback_um=sb, roll_model=model[0],
                           p_mca_T=round(float(pT[k]), 4), p_mca_M=round(float(pM[k]), 4))
                for src, counts in OBSERVED.items():
                    key = src.replace(" ", "_")
                    rl = relative_likelihood(float(pT[k]), float(pM[k]), counts)
                    loT, hiT = wilson(*counts["T"])
                    loM, hiM = wilson(*counts["M"])
                    row[f"{key}_relative_likelihood"] = round(rl, 4)
                    row[f"{key}_rejected_95"] = int(rl < LR95)
                    row[f"{key}_both_inside_wilson_95"] = int(loT <= pT[k] <= hiT and
                                                              loM <= pM[k] <= hiM)
                rows.append(row)
    with (OUT / "fig2e_scenarios.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        runs = fig1(pool)
        for r in runs:
            print("fig1", r["case"], r["outcome"], f"clearance {r['clearance']:.1f}")
        fig2()
        print("fig2 done")
        tables = strip_tables(pool)
        fig3(pool, tables)
        print("fig3 done")
        rows = scenarios(tables)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
