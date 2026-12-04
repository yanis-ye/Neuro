"""Tables and figures for the clearance-controlled exit pose (direction 1).

Run from this folder:  python -B exit_pose_report.py
Writes results/*.csv and results/*.png. Inputs: ../figureS6/fits.csv and the
published dimensions quoted below. Everything here is a model calculation.
"""

import csv
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from exit_geometry import lateral_position, three_point_bend  # noqa: E402
from guide_exit import (exit_pose, exit_pose_nonlinear, regime, ribbon_clearance,  # noqa: E402
                        solve_qp)

OUT = HERE / "results"
TIGHT, GENTLE, THIRD = "#f47230", "#257de0", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"

# Bench (manual section 2): PET 0.10 mm, slot 0.16-0.22 mm, guide 12-18 mm.
BENCH_R = {"T": 85.0, "M": 185.0}
D_BENCH = 10.0
# Published device (supplement pp. 1-2, 6-8): PE-8 catheter ID 200 um; SU-8 guidewire
# 10 um thick, 25 or 75 um wide; free radii 8.5 and 18.5 mm (Fig. 2C).
CATHETER_ID, GUIDE_T = 0.200, 0.010
DEVICE = {25: dict(width=0.025, radius=8.5), 75: dict(width=0.075, radius=18.5)}
ICA_HALF_WIDTH = 0.200


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def deg(rad):
    return math.degrees(rad)


def y_at(d, radius, alpha, e):
    return lateral_position(d, 1 / radius, alpha, e)


def first_wall_contact(radius, alpha, e, half_width, x_max=20.0):
    """Axial distance where the free arc first reaches y = +half_width (or nan)."""
    xs = np.linspace(0, x_max, 20001)
    k = 1 / radius
    ok = np.abs(math.sin(alpha) + k * xs) < 1
    ys = np.array([y_at(x, radius, alpha, e) if good else np.nan for x, good in zip(xs, ok)])
    hit = np.nonzero(ys >= half_width)[0]
    if not hit.size:
        return math.nan
    i = hit[0]
    return brentq(lambda x: y_at(x, radius, alpha, e) - half_width, xs[i - 1], xs[i])


# ------------------------------------------------------------------ bench tables

def bench_rows():
    rows = []
    for g, length in product((0.04, 0.06, 0.09, 0.12), (12, 15, 18, 20, 24)):
        row = dict(clearance_mm=g, guide_mm=length)
        poses = {}
        for group, radius in BENCH_R.items():
            pose = exit_pose(radius, g, length)
            poses[group] = pose
            row[f"{group}_regime"] = pose["regime"]
            row[f"{group}_alpha_deg"] = deg(pose["alpha"])
            row[f"{group}_alpha_min_deg"] = deg(pose.get("alpha_min", pose["alpha"]))
            row[f"{group}_alpha_max_deg"] = deg(pose.get("alpha_max", pose["alpha"]))
            row[f"{group}_e_mm"] = pose["e"]
            row[f"{group}_4pt_length_needed_mm"] = 2 * math.sqrt(6 * g * radius)
        aT, aM = poses["T"]["alpha"], poses["M"]["alpha"]
        determinate = "fits" not in (poses["T"]["regime"], poses["M"]["regime"])
        row["alpha_T_minus_M_deg"] = deg(aT - aM) if determinate else math.nan
        for name, (tT, tM) in {"aligned": (0, 0), "opposed": (-1.5, 1.5),
                               "reinforcing": (1.5, -1.5)}.items():
            if determinate:
                yT = y_at(D_BENCH, BENCH_R["T"], math.radians(tT) + aT, g / 2)
                yM = y_at(D_BENCH, BENCH_R["M"], math.radians(tM) + aM, g / 2)
                row[f"{name}_dy_mm"] = yT - yM
            else:
                row[f"{name}_dy_mm"] = math.nan
        if determinate:
            row["opposed_dG_mm"] = (
                three_point_bend(D_BENCH, 1 / BENCH_R["T"], math.radians(-1.5) + aT, g / 2)
                - three_point_bend(D_BENCH, 1 / BENCH_R["M"], math.radians(1.5) + aM, g / 2))
        else:
            row["opposed_dG_mm"] = math.nan
        rows.append(row)
    return rows


def upstream_rows(step=0.05):
    """Exit angle when the strip is clamped upstream, e.g. by a feed carriage."""
    tip_out, formed = 10.0, 30.0
    rows = []
    for g, length, group in product((0.06, 0.12), (12, 18), ("T", "M")):
        radius = BENCH_R[group]
        k = 1 / radius
        # Curved distal 30 mm, straight beyond; the tip is 10 mm out.
        profile = (lambda x, k=k: k if tip_out - x <= formed else 0.0)
        pose = exit_pose(radius, g, length)
        for upstream_len, turn in product((20, 40, 60), (0.0, 1.5, -1.5)):
            # Guide turned by `turn` about its exit lip while the clamp stays on the
            # laboratory x axis (a feed carriage that does not turn with the guide).
            span = length + upstream_len
            t = math.radians(turn)
            clamp = dict(length_mm=upstream_len, offset_mm=span * math.sin(t), angle_rad=-t)
            q = solve_qp(g, length, profile, step=step, upstream=clamp)
            rows.append(dict(clearance_mm=g, guide_mm=length, group=group, R_mm=radius,
                             regime_free=pose["regime"],
                             alpha_free_deg=deg(pose["alpha"]),
                             alpha_free_min_deg=deg(pose.get("alpha_min", pose["alpha"])),
                             alpha_free_max_deg=deg(pose.get("alpha_max", pose["alpha"])),
                             clamp_upstream_mm=upstream_len, guide_turn_deg=turn,
                             clamp_offset_mm=clamp["offset_mm"],
                             alpha_clamped_deg=deg(math.atan(q["slope"])),
                             change_deg=deg(math.atan(q["slope"])) - deg(pose["alpha"]),
                             e_mm=q["e"]))
    return rows


def friction_rows():
    rows = []
    cases = [("bench T", BENCH_R["T"], 0.06), ("bench M", BENCH_R["M"], 0.06)]
    for width, spec in DEVICE.items():
        g = ribbon_clearance(CATHETER_ID, spec["width"], GUIDE_T)
        cases.append((f"device {width} um", spec["radius"], g))
    for label, radius, g in cases:
        base = exit_pose_nonlinear(radius, g)["alpha"]
        for mu in (-0.4, -0.2, 0.0, 0.2, 0.4):
            a = exit_pose_nonlinear(radius, g, friction=mu)["alpha"]
            rows.append(dict(case=label, R_mm=radius, clearance_mm=g, lip_friction=mu,
                             alpha_deg=deg(a), relative_change=(a - base) / base))
    return rows


def validation_rows():
    """Closed forms against the discretized QP and the large-rotation elastica."""
    rows = []
    cases = [(85, 0.06, 12), (185, 0.06, 12), (85, 0.12, 15), (185, 0.09, 18),
             (185, 0.06, 18), (85, 0.06, 40)]
    for radius, g, length in cases:
        pose = exit_pose(radius, g, length)
        nonlinear = exit_pose_nonlinear(radius, g, length)
        for step in (0.05, 0.02, 0.01):
            q = solve_qp(g, length, 1 / radius, step=step)
            rows.append(dict(R_mm=radius, clearance_mm=g, guide_mm=length,
                             regime=pose["regime"], step_mm=step,
                             closed_slope=pose["alpha"], qp_slope=q["slope"],
                             qp_relative_error=(q["slope"] - pose["alpha"]) / pose["alpha"],
                             qp_e_error_mm=q["e"] - pose["e"],
                             nonlinear_angle=nonlinear["alpha"],
                             nonlinear_relative_difference=(nonlinear["alpha"] - pose["alpha"])
                             / nonlinear["alpha"]))
    for width, spec in DEVICE.items():
        g = ribbon_clearance(CATHETER_ID, spec["width"], GUIDE_T)
        pose = exit_pose(spec["radius"], g)
        nonlinear = exit_pose_nonlinear(spec["radius"], g)
        rows.append(dict(R_mm=spec["radius"], clearance_mm=g, guide_mm=math.inf,
                         regime=pose["regime"], step_mm=math.nan,
                         closed_slope=pose["alpha"], qp_slope=math.nan,
                         qp_relative_error=math.nan, qp_e_error_mm=math.nan,
                         nonlinear_angle=nonlinear["alpha"],
                         nonlinear_relative_difference=(nonlinear["alpha"] - pose["alpha"])
                         / nonlinear["alpha"]))
    return rows


# ------------------------------------------------------------------ device tables

def device_rows():
    rows = []
    for width, spec in DEVICE.items():
        g_full = ribbon_clearance(CATHETER_ID, spec["width"], GUIDE_T)
        for label, g in (("ribbon in 200 um tube", g_full), ("half clearance", g_full / 2),
                         ("no clearance", 0.0)):
            if g > 0:
                pose = exit_pose_nonlinear(spec["radius"], g)
                alpha, e, inner = pose["alpha"], g / 2, pose["inner_contact_mm"]
            else:
                alpha, e, inner = 0.0, 0.0, math.nan
            row = dict(width_um=width, R_mm=spec["radius"], case=label, clearance_um=1000 * g,
                       exit_angle_deg=deg(alpha), exit_offset_um=1000 * e,
                       inner_contact_mm=inner)
            for d in (0.5, 1.0, 2.0):
                row[f"y_at_{d:g}mm_um"] = 1000 * y_at(d, spec["radius"], alpha, e)
            row["first_contact_ICA_halfwidth_mm"] = first_wall_contact(
                spec["radius"], alpha, e, ICA_HALF_WIDTH)
            rows.append(row)
    return rows


def device_pair_rows():
    """Repeat the 400 cross-width S6 comparisons with clearance-set exit poses."""
    with (ROOT / "figureS6" / "fits.csv").open(encoding="utf-8-sig") as f:
        fits = [r for r in csv.DictReader(f) if r["include"].strip() == "1"]
    narrow = [r for r in fits if int(r["width_um"]) == 25]
    wide = [r for r in fits if int(r["width_um"]) == 75]
    gN = ribbon_clearance(CATHETER_ID, 0.025, GUIDE_T)
    gW = ribbon_clearance(CATHETER_ID, 0.075, GUIDE_T)
    pose = {}
    for r, g in [(r, gN) for r in narrow] + [(r, gW) for r in wide]:
        radius = float(r["radius_mm"])
        pose[(r["width_um"], r["sample"])] = (radius, exit_pose_nonlinear(radius, g)["alpha"], g / 2)
    rows = []
    d = 1.0
    for a, b in product(narrow, wide):
        rN, aN, eN = pose[(a["width_um"], a["sample"])]
        rW, aW, eW = pose[(b["width_um"], b["sample"])]
        row = dict(sample25=a["sample"], sample75=b["sample"], R25_mm=rN, R75_mm=rW,
                   exit25_deg=deg(aN), exit75_deg=deg(aW))
        row["gap_um_no_clearance"] = 1000 * (y_at(d, rN, 0, 0) - y_at(d, rW, 0, 0))
        for extra in (0.0, 1.0, 2.0, 5.0):
            t = math.radians(extra)
            row[f"gap_um_clearance_opposed_{extra:g}deg"] = 1000 * (
                y_at(d, rN, aN - t, eN) - y_at(d, rW, aW + t, eW))
        root = brentq(lambda t: y_at(d, rN, aN - t, eN) - y_at(d, rW, aW + t, eW),
                      0, math.radians(30))
        row["cancel_extra_opposed_yaw_deg_each"] = deg(root)
        rows.append(row)
    return rows


# ------------------------------------------------------------------ figures

def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def figure_regimes(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), layout="constrained")
    ax = axes[0]
    g, length = 0.06, 12
    for group, color, label in (("T", TIGHT, "T, R = 85 mm (four-point)"),
                                ("M", GENTLE, "M, R = 185 mm (three-point)")):
        q = solve_qp(g, length, 1 / BENCH_R[group], step=0.02)
        ax.plot(q["x"], 1000 * q["w"], color=color, lw=2, label=label)
        xs = np.linspace(0, 2.5, 50)
        ax.plot(xs, 1000 * np.array([y_at(x, BENCH_R[group], q["alpha"], q["e"]) for x in xs]),
                color=color, lw=2, ls=(0, (3, 2)))
        hits = np.flatnonzero(q["contact"])
        # One marker per contact run; a run longer than one node is drawn as a bar.
        runs = np.split(hits, np.flatnonzero(np.diff(hits) > 1) + 1)
        for run in runs:
            xs_run, ys_run = q["x"][run], 1000 * q["w"][run]
            if xs_run[-1] - xs_run[0] > 0.05:
                ax.plot(xs_run, ys_run, color=color, lw=6, solid_capstyle="round", alpha=0.6)
            ax.plot(xs_run.mean(), ys_run.mean(), "o", ms=7, color=color, mec="white", mew=1.0,
                    zorder=4)
    for yw in (30, -30):
        ax.plot([-length, 0], [yw, yw], color=INK, lw=1.2)
    ax.axvline(0, color=MUTED, lw=0.8, ls=":")
    ax.text(-length + 0.2, 33, "slot wall, g = 0.06 mm", color=MUTED, fontsize=8.5)
    ax.text(0.15, -55, "exit lip", color=MUTED, fontsize=8.5)
    ax.set(xlim=(-12.4, 2.6), ylim=(-62, 120), xlabel="x along the guide (mm)",
           ylabel="Centerline y (µm)")
    ax.set_title("A   Shapes inside a 12 mm guide (dots: wall contact)", loc="left",
                 fontsize=10.5, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(ax)

    ax = axes[1]
    lengths = np.linspace(6, 26, 401)
    for group, color in (("T", TIGHT), ("M", GENTLE)):
        radius = BENCH_R[group]
        for g, dash in ((0.06, "-"), (0.12, (0, (4, 2)))):
            vals, lo, hi = [], [], []
            for L in lengths:
                p = exit_pose(radius, g, L)
                vals.append(deg(p["alpha"]))
                lo.append(deg(p.get("alpha_min", p["alpha"])))
                hi.append(deg(p.get("alpha_max", p["alpha"])))
            vals, lo, hi = map(np.array, (vals, lo, hi))
            fits = np.array([regime(radius, g, L) == "fits" for L in lengths])
            ax.plot(lengths[~fits], vals[~fits], color=color, lw=2, ls=dash)
            if fits.any():
                ax.fill_between(lengths[fits], lo[fits], hi[fits], color=color, alpha=0.18, lw=0)
            for bound, mark in ((math.sqrt(24 * g * radius), "|"),):
                if lengths[0] < bound < lengths[-1]:
                    p = exit_pose(radius, g, bound * 1.0001)
                    ax.plot(bound, deg(p["alpha"]), marker="o", ms=5, color=color,
                            mec="white", mew=0.8)
            nudge = {("T", 0.06): 0.07, ("M", 0.12): -0.07}.get((group, g), 0.0)
            ax.text(26.3, vals[-1] + nudge, f"{group}, g = {g:g} mm", color=INK, fontsize=8.5,
                    va="center")
    ax.set(xlim=(6, 31.5), ylim=(0.5, 3.6), xlabel="Guide length L (mm)",
           ylabel="Exit tangent from guide axis (°)")
    ax.set_title("B   Clearance alone tilts the exit; dots: start of four-point", loc="left",
                 fontsize=10.5, color=INK)
    ax.text(6.3, 3.45, "shaded: pose not unique (arc fits in slot)", fontsize=8.5, color=MUTED)
    style(ax)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def figure_bench(path, bench):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), layout="constrained")
    ax = axes[0]
    theta = np.linspace(0, 3, 301)
    for label, aT, aM, color, dash in (
            ("exit tangent = setting (note of 12-03)", 0.0, 0.0, MUTED, (0, (4, 2))),
            ("plus clearance, g = 0.06, L = 18", exit_pose(85, 0.06, 18)["alpha"],
             exit_pose(185, 0.06, 18)["alpha"], INK, "-")):
        dy = [y_at(D_BENCH, 85, aT - math.radians(t), 0) - y_at(D_BENCH, 185, aM + math.radians(t), 0)
              for t in theta]
        ax.plot(theta, dy, color=color, lw=2, ls=dash, label=label)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(1.5, color=MUTED, lw=0.8, ls=":")
    ax.text(1.55, 0.38, "planned ±1.5°", fontsize=8.5, color=MUTED)
    ax.set(xlabel="Opposed setting magnitude, T at −θ and M at +θ (°)",
           ylabel="Δy = y_T − y_M at x = 10 mm (mm)", xlim=(0, 3))
    ax.set_title("A   Reversal margin shrinks when the exit tilts", loc="left",
                 fontsize=10.5, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    style(ax)

    ax = axes[1]
    gs = np.linspace(0.02, 0.14, 121)
    for length, dash in ((12, (0, (4, 2))), (18, "-")):
        vals = []
        for g in gs:
            pT, pM = exit_pose(85, g, length), exit_pose(185, g, length)
            vals.append(np.nan if "fits" in (pT["regime"], pM["regime"])
                        else y_at(D_BENCH, 85, pT["alpha"] - math.radians(1.5), g / 2)
                        - y_at(D_BENCH, 185, pM["alpha"] + math.radians(1.5), g / 2))
        ax.plot(gs, vals, color=INK, lw=2, ls=dash)
        last = np.flatnonzero(np.isfinite(vals))[-1]
        note = " (M arc fits beyond)" if length == 12 else ""
        ax.text(gs[last] + 0.002, vals[last], f"L = {length} mm{note}", fontsize=8.5, color=INK,
                va="center")
    ax.axhline(-0.2058, color=MUTED, lw=1, ls=":")
    ax.text(0.021, -0.198, "without clearance: −0.206 mm", fontsize=8.5, color=MUTED)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set(xlabel="Slot clearance g = slot width − strip thickness (mm)",
           ylabel="Opposed Δy at ±1.5° (mm)", xlim=(0.02, 0.16), ylim=(-0.23, 0.02))
    ax.set_title("B   Planned opposed condition vs clearance", loc="left", fontsize=10.5,
                 color=INK)
    style(ax)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def figure_device(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.4, 4.0), layout="constrained")
    for width, color in ((25, TIGHT), (75, GENTLE)):
        spec = DEVICE[width]
        g = ribbon_clearance(CATHETER_ID, spec["width"], GUIDE_T)
        a = exit_pose_nonlinear(spec["radius"], g)["alpha"]
        for alpha, e, dash in ((a, g / 2, "-"), (0.0, 0.0, (0, (4, 2)))):
            stop = first_wall_contact(spec["radius"], alpha, e, ICA_HALF_WIDTH)
            xs = np.linspace(0, stop if math.isfinite(stop) else 3, 200)
            ys = [y_at(x, spec["radius"], alpha, e) for x in xs]
            ax.plot(xs, 1000 * np.array(ys), color=color, lw=2, ls=dash)
            if math.isfinite(stop):
                ax.plot(stop, 1000 * ICA_HALF_WIDTH, "o", ms=6, color=color, mec="white", mew=0.8)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=TIGHT, lw=2, label="25 µm guide, R = 8.5 mm"),
               Line2D([], [], color=GENTLE, lw=2, label="75 µm guide, R = 18.5 mm"),
               Line2D([], [], color=INK, lw=2, label="exit set by catheter clearance"),
               Line2D([], [], color=INK, lw=2, ls=(0, (4, 2)),
                      label="exit on axis, tangent along axis (note of 12-03)")]
    fig.legend(handles=handles, frameon=False, fontsize=8.5, loc="outside lower center", ncol=2)
    ax.axhline(1000 * ICA_HALF_WIDTH, color=INK, lw=1.2)
    ax.axhline(0, color=MUTED, lw=0.8, ls=":")
    ax.text(0.03, 207, "ICA phantom side wall, 200 µm from the catheter axis", fontsize=8.5,
            color=MUTED)
    ax.set(xlim=(0, 3.0), ylim=(-10, 230), xlabel="Distance from catheter tip (mm)",
           ylabel="Lateral position (µm)")
    ax.set_title("Clearance in a 200 µm catheter moves first wall contact to ≈0.5–0.8 mm",
                 loc="left", fontsize=10.5, color=INK)
    style(ax)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    bench = bench_rows()
    write("bench_exit_pose.csv", bench)
    write("validation.csv", validation_rows())
    write("friction.csv", friction_rows())
    write("upstream_clamp.csv", upstream_rows())
    write("device_exit_pose.csv", device_rows())
    pairs = device_pair_rows()
    write("device_specimen_pairs.csv", pairs)
    figure_regimes(OUT / "exit_regimes.png")
    figure_bench(OUT / "bench_reversal_margin.png", bench)
    figure_device(OUT / "device_exit.png")
    gaps0 = np.array([p["gap_um_no_clearance"] for p in pairs])
    gaps = np.array([p["gap_um_clearance_opposed_0deg"] for p in pairs])
    cancel = np.array([p["cancel_extra_opposed_yaw_deg_each"] for p in pairs])
    print("S6 pairs at d = 1 mm: median gap without/with clearance (um):",
          round(float(np.median(gaps0)), 1), round(float(np.median(gaps)), 1))
    for extra in (1, 2, 5):
        k = f"gap_um_clearance_opposed_{extra}deg"
        print(f"  positive with {extra} deg extra opposed yaw:",
              sum(p[k] > 0 for p in pairs), "/", len(pairs))
    print("  canceling extra opposed yaw per strip, 10/50/90 %:",
          np.round(np.percentile(cancel, [10, 50, 90]), 2))


if __name__ == "__main__":
    main()
