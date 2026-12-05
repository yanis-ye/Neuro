"""Recompute the swelling-shape screening study, figures and machine-readable output."""

import argparse
import csv
import json
from pathlib import Path
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from branch_selection.branch_rules import (
    CARINA_X_MM, CARINA_Y_MM, branch_margin, margin_from_tip_y,
)
from swelling_shape.model import (
    SaltResponse, curvature_fraction, laminate_response, moving_crossing, neutral_axis_lever,
    radius_for_static_crossing, uptake,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results"
C_IN, C_OUT = 1.0, 0.15  # Illustrative laboratory baths, mol/L.
PVA_STRETCH = (2.8987922390770486, 3.2279254614149773)  # Verified local PWS model.
SUBSTRATE_UM, SUBSTRATE_MPA = 10.0, 3000.0
DEMO_GEL_UM, DEMO_GEL_MPA, DIFFUSIVITY = 10.0, 1.0, 3e-10
LEVER = neutral_axis_lever(SUBSTRATE_UM, DEMO_GEL_UM, SUBSTRATE_MPA, DEMO_GEL_MPA)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def equilibrium_sources(pva_path):
    pairs = []
    for chi in (0.02, 0.05, 0.10):
        model = SaltResponse(chi_per_molar=chi)
        pairs.append((f"reduced_FR_slope_{chi:.2f}", model.stretch(C_IN), model.stretch(C_OUT)))

    pva = PVA_STRETCH
    if pva_path is not None:
        solve = runpy.run_path(str(pva_path))["solve_swelling"]
        results = solve("Na", "Cl", [C_IN, C_OUT])
        if any(not result["ok"] or result["stability"] != "stable" for result in results):
            raise ValueError("The local PVA source did not give stable equilibria at both baths.")
        pva = tuple(result["lambda"] for result in results)
        if not np.allclose(pva, PVA_STRETCH, rtol=1e-8, atol=0):
            raise ValueError("The supplied PVA model differs from the screened reference version.")
    pairs.append(("local_PVA_bulk_M1_NaCl", *pva))
    return [dict(model=name, c_inside_molar=C_IN, c_outside_molar=C_OUT,
                 stretch_inside=inside, stretch_outside=outside, free_strain=outside / inside - 1)
            for name, inside, outside in pairs]


def laminate_sweep(strains):
    rows = []
    for record in strains:
        for h_g in (5.0, 10.0, 20.0, 50.0):
            for e_g in (0.1, 1.0, 10.0):
                eps, kappa = laminate_response(SUBSTRATE_UM, h_g, SUBSTRATE_MPA,
                                               e_g, record["free_strain"])
                rows.append(dict(model=record["model"], free_strain=record["free_strain"],
                                 h_substrate_um=SUBSTRATE_UM, h_gel_um=h_g,
                                 substrate_modulus_mpa=SUBSTRATE_MPA, gel_modulus_mpa=e_g,
                                 interface_strain=eps, kappa_eq_per_mm=kappa, radius_eq_mm=1 / kappa))
    return rows


def phase_screen(numbers, radii):
    rows = []
    gap = np.full((len(radii), len(numbers)), np.nan)
    for i, radius in enumerate(radii):
        for j, number in enumerate(numbers):
            reach = moving_crossing(CARINA_X_MM, radius, number, lever=LEVER)
            y, length, theta = reach if reach else (None, None, None)
            margin = margin_from_tip_y(y) if reach else None
            if reach:
                gap[i, j] = 1000 * margin
            rows.append(dict(swelling_number=number, equilibrium_radius_mm=radius,
                             phase=("upper" if margin > 0 else "lower") if reach else "turns_before_plane",
                             y_um=1000 * y if reach else None,
                             margin_um=1000 * margin if reach else None,
                             deployed_length_mm=length, tip_angle_deg=np.degrees(theta) if reach else None))
    return rows, gap


def passive_reference():
    rows = []
    with (ROOT / "figureS6" / "fits.csv").open(encoding="utf-8-sig") as file:
        fits = list(csv.DictReader(file))
    groups = sorted({int(row["width_um"]) for row in fits})
    for group in groups:
        mean_radius = np.mean([float(row["radius_mm"]) for row in fits
                               if int(row["width_um"]) == group and row["include"].strip() == "1"])
        for loss in (0, 0.07, 0.19):
            curvature = (1 - loss) / mean_radius
            margin = branch_margin(0, curvature)
            rows.append(dict(width_um=group, s6_mean_radius_mm=mean_radius, assumed_loss_fraction=loss,
                             y_um=1000 * (margin + CARINA_Y_MM), margin_um=1000 * margin))
    return rows


def render(numbers, radii, gap, time, curvature, tau, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
                         "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "white"})
    fig, (ax, ab) = plt.subplots(1, 2, figsize=(7.2, 2.75), layout="constrained",
                                 gridspec_kw={"width_ratios": (1.45, 1)})
    cmap = plt.get_cmap("RdBu")
    mesh = ax.pcolormesh(numbers, radii, np.ma.masked_invalid(gap), cmap=cmap,
                         vmin=-45, vmax=45, shading="nearest", rasterized=True)
    ax.set_facecolor("#E4E5E8")
    ax.contour(numbers, radii, gap, levels=[0], colors="#132739", linewidths=1.4)
    ax.scatter([.01, 1], [.2, .2], facecolors="white", edgecolors="#132739",
               linewidths=1.1, s=17, zorder=3)
    ax.set(xscale="log", yscale="log", xlabel=r"Swelling number  $v\tau/d_C$",
           ylabel=r"Equilibrium radius  $R_\infty$ (mm)")
    ax.set_title("A   First crossing of the ridge plane", loc="left")
    ax.set_yticks([.01, .02, .05, .1, .2, .5], ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
    ax.text(0.025, 0.96, "Gray: turns before plane", transform=ax.transAxes, va="top",
            fontsize=7, color="#293646", bbox={"facecolor": "white", "alpha": .92, "edgecolor": "none", "pad": 2})
    cbar = fig.colorbar(mesh, ax=ax, shrink=.88, pad=.02)
    cbar.set_label(r"Ridge margin (µm)")
    cbar.set_ticks([-40, 0, 40])

    ab.plot(time, curvature, color="#177477", lw=2.5)
    ab.axvline(tau, color="#65778A", lw=.9, ls="--")
    ab.scatter([tau], [curvature_fraction(1, LEVER)], color="#177477", s=18, zorder=3)
    ab.text(tau + .04, .27, r"$\tau=h_g^2/D=0.333$ s", color="#465972", fontsize=8)
    ab.set(xlabel="Time outside the slot (s)", ylabel=r"Normalized curvature  $\kappa/\kappa_\infty$",
           xlim=(0, time[-1]), ylim=(0, 1.04))
    ab.set_title("B   Curvature buildup", loc="left")
    ab.grid(axis="y", color="#DEE2E6", zorder=0)
    fig.savefig(output, dpi=260)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pva-model", type=Path, help="Optional path to independently rerun the local PVA API.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    strains = equilibrium_sources(args.pva_model)
    laminates = laminate_sweep(strains)
    passive = passive_reference()
    numbers = np.geomspace(0.005, 100, 64)
    radii = np.geomspace(0.008, 0.65, 64)
    phase, gaps = phase_screen(numbers, radii)
    pva_rows = [row for row in laminates if row["model"] == "local_PVA_bulk_M1_NaCl"]
    demo = next(r for r in pva_rows if r["h_gel_um"] == DEMO_GEL_UM and r["gel_modulus_mpa"] == DEMO_GEL_MPA)
    tau = (DEMO_GEL_UM * 1e-6)**2 / DIFFUSIVITY
    time = np.linspace(0, 3 * tau, 161)
    geometry_curvature = curvature_fraction(time / tau, LEVER)
    transient = [dict(time_s=t, mean_uptake=u, normalized_curvature=f,
                      transferred_pva_kappa_per_mm=f * demo["kappa_eq_per_mm"])
                 for t, u, f in zip(time, uptake(time / tau), geometry_curvature)]

    convergence = []
    for number, radius in ((0.01, 0.20), (1.0, 0.20), (10.0, 0.20), (0.01, 0.165)):
        for points in (41, 81, 161, 321):
            y, length, _ = moving_crossing(CARINA_X_MM, radius, number, point_count=points, lever=LEVER)
            convergence.append(dict(swelling_number=number, radius_mm=radius, points=points,
                                    margin_um=1000 * margin_from_tip_y(y), deployed_length_mm=length))

    def margin_at_r02(number):
        return margin_from_tip_y(moving_crossing(CARINA_X_MM, .2, number, lever=LEVER)[0])

    for filename, rows in (("equilibria.csv", strains), ("laminate_screen.csv", laminates),
                           ("passive_reference.csv", passive), ("phase_map.csv", phase),
                           ("swelling_transient.csv", transient), ("convergence.csv", convergence)):
        write_csv(args.output / filename, rows)
    stats = dict(
        station_mm=CARINA_X_MM, ridge_mm=CARINA_Y_MM,
        static_threshold_radius_mm=radius_for_static_crossing(CARINA_X_MM, CARINA_Y_MM),
        transferred_pva_free_strain=demo["free_strain"],
        representative_pva_equilibrium_radius_mm=demo["radius_eq_mm"],
        smallest_pva_equilibrium_radius_mm=min(r["radius_eq_mm"] for r in pva_rows),
        nominal_tau_s=tau, nominal_kinetics_diffusivity_m2_per_s=DIFFUSIVITY,
        neutral_axis_lever_in_gel_thicknesses=LEVER,
        margin_um_at_R0p2_q0p01=1000 * margin_at_r02(.01),
        margin_um_at_R0p2_q1=1000 * margin_at_r02(1),
        critical_swelling_number_at_R0p2=brentq(margin_at_r02, .01, 5),
        phase_grid_shape=list(gaps.shape),
        phase_counts={name: sum(r["phase"] == name for r in phase)
                      for name in ("upper", "lower", "turns_before_plane")},
    )
    with (args.output / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(stats, file, indent=2, allow_nan=False)
    render(numbers, radii, gaps, time, geometry_curvature, tau, args.output / "swelling_overview.png")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
