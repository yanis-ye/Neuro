"""Regenerate the synthetic magnetic branch maps and validate selected equilibria."""

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from branch_selection.branch_rules import CARINA_X_MM, CARINA_Y_MM, branch_margin
from branch_selection.contact_elastica import solve_elastica
from branch_selection.y_channel import channel_walls


HERE = Path(__file__).resolve().parent
DS = np.linspace(0., 1.5, 61)
FIELDS = np.linspace(-300., 300., 121)
DESIGNS = {"T": (25., 8.82), "M": (75., 18.10)}  # width (µm), S6 mean radius (mm)
OFFSETS = {"centered": 0., "near_splitter": 0.048}
MAG_LENGTH = 1.0   # mm, measured rearward from the tip
SATURATION = 1e5   # A/m, assumed remanence magnitude in this permanent-dipole model
UNIFORM = np.ones(4)
COMPARISON_FIELD = 20.  # mT


def section_rigidity(width_um, coated):
    """EI about the through-thickness weak bending axis, in N m²."""
    width = width_um * 1e-6
    layers = [(10e-6, 3e9)] + ([(5e-6, 2e6)] if coated else [])
    thickness, modulus = np.asarray(layers).T
    z = np.cumsum(thickness) - thickness / 2
    ea = modulus * width * thickness
    neutral = ea @ z / ea.sum()
    return float(ea @ (thickness**2 / 12 + (z - neutral)**2))


def material(distance_from_tip, design, field_mT, pattern):
    width, _ = DESIGNS[design]
    coated = distance_from_tip < MAG_LENGTH
    regions = np.minimum((distance_from_tip / (MAG_LENGTH / 4)).astype(int), 3)
    ei = np.where(coated, section_rigidity(width, True), section_rigidity(width, False))
    # Signed field along ±y; axial remanence rotates with the local rod tangent.
    q = coated * np.asarray(pattern)[regions] * SATURATION * width * 1e-6 * 5e-6 * field_mT / 1000
    return ei, q


def small_slope_response(x, ei_N_m2, torque_N):
    """Exact piecewise-constant linear beam response on a supplied x grid."""
    h = np.diff(x)
    ei = ei_N_m2 * 1e6  # N mm²
    m = np.cumsum((torque_N * h)[::-1])[::-1]
    a = np.r_[0., np.cumsum((m * h - torque_N * h**2 / 2) / ei)]
    y = np.r_[0., np.cumsum(a[:-1] * h + (m * h**2 / 2 - torque_N * h**3 / 6) / ei)]
    return a, y


def base_and_response(D, design, yaw_deg=0., offset=0., pattern=UNIFORM):
    """Exact unloaded arc + first-order response to one mT through a fixed clamp."""
    length = D + CARINA_X_MM
    material_boundaries = np.maximum(0., length - np.arange(1, 5) * MAG_LENGTH / 4)
    x = np.unique(np.r_[np.linspace(0., length, max(32, math.ceil(length / 0.006))),
                         material_boundaries, D])
    _, radius = DESIGNS[design]
    yaw = np.deg2rad(yaw_deg)
    sin_tip = np.sin(yaw) + x / radius
    theta = np.arcsin(sin_tip)
    y = offset + x * (np.sin(yaw) + sin_tip) / (np.cos(yaw) + np.sqrt(1 - sin_tip**2))
    ei, q = material(length - (x[1:] + x[:-1]) / 2, design, 1., pattern)
    aB, yB = small_slope_response(x, ei, q)
    return x, theta, y, aB, yB


def solve_at_splitter(D, design, field_mT, offset=0., yaw_deg=0., pattern=UNIFORM, segments=42):
    """Evaluate the constrained rod at the first feed length that reaches the splitter."""
    distance = D + CARINA_X_MM
    _, radius = DESIGNS[design]

    def solve(length):
        mid = (np.arange(segments) + 0.5) * length / segments
        ei, q = material(length - mid, design, field_mT, pattern)
        state = solve_elastica(length, 1 / radius, ei, yaw_deg=yaw_deg, offset_mm=offset,
                              walls=lambda x: channel_walls(x, D), magnetic_N=q, segments=segments)
        if not state["converged"]:
            raise RuntimeError(state["message"])
        return state

    length = brentq(lambda length: solve(length)["x_mm"][-1] - distance,
                    distance * (1 - 1e-9), distance * 1.35, xtol=5e-8)
    state = solve(length)
    if abs(state["x_mm"][-1] - distance) > 5e-6:
        raise RuntimeError("The splitter station was not resolved.")
    return state


def sweep():
    rows, shapes = [], {}
    for design in DESIGNS:
        for scenario, offset in OFFSETS.items():
            phase = []
            for D in DS:
                x, theta, y, aB, yB = base_and_response(D, design, offset=offset)
                angles = theta + FIELDS[:, None] * aB
                estimated = y + FIELDS[:, None] * yB
                lo, hi, *_ = channel_walls(x, D)
                clear = np.minimum(estimated - lo, hi - estimated).min(axis=1)
                usable = (clear >= 0) & (np.rad2deg(abs(angles)).max(axis=1) <= 20)
                margins = estimated[:, -1] - CARINA_Y_MM
                phase.append(np.where(usable, margins, np.nan))
                for i, B in enumerate(FIELDS):
                    rows.append(dict(design=design, scenario=scenario, D_mm=D, field_mT=B,
                                     predicted_margin_um=1e3 * margins[i],
                                     predicted_tip_yaw_deg=np.rad2deg(angles[i, -1]),
                                     wall_clearance_um=1e3 * clear[i],
                                     rule_status=("usable" if usable[i] else "wall_or_angle_limit"),
                                     branch=("upper" if margins[i] > 0 else "lower"
                                             if margins[i] < 0 else "separatrix") if usable[i] else ""))
            shapes[design, scenario] = np.asarray(phase)
    return rows, shapes


def threshold_rows():
    rows = []
    for design in DESIGNS:
        for scenario, offset in OFFSETS.items():
            for D in DS:
                x, theta, y, aB, yB = base_and_response(D, design, offset=offset)
                crossing = (CARINA_Y_MM - y[-1]) / yB[-1]
                lo, hi, *_ = channel_walls(x, D)
                profile = y + crossing * yB
                valid = (abs(crossing) <= FIELDS[-1] and np.all((profile >= lo) & (profile <= hi))
                         and np.rad2deg(abs(theta + crossing * aB)).max() <= 20)
                rows.append(dict(design=design, scenario=scenario, D_mm=D,
                                 passive_margin_um=1e3 * (y[-1] - CARINA_Y_MM),
                                 rule_threshold_mT=crossing if valid else None,
                                 threshold_status="within_grid" if valid else "not_resolved_in_grid"))
    return rows


def programmed(design, D, offset, B=COMPARISON_FIELD):
    """Maximize first-order margin at a fixed field with equal remanence budget."""
    weights = np.array([base_and_response(D, design, offset=offset, pattern=row)[-1][-1] * B
                        for row in np.eye(4)])
    # A transfer from a lower-weight to a higher-weight bin cannot reduce margin.
    # With two unit budgets, fill the top two bins, breaking equal weights distally.
    pattern = np.zeros(4)
    pattern[np.argsort(-weights, kind="stable")[:2]] = 1.
    return pattern


def comparison_rows():
    rows = []
    offset = OFFSETS["near_splitter"]
    for design in DESIGNS:
        for D in (0., 0.4, 0.838, 1.5):
            initial = solve_at_splitter(D, design, 0., offset=offset)
            for name, pattern in (("uniform", UNIFORM * 0.5),
                                  ("programmed", programmed(design, D, offset))):
                _, _, y, aB, yB = base_and_response(D, design, offset=offset, pattern=pattern)
                solved = solve_at_splitter(D, design, COMPARISON_FIELD, offset=offset, pattern=pattern)
                rows.append(dict(design=design, D_mm=D, field_mT=COMPARISON_FIELD, pattern=name,
                                 **{f"M_fraction_distal_bin_{i+1}": level for i, level in enumerate(pattern)},
                                 added_margin_um=1e3 * yB[-1] * COMPARISON_FIELD,
                                 margin_um=1e3 * (y[-1] - CARINA_Y_MM + yB[-1] * COMPARISON_FIELD),
                                 tip_angle_change_deg=np.rad2deg(aB[-1] * COMPARISON_FIELD),
                                 elasticity_added_margin_um=1e3 * (solved["y_mm"][-1] - initial["y_mm"][-1]),
                                 elasticity_wall_active=solved["wall_active"]))
    return rows


def near_separatrix_checks():
    """Find and check a small setback interval in which ±20 mT changes the sign."""
    rows = []
    for design in DESIGNS:
        for name, offset in OFFSETS.items():
            def margin(D, B):
                _, _, y, _, yB = base_and_response(D, design, offset=offset)
                return y[-1] + B * yB[-1] - CARINA_Y_MM

            D0 = brentq(lambda D: margin(D, 0.), 0., 1.5)
            D20 = brentq(lambda D: margin(D, COMPARISON_FIELD), 0., 1.5)
            D = (D0 + D20) / 2
            released = [solve_at_splitter(D, design, B, offset=offset) for B in (0., COMPARISON_FIELD)]
            margins = [1e3 * (state["y_mm"][-1] - CARINA_Y_MM) for state in released]
            rows.append(dict(design=design, scenario=name, offset_um=1e3 * offset,
                             passive_crossing_D_mm=D0, positive_20mT_crossing_D_mm=D20,
                             change_in_threshold_D_um=1e3 * (D0 - D20), sample_D_mm=D,
                             passive_elastica_margin_um=margins[0], positive_20mT_elastica_margin_um=margins[1],
                             elastica_reversal_verified=bool(margins[0] < 0 < margins[1])))
    return rows


def validations():
    rows = []
    for design in DESIGNS:
        cases = [(D, B, offset) for D in (0., 0.438, 0.838, 1.5)
                 for B, offset in ((0., 0.), (20., 0.048), (-20., 0.048))]
        for D in (0., 0.438, 0.838):
            for offset in OFFSETS.values():
                _, _, y, _, yB = base_and_response(D, design, offset=offset)
                field = (CARINA_Y_MM - y[-1]) / yB[-1]
                if abs(field) <= FIELDS[-1]:
                    cases.extend((D, B, offset) for B in (field - 5., field + 5.))
        cases.append((1.5, 300., 0.048))
        for D, B, offset in cases:
            _, _, y, aB, yB = base_and_response(D, design, offset=offset)
            approximate = y[-1] + B * yB[-1] - CARINA_Y_MM
            try:
                solved = solve_at_splitter(D, design, B, offset=offset)
                exact = solved["y_mm"][-1] - CARINA_Y_MM
                rows.append(dict(design=design, D_mm=D, B_mT=B, e_mm=offset, converged=True,
                                 wall_active=solved["wall_active"], approx_margin_um=1e3 * approximate,
                                 elasticity_margin_um=1e3 * exact, abs_difference_um=1e3 * abs(approximate - exact),
                                 rule_angle_change_deg=np.rad2deg(B * aB[-1]),
                                 elastic_tip_yaw_deg=np.rad2deg(solved["theta_rad"][-1]),
                                 rule_agrees=bool(np.sign(approximate) == np.sign(exact))))
            except (RuntimeError, ValueError) as error:
                rows.append(dict(design=design, D_mm=D, B_mT=B, e_mm=offset, converged=False, error=str(error)))
    return rows


def save_csv(path, rows):
    keys = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(rows)


def figure(path, shapes, compared):
    fig = plt.figure(figsize=(11.8, 4.65), layout="constrained")
    grid = fig.add_gridspec(2, 3)
    palette = matplotlib.colors.ListedColormap(["#17608c", "#efab61"])
    palette.set_bad("#dddddd")
    for i, (scenario, offset) in enumerate(OFFSETS.items()):
        for j, design in enumerate(DESIGNS):
            ax = fig.add_subplot(grid[i, j])
            values = shapes[design, scenario].T
            ax.pcolormesh(DS, FIELDS, np.ma.masked_invalid((values > 0).astype(float) + 0 * values),
                          shading="nearest", cmap=palette, vmin=0, vmax=1)
            ax.contour(DS, FIELDS, values, levels=[0.], colors="black", linewidths=1.1)
            ax.axhline(0, color="white", linewidth=0.8, linestyle=":")
            ax.axhline(COMPARISON_FIELD, color="white", linewidth=0.8, linestyle="--")
            ax.axhline(-COMPARISON_FIELD, color="white", linewidth=0.8, linestyle="--")
            ax.set_title(f"{design} · outlet offset {1000 * offset:g} µm", loc="left", fontsize=11)
            ax.set(xlim=(0, 1.5), ylim=(-300, 300))
            if i == 1:
                ax.set_xlabel("Setback from fork (mm)")
            if j == 0:
                ax.set_ylabel("Signed field (mT)")

    response_ax, pattern_ax = (fig.add_subplot(grid[row, 2]) for row in range(2))
    for pattern, color, marker in [("uniform", "#17608c", "o"), ("programmed", "#c86a34", "s")]:
        data = [r for r in compared if r["design"] == "T" and r["pattern"] == pattern]
        response_ax.plot([r["D_mm"] for r in data], [r["elasticity_added_margin_um"] for r in data],
                         color=color, marker=marker, label=pattern.capitalize())
        point = next(r for r in data if r["D_mm"] == 0.838)
        pattern_ax.stairs([point[f"M_fraction_distal_bin_{i+1}"] for i in range(4)],
                          np.linspace(0, 1, 5), baseline=None, color=color, linewidth=2)
    response_ax.set_title("T · equal remanence budget, +20 mT", loc="left", fontsize=11)
    response_ax.set(xlabel="Setback from fork (mm)", ylabel="Added tip margin (µm)", xlim=(0, 1.5))
    response_ax.legend(frameon=False, fontsize=9, loc="upper left")
    pattern_ax.set_title("Remanence profile · 1 mm exposed", loc="left", fontsize=11)
    pattern_ax.set(xlabel="Distance behind the tip (mm)", ylabel="Remanence fraction",
                   xlim=(0, 1), ylim=(0, 1.12))
    for ax in (response_ax, pattern_ax):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Magnetic torque shifts branch selection near the separatrix\n"
                 "Blue lower branch   ·   orange upper branch   ·   gray wall or slope limit", fontsize=14)
    fig.savefig(path, dpi=210, facecolor="white")
    plt.close(fig)


def main():
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    rows, shapes = sweep()
    compared = comparison_rows()
    thresholds = threshold_rows()
    checks = validations()
    near = near_separatrix_checks()
    for name, data in (("phase.csv", rows), ("thresholds.csv", thresholds),
                       ("programmed_vs_uniform.csv", compared), ("elastica_validation.csv", checks),
                       ("near_separatrix.csv", near)):
        save_csv(out / name, data)
    figure(out / "magnetic_branching.png", shapes, compared)
    zero = [r for r in checks if r["converged"] and r["B_mT"] == 0.]
    key = dict(coated_EI_N_m2={g: section_rigidity(width, True) for g, (width, _) in DESIGNS.items()},
               D0_yaw_to_cross_deg={g: brentq(lambda yaw: branch_margin(0, 1 / radius, yaw), 0, 40)
                                    for g, (_, radius) in DESIGNS.items()},
               D0_passive_margin_um={g: float(1e3 * branch_margin(0, 1 / radius))
                                     for g, (_, radius) in DESIGNS.items()},
               D0_and_1mm_at_20mT=[r for r in checks if r["D_mm"] in (0., 0.838) and r["B_mT"] == 20.],
               validations=len(checks), validations_converged=sum(r["converged"] for r in checks),
               validations_sign_agreements=sum(r.get("rule_agrees", False) for r in checks),
               zero_field_max_difference_um=max(r["abs_difference_um"] for r in zero),
               near_separatrix=near,
               centered_passive_separation_um=1e3 * (branch_margin(0, 1/8.82) - branch_margin(0, 1/18.10)))
    (out / "key_metrics.json").write_text(json.dumps(key, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(key, indent=2))


if __name__ == "__main__":
    main()
