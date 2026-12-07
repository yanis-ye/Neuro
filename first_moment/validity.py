"""Audit the first curvature moment at a fixed axial splitter station.

This is a constant-intrinsic-curvature, planar, zero-field audit of the stylized
first fork. It does not validate magnetic, swelling or second-fork approximations.
X denotes axial station; arc length S is adjusted separately for the exact rod.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np
from scipy.optimize import brentq

from branch_selection.branch_rules import CARINA_X_MM, CARINA_Y_MM, PARENT_WIDTH_MM
from branch_selection.contact_elastica import solve_elastica
from branch_selection.y_channel import channel_walls
from inverse_design.model import EDGES, equilibrium


HALF_WIDTH = PARENT_WIDTH_MM / 2
CLASSIFICATION_TOL_MM = 1e-3  # Declare a one-micron numerical comparison band.
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results"


def branch_label(margin, tolerance=CLASSIFICATION_TOL_MM):
    """Comparison label, not an experimental uncertainty or success criterion."""
    return 1 if margin > tolerance else -1 if margin < -tolerance else 0


def circle_at_station(x, curvature, offset=0., yaw_deg=0.):
    """Exact first-forward unloaded circle, including its actual arc length."""
    yaw = np.deg2rad(yaw_deg)
    sine = np.sin(yaw) + curvature*x
    if x < 0 or abs(yaw) >= np.pi/2 or abs(sine) >= 1:
        raise ValueError("No first forward circle crossing at the requested station.")
    tip_angle = np.arcsin(sine)
    y = offset + x*(np.sin(yaw)+sine)/(np.cos(yaw)+np.sqrt(1-sine*sine))
    arc = x/np.cos(yaw) if abs(curvature) < 1e-12 else (tip_angle-yaw)/curvature
    return float(y), float(arc), float(tip_angle)


def circle_clearance(x, curvature, offset=0., yaw_deg=0.):
    """Exact minimum wall gap for a monotone circle and piecewise-linear walls.

    Extrema of y(x)-wall(x) occur at a wall corner or where tan(theta)=wall slope.
    Both walls have the same slope in this first-fork envelope.
    """
    setback = x-CARINA_X_MM
    if setback < -1e-12:
        raise ValueError("The splitter cannot precede the start of the fork.")
    setback = max(0., setback)
    points = [0., setback, x]
    if abs(curvature) > 1e-12:
        for left, right, slope in [(0., setback, 0.),
                                   (setback, x, CARINA_Y_MM/CARINA_X_MM)]:
            critical = (np.sin(np.arctan(slope))-np.sin(np.deg2rad(yaw_deg)))/curvature
            if left < critical < right:
                points.append(critical)
    values = np.asarray([circle_at_station(p, curvature, offset, yaw_deg)[0] for p in points])
    lower, upper, *_ = channel_walls(np.asarray(points), setback)
    return float(np.minimum(values-lower, upper-values).min())


def nonlinear_at_station(x, curvature, offset=0., yaw_deg=0., segments=24):
    """Adjust fed arc length until the constrained rod tip reaches axial X."""
    if x < CARINA_X_MM or abs(offset) > HALF_WIDTH:
        raise ValueError("Require X >= carina distance and an outlet inside the parent.")
    setback = x-CARINA_X_MM
    cache = {}
    restarts = 0

    def solve(arc):
        nonlocal restarts
        key = float(arc)
        if key not in cache:
            nearest = min(cache, key=lambda value: abs(value-key)) if cache else None
            start = cache[nearest]["theta_rad"][1:] if nearest is not None else None
            state = solve_elastica(arc, curvature, 6.25e-12, yaw_deg=yaw_deg,
                                   offset_mm=offset, segments=segments,
                                   walls=lambda coordinate: channel_walls(coordinate, setback), start=start)
            if not state["converged"]:
                # A straight start avoids natural-arc starts far outside the wall.
                # Retrying changes no model or constraint and remains logged.
                restarts += 1
                state = solve_elastica(arc, curvature, 6.25e-12, yaw_deg=yaw_deg,
                                       offset_mm=offset, segments=segments,
                                       walls=lambda coordinate: channel_walls(coordinate, setback),
                                       start=np.full(segments, np.deg2rad(yaw_deg)))
            if not state["converged"]:
                raise RuntimeError("Nonlinear optimizer: "+state["message"])
            cache[key] = state
        return cache[key]

    low = x
    high = x*1.12
    low_residual = solve(low)["x_mm"][-1]-x
    if abs(low_residual) < 1e-9:
        root = low
    else:
        while solve(high)["x_mm"][-1] < x:
            high *= 1.15
            if high > 1.8*x:
                raise RuntimeError("Could not bracket the first forward station.")
        root = brentq(lambda arc: solve(arc)["x_mm"][-1]-x, low, high,
                      xtol=2e-9, rtol=1e-10)
    state = solve(root)
    # The original solver constrains nodes only. Check the polygon at the wall
    # corner too; a node-feasible coarse mesh can cut a convex wall corner.
    check_x = np.unique(np.r_[state["x_mm"], setback])
    check_y = np.interp(check_x, state["x_mm"], state["y_mm"])
    lower, upper, *_ = channel_walls(check_x, setback)
    state["polygon_wall_clearance_mm"] = float(np.minimum(check_y-lower, upper-check_y).min())
    state["station_residual_mm"] = float(state["x_mm"][-1]-x)
    state["fed_length_mm"] = float(root)
    state["straight_start_retries"] = restarts
    if abs(state["station_residual_mm"]) > 1e-7:
        raise RuntimeError("Nonlinear tip missed the axial comparison station.")
    return state


def compare_case(x, curvature, offset, segments=24, kind="grid"):
    """One auditable row; all failed comparisons retain an explicit status."""
    linear_y = offset+curvature*x*x/2
    circle_y, circle_arc, circle_angle = circle_at_station(x, curvature, offset)
    row = dict(kind=kind, axial_X_mm=float(x), setback_D_mm=float(x-CARINA_X_MM),
               curvature_per_mm=float(curvature), curvature_X=float(curvature*x),
               outlet_offset_mm=float(offset), offset_over_halfwidth=float(offset/HALF_WIDTH),
               segments=segments, first_moment_y_mm=float(linear_y),
               first_moment_margin_mm=float(linear_y-CARINA_Y_MM),
               free_circle_y_mm=circle_y, free_circle_arc_mm=circle_arc,
               free_circle_tip_deg=float(np.rad2deg(circle_angle)),
               free_circle_wall_clearance_mm=circle_clearance(x, curvature, offset),
               nonlinear_status="not_run", linear_contact_status="not_run")
    try:
        state = nonlinear_at_station(x, curvature, offset, segments=segments)
        exact_y = state["y_mm"][-1]
        margin = exact_y-CARINA_Y_MM
        labels = [branch_label(linear_y-CARINA_Y_MM), branch_label(margin)]
        max_angle = float(np.max(np.abs(np.rad2deg(state["theta_rad"]))))
        near = 0 in labels
        mismatch = not near and labels[0] != labels[1]
        # Pre-contact natural circle violating a wall is the robust contact flag;
        # it is independent of mesh nodes lying just short of the wall corner.
        contact_required = row["free_circle_wall_clearance_mm"] < -1e-7
        category = 4 if near else 3 if mismatch else 1 if contact_required else 2 if max_angle > 20 else 0
        row.update(nonlinear_status="converged", nonlinear_y_mm=float(exact_y),
                   nonlinear_margin_mm=float(margin), nonlinear_fed_length_mm=state["fed_length_mm"],
                   station_residual_mm=state["station_residual_mm"],
                   straight_start_retries=state["straight_start_retries"],
                   nonlinear_wall_active=state["wall_active"], contact_required=contact_required,
                   nonlinear_wall_clearance_mm=state["wall_clearance_mm"],
                   polygon_wall_clearance_mm=state["polygon_wall_clearance_mm"],
                   nonlinear_max_angle_deg=max_angle, above_20_degrees=max_angle > 20,
                   first_moment_minus_nonlinear_mm=float(linear_y-exact_y),
                   linear_minus_nonlinear_um=float((linear_y-exact_y)*1e3),
                   near_splitter=near, raw_branch_disagreement=mismatch,
                   branch_disagreement=mismatch, category=category,
                   mesh_status="coarse_no_trigger")
    except (RuntimeError, ValueError) as error:
        row.update(nonlinear_status="failed", nonlinear_error=str(error), category=5)
    try:
        small = equilibrium(np.full(len(EDGES)-1, curvature), x-CARINA_X_MM,
                            0., offset, 1., CARINA_X_MM, x/segments)
        row.update(linear_contact_status="converged", linear_contact_y_mm=float(small.y[-1]),
                   linear_contact_nodes=int(small.contact), linear_contact_kkt=small.projected_gradient)
        if row["nonlinear_status"] == "converged":
            a = branch_label(small.y[-1]-CARINA_Y_MM)
            b = branch_label(row["nonlinear_margin_mm"])
            row["linear_contact_branch_disagreement"] = a != b and a != 0 and b != 0
            row["raw_linear_contact_branch_disagreement"] = row["linear_contact_branch_disagreement"]
            row["linear_contact_minus_nonlinear_um"] = float((small.y[-1]-row["nonlinear_y_mm"])*1e3)
    except (RuntimeError, ValueError) as error:
        row.update(linear_contact_status="failed", linear_contact_error=str(error))
    return row


def refine_required(row):
    """Refine every branch flip or >1 µm wall-corner penetration, or mark unresolved."""
    if row["nonlinear_status"] != "converged":
        return row
    triggered = (row["raw_branch_disagreement"] or row.get("raw_linear_contact_branch_disagreement", False)
                 or row["polygon_wall_clearance_mm"] < -.001)
    if not triggered:
        return row
    previous = row
    attempted = []
    for segments in (48, 96):
        attempted.append(segments)
        fine = compare_case(row["axial_X_mm"], row["curvature_per_mm"],
                            row["outlet_offset_mm"], segments=segments, kind=row["kind"])
        if fine["nonlinear_status"] != "converged":
            previous["failed_refinement_error"] = fine.get("nonlinear_error", "unknown failure")
            break
        difference = abs(fine["nonlinear_y_mm"]-previous["nonlinear_y_mm"])
        same_branch = branch_label(fine["nonlinear_margin_mm"]) == branch_label(previous["nonlinear_margin_mm"])
        fine["refinement_difference_mm"] = difference
        fine["refinement_label_agreement"] = same_branch
        if fine["polygon_wall_clearance_mm"] >= -.001 and difference <= .001 and same_branch:
            fine["mesh_status"] = f"refined_{segments}"
            fine["attempted_refinement_segments"] = ";".join(map(str, attempted))
            return fine
        previous = fine
    previous["mesh_status"] = "unresolved_after_refinement"
    previous["category"] = 6
    previous["branch_disagreement"] = False
    previous["linear_contact_branch_disagreement"] = False
    previous["attempted_refinement_segments"] = ";".join(map(str, attempted))
    return previous


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_grid(rows, lengths, curvature_lengths, output, stress=()):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6), constrained_layout=True)
    colors = ["#b8d9cf", "#f1c57a", "#8db3d9", "#cf5660", "#e1dde7", "#303030", "#bf91c5"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-.5, 7.5), 7)
    for col, ratio in enumerate([-.5, 0., .5]):
        selected = [row for row in rows if abs(row["offset_over_halfwidth"]-ratio) < 1e-8]
        categories = np.asarray([row["category"] for row in selected]).reshape(len(lengths), -1).T
        errors = np.asarray([row.get("linear_minus_nonlinear_um", np.nan) for row in selected]).reshape(len(lengths), -1).T
        errors = np.where(categories >= 5, np.nan, errors)
        axes[0, col].pcolormesh(lengths, curvature_lengths, categories, cmap=cmap, norm=norm, shading="nearest")
        im = axes[1, col].pcolormesh(lengths, curvature_lengths, errors, cmap="RdBu_r",
                                   vmin=-400, vmax=400, shading="nearest")
        threshold = 2*(CARINA_Y_MM-ratio*HALF_WIDTH)/lengths
        for ax in axes[:, col]:
            ax.plot(lengths, threshold, "k--", lw=1, label="first-moment separatrix")
            ax.set(xlim=(lengths[0], lengths[-1]), ylim=(curvature_lengths[0], curvature_lengths[-1]),
                   xlabel="Axial splitter distance X (mm)", ylabel=r"Intrinsic curvature $\kappa_0 X$")
        axes[0, col].set_title(f"Outlet offset e / w = {ratio:+.1f}")
        flips = [row for row in stress if row.get("branch_disagreement", False)
                 and row.get("mesh_status", "").startswith("refined_")
                 and abs(row["offset_over_halfwidth"]-ratio) < 1e-8
                 and curvature_lengths[0] <= row["curvature_X"] <= curvature_lengths[-1]]
        if flips:
            axes[0, col].scatter([r["axial_X_mm"] for r in flips], [r["curvature_X"] for r in flips],
                                 marker="*", s=95, facecolor="#a00023", edgecolor="white", linewidth=.6)
    from matplotlib.patches import Patch
    labels = ["clear, angle ≤20°, agree", "wall contact required, agree", "angle >20°, agree",
              "refined branch disagreement", "within 1 µm of ridge", "solver failed", "mesh unresolved"]
    fig.legend([Patch(facecolor=c) for c in colors], labels, loc="outside lower center", ncol=3,
               fontsize=8, frameon=False)
    fig.colorbar(im, ax=axes[1, :], label="First moment − constrained nonlinear tip (µm)",
                 shrink=.75, extend="both")
    fig.suptitle("First-fork applicability audit at a common axial station\n"
                 "24 elements; triggered refinement to 48/96; w = 0.20 mm; star: targeted ridge flip", fontsize=12)
    fig.savefig(output / "validity_map.png", dpi=190)
    plt.close(fig)


def run(output=DEFAULT_OUTPUT):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    lengths = np.linspace(CARINA_X_MM, 2.5, 13)
    curvature_lengths = np.linspace(-.5, .5, 21)
    rows = []
    for ratio in [-.5, 0., .5]:
        rows.extend(refine_required(compare_case(x, q/x, ratio*HALF_WIDTH))
                    for x in lengths for q in curvature_lengths)
        print(f"Applicability grid: {len(rows)}/819 cases evaluated", flush=True)
    write_csv(output / "validity_grid.csv", rows)
    # Deliberate separatrix stress points supplement, rather than inflate, grid prevalence.
    stress = []
    for ratio in [-.5, 0., .5]:
        for x in [.5, 1., 1.5, 2., 2.5]:
            for margin in [-.005, -.002, .002, .005]:
                curvature = 2*(CARINA_Y_MM+margin-ratio*HALF_WIDTH)/x**2
                if abs(curvature*x) <= .75:
                    stress.append(refine_required(compare_case(x, curvature, ratio*HALF_WIDTH, kind="near_ridge")))
    write_csv(output / "validity_near_ridge.csv", stress)
    # Largest displacement error in each class, plus worst wall-corner penetration.
    chosen = {}
    for row in rows+stress:
        key = (row["kind"], row["category"], row["offset_over_halfwidth"])
        if row["nonlinear_status"] == "converged":
            if key not in chosen or abs(row["linear_minus_nonlinear_um"]) > abs(chosen[key]["linear_minus_nonlinear_um"]):
                chosen[key] = row
            corner_key = ("wall_corner", row["offset_over_halfwidth"])
            if (corner_key not in chosen or row["polygon_wall_clearance_mm"]
                    < chosen[corner_key]["polygon_wall_clearance_mm"]):
                chosen[corner_key] = row
    refinement = []
    for coarse in chosen.values():
        if coarse["segments"] != 24:
            coarse = compare_case(coarse["axial_X_mm"], coarse["curvature_per_mm"],
                                  coarse["outlet_offset_mm"], segments=24, kind="coarse_refinement")
        fine = compare_case(coarse["axial_X_mm"], coarse["curvature_per_mm"],
                            coarse["outlet_offset_mm"], segments=48, kind="refinement")
        fine["coarse_y_mm"] = coarse["nonlinear_y_mm"]
        if fine["nonlinear_status"] == "converged":
            fine["coarse_minus_fine_um"] = 1e3*(coarse["nonlinear_y_mm"]-fine["nonlinear_y_mm"])
            fine["refined_branch_agreement"] = (branch_label(coarse["nonlinear_margin_mm"])
                                                == branch_label(fine["nonlinear_margin_mm"]))
        refinement.append(fine)
    write_csv(output / "validity_refinement.csv", refinement)

    def summarize(items):
        good = [row for row in items if row["nonlinear_status"] == "converged"]
        return dict(cases=len(items), nonlinear_converged=len(good),
                    nonlinear_failed=len(items)-len(good),
                    linear_contact_failed=sum(row["linear_contact_status"] != "converged" for row in items),
                    branch_disagreements=sum(row["branch_disagreement"] and row["mesh_status"].startswith("refined_") for row in good),
                    raw_branch_disagreements=sum(row["raw_branch_disagreement"] for row in good),
                    mesh_unresolved=sum(row["mesh_status"] == "unresolved_after_refinement" for row in good),
                    adaptively_refined=sum("attempted_refinement_segments" in row for row in good),
                    near_ridge_cases=sum(row["near_splitter"] for row in good),
                    contact_required=sum(row["contact_required"] for row in good),
                    above_20_degrees=sum(row["above_20_degrees"] for row in good),
                    linear_contact_branch_disagreements=sum(row.get("linear_contact_branch_disagreement", False)
                                                           and row["mesh_status"].startswith("refined_") for row in good),
                    raw_linear_contact_branch_disagreements=sum(row.get("raw_linear_contact_branch_disagreement", False) for row in good),
                    max_station_residual_mm=max(abs(row["station_residual_mm"]) for row in good),
                    max_polygon_wall_penetration_um=1e3*max(0., -min(row["polygon_wall_clearance_mm"] for row in good)),
                    polygon_wall_penetration_above_1um=sum(row["polygon_wall_clearance_mm"] < -.001 for row in good),
                    max_absolute_tip_difference_um=max(abs(row["linear_minus_nonlinear_um"]) for row in good))
    summary = dict(comparison="same axial station, fed arc length solved independently",
                   grid=summarize(rows), near_ridge_stress=summarize(stress),
                   refinement=summarize(refinement),
                   classification_tolerance_um=1e3*CLASSIFICATION_TOL_MM,
                   max_refinement_tip_difference_um=max(abs(row.get("coarse_minus_fine_um", 0)) for row in refinement),
                   refinement_label_changes=sum(row.get("refined_branch_agreement") is False for row in refinement),
                   refinement_failed_comparisons=sum("refined_branch_agreement" not in row for row in refinement),
                   limitations=["Stylized planar first fork, zero yaw, constant intrinsic curvature, no field or swelling.",
                                "All rods have prescribed outlet pose, frictionless walls and no splitter wedge before the station.",
                                "Independent equilibrium per fed length; no frictional feeding history or stability guarantee.",
                                "Node constraints are checked separately at the wall corner; any polygon penetration is reported explicitly.",
                                "Every raw branch flip or >1 micrometre polygon penetration triggers 48/96-element refinement; unresolved cases are not counted as verified flips.",
                                "The 1 micrometre ridge band is numerical reporting tolerance, not calibrated experimental uncertainty.",
                                "The linear-contact model shares the small-slope geometry and is not an independent exact reference.",
                                "Uniform grid and targeted ridge stress counts are not probabilities for experimental conditions."])
    (output / "validity_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    plot_grid(rows, lengths, curvature_lengths, output, stress)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    run(parser.parse_args().output)
