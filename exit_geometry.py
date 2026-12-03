"""Pre-contact, planar, unloaded release of a constant-curvature centerline.

Radii are the two means and SDs in Zhang et al., Science (2023), Fig. 2C.
Distances, clearance and rotations in the sweep are design scenarios.
"""

import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

# Lateral half-width of the straight ICA phantom in the published supplement,
# pp. 2–3. Ignoring the probe envelope gives a generous centerline bound.
HALF_WIDTH_MM = 0.2


def lateral_position(d, curvature, yaw, offset=0.0):
    """y in mm at the first forward crossing of x=d. Yaw is in radians."""
    sin_exit = math.sin(yaw)
    sin_tip = sin_exit + curvature * d
    if d < 0 or abs(yaw) >= math.pi / 2 or abs(sin_tip) >= 1:
        raise ValueError("The observation plane must be on the forward arc.")
    # Rationalize the circle equation to keep the straight-strip limit.
    return offset + d * (2 * sin_exit + curvature * d) / (
        math.cos(yaw) + math.sqrt(1 - sin_tip**2)
    )


def three_point_bend(d, curvature, yaw, offset=0.0):
    """Second difference of one centerline at x=0, d/2 and d, in mm."""
    return (lateral_position(d, curvature, yaw, offset)
            - 2 * lateral_position(d / 2, curvature, yaw, offset) + offset)


def touches_wall(d, curvature, yaw, offset, clearance):
    """First contact anywhere up to x=d with either straight wall, y=±clearance."""
    positions = [offset, lateral_position(d, curvature, yaw, offset)]
    if curvature:
        x_extreme = -math.sin(yaw) / curvature
        if 0 < x_extreme < d:
            positions.append(lateral_position(x_extreme, curvature, yaw, offset))
    return max(map(abs, positions)) >= clearance


def critical_yaw(d, tight_radius, mild_radius):
    """Equal and opposite exit errors that erase the paired design difference."""
    def margin(a):
        return (lateral_position(d, 1 / tight_radius, -a)
                - lateral_position(d, 1 / mild_radius, a))

    return brentq(margin, 0, math.radians(15), xtol=1e-14)


def calculate_rows(distances, photo_radii):
    # 'nearer' and 'farther' shift reported radii by one SD in opposite directions.
    # These deterministic cases carry no assumption about the radius distribution.
    pairs = {"means": (8.5, 18.5), "nearer": (9.8, 14.3), "farther": (7.2, 22.7),
             "photo_pair": photo_radii}
    rows = []
    for case, (tight, mild) in pairs.items():
        for d in distances:
            y_tight = lateral_position(d, 1 / tight, 0)
            y_mild = lateral_position(d, 1 / mild, 0)
            a = critical_yaw(d, tight, mild)
            rows.append({
                "radius_case": case, "tight_R_mm": tight, "mild_R_mm": mild,
                "plane_mm": d, "tight_y_um": y_tight * 1000,
                "mild_y_um": y_mild * 1000, "gap_um": (y_tight - y_mild) * 1000,
                "critical_opposed_yaw_deg_each": math.degrees(a),
                "critical_opposed_offset_um_each": (y_tight - y_mild) * 500,
                "three_point_gap_at_critical_yaw_um": 1000 * (
                    three_point_bend(d, 1 / tight, -a) - three_point_bend(d, 1 / mild, a)),
                "either_nominal_arc_contacts_at_halfwidth_0p2mm":
                    any(touches_wall(d, 1 / r, 0, 0, HALF_WIDTH_MM) for r in (tight, mild)),
                "either_opposed_arc_contacts_at_halfwidth_0p2mm":
                    (touches_wall(d, 1 / tight, -a, 0, HALF_WIDTH_MM)
                     or touches_wall(d, 1 / mild, a, 0, HALF_WIDTH_MM)),
            })
    return rows


def plot_results(rows, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2), layout="constrained")
    for radius, color in [(8.5, "#a74c24"), (18.5, "#196d78")]:
        xs = np.linspace(0, 2.4, 241)
        ys = np.array([lateral_position(x, 1 / radius, 0) for x in xs])
        mask = ys < HALF_WIDTH_MM
        ax1.plot(xs[mask], 1000 * ys[mask], color=color, lw=2.5,
                 label=f"R = {radius:g} mm")
        if not mask.all():
            hit = math.sqrt(2 * radius * HALF_WIDTH_MM - HALF_WIDTH_MM**2)
            ax1.scatter(hit, HALF_WIDTH_MM * 1000, color=color, zorder=3)
    ax1.axhline(HALF_WIDTH_MM * 1000, color="#555", ls=":", label="Phantom half-width")
    ax1.set(xlabel="Distance from exit, d (mm)", ylabel="Lateral offset (µm)",
            title="A   Aligned exits in a straight channel", xlim=(0, 2.45), ylim=(0, 225))
    ax1.legend(frameon=False)

    styles = [("means", "#252525", "-", "Reported means"),
              ("nearer", "#315d89", "--", "Radii closer by 1 SD each"),
              ("farther", "#945521", "-.", "Radii farther by 1 SD each"),
              ("photo_pair", "#187d72", ":", "Two photographed specimens")]
    for name, color, style, label in styles:
        values = [r for r in rows if r["radius_case"] == name]
        ax2.plot([r["plane_mm"] for r in values],
                 [r["critical_opposed_yaw_deg_each"] for r in values],
                 ls=style, color=color, lw=2.2, label=label)
    ax2.set(xlabel="Distance from exit, d (mm)", ylabel="Yaw magnitude per strip (°)",
            title="B   Opposed yaw in an open bath")
    ax2.legend(frameon=False, fontsize=9)
    for ax in (ax1, ax2):
        ax.grid(axis="y", color="#e0e3e5")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(destination, dpi=210)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent
    output = root / "results"
    output.mkdir(exist_ok=True)
    with (root / "figure2c" / "fit_summary.csv").open(encoding="utf-8") as f:
        radius = {int(r["width_um"]): float(r["radius_mm"]) for r in csv.DictReader(f)}
    rows = calculate_rows(np.round(np.linspace(0.25, 2, 71), 3), (radius[25], radius[75]))
    with (output / "exit_geometry.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot_results(rows, output / "exit_geometry.png")
    for r in rows:
        if r["plane_mm"] == 1 or (r["radius_case"] == "means" and r["plane_mm"] in (0.5, 2)):
            print(r)


if __name__ == "__main__":
    main()
