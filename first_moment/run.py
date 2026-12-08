"""Recompute S6-based scenario noise budgets and the applicability map."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from first_moment.model import lateral_budget, noise_budget
from inverse_design.run import manufacturing
from exit_geometry import lateral_position


HERE = Path(__file__).resolve().parent
LENGTHS = (.162, .5, 1., 1.5, 2.)


def inclined_frame_audit(output):
    """Isolate the axial-frame curvature error on an unloaded circular arc."""
    rows = []
    distance, curvature = .5, .1
    for slope in (0., .2, .4, .7):
        yaw = np.arctan(slope)
        linear = lateral_budget(distance, curvature, yaw_deg=np.rad2deg(yaw))["total_mm"]
        exact = lateral_position(distance, curvature, yaw, 0.)
        factor = (1+slope*slope)**1.5
        quadratic = slope*distance+curvature*distance**2*factor/2
        rows.append(dict(guide_slope=slope, yaw_deg=float(np.rad2deg(yaw)),
                         axial_distance_mm=distance, curvature_per_mm=curvature,
                         curvature_to_y_second_derivative_factor=factor,
                         global_linear_y_mm=linear, corrected_quadratic_y_mm=quadratic,
                         exact_circle_y_mm=exact,
                         global_linear_error_um=1e3*(linear-exact),
                         corrected_quadratic_error_um=1e3*(quadratic-exact)))
    with (output/"inclined_frame.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def noise_study(output):
    """Untruncated Gaussian scenarios; pose inputs are not bench measurements."""
    output.mkdir(parents=True, exist_ok=True)
    groups, _, _, _ = manufacturing(HERE.parent/"figureS6"/"fits.csv")
    rows = []
    rng = np.random.default_rng(120602)
    sample_count = 131072
    e, psi, roll_z, curvature_z = rng.normal(size=(4, sample_count))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, layout="constrained")
    colors = ("#527A97", "#E9AD54", "#82AA80", "#A479AC")
    names = ("offset", "yaw", "curvature", "roll")
    for i, group in enumerate(groups):
        design = "T" if group["width_um"] == 25 else "M"
        for j, roll_sd in enumerate((0., 18.)):
            subset = []
            for length in LENGTHS:
                moment = lateral_budget(length, group["mean_curvature_per_mm"])["intrinsic_mm"]
                result = noise_budget(length, moment, offset_sd_mm=.010, yaw_sd_deg=1.1,
                                      curvature_cv=group["curvature_cv"], roll_sd_deg=roll_sd)
                samples = (.010*e+length*np.tan(np.deg2rad(1.1*psi))
                           + moment*(1+group["curvature_cv"]*curvature_z)
                           * np.cos(np.deg2rad(roll_sd*roll_z)))
                values = result["contributions_mm2"]
                row = dict(design=design, width_um=group["width_um"], length_mm=length,
                           mean_curvature_per_mm=group["mean_curvature_per_mm"],
                           curvature_cv=group["curvature_cv"], offset_sd_um=10.,
                           yaw_sd_deg=1.1, roll_sd_deg=roll_sd,
                           mean_y_um=1e3*result["mean_shape_mm"],
                           sigma_y_um=1e3*result["sigma_mm"],
                           mc_mean_y_um=1e3*float(samples.mean()),
                           mc_sigma_y_um=1e3*float(samples.std(ddof=1)),
                           **{name+"_variance_um2": 1e6*values[name] for name in names})
                rows.append(row)
                subset.append(row)
            bottom = np.zeros(len(LENGTHS))
            ax = axes[i, j]
            for name, color in zip(names, colors):
                component = np.array([r[name+"_variance_um2"] for r in subset])
                ax.bar(np.arange(len(LENGTHS)), component, bottom=bottom, color=color,
                       label=name.capitalize(), width=.68)
                bottom += component
            for index, row in enumerate(subset):
                ax.annotate(f'{row["sigma_y_um"]:.1f}', (index, bottom[index]),
                            xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)
            ax.set_title(f'{design}: curvature CV {100*group["curvature_cv"]:.2f}%; '
                         f'roll SD {roll_sd:g} deg')
            ax.set_xticks(np.arange(len(LENGTHS)), [str(v) for v in LENGTHS])
            ax.set_ylim(0, bottom.max()*1.19)
            ax.set_ylabel("Lateral variance (um squared)")
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
    for ax in axes[-1]:
        ax.set_xlabel("Axial distance to evaluation plane (mm)")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Scenario noise budget before contact\n"
                 "Offset SD 10 um; yaw SD 1.1 deg; bar labels = total lateral SD (um)", fontsize=13)
    fig.savefig(output/"noise_budget.png", dpi=180)
    plt.close(fig)
    with (output/"noise_budget.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    error = max(abs(row["mc_sigma_y_um"]/row["sigma_y_um"]-1) for row in rows)
    summary = dict(
        source="figureS6/fits.csv; include=1; sample SD of inverse radii (ddof=1)",
        groups=groups, monte_carlo_n=sample_count, seed=120602,
        max_relative_sd_difference=error,
        scenarios="Independent untruncated Gaussian offset, yaw, curvature amplitude and roll; "
        "not the clipped distributions of inverse_design and not measured pose statistics.",
        model="Small-slope, pre-contact; exact Gaussian roll moments and linearized yaw variance.",
        limitations="No contact, out-of-plane wall check, field error or swelling error in this table. "
        "Curve segments share the same manufacturing amplitude; it is not independent segment noise.",
    )
    (output/"noise_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    if error > .015:
        raise RuntimeError("Noise identity check differs by more than 1.5% from the Monte Carlo audit")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"results")
    parser.add_argument("--noise-only", action="store_true", help="Skip the longer contact audit")
    args = parser.parse_args()
    noise = noise_study(args.output)
    inclined_frame_audit(args.output)
    print(json.dumps({"noise_max_sd_relative_error": noise["max_relative_sd_difference"]}, indent=2))
    if not args.noise_only:
        from first_moment.validity import run
        run(args.output)


if __name__ == "__main__":
    main()
