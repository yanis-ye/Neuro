"""Plot dimensionless free-arc margins and deterministic pose tolerances."""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from setback_design.model import critical_setback, equal_margin_optimum, s6_groups
from .model import small_slope, exact_pair, s6_pairs, relative_error_threshold

HERE = Path(__file__).resolve().parent


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output=HERE/"results"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    c_values = np.linspace(.1, .99, 180)
    eps_values = (.005, .02, .05, .1)
    curves = []
    for eps in eps_values:
        for c in c_values:
            linear = small_slope(float(c), eps)
            exact = equal_margin_optimum(1., 1/float(c), a_mm=eps, d0_mm=0.)
            exact_ratio = exact["minimum_margin_um"]/1000/eps
            lower = critical_setback(1., eps, 0.)
            upper = critical_setback(1/float(c), eps, 0.)
            curves.append(dict(c=float(c), eps=eps, closed_margin_over_a=linear["m_over_a"],
                               exact_margin_over_a=exact_ratio,
                               relative_margin_error=abs(linear["m_over_a"]-exact_ratio)/exact_ratio,
                               closed_yaw_deg=linear["yaw_deg"],
                               closed_L_over_R_T=linear["L_opt_mm"],
                               exact_L_over_R_T=exact["axial_L_mm"],
                               lower_L_over_R_T=lower, raw_upper_L_over_R_T=upper,
                               forward_upper_L_over_R_T=min(upper,1.),
                               forward_window_width_over_R_T=min(upper,1.)-lower))
    write_csv(output/"dimensionless_curves.csv", curves)

    points, wall_checks, shifts, scaling = [], {}, {}, {}
    for name, radii in s6_pairs().items():
        rt, rm = radii["radius_T_mm"], radii["radius_M_mm"]
        detail = exact_pair(rt, rm)
        wall_checks[name] = detail["baseline_wall_check"]
        linear = small_slope(detail["c"], detail["eps"], rt)
        exact_ratio = detail["exact"]["minimum_margin_um"]/50.
        points.append(dict(pair=name, radius_T_mm=rt, radius_M_mm=rm,
                           c=detail["c"], eps=detail["eps"], a_mm=.05,
                           exact_margin_um=detail["exact"]["minimum_margin_um"],
                           closed_margin_um=linear["margin_um"],
                           exact_margin_over_a=exact_ratio, closed_margin_over_a=linear["m_over_a"],
                           exact_offset_alone_um=detail["pose"]["offset_alone_mm"]*1000,
                           closed_yaw_deg=linear["yaw_deg"],
                           exact_yaw_alone_deg=detail["pose"]["yaw_alone_deg"],
                           relative_margin_error=abs(linear["m_over_a"]-exact_ratio)/exact_ratio,
                           eps_at_1pct_margin_error=relative_error_threshold(detail["c"], .01),
                           eps_at_5pct_margin_error=relative_error_threshold(detail["c"], .05)))
        shifts[name] = []
        for d in (.130, .162, .200):
            check = exact_pair(rt, rm, d0_mm=d)
            shifts[name].append(dict(d0_mm=d, exact_margin_um=check["exact"]["minimum_margin_um"],
                                     exact_L_opt_mm=check["exact"]["axial_L_mm"],
                                     exact_D_opt_mm=check["exact"]["setback_mm"],
                                     exact_offset_alone_um=check["pose"]["offset_alone_um"],
                                     exact_yaw_alone_deg=check["pose"]["yaw_alone_deg"],
                                     lower_D_mm=check["window"]["physical_lower_D_mm"],
                                     upper_D_mm=check["window"]["physical_upper_D_mm"],
                                     width_mm=check["window"]["physical_width_mm"],
                                     interior_optimum_admissible=check["interior_optimum_admissible"]))
        scaling[name] = [dict(a_mm=a, **small_slope(rt/rm, a/rt, rt)) for a in (.05, .1)]
    write_csv(output/"s6_points.csv", points)

    source = s6_groups()
    sensitivity_errors = []
    with (HERE.parent/"setback_design/results/geometry_sensitivity.csv").open(
            encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            radius = source[row["design"]]["radius_of_mean_curvature_mm"]
            computed = critical_setback(radius, float(row["a_mm"]), float(row["d0_mm"]))
            sensitivity_errors.append(abs(computed-float(row["Dstar_mm"])))
    summary = dict(
        scope="Planar unloaded free arcs; centered aligned nominal outlet; deterministic single-axis "
              "offset/yaw limits, not Gaussian SDs or success probabilities. No new contact physics.",
        groups="c=R_T/R_M, eps=a/R_T; no fitted outcome counts",
        exact_reference="setback_design.model; exact arc not reimplemented",
        margin_error="Relative deficit from exact: 2*c*eps/(1+c), within the interior equal-margin domain",
        error_thresholds="For a fixed c, eps_p=p*(1+c)/(2*c). Errors exceed p above this value.",
        sweep=dict(c_min=.1, c_max=.99, eps=list(eps_values), points=len(curves),
                   maximum_relative_error=max(r["relative_margin_error"] for r in curves)),
        s6_points=points, baseline_wall_checks=wall_checks, d0_invariance=shifts, a_scaling=scaling,
        existing_geometry_sensitivity=dict(rows=len(sensitivity_errors),
                                            max_absolute_Dstar_difference_mm=max(sensitivity_errors)),
        applicability="D_opt>=0 and first-forward arcs must hold. The raw window width is translation "
                      "invariant in d0; clipping at D=0 or the forward limit can change the feasible window. "
                      "Existing passive_contact_setback is consulted only for the fixed baseline S6 geometry. "
                      "Dimensionless collapse does not remove eps dependence or certify arbitrary channel walls.")
    (output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    draw_figure(curves, points, output/"dimensionless_window.png")
    print(json.dumps(dict(s6_points=points,
                         geometry_crosscheck=summary["existing_geometry_sensitivity"]), indent=2))
    return summary


def draw_figure(curves, points, destination):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.6), layout="constrained")
    left, right = axes
    cs = np.linspace(.1, .99, 300)
    left.plot(cs, (1-cs)/(1+cs), color="#222222", ls="--", lw=1.7)
    palette = ["#75A6B1", "#358092", "#3D559C", "#A05543"]
    locations = [(.18, .28, .86), (.36, .47, .70), (.55, .65, .52), (.75, .85, .35)]
    for eps, color, (anchor, tx, ty) in zip((.005,.02,.05,.1), palette, locations):
        rows = [r for r in curves if r["eps"] == eps]
        xx = [r["c"] for r in rows]
        yy = [r["exact_margin_over_a"] for r in rows]
        left.plot(xx, yy, color=color, lw=1.7)
        left.annotate(f"Exact, ε = {eps:g}", xy=(anchor, np.interp(anchor,xx,yy)), xytext=(tx,ty),
                      color=color, fontsize=9, ha="center",
                      arrowprops=dict(arrowstyle="-",color=color,lw=.8))
    left.annotate("Small-slope", xy=(.27,(1-.27)/(1+.27)), xytext=(.12,.42),
                  fontsize=9, color="#222222", arrowprops=dict(arrowstyle="-",color="#222222",lw=.8))
    left.set(xlim=(.08,1.01), ylim=(0,.92), xlabel="Radius ratio c = R$_T$/R$_M$",
             ylabel="Optimal worst margin / splitter offset, m* / a",
             title="(a) Margin scaling: exact and small-slope")
    left.grid(alpha=.15)

    ee = np.geomspace(.002,.1,240)
    cc, ep = np.meshgrid(cs,ee)
    yaw = np.rad2deg((1-cc)/2*np.sqrt(ep/(1+cc)))
    contour = right.contour(cc,ep,yaw,levels=[.1,.28,.5,1.,2.],colors="#455F73",linewidths=1.3)
    # Keep all contour labels inside the axes, away from the near-coincident S6 points.
    label_positions = []
    for level, eps_label in zip((.1,.28,.5,1.,2.),(.05,.015,.035,.025,.04)):
        yy = np.rad2deg((1-cs)/2*np.sqrt(eps_label/(1+cs)))
        label_positions.append((float(np.interp(level, yy[::-1], cs[::-1])), eps_label))
    right.clabel(contour,fmt=lambda v:f"{v:g}°",inline=True,fontsize=10,manual=label_positions)
    right.set(xlim=(.08,1.01), ylim=(.002,.1), yscale="log", xlabel="Radius ratio c = R$_T$/R$_M$",
              ylabel="Normalized splitter offset, ε = a / R$_T$",
              title="(b) Small-slope yaw-alone tolerance")
    right.grid(alpha=.15, which="both")
    labels = {"limiting":"Limiting S6 pair", "mean_radius":"Mean radii",
              "mean_curvature":"Radii of mean curvatures"}
    symbols = {"limiting":("D","#7A3C60"), "mean_radius":("o","#226A4C"),
               "mean_curvature":("s","#B46E20")}
    # Separate the two representative pairs, whose c and eps nearly coincide.
    text_a = {"limiting":(.68,.05),"mean_radius":(.22,.27),"mean_curvature":(.50,.17)}
    text_b = {"limiting":(.77,.0031),"mean_radius":(.28,.0035),"mean_curvature":(.53,.011)}
    for p in points:
        name = p["pair"]
        marker, color = symbols[name]
        for ax, y, position in ((left,p["exact_margin_over_a"],text_a[name]),
                                (right,p["eps"],text_b[name])):
            ax.scatter(p["c"],y,s=42,marker=marker,color=color,edgecolors="white",linewidths=.6,zorder=5)
            ax.annotate(labels[name],xy=(p["c"],y),xytext=position,fontsize=8.8,color=color,
                        ha="center",arrowprops=dict(arrowstyle="-",color=color,lw=.8),
                        bbox=dict(facecolor="white",edgecolor="none",pad=1,alpha=.9))
    fig.savefig(destination,dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"results")
    run(parser.parse_args().output)
