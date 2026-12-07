"""Regenerate the bounded Q1/Q2 setback decision study; no empirical probabilities."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, minimize_scalar

from branch_selection.contact_elastica import solve_elastica
from branch_selection.y_channel import channel_walls
from branch_selection.branch_rules import CARINA_X_MM, CARINA_Y_MM
from .model import (critical_setback, maximum_radius, projected_tip, s6_groups,
                    equal_margin_optimum, specimen_interval, gaussian_tolerance,
                    upper_roll_interval, passive_contact_setback, pose_tolerance_limit)

HERE = Path(__file__).resolve().parent


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def nonlinear_checks(groups):
    """Sparse, fixed-axial-plane checks, including two wall-contact stress cases."""
    profiles = [("T_mean_curvature", groups["T"]["radius_of_mean_curvature_mm"]),
                ("M_mean_curvature", groups["M"]["radius_of_mean_curvature_mm"]),
                ("T_largest_sample_radius", max(groups["T"]["radii_mm"])),
                ("M_smallest_sample_radius", min(groups["M"]["radii_mm"]))]
    cases = [(name, radius, critical_setback(radius)+shift, "near_splitter")
             for name, radius in profiles for shift in (-.010, .010)]
    cases += [("T_mean_wall_stress", profiles[0][1], 2.10, "wall_stress"),
              ("tight_radius_stress", 3., 1.50, "wall_stress")]
    rows = []
    for name, radius, D, kind in cases:
        L = D+CARINA_X_MM
        exact = projected_tip(D, 1/radius)-CARINA_Y_MM
        for n in ((24, 48, 64) if kind=="wall_stress" else (24, 48)):
            def solve(arc):
                state = solve_elastica(arc, 1/radius, 6.25e-12, segments=n,
                                       walls=lambda x:channel_walls(x, D))
                if not state["converged"]:
                    raise RuntimeError(state["message"])
                return state
            try:
                arc = brentq(lambda arc:solve(arc)["x_mm"][-1]-L, L, 1.3*L, xtol=2e-9)
                state = solve(arc)
                margin = float(state["y_mm"][-1]-CARINA_Y_MM)
                rows.append(dict(case=name, kind=kind, radius_mm=radius, setback_D_mm=D, segments=n,
                                 free_arc_mm=arc, exact_free_margin_um=exact*1e3,
                                 contact_margin_um=margin*1e3, difference_um=(margin-exact)*1e3,
                                 axial_residual_um=(state["x_mm"][-1]-L)*1e3,
                                 wall_active=state["wall_active"], wall_clearance_um=state["wall_clearance_mm"]*1e3,
                                 sign_agrees=bool((exact>0)==(margin>0)), converged=True,
                                 tip_angle_deg=float(np.rad2deg(state["theta_rad"][-1])), failure=""))
            except (ValueError, RuntimeError) as exc:
                rows.append(dict(case=name, kind=kind, radius_mm=radius, setback_D_mm=D, segments=n,
                                 free_arc_mm=None, exact_free_margin_um=exact*1e3, contact_margin_um=None,
                                 difference_um=None, axial_residual_um=None, wall_active=None,
                                 wall_clearance_um=None, sign_agrees=None, converged=False,
                                 tip_angle_deg=None, failure=str(exc)))
    return rows


def run(output=None):
    output = Path(output) if output else HERE/"results"
    output.mkdir(parents=True, exist_ok=True)
    groups = s6_groups()
    specimens = []
    for name, group in groups.items():
        for ident, radius in zip(group["sample_ids"], group["radii_mm"]):
            specimens.append(dict(design=name, sample=ident, radius_mm=radius, curvature_per_mm=1/radius,
                                  Dstar_a050_mm=critical_setback(radius),
                                  Dstar_plan_a0503_mm=critical_setback(radius, a_mm=.0503)))
    conventions = []
    optima = {}
    for convention in ("mean_radius_mm", "radius_of_mean_curvature_mm"):
        for a in (.050, .0503):
            rt, rm = [groups[name][convention] for name in ("T", "M")]
            optimum = equal_margin_optimum(rt, rm, a_mm=a)
            linear = equal_margin_optimum(rt, rm, a_mm=a, linear=True)
            conventions.append(dict(convention=convention, a_mm=a, T_R_mm=rt, M_R_mm=rm,
                                    T_Dstar_mm=critical_setback(rt,a_mm=a),
                                    M_Dstar_mm=critical_setback(rm,a_mm=a),
                                    exact_optimal_D_mm=optimum["setback_mm"],
                                    exact_minimum_margin_um=optimum["minimum_margin_um"],
                                    linear_optimal_D_mm=linear["setback_mm"],
                                    linear_minimum_margin_um=linear["minimum_margin_um"]))
            optima[f"{convention}_a{a:g}"] = dict(exact=optimum, linear=linear)
    bounds = []
    for e, yaw, roll in ((0.,0.,0.), (.002,.1,10.), (.005,.1,10.), (0.,.2,0.), (.005,.2,20.), (0.,.5,0.)):
        bounds.append(dict(offset_bound_um=e*1e3, yaw_bound_deg=yaw, roll_bound_deg=roll,
                           **specimen_interval(groups,offset_bound_mm=e,yaw_bound_deg=yaw,roll_bound_deg=roll)))
    limits = []
    for axis, fixed in (("offset", {}), ("yaw", {}), ("roll", {}),
                        ("offset", dict(yaw_bound_deg=.1, roll_bound_deg=10.)),
                        ("yaw", dict(offset_bound_mm=.002, roll_bound_deg=10.))):
        found = pose_tolerance_limit(groups, axis, **fixed)
        scale = 1e3 if axis == "offset" else 1.
        limits.append(dict(free_axis=axis,
                           limit=found["limit"]*scale if found["limit"] is not None else None,
                           limit_unit="um" if axis == "offset" else "deg",
                           fixed_offset_bound_um=None if found["offset_bound_mm"] is None else found["offset_bound_mm"]*1e3,
                           fixed_yaw_bound_deg=found["yaw_bound_deg"],
                           fixed_roll_bound_deg=found["roll_bound_deg"],
                           collapse_D_mm=found["collapse_D_mm"],
                           wall_certified_at_limit=found["wall_certified_at_limit"]))
    a0, d0 = CARINA_Y_MM, CARINA_X_MM
    sensitivity = []
    for a in (.040,.050,.0503,.060):
        for d in (.130,.162,.200):
            for name, group in groups.items():
                radius = group["radius_of_mean_curvature_mm"]
                sensitivity.append(dict(design=name,a_mm=a,d0_mm=d,
                                        input_status="synthetic_geometry_sensitivity_not_anatomical_measurement",
                                        Dstar_mm=critical_setback(radius,a,d),
                                        dD_da=(radius-a)/math.sqrt(a*(2*radius-a)),dD_dd0=-1.))
    distance = np.linspace(.60,1.35,301)
    curves, tolerances = [], []
    for D in distance:
        rt, rm = [groups[name]["radius_of_mean_curvature_mm"] for name in ("T", "M")]
        row = dict(D_mm=float(D), T_exact_margin_um=(projected_tip(D,1/rt)-a0)*1e3,
                   M_exact_target_margin_um=(a0-projected_tip(D,1/rm))*1e3,
                   T_all_specimen_worst_margin_um=(projected_tip(D,1/max(groups["T"]["radii_mm"]))-a0)*1e3,
                   M_all_specimen_worst_margin_um=(a0-projected_tip(D,1/min(groups["M"]["radii_mm"])))*1e3)
        roll = upper_roll_interval(rt,D)
        row["T_max_projected_roll_deg"] = roll["max_abs_roll_deg"] if roll else None
        curves.append(row)
        for level in (.90,.95):
            for e in (0.,.005):
                tol=gaussian_tolerance(D,groups,marginal_level=level,offset_sd_mm=e)
                tolerances.append(dict(D_mm=float(D),marginal_gaussian_level=level,offset_sd_um=e*1e3,
                                       yaw_sd_limit_deg=tol["yaw_sd_limit_deg"],z=tol["z"],
                                       joint_lower_bound=tol["joint_lower_bound_without_independence"]))
    gaussian_optima=[]
    for level in (.90,.95):
        for e in (0.,.005):
            def objective(D):
                yaw = gaussian_tolerance(D,groups,marginal_level=level,offset_sd_mm=e)["yaw_sd_limit_deg"]
                return -yaw if yaw is not None else 1e3
            result = minimize_scalar(objective,bounds=(.80,1.12),method="bounded",options={"xatol":1e-12})
            gaussian_optima.append(dict(marginal_level=level,offset_sd_um=e*1e3,
                                        best_D_mm=float(result.x),max_yaw_sd_deg=float(-result.fun),
                                        joint_lower_bound=max(0.,2*level-1)))
    all40=specimen_interval(groups)
    weakest=(max(groups["T"]["radii_mm"]),min(groups["M"]["radii_mm"]))
    worst_optimum=equal_margin_optimum(*weakest)
    kt,km=[groups[name]["mean_curvature_per_mm"] for name in ("T","M")]
    ct,cm=[groups[name]["curvature_cv"] for name in ("T","M")]
    half_L2=a0*(1/(kt*ct)+1/(km*cm))/(1/ct+1/cm)
    standardized=dict(setback_mm=math.sqrt(2*half_L2)-d0,
                      minimum_margin_over_curvature_sd=(kt*half_L2-a0)/(kt*half_L2*ct),
                      model="linear moments; no pose scatter; S6 curvature SD; not a calibrated distribution")
    nonlinear=nonlinear_checks(groups)
    near=[r for r in nonlinear if r["kind"]=="near_splitter" and r["converged"]]
    refinements, near_refinements, stress_refinements=[] ,[], []
    for coarse in (row for row in nonlinear if row["segments"]==24):
        fine=next(r for r in nonlinear if r["case"]==coarse["case"]
                  and r["setback_D_mm"]==coarse["setback_D_mm"] and r["segments"]==48)
        if coarse["converged"] and fine["converged"]:
            refinements.append(abs(coarse["contact_margin_um"]-fine["contact_margin_um"]))
            if coarse["kind"]=="near_splitter":
                near_refinements.append(refinements[-1])
            else:
                finest=next(r for r in nonlinear if r["case"]==coarse["case"] and r["segments"]==64)
                if finest["converged"]:
                    stress_refinements.append(abs(fine["contact_margin_um"]-finest["contact_margin_um"]))
    zero_setback=dict(D_mm=0.,T_tip_um=projected_tip(0.,kt)*1e3,M_tip_um=projected_tip(0.,km)*1e3,
                      splitter_um=a0*1e3,meaning="mean-curvature free arcs at the splitter station with the outlet at the fork")
    zero_setback["T_minus_M_um"]=zero_setback["T_tip_um"]-zero_setback["M_tip_um"]
    summary=dict(baseline_geometry=dict(a_mm=a0,d0_mm=d0,source="existing stylized repository geometry"),
                 zero_setback_tips=zero_setback,
                 groups=groups,conventions=optima,all_40_nominal_open_interval=all40,
                 all_40_maximin=worst_optimum,gaussian_tolerance_optima=gaussian_optima,
                 pose_tolerance_limits=limits,
                 curvature_only_standardized_optimum=standardized,
                 T_roll_at_D1_examples=[dict(convention=conv,a_mm=a,
                                             **upper_roll_interval(groups["T"][conv],1.,a_mm=a))
                                        for conv in ("mean_radius_mm","radius_of_mean_curvature_mm")
                                        for a in (.050,.0503)],
                 inverse_radius_examples=[dict(D_mm=D,Rmax_mm=maximum_radius(D)) for D in (0.,.5,1.)],
                 nonlinear=dict(total=len(nonlinear),converged=sum(r["converged"] for r in nonlinear),
                                near_splitter_cases=len(near),near_splitter_sign_agreements=sum(r["sign_agrees"] for r in near),
                                max_near_splitter_difference_um=max(abs(r["difference_um"]) for r in near),
                                max_near_splitter_24_to_48_change_um=max(near_refinements),
                                max_24_to_48_change_um=max(refinements),
                                max_stress_48_to_64_change_um=max(stress_refinements)),
                 scope="Exact projected planar free arcs, deterministic specimen bounds, and conditional linear Gaussian tolerances; no empirical success rate, anatomical fit or Fig.2E validation.")
    for filename, rows in (("specimens.csv",specimens),("radius_conventions.csv",conventions),
                           ("bounded_pose_intervals.csv",bounds),("pose_tolerance_limits.csv",limits),
                           ("geometry_sensitivity.csv",sensitivity),
                           ("margin_curves.csv",curves),("gaussian_tolerances.csv",tolerances),
                           ("nonlinear_checks.csv",nonlinear)):
        write_csv(output/filename,rows)
    (output/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    plot(output,groups,curves,tolerances,summary)
    print(json.dumps({key:summary[key] for key in ("all_40_nominal_open_interval","all_40_maximin", "gaussian_tolerance_optima","pose_tolerance_limits","nonlinear")},indent=2))


def plot(output,groups,curves,tolerances,summary):
    colors={"T":"#12698d","M":"#b65339"}
    R=np.linspace(5.,32.,250)
    threshold=np.array([critical_setback(r) for r in R])
    fig,ax=plt.subplots(figsize=(8.1,5.2),layout="constrained")
    ax.fill_between(R,0,threshold,color="#f0f1f3",label="Lower side of splitter (free arc)")
    ax.fill_between(R,threshold,1.85,color="#e2ece9",label="Upper side of splitter (free arc)")
    ax.plot(R,threshold,color="#303b42",lw=1.8,label="Exact boundary, a = 50 µm")
    ax.plot(R,[critical_setback(r,a_mm=.0503) for r in R],color="#303b42",ls=":",label="Plan sensitivity, a = 50.3 µm")
    contact=np.array([passive_contact_setback(r) for r in R])
    ax.fill_between(R,contact,1.85,where=contact<1.85,facecolor="white",edgecolor="#9a9a9a",
                    hatch="////",alpha=.65,label="Free arc reaches external wall")
    for name,g in groups.items():
        radii=np.array(g["radii_mm"])
        ax.scatter(radii,[critical_setback(r) for r in radii],color=colors[name],s=26,label=f"{name}: 20 S6 profiles",zorder=3)
    window=summary["all_40_nominal_open_interval"]
    ax.axhspan(window["lower_D_mm"],window["upper_D_mm"],facecolor="#d1b775",alpha=.33,
               label="All 40: T upper and M lower; zero pose error")
    ax.set(xlabel="Free-shape radius R (mm)",ylabel="Setback D (mm)",xlim=(5,32),ylim=(0,1.85),
           title="Exact setback rule in the existing planar geometry")
    ax.legend(frameon=False,fontsize=8,loc="lower right")
    ax.grid(alpha=.14)
    fig.savefig(output/"setback_design.png",dpi=190)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.4),layout="constrained")
    D=np.array([r["D_mm"] for r in curves])
    for name,mean_key,worst_key in (("T","T_exact_margin_um","T_all_specimen_worst_margin_um"),
                                     ("M","M_exact_target_margin_um","M_all_specimen_worst_margin_um")):
        axes[0].plot(D,[r[mean_key] for r in curves],color=colors[name],label=f"{name}: mean curvature")
        axes[0].plot(D,[r[worst_key] for r in curves],color=colors[name],ls="--",label=f"{name}: worst included specimen")
    axes[0].axhline(0,color=".4",lw=.8)
    axes[0].axvspan(window["lower_D_mm"],window["upper_D_mm"],color="#d1b775",alpha=.25)
    axes[0].set(xlabel="Setback D (mm)",ylabel="Margin toward assigned branch (µm)",ylim=(-40,65),
                title="Exact deterministic margins; roll fixed at zero")
    for level,color in ((.90,"#12698d"),(.95,"#b65339")):
        for e,style in ((0.,"-"),(5.,"--")):
            rows=[r for r in tolerances if r["marginal_gaussian_level"]==level and r["offset_sd_um"]==e]
            axes[1].plot([r["D_mm"] for r in rows],
                         [r["yaw_sd_limit_deg"] if r["yaw_sd_limit_deg"] is not None else np.nan for r in rows],
                         color=color,ls=style,label=f"Each {level:.0%}, offset SD {e:g} µm")
    axes[1].set(xlabel="Setback D (mm)",ylabel="Maximum common yaw SD (°)",xlim=(.70,1.25),
                title="Conditional Gaussian requirements, not measured rates")
    for ax in axes:
        ax.grid(alpha=.15)
        ax.legend(frameon=False,fontsize=8)
    fig.savefig(output/"pose_tolerances.png",dpi=190)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    run(parser.parse_args().output)
