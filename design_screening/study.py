"""Conditional delivery budget and mechanism screen; no inferred dwell-time data."""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtri

from branch_selection.branch_rules import CARINA_X_MM, CARINA_Y_MM
from branch_selection.contact_elastica import solve_elastica
from branch_selection.y_channel import channel_walls
from magnetic_selection.scaling import (Section, curvature_groups, magnetic_response,
                                         noise_budget, first_order_profile)
from swelling_shape.model import laminate_response, neutral_axis_lever, curvature_fraction
from setback_design.model import s6_groups, equal_margin_optimum, gaussian_tolerance
from swelling_shape.run import PVA_STRETCH

HERE = Path(__file__).resolve().parent
FREE_STRAIN = PVA_STRETCH[1]/PVA_STRETCH[0]-1
BASE_OFFSET_SD_MM, BASE_YAW_SD_DEG = .010, 1.1   # uncalibrated screen baseline (earlier plan estimate)
SCAN_D_MM = np.linspace(0., 8., 401)              # 0.02 mm step; wide enough to reach every check limit
MATCHED_CV_FROM = "T"                             # matched-curvature scatter assumed equal to T's S6 CV


def matched_curvature(length_mm, ridge=CARINA_Y_MM):
    """Curvature whose unloaded exact arc reaches the splitter height at L: R = Rmax(D).

    From L^2 = a(2R - a): kappa = 2a / (L^2 + a^2). The passive margin is zero,
    so a two-way command only has to beat scatter. A design rule, not a device.
    """
    length = np.asarray(length_mm, dtype=float)
    if np.any(length <= 0) or ridge <= 0:
        raise ValueError("Require positive length and splitter height.")
    value = 2*ridge/(length*length+ridge*ridge)
    return value.item() if value.ndim == 0 else value


def design_inputs(name, groups, length_mm):
    """Mean curvature, curvature SD and width for one candidate at axial length L."""
    if name == "straight":
        return 0., 0., 25
    if name == "matched":
        k = matched_curvature(length_mm)
        return k, groups[MATCHED_CV_FROM]["curvature_cv"]*k, groups[MATCHED_CV_FROM]["width_um"]
    group = groups[name]
    return group["mean_curvature_per_mm"], group["sd_curvature_per_mm"], group["width_um"]


def screen_point(name, groups, setback_mm, modulus_Pa, **noise):
    """Required two-way command and the nominal wall/20-degree screen at one setback."""
    length = setback_mm+CARINA_X_MM
    k, sd, width = design_inputs(name, groups, length)
    section = Section(width_um=width, substrate_Pa=modulus_Pa)
    result = required_fields(length, k, sd, section, **noise)
    field = result["symmetric_command_field_mT"]
    checks = [first_order_profile(length, k, polarity*field, section) for polarity in (-1, 1)]
    nominal_clear = min(c[0] for c in checks) >= 0
    angles_small = max(c[1] for c in checks) <= 20
    return dict(design=name, substrate_modulus_GPa=modulus_Pa/1e9, setback_D_mm=float(setback_mm),
                axial_length_mm=float(length), curvature_per_mm=float(k), **result,
                nominal_both_directions_clear=bool(nominal_clear),
                nominal_both_directions_angle_below20=bool(angles_small),
                screening_pass=bool(nominal_clear and angles_small))


def setback(curvature, ridge=CARINA_Y_MM, d0=CARINA_X_MM):
    """First-forward zero-pose boundary, not a contact or delivery guarantee."""
    if not np.isfinite([curvature, ridge, d0]).all() or curvature <= 0 or ridge <= 0 or d0 < 0:
        raise ValueError("Require positive curvature/ridge, nonnegative fork distance")
    radius = 1/curvature
    if ridge >= radius:
        raise ValueError("Boundary lies past the first forward arc")
    return math.sqrt(ridge*(2*radius-ridge))-d0


def loss_budget(curvature, loss_fraction, distance_mm):
    if not 0 <= loss_fraction < 1 or distance_mm <= 0:
        raise ValueError("Loss must be in [0,1) and evaluation distance positive")
    retained = curvature*(1-loss_fraction)
    return dict(retained_curvature_per_mm=retained,
                precompensation_factor=1/(1-loss_fraction),
                setback_before_mm=setback(curvature), setback_after_mm=setback(retained),
                setback_shift_mm=setback(retained)-setback(curvature),
                first_moment_position_change_um=-1e3*curvature*loss_fraction*distance_mm**2/2)


def required_fields(length_mm, curvature, curvature_sd, section=Section(), quantile=.9,
                    offset_sd_mm=BASE_OFFSET_SD_MM, yaw_sd_deg=BASE_YAW_SD_DEG):
    """Signed target requirements under an explicit Gaussian linear noise model.

    Each direction's margin target is z*sigma, a marginal conditional criterion.
    This is not an empirical success rate or a joint two-command guarantee.
    Offset and yaw SDs are scenario inputs; the defaults are the screen baseline.
    """
    if not 0.5 < quantile < 1 or curvature < 0 or curvature*length_mm >= 1:
        raise ValueError("Use positive forward geometry and a quantile between .5 and 1")
    signal_per_mT = float(magnetic_response(length_mm, 1., section=section)[0])
    y0 = curvature*length_mm**2/(1+math.sqrt(1-(curvature*length_mm)**2))
    sigma = float(noise_budget(length_mm, curvature_sd, offset_sd_mm=offset_sd_mm,
                               yaw_sd_deg=yaw_sd_deg)[0])
    margin = y0-CARINA_Y_MM
    safety = float(ndtri(quantile))*sigma
    positive = max(0., (safety-margin)/signal_per_mT)
    negative = max(0., (safety+margin)/signal_per_mT)
    return dict(passive_margin_um=1e3*margin, sigma_y_um=1e3*sigma,
                positive_target_field_mT=positive, negative_target_magnitude_mT=negative,
                symmetric_command_field_mT=max(positive, negative),
                quantile=quantile, z=float(ndtri(quantile)))


def retention_factor(substrate_um, gel_um, substrate_mpa, gel_mpa):
    """Bare-substrate intrinsic bending moment divided by coated flexural rigidity.

    Substrate eigenstrain is kappa*(z+hs/2), with zero mean bare-layer extension;
    gel is stress-free in the common straight reference. Bonding on a precurved
    substrate does not in general give this factor. The actual reference is unknown.
    """
    if min(substrate_um, gel_um, substrate_mpa, gel_mpa) <= 0:
        raise ValueError("Thicknesses and moduli must be positive")
    hs, hg = substrate_um/1000, gel_um/1000
    a = substrate_mpa*hs+gel_mpa*hg
    b = (-substrate_mpa*hs**2+gel_mpa*hg**2)/2
    d = (substrate_mpa*hs**3+gel_mpa*hg**3)/3
    return (substrate_mpa*hs**3/12)/(d-b*b/a)


def compensation(curvature, loss_fraction, gel_um, gel_mpa, substrate_mpa=3000.,
                 diffusivity=3e-10, speed_mm_s=.1):
    """Report equilibrium restoration and finite passage through a ±2% band.

    Time and travel distance are illustrative local material-age estimates, not
    whole deployed tip recovery. The diffusivity and bath-transfer strain are scenarios.
    """
    if curvature <= 0 or not 0 <= loss_fraction < 1 or diffusivity <= 0 or speed_mm_s < 0:
        raise ValueError("Invalid compensation scenario")
    factor = retention_factor(10., gel_um, substrate_mpa, gel_mpa)
    base = factor*(1-loss_fraction)*curvature
    swelling = float(laminate_response(10., gel_um, substrate_mpa, gel_mpa, FREE_STRAIN)[1])
    total = base+swelling
    tau = (gel_um*1e-6)**2/diffusivity
    lever = neutral_axis_lever(10., gel_um, substrate_mpa, gel_mpa)
    lower, upper = .98*curvature, 1.02*curvature

    def crossing(value):
        if value <= base:
            return 0.
        fraction = (value-base)/swelling
        if fraction >= 1:
            return None
        return tau*brentq(lambda age: float(curvature_fraction(age, lever))-fraction, 0., 30.)

    enter = crossing(lower)
    leave = crossing(upper) if total > upper else None
    return dict(coating_retention_factor=factor, retained_coated_curvature_per_mm=base,
                swelling_curvature_per_mm=swelling, equilibrium_curvature_per_mm=total,
                equilibrium_relative_error=total/curvature-1,
                equilibrium_within_2pct=bool(lower <= total <= upper),
                tau_s=tau, local_material_band_entry_s=enter, local_material_band_exit_s=leave,
                assumed_speed_mm_s=speed_mm_s,
                material_entry_distance_mm=enter*speed_mm_s if enter is not None else None)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def nonlinear_tip(length, curvature, field, section, segments):
    """Independent fixed-station audit with coating in released material arclength."""
    def solve(arc):
        edges=np.linspace(0.,arc,segments+1)
        step=arc/segments
        fraction=np.clip((edges[1:]-(arc-1.))/step,0.,1.)
        ei=1/(fraction/section.rigidity(True)+(1-fraction)/section.rigidity(False))
        state=solve_elastica(arc,curvature,ei,magnetic_N=fraction*section.torque_density(field),
                             walls=lambda x:channel_walls(x,length-CARINA_X_MM),segments=segments)
        if not state['converged']:
            raise RuntimeError(state['message'])
        return state
    arc=brentq(lambda arc:solve(arc)['x_mm'][-1]-length,length,1.2*length,xtol=2e-9)
    state=solve(arc)
    if abs(state['x_mm'][-1]-length)>2e-7:
        raise RuntimeError('Nonlinear check missed the comparison station')
    return state


# Fixed categorical order (validated: lightness, chroma, CVD and normal-vision separation).
PALETTE = {"T": "#257de0", "M": "#f47230", "matched": "#00b894", "straight": "#f2a600"}
LABELS = {"T": "T (S6 mean)", "M": "M (S6 mean)", "matched": "Matched: R = Rmax(D)", "straight": "Straight"}
INK, MUTED_INK = "#1f2429", "#5d6670"


def _style(ax):
    ax.grid(alpha=.18, lw=.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED_INK, labelsize=8.5)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b9bfc6")


def plot_mechanisms(output, groups, field_rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for name in PALETTE:
        rr = [r for r in field_rows if r["design"]==name and r["substrate_modulus_GPa"]==2.]
        x = [r["setback_D_mm"] for r in rr]
        y = np.array([r["symmetric_command_field_mT"] for r in rr])
        ok = np.array([r["screening_pass"] for r in rr])
        axes[0].plot(x, y, color=PALETTE[name], alpha=.3, ls=":", lw=1.2)
        axes[0].plot(x, np.where(ok,y,np.nan), color=PALETTE[name], lw=2, label=LABELS[name])
    axes[0].set(xlabel="Setback D (mm)", ylabel="Two-way command field (mT)",
                yscale="log", ylim=(1,1e3), xlim=(0,7), title="Per-command 90% margin; dotted = fails nominal screen")
    for name, group in groups.items():
        fractions=np.linspace(0,.25,51)
        shifts=[loss_budget(group["mean_curvature_per_mm"], f,1.092)["setback_shift_mm"] for f in fractions]
        axes[1].plot(100*fractions,1e3*np.array(shifts),color=PALETTE[name],lw=2,label=LABELS[name])
    axes[1].set(xlabel="Assumed curvature loss (%)", ylabel="Increase in setback boundary (µm)",
                title="Loss sensitivity; no time calibration")
    for ax in axes:
        _style(ax)
        ax.legend(frameon=False, fontsize=8.5)
    fig.suptitle("Mechanism screen: declared geometry and noise; E = 2 GPa (SM value)", fontsize=12)
    fig.savefig(output/"mechanism_screen.png", dpi=180)
    plt.close(fig)


def plot_magnetic_design(output, field_rows, sweep_rows, minima, noise_summary):
    """Preview figure: field against setback, and against yaw SD at one setback."""
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9), layout="constrained")
    ax = axes[0]
    for name in PALETTE:
        rr = [r for r in field_rows if r["design"]==name and r["substrate_modulus_GPa"]==2.]
        x = np.array([r["setback_D_mm"] for r in rr])
        y = np.array([r["symmetric_command_field_mT"] for r in rr])
        ok = np.array([r["screening_pass"] for r in rr])
        ax.plot(x, y, color=PALETTE[name], alpha=.35, ls=":", lw=1.1)
        ax.plot(x, np.where(ok, y, np.nan), color=PALETTE[name], lw=2, label=LABELS[name])
        best = minima.get(f"{name}_2GPa")
        if best:
            ax.plot(best["setback_D_mm"], best["symmetric_command_field_mT"], "o", ms=6.5,
                    color=PALETTE[name], mec="white", mew=1.4, zorder=4)
            # M's minimum sits almost on the matched curve, so its label goes
            # into the empty space below with a thin leader line.
            ax.annotate(f"{best['symmetric_command_field_mT']:.2g} mT", (best["setback_D_mm"], best["symmetric_command_field_mT"]),
                        xytext=dict(T=(-36, -5), M=(18, -40), straight=(4, 5), matched=(2, 7))[name],
                        textcoords="offset points", fontsize=8, color=INK,
                        arrowprops=dict(arrowstyle="-", color=INK, lw=.6, shrinkA=1, shrinkB=4) if name=="M" else None)
    ax.axvline(noise_summary["setback_D_mm"], color="#9aa1a9", lw=.9, ls="--")
    ax.text(noise_summary["setback_D_mm"]+.06, 600, "D used in (b)", fontsize=7.8, color=MUTED_INK)
    ax.set(xlabel="Setback D (mm)", ylabel="Two-way command field (mT)", yscale="log",
           ylim=(1.5, 1e3), xlim=(0, 7))
    ax.set_title("(a) Field needed at each setback\n(offset SD 10 µm, yaw SD 1.1°; dots = minima)",
                 fontsize=9.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax)
    ax = axes[1]
    for name in PALETTE:
        rr = [r for r in sweep_rows if r["design"]==name and r["offset_sd_um"]==0.]
        x = np.array([r["yaw_sd_deg"] for r in rr])
        y = np.array([r["symmetric_command_field_mT"] for r in rr])
        ax.plot(x, y, color=PALETTE[name], lw=2, label=LABELS[name])
        ax.text(x[-1]+.03, y[-1], name if name in ("T", "M") else name.capitalize(),
                fontsize=8, color=INK, va="center")
    limit = noise_summary["passive_yaw_sd_limit_deg"]
    ax.axvline(limit, color="#9aa1a9", lw=.9, ls="--")
    ax.text(limit-.03, 66, f"passive T/M\nlimit {limit:.2f}°", fontsize=7.8, color=MUTED_INK, ha="right", va="top")
    ax.set(xlabel="Exit yaw SD (°)", ylabel="Two-way command field (mT)", xlim=(0, 1.72), ylim=(0, None))
    ax.set_title(f"(b) Field against pose scatter at D = {noise_summary['setback_D_mm']:.2f} mm\n(offset SD 0)",
                 fontsize=9.5, color=INK, loc="left")
    _style(ax)
    fig.savefig(output/"magnetic_design.png", dpi=200)
    plt.close(fig)


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    groups = curvature_groups()
    loss_rows = []
    for name, group in groups.items():
        for loss in (0., .05, .07, .13, .19, .25):
            loss_rows.append(dict(design=name, assumed_loss_fraction=loss,
                                 evaluation_distance_mm=1.092,
                                 **loss_budget(group["mean_curvature_per_mm"], loss, 1.092),
                                 evidence="sensitivity_only_no_measured_time_or_relaxation_law"))
    write_csv(output/"curvature_loss_budget.csv", loss_rows)
    candidates = ("T", "M", "straight", "matched")
    field_rows, minima = [], {}
    for modulus in (2e9, 3e9):
        for name in candidates:
            rows = [screen_point(name, groups, D, modulus) for D in SCAN_D_MM]
            field_rows.extend(rows)
            passing = [i for i, row in enumerate(rows) if row["screening_pass"]]
            if not passing:
                minima[f"{name}_{modulus/1e9:g}GPa"] = None
                continue
            best = min(passing, key=lambda i: rows[i]["symmetric_command_field_mT"])
            nxt = rows[best+1] if best+1 < len(rows) else None
            limited = None
            if nxt is None:
                limited = "grid_edge"
            elif not nxt["screening_pass"] and nxt["symmetric_command_field_mT"] < rows[best]["symmetric_command_field_mT"]:
                limited = ("nominal_wall" if not nxt["nominal_both_directions_clear"]
                           else "tip_angle_20deg")
            minima[f"{name}_{modulus/1e9:g}GPa"] = dict(rows[best], minimum_limited_by=limited,
                                                       scan_max_D_mm=float(SCAN_D_MM[-1]))
    write_csv(output/"magnetic_command_screen.csv", field_rows)
    # Same-setback comparison at the all-40 deterministic maximin setback of setback_design.
    s6 = s6_groups()
    same_D = equal_margin_optimum(max(s6["T"]["radii_mm"]), min(s6["M"]["radii_mm"]))["setback_mm"]
    passive_yaw = gaussian_tolerance(same_D, s6, marginal_level=.9)["yaw_sd_limit_deg"]
    same_setback = {name: screen_point(name, groups, same_D, 2e9) for name in candidates}
    sweep_rows = []
    for offset_sd in (0., BASE_OFFSET_SD_MM):
        for yaw_sd in np.round(np.linspace(0., 1.5, 31), 10):
            for name in candidates:
                row = screen_point(name, groups, same_D, 2e9, offset_sd_mm=offset_sd, yaw_sd_deg=float(yaw_sd))
                sweep_rows.append(dict(row, offset_sd_um=1e3*offset_sd, yaw_sd_deg=float(yaw_sd)))
    write_csv(output/"magnetic_noise_sweep.csv", sweep_rows)

    def sweep_value(name, yaw, offset_um=0.):
        row = min((r for r in sweep_rows if r["design"] == name and r["offset_sd_um"] == offset_um),
                  key=lambda r: abs(r["yaw_sd_deg"]-yaw))
        return row["symmetric_command_field_mT"]

    def interpolated(name, yaw):
        rows = [r for r in sweep_rows if r["design"] == name and r["offset_sd_um"] == 0.]
        return float(np.interp(yaw, [r["yaw_sd_deg"] for r in rows],
                               [r["symmetric_command_field_mT"] for r in rows]))

    noise_summary = dict(
        setback_D_mm=same_D, substrate_modulus_GPa=2.,
        source="all-40 deterministic maximin setback from setback_design; offset SD 0 unless stated",
        passive_yaw_sd_limit_deg=passive_yaw,
        passive_limit_meaning="largest common yaw SD at this D for which passive T and M each keep a 90% "
                              "conditional linear margin (zero offset SD, S6 curvature CV)",
        field_mT_at_zero_yaw_sd={name: sweep_value(name, 0.) for name in candidates},
        field_mT_at_passive_limit={name: interpolated(name, passive_yaw) for name in candidates},
        field_mT_at_baseline_noise={name: same_setback[name]["symmetric_command_field_mT"] for name in candidates})

    nonlinear_rows=[]
    for name in candidates:
        selected=minima[f'{name}_3GPa']
        if selected is None:
            continue
        L,B=selected['axial_length_mm'],selected['symmetric_command_field_mT']
        k, _, width = design_inputs(name, groups, L)
        for segments in (32,64):
            for polarity in (-1,1):
                state=nonlinear_tip(L,k,polarity*B,Section(width_um=width),segments)
                margin=state['y_mm'][-1]-CARINA_Y_MM
                nonlinear_rows.append(dict(design=name,segments=segments,command_sign=polarity,
                                           axial_length_mm=L,field_mT=polarity*B,
                                           nonlinear_margin_um=1e3*margin,
                                           signed_margin_um=1e3*polarity*margin,
                                           formal_required_margin_um=selected['z']*selected['sigma_y_um'],
                                           nominal_margin_requirement_met=bool(
                                               1e3*polarity*margin >= selected['z']*selected['sigma_y_um']),
                                           clearance_um=1e3*state['wall_clearance_mm'],
                                           wall_active=state['wall_active'],converged=state['converged']))
    write_csv(output/'magnetic_nominal_nonlinear_check.csv',nonlinear_rows)

    gel_rows = []
    for name, group in groups.items():
        for loss in (.07, .13, .19):
            for substrate_mpa in (2000., 3000.):
                for h in np.arange(1., 20.01, .5):
                    for modulus in (.1, .3, 1., 3., 10.):
                        result = compensation(group["mean_curvature_per_mm"], loss, h, modulus, substrate_mpa)
                        gel_rows.append(dict(design=name, assumed_loss_fraction=loss,
                                             substrate_modulus_MPa=substrate_mpa, gel_um=float(h),
                                             assumed_gel_modulus_MPa=modulus, **result))
    write_csv(output/"swelling_compensation_screen.csv", gel_rows)
    stable = [r for r in gel_rows if r["equilibrium_within_2pct"]]
    write_csv(output/"swelling_equilibrium_candidates.csv", stable)
    assist = []
    for D in (0., .5, 1.):
        L = D+CARINA_X_MM
        needed = 2*CARINA_Y_MM/(L*L+CARINA_Y_MM**2)
        for h in (3., 5., 10., 20.):
            for modulus in (1., 10.):
                k = float(laminate_response(10., h, 3000., modulus, FREE_STRAIN)[1])
                reaches_forward = k*L < 1
                gap, angle = first_order_profile(L, k, 0., Section()) if reaches_forward else (math.nan, math.nan)
                assist.append(dict(setback_D_mm=D, gel_um=h, assumed_gel_modulus_MPa=modulus,
                                   equilibrium_curvature_per_mm=k, equilibrium_radius_mm=1/k,
                                   required_curvature_per_mm=needed, first_forward_reachable=reaches_forward,
                                   static_geometric_crossing=bool(reaches_forward and k >= needed),
                                   static_clearance_um=1e3*gap, static_angle_deg=angle,
                                   nominal_tau_s=(h*1e-6)**2/3e-10))
    write_csv(output/"swelling_setback_assist.csv", assist)
    summary = dict(
        geometry="Stylized a=0.050 mm, d0=0.162 mm; not measured anatomical offsets",
        source_curvature="S6 inverse-radius mean and sample SD; no fitted branch outcomes",
        magnetic_minimum_on_grid=minima, setback_grid_step_mm=.02,
        magnetic_scan_D_mm=[float(SCAN_D_MM[0]), float(SCAN_D_MM[-1])],
        magnetic_baseline_noise=dict(offset_sd_um=1e3*BASE_OFFSET_SD_MM, yaw_sd_deg=BASE_YAW_SD_DEG,
                                     status="uncalibrated scenario carried over from the earlier plan"),
        matched_design=dict(rule="R = Rmax(D) = ((D+d0)^2 + a^2)/(2a), i.e. kappa = 2a/(L^2+a^2); zero passive margin",
                            curvature_cv_assumed=groups[MATCHED_CV_FROM]["curvature_cv"],
                            curvature_cv_source=f"S6 {MATCHED_CV_FROM} group; an assumption for a new design",
                            width_um=groups[MATCHED_CV_FROM]["width_um"]),
        magnetic_same_setback=noise_summary,
        magnetic_limitations="Each command has a conditional Gaussian 90% linear margin target. "
        "Nominal wall/20-degree checks do not validate noisy trajectories or guarantee classification. "
        "Requires nonlinear joint pose/contact audit before calling any region controllable.",
        substrate_moduli="2 GPa from Science SM; 3 GPa retained as previous scenario sensitivity",
        nonlinear_nominal_checks=len(nonlinear_rows),
        nonlinear_nominal_all_converged=all(r['converged'] for r in nonlinear_rows),
        nonlinear_64_margin_requirements_met=sum(r['nominal_margin_requirement_met']
                                                for r in nonlinear_rows if r['segments']==64),
        nonlinear_64_commands_checked=sum(r['segments']==64 for r in nonlinear_rows),
        nonlinear_shortfalls=[dict(design=r['design'], command_sign=r['command_sign'],
                                  shortfall_um=r['formal_required_margin_um']-r['signed_margin_um'])
                              for r in nonlinear_rows if r['segments']==64 and
                              not r['nominal_margin_requirement_met']],
        nonlinear_nominal_checks_are_not_noise_propagation=True,
        compensation_cases=len(gel_rows), equilibrium_candidate_count=len(stable),
        gel_free_strain=FREE_STRAIN, diffusivity_m2_s=3e-10,
        compensation_limitations="7-19% loss is the viscoelastic_recovery/ model range (SU-8 literature relaxation, "
        "10 min straightened, 0.5 s after exit); not measured on these probes; no dwell-time curve is fitted here. Bonding reference assumes "
        "gel stress-free in a common straight reference and bare-substrate eigenstrain "
        "kappa*(z+hs/2) with zero mean extension; constant wet moduli. Coating changes EI. "
        "Salt-bath free strain transferred from a separate PVA model; not a device material validation. "
        "Entry time follows local material age, not whole-tip recovery. 10 MPa and other moduli are scenarios.",
        omitted_effects="Not included in this screen: injection flow (see flow_loading/), gravity and the Searle "
        "plate correction (see theory_roll_width/). Those modules are model results, not measurements; they are "
        "not assigned zero here.")
    (output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")

    plot_mechanisms(output, groups, field_rows)
    plot_magnetic_design(output, field_rows, sweep_rows, minima, noise_summary)
    print(json.dumps({"equilibrium_candidates":len(stable),
                      "minimum_command_mT":{k:v["symmetric_command_field_mT"] if v else None for k,v in minima.items()}}, indent=2))
    return summary


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"results")
    run(parser.parse_args().output)
