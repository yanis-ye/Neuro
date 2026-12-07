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
from swelling_shape.run import PVA_STRETCH

HERE = Path(__file__).resolve().parent
FREE_STRAIN = PVA_STRETCH[1]/PVA_STRETCH[0]-1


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


def required_fields(length_mm, curvature, curvature_sd, section=Section(), quantile=.9):
    """Signed target requirements under an explicit Gaussian linear noise model.

    Each direction's margin target is z*sigma, a marginal conditional criterion.
    This is not an empirical success rate or a joint two-command guarantee.
    """
    if not 0.5 < quantile < 1 or curvature < 0 or curvature*length_mm >= 1:
        raise ValueError("Use positive forward geometry and a quantile between .5 and 1")
    signal_per_mT = float(magnetic_response(length_mm, 1., section=section)[0])
    y0 = curvature*length_mm**2/(1+math.sqrt(1-(curvature*length_mm)**2))
    sigma = float(noise_budget(length_mm, curvature_sd)[0])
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
    candidates = dict(groups)
    candidates["straight"] = dict(mean_curvature_per_mm=0., sd_curvature_per_mm=0., width_um=25)
    field_rows, minima = [], {}
    for modulus in (2e9, 3e9):
        for name, group in candidates.items():
            section = Section(width_um=group["width_um"], substrate_Pa=modulus)
            selected = []
            for D in np.linspace(0., 2.5, 126):
                length = D+CARINA_X_MM
                result = required_fields(length, group["mean_curvature_per_mm"],
                                         group["sd_curvature_per_mm"], section)
                field = result["symmetric_command_field_mT"]
                checks = [first_order_profile(length, group["mean_curvature_per_mm"], polarity*field, section)
                          for polarity in (-1, 1)]
                nominal_clear = min(c[0] for c in checks) >= 0
                angles_small = max(c[1] for c in checks) <= 20
                row = dict(design=name, substrate_modulus_GPa=modulus/1e9, setback_D_mm=float(D),
                           axial_length_mm=float(length), **result,
                           nominal_both_directions_clear=bool(nominal_clear),
                           nominal_both_directions_angle_below20=bool(angles_small),
                           screening_pass=bool(nominal_clear and angles_small))
                field_rows.append(row)
                if row["screening_pass"]:
                    selected.append(row)
            minima[f"{name}_{modulus/1e9:g}GPa"] = min(selected, key=lambda r:r["symmetric_command_field_mT"]) if selected else None
    write_csv(output/"magnetic_command_screen.csv", field_rows)
    nonlinear_rows=[]
    for name, group in candidates.items():
        selected=minima[f'{name}_3GPa']
        if selected is None:
            continue
        L,B=selected['axial_length_mm'],selected['symmetric_command_field_mT']
        for segments in (32,64):
            for polarity in (-1,1):
                state=nonlinear_tip(L,group['mean_curvature_per_mm'],polarity*B,
                                    Section(width_um=group['width_um']),segments)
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
        compensation_limitations="Uncalibrated 7-19% loss; no dwell-time curve. Bonding reference assumes "
        "gel stress-free in a common straight reference and bare-substrate eigenstrain "
        "kappa*(z+hs/2) with zero mean extension; constant wet moduli. Coating changes EI. "
        "Salt-bath free strain transferred from a separate PVA model; not a device material validation. "
        "Entry time follows local material age, not whole-tip recovery. 10 MPa and other moduli are scenarios.",
        omitted_effects="Flow, gravity and Searle correction lack reconstructable source modules/parameters; "
        "not assigned zero and not called negligible.")
    (output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    palette = {"T":"#267A8A", "M":"#BE6D3C", "straight":"#606B78"}
    for name in candidates:
        rr = [r for r in field_rows if r["design"]==name and r["substrate_modulus_GPa"]==3.]
        x = [r["setback_D_mm"] for r in rr]
        y = np.array([r["symmetric_command_field_mT"] for r in rr])
        ok = np.array([r["screening_pass"] for r in rr])
        axes[0].plot(x, y, color=palette[name], alpha=.3, ls=":")
        axes[0].plot(x, np.where(ok,y,np.nan), color=palette[name], label=name)
    axes[0].axhline(20, color=".4", ls="--", lw=.8)
    axes[0].set(xlabel="Setback D (mm)", ylabel="Symmetric command magnitude (mT)",
                yscale="log", ylim=(10,1e4), title="Conditional per-command 90% margin")
    for name, group in groups.items():
        fractions=np.linspace(0,.25,51)
        shifts=[loss_budget(group["mean_curvature_per_mm"], f,1.092)["setback_shift_mm"] for f in fractions]
        axes[1].plot(100*fractions,1e3*np.array(shifts),color=palette[name],label=name)
    axes[1].set(xlabel="Assumed curvature loss (%)", ylabel="Increase in setback boundary (um)",
                title="Loss sensitivity; no time calibration")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
    fig.suptitle("Mechanism screen: declared geometry and noise; 3 GPa baseline", fontsize=12)
    fig.savefig(output/"mechanism_screen.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"equilibrium_candidates":len(stable),
                      "minimum_command_mT":{k:v["symmetric_command_field_mT"] if v else None for k,v in minima.items()}}, indent=2))
    return summary


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"results")
    run(parser.parse_args().output)
