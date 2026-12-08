"""Audit finite-coating magnetic scaling against explicit exit-pose noise.

L denotes the axial outlet-to-splitter distance, identified with free arclength
only in this first-order beam model. None of the SNR thresholds is a measured
success probability or a guarantee of access to both branches.
"""

import csv
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from branch_selection.branch_rules import CARINA_X_MM, CARINA_Y_MM, PARENT_WIDTH_MM
from branch_selection.contact_elastica import solve_elastica
from branch_selection.y_channel import channel_walls
from magnetic_selection.study import small_slope_response

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Section:
    """Uncalibrated laminate scenario; all lengths in micrometres."""
    width_um: float = 25.
    substrate_um: float = 10.
    magnetic_um: float = 5.
    substrate_Pa: float = 3e9
    magnetic_Pa: float = 2e6
    remanence_A_m: float = 1e5

    def __post_init__(self):
        values = list(vars(self).values())
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("Section dimensions, moduli and remanence must be positive and finite.")

    def rigidity(self, coated=True):
        h = np.array([self.substrate_um, self.magnetic_um] if coated
                     else [self.substrate_um]) * 1e-6
        modulus = np.array([self.substrate_Pa, self.magnetic_Pa] if coated
                           else [self.substrate_Pa])
        z = np.cumsum(h)-h/2
        ea = modulus * self.width_um * 1e-6 * h
        neutral = ea @ z / ea.sum()
        return float(ea @ (h*h/12 + (z-neutral)**2))

    def torque_density(self, field_mT):
        return self.remanence_A_m*self.width_um*self.magnetic_um*1e-12*field_mT*1e-3


def magnetic_response(length_mm, field_mT=20., magnet_length_mm=1., section=Section()):
    """Return delta y [mm], delta angle [rad], and coated-section Lambda.

    r is measured backwards from the tip. M_b(r)=q*min(r,a), where
    a=min(L, magnet_length). Integrate r*M_b(r)/EI(r) analytically.
    The uncoated proximal part has bare-section stiffness.
    """
    length = np.asarray(length_mm, dtype=float)
    if (not np.isfinite(length).all() or np.any(length <= 0)
            or not np.isfinite([field_mT, magnet_length_mm]).all() or magnet_length_mm <= 0):
        raise ValueError("Use finite field, positive length and positive coating length.")
    a = np.minimum(length, magnet_length_mm)
    q = section.torque_density(field_mT)
    coated, bare = section.rigidity(True)*1e6, section.rigidity(False)*1e6
    y = q*(a**3/(3*coated)+a*(length**2-a**2)/(2*bare))
    angle = q*(a**2/(2*coated)+a*(length-a)/bare)
    lam = q*length**2/coated
    return y, angle, lam


def noise_budget(length_mm, curvature_sd_per_mm, offset_sd_mm=.010, yaw_sd_deg=1.1):
    """Independent, first-order offset/yaw/curvature variance, zero mean yaw.

    No roll, magnetic-material or field uncertainty is included in this coarse
    B-table audit. Pose SDs are hypothetical and are not the SDs after clipping
    inverse_design's sampled distributions.
    """
    L = np.asarray(length_mm, dtype=float)
    if (not np.isfinite(L).all() or np.any(L <= 0)
            or not np.isfinite([curvature_sd_per_mm, offset_sd_mm, yaw_sd_deg]).all()
            or min(curvature_sd_per_mm, offset_sd_mm, yaw_sd_deg) < 0):
        raise ValueError("Length must be positive; standard deviations nonnegative and finite.")
    terms = np.broadcast_arrays(np.asarray(offset_sd_mm**2),
                               (L*np.deg2rad(yaw_sd_deg))**2,
                               (L**2*curvature_sd_per_mm/2)**2)
    return np.sqrt(sum(terms)), terms


def curvature_groups():
    with (HERE.parent/"figureS6"/"fits.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = {}
    for name, width in (("T", 25), ("M", 75)):
        radii = np.array([float(row["radius_mm"]) for row in rows
                          if int(row["width_um"]) == width and int(row["include"]) == 1])
        k = 1/radii
        groups[name] = dict(width_um=width, n=len(k), mean_curvature_per_mm=float(k.mean()),
                            sd_curvature_per_mm=float(k.std(ddof=1)),
                            curvature_cv=float(k.std(ddof=1)/k.mean()),
                            mean_radius_mm=float(radii.mean()),
                            radius_of_mean_curvature_mm=float(1/k.mean()))
    return groups


def passive_first_wall(curvature_per_mm):
    """Exact circular-arc first contact with this repo's actual pre-fork walls.

    At fixed L, D=L-0.162. A convex circular graph minus each linear upper
    wall is convex, so its maximum is at a wall-segment endpoint. Check the
    parent end at x=D and splitter at x=L; the positive arc cannot hit the
    lower wall. This predicts onset only, not a post-contact equilibrium.
    """
    if not np.isfinite(curvature_per_mm) or not 0 < curvature_per_mm < 1:
        raise ValueError("This onset formula requires 0 < curvature < 1 / mm.")
    radius = 1/curvature_per_mm
    halfwidth = PARENT_WIDTH_MM/2
    x_parent = np.sqrt(2*radius*halfwidth-halfwidth**2)
    x_splitter = np.sqrt(2*radius*(halfwidth+CARINA_Y_MM)-(halfwidth+CARINA_Y_MM)**2)
    L = min(x_parent+CARINA_X_MM, x_splitter)
    D = L-CARINA_X_MM
    return dict(axial_L_mm=float(L), setback_D_mm=float(D),
                free_arc_length_mm=float(radius*np.arcsin(L/radius)),
                straight_parent_contact_x_mm=float(x_parent),
                contact_site="parent_end" if x_parent+CARINA_X_MM <= x_splitter else "splitter")


def first_order_profile(length_mm, curvature_per_mm, field_mT, section):
    """Exact unloaded circle plus the existing piecewise beam perturbation."""
    D = length_mm-CARINA_X_MM
    x = np.unique(np.r_[np.linspace(0., length_mm, 401), max(0., length_mm-1.), D])
    rmid = length_mm-(x[1:]+x[:-1])/2
    coated = rmid < 1.
    ei = np.where(coated, section.rigidity(True), section.rigidity(False))
    q = coated * section.torque_density(field_mT)
    da, dy = small_slope_response(x, ei, q)
    sin_tip = curvature_per_mm*x
    if np.any(abs(sin_tip) >= 1):
        return np.nan, np.nan
    y = curvature_per_mm*x*x/(1+np.sqrt(1-sin_tip*sin_tip))+dy
    lo, hi, *_ = channel_walls(x, D)
    clearance = min(float(np.min(y-lo)), float(np.min(hi-y)))
    angle = float(np.max(abs(np.arcsin(sin_tip)+da)))
    return clearance, np.rad2deg(angle)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def nonlinear_snr_audit(groups, summary):
    """Check the reported axial SNR=1 stations at both field signs and meshes.

    The unknown released arc length is root-solved separately for every case.
    Coating is the distal 1 mm of material arclength, not projected x. Cells
    crossing the coating edge use exact covered fraction and series compliance;
    this keeps total magnetic torque continuous during the feed-length solve.
    """
    rows = []
    for design, group in groups.items():
        L = summary[design]["minimum_L_snr1_20mT_mm"]
        D, k = L-CARINA_X_MM, group["mean_curvature_per_mm"]
        section = Section(width_um=group["width_um"])
        by_mesh = {}
        for segments in (32, 64):
            cases = {}
            for field in (0., -20., 20.):
                def state_at_length(arc):
                    edges = np.linspace(0., arc, segments+1)
                    step = arc/segments
                    fraction = np.clip((edges[1:]-(arc-1.))/step, 0., 1.)
                    ei = 1/(fraction/section.rigidity(True)+(1-fraction)/section.rigidity(False))
                    q = fraction*section.torque_density(field)
                    state = solve_elastica(arc, k, ei, magnetic_N=q,
                                           walls=lambda x:channel_walls(x, D), segments=segments)
                    if not state["converged"]:
                        raise RuntimeError(f"Nonlinear audit {design}, {field:g} mT, n={segments}: "
                                           + state["message"])
                    return state

                arc = brentq(lambda arc:state_at_length(arc)["x_mm"][-1]-L,
                             L, 1.15*L, xtol=2e-9)
                state = state_at_length(arc)
                station_error = state["x_mm"][-1]-L
                if abs(station_error) > 2e-7:
                    raise RuntimeError("Nonlinear audit failed to resolve the requested axial plane.")
                y = float(state["y_mm"][-1])
                delta = y-cases[0.]["tip_y_mm"] if field else 0.
                linear = float(magnetic_response(L, field, section=section)[0])
                row = dict(design=design, segments=segments, field_mT=field,
                           axial_L_mm=L, solved_free_arc_length_mm=arc,
                           axial_residual_um=float(station_error*1e3), tip_y_mm=y,
                           nonlinear_delta_vs_zero_um=delta*1e3,
                           first_order_delta_um=linear*1e3,
                           delta_difference_um=(delta-linear)*1e3,
                           nonlinear_over_first_order=delta/linear if field else 1.,
                           total_tip_angle_deg=float(np.rad2deg(state["theta_rad"][-1])),
                           wall_clearance_um=state["wall_clearance_mm"]*1e3,
                           wall_active=state["wall_active"], converged=state["converged"],
                           iterations=state["iterations"])
                rows.append(row)
                cases[field] = row
            by_mesh[segments] = cases
        fine, coarse = by_mesh[64], by_mesh[32]
        summary[design]["nonlinear_at_reported_snr1"] = dict(
            fields_mT=[-20., 0., 20.], meshes=[32, 64], all_six_converged=True,
            all_six_wall_inactive=not any(row["wall_active"] for row in rows if row["design"]==design),
            max_32_to_64_tip_y_change_um=max(abs(fine[b]["tip_y_mm"]-coarse[b]["tip_y_mm"])*1e3 for b in fine),
            max_32_to_64_delta_change_um=max(abs(fine[b]["nonlinear_delta_vs_zero_um"]
                                               -coarse[b]["nonlinear_delta_vs_zero_um"]) for b in fine),
            fine_negative_delta_um=fine[-20.]["nonlinear_delta_vs_zero_um"],
            fine_positive_delta_um=fine[20.]["nonlinear_delta_vs_zero_um"],
            fine_positive_signal_over_original_sigma=fine[20.]["nonlinear_over_first_order"],
            fine_max_relative_delta_difference=max(abs(fine[b]["nonlinear_over_first_order"]-1)
                                                    for b in (-20., 20.)))
    return rows


def run(output=None):
    output = Path(output) if output else HERE/"results"
    output.mkdir(parents=True, exist_ok=True)
    groups = curvature_groups()
    lengths = np.unique(np.r_[np.linspace(CARINA_X_MM, 3., 240), .5, 1., 1.5, 2.])
    rows, table, summary = [], [], {}
    for design, group in groups.items():
        section = Section(width_um=group["width_um"])
        for L in lengths:
            dy, angle, lam = magnetic_response(L, section=section)
            sigma, parts = noise_budget(L, group["sd_curvature_per_mm"])
            gap, max_angle = first_order_profile(L, group["mean_curvature_per_mm"], 20., section)
            formal_B = float(40*sigma/dy)
            gap2, angle2 = first_order_profile(L, group["mean_curvature_per_mm"], formal_B, section)
            row = dict(design=design, axial_L_mm=float(L), setback_D_mm=float(L-CARINA_X_MM),
                       displacement_20mT_um=float(dy*1e3), tip_rotation_20mT_deg=float(np.rad2deg(angle)),
                       sigma_y_um=float(sigma*1e3), snr_20mT=float(dy/sigma),
                       formal_field_2sigma_mT=formal_B, lambda_20mT=float(lam),
                       sigma_offset_um=float(np.sqrt(parts[0])*1e3),
                       sigma_yaw_um=float(np.sqrt(parts[1])*1e3),
                       sigma_curvature_um=float(np.sqrt(parts[2])*1e3),
                       clearance_20mT_um=gap*1e3, max_angle_20mT_deg=max_angle,
                       first_order_20mT_inside_wall_angle_limits=bool(gap>=0 and max_angle<=20),
                       first_order_2sigma_inside_wall_angle_limits=bool(gap2>=0 and angle2<=20))
            rows.append(row)
            if any(abs(L-ref)<1e-10 for ref in (CARINA_X_MM, .5, 1., 1.5, 2.)):
                table.append(row)
        root = brentq(lambda L: magnetic_response(L, section=section)[0]
                      - noise_budget(L, group["sd_curvature_per_mm"])[0], CARINA_X_MM, 3.)
        gap, angle = first_order_profile(root, group["mean_curvature_per_mm"], 20., section)
        summary[design] = dict(**group, minimum_L_snr1_20mT_mm=root,
                              setback_at_snr1_mm=root-CARINA_X_MM,
                              clearance_at_snr1_um=gap*1e3, max_angle_at_snr1_deg=angle,
                              passive_first_wall=passive_first_wall(group["mean_curvature_per_mm"]))
    materials = []
    for ts in (7., 10.):
        for tm in (2., 5., 10.):
            for mr in (1e5, 3e5, 5e5):
                section = Section(substrate_um=ts, magnetic_um=tm, remanence_A_m=mr)
                y, angle, lam = magnetic_response(1., section=section)
                materials.append(dict(substrate_um=ts, magnetic_um=tm, remanence_A_m=mr,
                                      assumed_magnetic_modulus_Pa=section.magnetic_Pa,
                                      EI_N_m2=section.rigidity(), lambda_L1mm_B20mT=float(lam),
                                      first_order_displacement_um=float(y*1e3),
                                      first_order_rotation_deg=float(np.rad2deg(angle)),
                                      evidence="parameter_scenario_not_verified_material"))
    reference = magnetic_response(1.)[2]
    summary["thinning_10_to_7um_lambda_ratio"] = float(
        magnetic_response(1., section=Section(substrate_um=7.))[2]/reference)
    summary["scope"] = ("Small-slope pre-contact magnetic increment; S6 mean curvature and sample SD; "
                         "independent uncalibrated offset SD 0.010 mm and yaw SD 1.1 deg; roll and "
                         "field/material uncertainty omitted. SNR is not branch success probability. "
                         "Formal 2sigma fields outside wall/angle limits are not model-valid predictions.")
    write_csv(output/"scaling_curve.csv", rows)
    write_csv(output/"scaling_table.csv", table)
    write_csv(output/"scaling_material_scenarios.csv", materials)
    nonlinear_rows = nonlinear_snr_audit(groups, summary)
    write_csv(output/"scaling_nonlinear_check.csv", nonlinear_rows)
    (output/"scaling_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), constrained_layout=True)
    colors = {"T": "#176c97", "M": "#b75b38"}
    for design in groups:
        rr = [r for r in rows if r["design"] == design]
        L = np.array([r["axial_L_mm"] for r in rr])
        valid = np.array([r["first_order_20mT_inside_wall_angle_limits"] for r in rr])
        noise = np.array([r["sigma_y_um"] for r in rr])
        signal = np.array([r["displacement_20mT_um"] for r in rr])
        axes[0].plot(L, noise, color=colors[design], label=f"{design} noise SD")
        axes[1].plot(L, signal/noise, color=colors[design], alpha=.3, ls=":")
        axes[1].plot(L, np.where(valid, signal/noise, np.nan), color=colors[design], label=design)
        B = np.array([r["formal_field_2sigma_mT"] for r in rr])
        valid2 = np.array([r["first_order_2sigma_inside_wall_angle_limits"] for r in rr])
        axes[2].plot(L, B, color=colors[design], ls=":", alpha=.3)
        axes[2].plot(L, np.where(valid2, B, np.nan), color=colors[design], label=design)
    axes[0].plot(L, signal, "k--", label="20 mT signal (T = M)")
    axes[1].axhline(1, color=".5", lw=.8)
    axes[2].axhline(20, color=".5", lw=.8)
    for ax, title, ylabel in zip(axes, ("Finite distal magnetic coating", "Signal relative to pose scatter", "Formal two-SD field"),
                                  ("Transverse distance (µm)", "Magnetic displacement / noise SD", "Field (mT)")):
        ax.set(xlabel="Axial outlet-to-splitter distance L (mm)", ylabel=ylabel, title=title)
        ax.grid(alpha=.18)
        ax.legend(frameon=False, fontsize=8, loc="upper left" if ax==axes[0] else "best")
    axes[2].set(yscale="log", ylim=(10, 15000))
    fig.suptitle("Uncalibrated noise scenario; dotted extensions exceed wall/20° checks; SNR is not branch probability", fontsize=10)
    fig.savefig(output/"scaling.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
