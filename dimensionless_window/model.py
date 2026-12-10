"""Dimensionless two-radius window; exact geometry is delegated to setback_design.

The interior equal-margin optimum is an algebraic comparison point. It is not
a physically allowed optimum if its setback is negative. Window clipping and
pose-only tolerance searches retain the nonnegative-setback domain separately.
"""

import math

from setback_design.model import (
    equal_margin_optimum, critical_setback, specimen_interval,
    pose_tolerance_limit, passive_contact_setback, s6_groups,
)


def _dimensionless_inputs(c, eps, radius_T_mm):
    if (not all(math.isfinite(x) for x in (c,eps,radius_T_mm))
            or not 0<c<1 or eps<=0 or radius_T_mm<=0):
        raise ValueError("Require finite 0<c<1, eps>0 and radius_T_mm>0.")


def small_slope(c, eps, radius_T_mm=1.):
    """Closed first-order optimum and separate offset/yaw-only tolerances.

    c=R_T/R_M and eps=a/R_T. The yaw result is a first-order angle in radians
    (m/L), not an angular standard deviation or a joint offset/yaw allowance.
    These formulas do not check walls, finite-angle validity or D>=0.
    """
    _dimensionless_inputs(c,eps,radius_T_mm)
    a=eps*radius_T_mm
    length=2*radius_T_mm*math.sqrt(eps/(1+c))
    ratio=(1-c)/(1+c)
    margin=a*ratio
    yaw=margin/length
    return dict(L_opt_mm=length,m_over_a=ratio,margin_um=margin*1e3,
                yaw_rad=yaw,yaw_deg=math.degrees(yaw))


def relative_margin_deficit(c, eps):
    """(exact interior margin - first-order margin)/exact interior margin.

    Each margin is optimized at its own L; this is not the error from applying
    the first-order L to the exact circle. The identity is valid where the exact equal-margin point lies on
    both first-forward arcs. It does not resolve setback clipping or wall contact.
    The exact reference elsewhere in this module always calls the existing solver.
    """
    _dimensionless_inputs(c,eps,1.)
    return 2*c*eps/(1+c)


def relative_error_threshold(c, relative_error):
    """Formal eps at a target relative margin deficit (e.g. .01 or .05).

    A threshold outside a plotted eps interval should be reported as outside
    that interval, not as observed in the scan. Check the first-forward domain
    before applying this algebraic threshold beyond the study range.
    """
    _dimensionless_inputs(c,1.,1.)
    if not math.isfinite(relative_error) or not 0<relative_error<1:
        raise ValueError("Relative error must be finite and strictly between zero and one.")
    return relative_error*(1+c)/(2*c)


def equal_margin_eps_upper(c):
    """Strict upper eps for an equal-margin point before the T vertical tangent."""
    _dimensionless_inputs(c,1.,1.)
    # Stable equivalent of ((1+c)-sqrt(1-c*c))/(2*c).
    return .5*(1+c/(1+math.sqrt(1-c*c)))


def s6_pairs():
    """Use the full precision included fits; do not substitute rounded radii."""
    groups=s6_groups()
    return {
        "limiting":dict(radius_T_mm=max(groups["T"]["radii_mm"]),
                        radius_M_mm=min(groups["M"]["radii_mm"])),
        "mean_radius":dict(radius_T_mm=groups["T"]["mean_radius_mm"],
                           radius_M_mm=groups["M"]["mean_radius_mm"]),
        "mean_curvature":dict(radius_T_mm=groups["T"]["radius_of_mean_curvature_mm"],
                              radius_M_mm=groups["M"]["radius_of_mean_curvature_mm"]),
    }


def exact_pair(radius_T, radius_M, a_mm=.05, d0_mm=.162, include_pose=True):
    """Wrap existing exact/linear solvers with explicit dimensionless/domain data.

    `exact` and `linear` retain their original unconstrained equal-margin points.
    `interior_optimum_admissible` checks only D>=0, not walls. `window` reports
    both uncut analytic thresholds and physical clipping at D=0/forward limit.
    `pose` inverts offset-only or yaw-only bounds over that physical window.
    No probabilities, new contact law or reimplementation of circular geometry
    are introduced here.
    """
    if (not all(math.isfinite(x) for x in (radius_T,radius_M,a_mm,d0_mm))
            or not 0<a_mm<radius_T<radius_M or d0_mm<0):
        raise ValueError("Require finite 0<a<R_T<R_M and d0>=0.")
    c,eps=radius_T/radius_M,a_mm/radius_T
    eps_upper=equal_margin_eps_upper(c)
    if eps>=eps_upper:
        raise ValueError("No interior equal-margin point on both first-forward arcs.")
    # This existing routine also rejects an equal-margin point beyond the first
    # vertical tangent; a real radical alone would not establish the domain.
    try:
        exact=equal_margin_optimum(radius_T,radius_M,a_mm=a_mm,d0_mm=d0_mm)
    except ValueError as error:
        raise ValueError("No interior equal-margin point on both first-forward arcs.") from error
    linear=equal_margin_optimum(radius_T,radius_M,a_mm=a_mm,d0_mm=d0_mm,linear=True)
    groups={"T":{"radii_mm":[radius_T]},"M":{"radii_mm":[radius_M]}}
    physical=specimen_interval(groups,a_mm=a_mm,d0_mm=d0_mm)
    raw_low=critical_setback(radius_T,a_mm,d0_mm)
    raw_high=critical_setback(radius_M,a_mm,d0_mm)
    window=dict(raw_lower_D_mm=raw_low,raw_upper_D_mm=raw_high,
                scope="Only the two specified radii; not all-S6 wall/forward certification.",
                raw_width_mm=raw_high-raw_low,
                physical_lower_D_mm=physical["lower_D_mm"],
                physical_upper_D_mm=physical["upper_D_mm"],
                physical_width_mm=physical["width_mm"],nonempty=physical["nonempty"],
                forward_limit_D_mm=physical["forward_limit_D_mm"],
                clipped_at_zero=raw_low<0,
                clipped_at_forward_limit=raw_high>physical["forward_limit_D_mm"],
                wall_certified_for_entire_interval=physical["wall_certified_for_entire_interval"],
                wall_certificate_margin_mm=physical["wall_certificate_margin_mm"])
    pose=None
    if include_pose:
        offset=pose_tolerance_limit(groups,"offset",a_mm=a_mm,d0_mm=d0_mm)
        yaw=pose_tolerance_limit(groups,"yaw",a_mm=a_mm,d0_mm=d0_mm)
        pose=dict(offset_alone_mm=offset["limit"],
                  offset_alone_um=offset["limit"]*1e3 if offset["limit"] is not None else None,
                  offset_collapse_D_mm=offset["collapse_D_mm"],
                  offset_wall_certified_at_limit=offset["wall_certified_at_limit"],
                  yaw_alone_deg=yaw["limit"],
                  yaw_alone_rad=math.radians(yaw["limit"]) if yaw["limit"] is not None else None,
                  yaw_collapse_D_mm=yaw["collapse_D_mm"],
                  yaw_wall_certified_at_limit=yaw["wall_certified_at_limit"])
    wall=dict(applicable=False,reason="Only the original a=.050 mm, d0=.162 mm wall geometry is checked.")
    if a_mm==.05 and d0_mm==.162 and radius_T>.25:
        t_contact=passive_contact_setback(radius_T)
        m_contact=passive_contact_setback(radius_M)
        wall=dict(applicable=True,T_first_contact_D_mm=t_contact,M_first_contact_D_mm=m_contact,
                  interior_optimum_before_first_contact=bool(0<=exact["setback_mm"]<min(t_contact,m_contact)),
                  scope="Baseline zero-pose free-arc wall onset only; not pose-dependent contact validation.")
    return dict(radius_T_mm=radius_T,radius_M_mm=radius_M,a_mm=a_mm,d0_mm=d0_mm,
                c=c,eps=eps,eps_upper_for_interior_optimum=eps_upper,exact=exact,linear=linear,
                small_slope=small_slope(c,eps,radius_T),
                interior_optimum_admissible=bool(exact["setback_mm"]>=0),
                linear_interior_optimum_admissible=bool(linear["setback_mm"]>=0),
                relative_margin_deficit=(exact["minimum_margin_um"]-linear["minimum_margin_um"])
                                        /exact["minimum_margin_um"],
                window=window,pose=pose,baseline_wall_check=wall)
