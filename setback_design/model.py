"""Exact forward-arc setback rules and explicitly conditional pose budgets.

All distances are mm. Roll is represented by a projected planar curvature;
this is not a three-dimensional rod solution. No branch statistic is fitted.
"""

import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from branch_selection.branch_rules import CARINA_X_MM, CARINA_Y_MM, PARENT_WIDTH_MM
from exit_geometry import lateral_position
from first_moment.model import lateral_budget, noise_budget


def critical_setback(radius_mm, a_mm=CARINA_Y_MM, d0_mm=CARINA_X_MM):
    """Unclipped equality D*: positive curvature, centered zero-yaw outlet.

    Require 0<a<R, not just a(2R-a)>=0: the latter also admits the backward
    circular branch. Negative D* means the upper boundary was crossed before
    D=0; it does not authorize a negative physical setback. First-forward
    evaluation additionally requires D+d0<R.
    """
    if not np.isfinite([radius_mm, a_mm, d0_mm]).all() or not 0 < a_mm < radius_mm or d0_mm < 0:
        raise ValueError("Require finite R>a>0 and d0>=0 for a first-forward equality.")
    return math.sqrt(a_mm*(2*radius_mm-a_mm))-d0_mm


def maximum_radius(setback_mm, a_mm=CARINA_Y_MM, d0_mm=CARINA_X_MM):
    """Equality radius; the upper-branch interval is L<R<Rmax, not R<Rmax alone."""
    L = setback_mm+d0_mm
    if (not np.isfinite([setback_mm, a_mm, d0_mm]).all() or setback_mm < 0
            or d0_mm < 0 or a_mm <= 0 or L <= a_mm):
        raise ValueError("Require nonnegative setback and d0, and axial L>a>0.")
    return (L*L+a_mm*a_mm)/(2*a_mm)


def passive_contact_setback(radius_mm):
    """First zero-pose free-arc contact with the repository's external walls.

    A convex circle minus each straight wall segment is convex, so checking
    the parent end and splitter plane suffices. Applicable to R>halfwidth+a.
    """
    w, a, d0 = PARENT_WIDTH_MM/2, CARINA_Y_MM, CARINA_X_MM
    if not np.isfinite(radius_mm) or radius_mm <= w+a:
        raise ValueError("This wall-onset formula needs R>parent half-width+a.")
    return min(math.sqrt(2*radius_mm*w-w*w),
               math.sqrt(2*radius_mm*(w+a)-(w+a)**2)-d0)


def projected_tip(setback_mm, curvature_per_mm, *, yaw_deg=0., offset_mm=0.,
                  roll_deg=0., d0_mm=CARINA_X_MM):
    """Exact planar circular graph after the explicit k*cos(roll) projection."""
    if not np.isfinite([setback_mm, curvature_per_mm, yaw_deg, offset_mm, roll_deg, d0_mm]).all():
        raise ValueError("Use finite geometry and pose inputs.")
    if setback_mm < 0 or d0_mm < 0:
        raise ValueError("Setback and d0 must be nonnegative.")
    k = curvature_per_mm*math.cos(math.radians(roll_deg))
    return lateral_position(setback_mm+d0_mm, k, math.radians(yaw_deg), offset_mm)


def pose_critical_setback(radius_mm, *, yaw_deg=0., offset_mm=0., roll_deg=0.,
                          a_mm=CARINA_Y_MM, d0_mm=CARINA_X_MM):
    """Exact upward crossing of y=a from an outlet below a, projected roll model."""
    if (not np.isfinite([radius_mm, yaw_deg, offset_mm, roll_deg, a_mm, d0_mm]).all()
            or radius_mm <= 0 or abs(yaw_deg) >= 90 or abs(roll_deg) >= 90
            or d0_mm < 0):
        raise ValueError("Use positive R, forward yaw, |roll|<90 and finite inputs.")
    radius = radius_mm/math.cos(math.radians(roll_deg))
    psi = math.radians(yaw_deg)
    height = a_mm-offset_mm
    if not 0 < height < radius*math.cos(psi):
        raise ValueError("Outlet must be below a and the crossing must precede a vertical tangent.")
    L = -radius*math.sin(psi)+math.sqrt(radius*radius-(radius*math.cos(psi)-height)**2)
    return L-d0_mm


def bounded_tip_interval(setback_mm, curvature_per_mm, *, offset_bound_mm=0.,
                         yaw_bound_deg=0., roll_bound_deg=0., d0_mm=CARINA_X_MM):
    """Extrema under independent symmetric deterministic bounds about zero.

    For k>0, |roll|<=90 and a forward graph throughout, y increases with
    offset, yaw and projected curvature. Thus the extrema are exact corners.
    Raises if either corner loses its first-forward crossing; no clipping.
    """
    if (not np.isfinite([curvature_per_mm, offset_bound_mm, yaw_bound_deg, roll_bound_deg]).all()
            or curvature_per_mm <= 0 or offset_bound_mm < 0
            or not 0 <= yaw_bound_deg < 90 or not 0 <= roll_bound_deg <= 90):
        raise ValueError("Use positive curvature, nonnegative bounds and forward angles.")
    lower = projected_tip(setback_mm, curvature_per_mm, offset_mm=-offset_bound_mm,
                          yaw_deg=-yaw_bound_deg, roll_deg=roll_bound_deg, d0_mm=d0_mm)
    upper = projected_tip(setback_mm, curvature_per_mm, offset_mm=offset_bound_mm,
                          yaw_deg=yaw_bound_deg, roll_deg=0., d0_mm=d0_mm)
    return lower, upper


def upper_roll_interval(radius_mm, setback_mm, a_mm=CARINA_Y_MM, d0_mm=CARINA_X_MM):
    """Range of |roll| for an upper first-forward crossing in the projected model.

    An overly tight radius may need a nonzero minimum roll to reach the plane.
    The lower endpoint is then excluded, as is the upper (splitter equality).
    """
    if not np.isfinite(radius_mm) or radius_mm <= 0:
        raise ValueError("Radius must be positive and finite.")
    rmax = maximum_radius(setback_mm, a_mm, d0_mm)
    L = setback_mm+d0_mm
    if radius_mm >= rmax:
        return None
    return dict(min_abs_roll_deg=math.degrees(math.acos(min(1., radius_mm/L))),
                max_abs_roll_deg=math.degrees(math.acos(radius_mm/rmax)),
                min_included=bool(radius_mm > L), max_included=False)


def s6_groups(path=None):
    path = Path(path) if path else Path(__file__).resolve().parents[1]/"figureS6"/"fits.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = {}
    for label, width in (("T", 25), ("M", 75)):
        rr = [row for row in rows if int(row["width_um"])==width and row["include"]=="1"]
        radii = np.array([float(row["radius_mm"]) for row in rr])
        k = 1/radii
        groups[label] = dict(width_um=width, n=len(k), sample_ids=[int(row["sample"]) for row in rr],
                             radii_mm=radii.tolist(), mean_radius_mm=float(radii.mean()),
                             radius_cv=float(radii.std(ddof=1)/radii.mean()),
                             mean_curvature_per_mm=float(k.mean()),
                             curvature_sd_per_mm=float(k.std(ddof=1)),
                             curvature_cv=float(k.std(ddof=1)/k.mean()),
                             radius_of_mean_curvature_mm=float(1/k.mean()))
    return groups


def equal_margin_optimum(radius_T, radius_M, a_mm=CARINA_Y_MM, d0_mm=CARINA_X_MM,
                         *, linear=False):
    """Maximize the smaller deterministic margin for two specified radii."""
    if radius_T >= radius_M:
        raise ValueError("The upper-target design must have the tighter radius.")
    if linear:
        L = math.sqrt(4*a_mm/(1/radius_T+1/radius_M))
        margin = L*L/(2*radius_T)-a_mm
    else:
        low = math.sqrt(a_mm*(2*radius_T-a_mm))
        high = min(math.sqrt(a_mm*(2*radius_M-a_mm)), radius_T*(1-1e-12))
        L = brentq(lambda L:lateral_position(L, 1/radius_T, 0.)
                   + lateral_position(L, 1/radius_M, 0.)-2*a_mm, low, high, xtol=1e-14)
        margin = lateral_position(L, 1/radius_T, 0.)-a_mm
    return dict(setback_mm=L-d0_mm, axial_L_mm=L, minimum_margin_um=margin*1e3)


def specimen_interval(groups, *, offset_bound_mm=0., yaw_bound_deg=0., roll_bound_deg=0.,
                      a_mm=CARINA_Y_MM, d0_mm=CARINA_X_MM):
    """Open interval for splitter signs and forward arcs, plus a wall certificate.

    `nonempty` alone is a geometry-only condition, not a collision-free claim.
    The separate conservative certificate covers every D, specimen and bounded
    pose in the interval if true. False means unverified, not proven collision.
    """
    if min(offset_bound_mm, yaw_bound_deg, roll_bound_deg) < 0:
        raise ValueError("Bounds must be nonnegative.")
    low = max(pose_critical_setback(r, yaw_deg=-yaw_bound_deg, offset_mm=-offset_bound_mm,
                                    roll_deg=roll_bound_deg, a_mm=a_mm, d0_mm=d0_mm)
              for r in groups["T"]["radii_mm"])
    high = min(pose_critical_setback(r, yaw_deg=yaw_bound_deg, offset_mm=offset_bound_mm,
                                    a_mm=a_mm, d0_mm=d0_mm)
               for r in groups["M"]["radii_mm"])
    # Forward crossing at every admissible pose is needed independently of the
    # splitter-sign conditions. The maximum k/yaw corner gives the upper limit.
    forward = min(r*(1-math.sin(math.radians(yaw_bound_deg)))-d0_mm
                  for group in groups.values() for r in group["radii_mm"])
    low, high = max(0., low), min(high, forward)
    result = dict(lower_D_mm=low, upper_D_mm=high, width_mm=max(0., high-low),
                nonempty=bool(high>low), endpoints="open; D=0 may be included if already strictly upper",
                forward_limit_D_mm=forward, interval_kind="splitter_sign_and_forward_arc_only")
    result.update(certify_interval_walls(result, groups, offset_bound_mm=offset_bound_mm,
                                         yaw_bound_deg=yaw_bound_deg, roll_bound_deg=roll_bound_deg,
                                         a_mm=a_mm, d0_mm=d0_mm))
    return result


def pose_tolerance_limit(groups, axis, *, offset_bound_mm=0., yaw_bound_deg=0., roll_bound_deg=0.,
                         a_mm=CARINA_Y_MM, d0_mm=CARINA_X_MM, iterations=60):
    """Largest bound on one pose axis that still leaves a common all-specimen interval.

    The other two bounds stay fixed. Each bound only enlarges the pose box, so
    the interval shrinks monotonically and bisection on `nonempty` is valid.
    At the returned limit the interval has collapsed to a point; the result
    reports where. This inverts the pass/fail boxes; it is still a deterministic
    worst case over the 40 S6 profiles, not a probability.
    """
    brackets = dict(offset=a_mm, yaw=5., roll=85.)
    if axis not in brackets:
        raise ValueError("Axis must be offset, yaw or roll.")
    fixed = dict(offset_bound_mm=offset_bound_mm, yaw_bound_deg=yaw_bound_deg,
                 roll_bound_deg=roll_bound_deg)
    key = dict(offset="offset_bound_mm", yaw="yaw_bound_deg", roll="roll_bound_deg")[axis]

    def interval(value):
        try:
            return specimen_interval(groups, **{**fixed, key: value}, a_mm=a_mm, d0_mm=d0_mm)
        except ValueError:  # The pose box leaves the first-forward domain: no guarantee.
            return dict(nonempty=False)

    if not interval(fixed[key])["nonempty"]:
        fixed[key] = None
        return dict(axis=axis, limit=None, **fixed, collapse_D_mm=None,
                    wall_certified_at_limit=None)
    low, high = fixed[key], brackets[axis]
    if interval(high)["nonempty"]:
        raise RuntimeError("Bracket too small for the tolerance search.")
    for _ in range(iterations):
        middle = (low+high)/2
        low, high = (middle, high) if interval(middle)["nonempty"] else (low, middle)
    last = interval(low)
    fixed[key] = None
    return dict(axis=axis, limit=low, **fixed,
                collapse_D_mm=(last["lower_D_mm"]+last["upper_D_mm"])/2,
                wall_certified_at_limit=last["wall_certified_for_entire_interval"])


def certify_interval_walls(interval, groups, *, offset_bound_mm=0., yaw_bound_deg=0.,
                           roll_bound_deg=0., a_mm=CARINA_Y_MM, d0_mm=CARINA_X_MM):
    """Sufficient continuous-wall check, independent of the splitter inequalities.

    The fixed rectangle [-w+a,w] lies inside every pre-splitter external-wall
    section in the repository baseline geometry. At Lmax, the positive-yaw,
    maximum-curvature corner bounds all tip heights from above. The minimum
    over [0,Lmax] of the opposite corner is at an endpoint or its horizontal
    tangent. This also bounds all shorter D, all intermediate poses and the
    entire centerline, not merely sampled nodes. The certificate is sufficient
    but not necessary; it intentionally does not certify alternate geometries.
    """
    failed = dict(wall_certified_for_entire_interval=False, wall_certificate_margin_mm=None,
                  wall_certificate_method="not_certified")
    if (not interval["nonempty"] or a_mm!=CARINA_Y_MM or d0_mm!=CARINA_X_MM
            or interval["upper_D_mm"]>=interval["forward_limit_D_mm"]):
        return failed
    L=interval["upper_D_mm"]+d0_mm
    psi=math.radians(yaw_bound_deg)
    projection=math.cos(math.radians(roll_bound_deg))
    lower,upper=math.inf,-math.inf
    try:
        for group in groups.values():
            for radius in group["radii_mm"]:
                k_low=projection/radius
                x_values=[0.,L]
                x_horizontal=math.sin(psi)/k_low if k_low>0 else math.inf
                if 0<x_horizontal<L:
                    x_values.append(x_horizontal)
                lower=min(lower,*(lateral_position(x,k_low,-psi,-offset_bound_mm) for x in x_values))
                upper=max(upper,lateral_position(L,1/radius,psi,offset_bound_mm))
    except ValueError:
        return failed
    w=PARENT_WIDTH_MM/2
    clearance=min(lower-(-w+CARINA_Y_MM),w-upper)
    return dict(wall_certified_for_entire_interval=bool(clearance>0),
                wall_certificate_margin_mm=clearance,
                wall_certificate_method="continuous_common_corridor_rectangle_sufficient_bound")


def gaussian_tolerance(setback_mm, groups, *, marginal_level=.90, offset_sd_mm=0.,
                       a_mm=CARINA_Y_MM, d0_mm=CARINA_X_MM):
    """Common yaw SD allowed by two marginal, linear Gaussian inequalities.

    Reuses first_moment's amplitude-noise model with S6 mean curvature and CV.
    Roll is fixed at zero. Offset, yaw and curvature errors are assumed
    independent within each design. Cross-design dependence is unspecified.
    """
    if not .5 < marginal_level < 1 or offset_sd_mm < 0 or setback_mm < 0:
        raise ValueError("Use nonnegative setback/offset SD and .5<p<1.")
    z, L = float(norm.ppf(marginal_level)), setback_mm+d0_mm
    allowances, details = [], {}
    for name, sign in (("T", 1), ("M", -1)):
        group = groups[name]
        moment = lateral_budget(L, group["mean_curvature_per_mm"])["intrinsic_mm"]
        margin = sign*(moment-a_mm)
        budget = noise_budget(L, moment, offset_sd_mm=offset_sd_mm,
                              curvature_cv=group["curvature_cv"])
        allowed = (margin/z)**2-budget["variance_mm2"] if margin>0 else -math.inf
        allowances.append(allowed)
        details[name] = dict(margin_mm=margin, curvature_sd_y_mm=moment*group["curvature_cv"],
                             variance_left_for_yaw_mm2=allowed)
    variance = min(allowances)
    return dict(yaw_sd_limit_deg=math.degrees(math.sqrt(variance)/L) if variance>=0 else None,
                marginal_level=marginal_level, z=z,
                joint_lower_bound_without_independence=max(0., 2*marginal_level-1),
                details=details)
