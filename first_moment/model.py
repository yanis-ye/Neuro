"""Pre-contact, small-slope displacement and an explicit scenario noise budget.

Distances are mm, intrinsic curvatures mm^-1, EI N m^2 and torque density N.
Profile coordinates r run backward from the tip. L is the *axial* distance to
the evaluation plane; replacing arc length by L is part of the approximation.
"""

import math

import numpy as np


def _profile(values, size, name):
    result = np.broadcast_to(np.asarray(values, dtype=float), (size,))
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def lateral_budget(length_mm, curvature_per_mm=0., *, edges_mm=None,
                   swelling_per_mm=0., magnetic_N=0., stiffness_N_m2=1.,
                   offset_mm=0., yaw_deg=0., roll_deg=0.):
    """Integrate piecewise-constant profiles exactly in the linear beam model.

    All profiles share increasing r edges covering [0,L]. Intrinsic and swelling
    curvature rotate with the strip; magnetic_N is an already projected, signed
    laboratory-plane couple density (the transverse-field linearization).
    Profiles may be scalar. No wall, saturation, or large-rotation correction
    is hidden in this function. Returning a number is not a validity certificate.
    """
    if not np.isfinite([length_mm, offset_mm, yaw_deg, roll_deg]).all():
        raise ValueError("Geometry must be finite")
    if length_mm <= 0 or abs(yaw_deg) >= 85:
        raise ValueError("Use a positive distance and a forward outlet angle")
    edges = np.asarray([0., length_mm] if edges_mm is None else edges_mm, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or edges[0] != 0 or np.any(np.diff(edges) <= 0) or edges[-1] < length_mm):
        raise ValueError("Edges must increase from zero and cover the free distance")
    size = len(edges)-1
    k = _profile(curvature_per_mm, size, "Intrinsic curvature")
    sw = _profile(swelling_per_mm, size, "Swelling curvature")
    q = _profile(magnetic_N, size, "Magnetic couple density")
    ei = 1e6*_profile(stiffness_N_m2, size, "Flexural rigidity")
    if np.any(ei <= 0):
        raise ValueError("Flexural rigidity must be positive")
    a, b = np.minimum(edges[:-1], length_mm), np.minimum(edges[1:], length_mm)
    h = b-a
    weight = (b*b-a*a)/2
    accumulated_moment = np.r_[0., np.cumsum(q*h)[:-1]]
    # Integral_a^b r [M(a)+q(r-a)]/EI dr, kept local to avoid cancellation.
    mag = (accumulated_moment*weight + q*(a*h*h/2+h**3/3))/ei
    mag_angle = (accumulated_moment*h+q*h*h/2)/ei
    projection = math.cos(math.radians(roll_deg))
    curvature_moment = float(weight@k)
    swelling_moment = float(weight@sw)
    contributions = dict(offset_mm=float(offset_mm),
                         yaw_mm=length_mm*math.tan(math.radians(yaw_deg)),
                         intrinsic_mm=projection*curvature_moment,
                         swelling_mm=projection*swelling_moment,
                         magnetic_mm=float(mag.sum()))
    return dict(**contributions, total_mm=sum(contributions.values()),
                intrinsic_unprojected_mm=curvature_moment,
                swelling_unprojected_mm=swelling_moment,
                tip_slope=math.tan(math.radians(yaw_deg))
                + projection*float((k+sw)@h)+float(mag_angle.sum()))


def noise_budget(length_mm, intrinsic_moment_mm, *, offset_sd_mm=0.,
                 yaw_sd_deg=0., curvature_cv=0., roll_sd_deg=0.,
                 yaw_mean_deg=0., roll_mean_deg=0., offset_yaw_correlation=0.,
                 magnetic_moment_mm=0., magnetic_cv=0.,
                 swelling_moment_mm=0., swelling_cv=0.):
    """Variance for explicitly assumed independent amplitudes and Gaussian roll.

    Curvature CV scales the whole intrinsic profile together, not each segment
    independently. Swelling amplitude and field amplitude have independent CVs.
    The common roll projection is integrated exactly for a Gaussian angle;
    tan(yaw) is linearized at its mean. Only offset/yaw correlation is included.
    All uncertainties describe scenarios until measured on the bench.
    """
    values = [length_mm, intrinsic_moment_mm, offset_sd_mm, yaw_sd_deg,
              curvature_cv, roll_sd_deg, yaw_mean_deg, roll_mean_deg,
              offset_yaw_correlation, magnetic_moment_mm, magnetic_cv,
              swelling_moment_mm, swelling_cv]
    if not np.isfinite(values).all() or length_mm <= 0 or abs(yaw_mean_deg) >= 85:
        raise ValueError("Use finite parameters, positive length and a forward outlet")
    if min(offset_sd_mm, yaw_sd_deg, curvature_cv, roll_sd_deg, magnetic_cv, swelling_cv) < 0:
        raise ValueError("Standard deviations and CVs must be nonnegative")
    if abs(offset_yaw_correlation) > 1:
        raise ValueError("Correlation must lie in [-1, 1]")
    roll = math.radians(roll_mean_deg)
    roll_variance = math.radians(roll_sd_deg)**2
    mean_cos = math.cos(roll)*math.exp(-roll_variance/2)
    mean_cos2 = (1+math.cos(2*roll)*math.exp(-2*roll_variance))/2
    var_cos = max(0., mean_cos2-mean_cos**2)
    yaw_sd_mm = length_mm*math.radians(yaw_sd_deg)/math.cos(math.radians(yaw_mean_deg))**2
    contributions = dict(
        offset=offset_sd_mm**2,
        yaw=yaw_sd_mm**2,
        curvature=(intrinsic_moment_mm*curvature_cv)**2*mean_cos2,
        roll=(intrinsic_moment_mm+swelling_moment_mm)**2*var_cos,
        magnetic=(magnetic_moment_mm*magnetic_cv)**2,
        swelling=(swelling_moment_mm*swelling_cv)**2*mean_cos2,
        offset_yaw_covariance=2*offset_yaw_correlation*offset_sd_mm*yaw_sd_mm,
    )
    variance = max(0., sum(contributions.values()))
    return dict(variance_mm2=variance, sigma_mm=math.sqrt(variance),
                contributions_mm2=contributions, mean_roll_projection=mean_cos,
                mean_shape_mm=(intrinsic_moment_mm+swelling_moment_mm)*mean_cos
                + magnetic_moment_mm)
