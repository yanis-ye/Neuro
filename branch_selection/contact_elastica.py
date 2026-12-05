"""A fixed-length planar elastic rod with frictionless graph-wall constraints."""

import numpy as np
from scipy.optimize import minimize


def solve_elastica(length_mm, curvature_per_mm, stiffness_N_m2, yaw_deg=0.,
                  offset_mm=0., walls=None, magnetic_N=0., field_deg=90.,
                  magnet_angle_deg=0., segments=48, start=None):
    """Solve bending plus dipole energy with prescribed outlet pose and free tip.

    Intrinsic curvature, stiffness, and signed magnetic moment density times field
    can be scalars or arrays per segment. `walls(x)` supplies lower/upper y and
    their slopes. Angles are reconstructed inextensibly at segment midpoints;
    fixed arc length is independent of the final axial coordinate.
    """
    if length_mm <= 0 or segments < 4 or abs(yaw_deg) >= 85:
        raise ValueError("Require positive length, at least four segments and a forward clamp.")
    step = length_mm / segments
    k = np.broadcast_to(np.asarray(curvature_per_mm, dtype=float), (segments,))
    ei = 1e6 * np.broadcast_to(np.asarray(stiffness_N_m2, dtype=float), (segments,))
    q = np.broadcast_to(np.asarray(magnetic_N, dtype=float), (segments,))
    if np.any(ei <= 0) or not np.isfinite([k, ei, q]).all():
        raise ValueError("Curvature and magnetic density must be finite, and stiffness positive.")
    relative = np.broadcast_to(np.deg2rad(magnet_angle_deg), (segments,)) - np.deg2rad(field_deg)
    clamp = np.deg2rad(yaw_deg)
    # Normalize energy and gradient without changing the equilibrium or wall constraints.
    energy_scale = float(np.median(ei)) / length_mm
    natural = clamp + np.cumsum(k * step)
    angle_limit = np.deg2rad(85)
    midpoint_jac = (np.eye(segments) + np.eye(segments, k=-1)) / 2

    def angles(free):
        theta = np.r_[clamp, free]
        return theta, (theta[:-1] + theta[1:]) / 2

    def energy(free):
        theta, mid = angles(free)
        bend = np.diff(theta) - step * k
        moment = ei * bend / step
        value = (0.5 * moment @ bend - step * q @ np.cos(mid + relative)) / energy_scale
        derivative = moment - np.r_[moment[1:], 0.]
        torque_gradient = step * q * np.sin(mid + relative)
        derivative += (torque_gradient + np.r_[torque_gradient[1:], 0.]) / 2
        return value, derivative / energy_scale

    def states(free):
        theta, mid = angles(free)
        x = np.cumsum(step * np.cos(mid))
        y = offset_mm + np.cumsum(step * np.sin(mid))
        return theta, mid, x, y

    constraints = []
    if walls is not None:
        lo, hi, *_ = walls(np.asarray(0.))
        if not lo <= offset_mm <= hi:
            raise ValueError("The prescribed outlet lies outside the channel.")

        def clearance(free):
            _, _, x, y = states(free)
            lo, hi, *_ = walls(x)
            return np.r_[y - lo, hi - y]

        def clearance_jac(free):
            _, mid, x, _ = states(free)
            _, _, lo_dx, hi_dx = walls(x)
            dx = np.cumsum((-step * np.sin(mid))[:, None] * midpoint_jac, axis=0)
            dy = np.cumsum((step * np.cos(mid))[:, None] * midpoint_jac, axis=0)
            return np.vstack([dy - lo_dx[:, None] * dx, hi_dx[:, None] * dx - dy])

        constraints.append(dict(type="ineq", fun=clearance, jac=clearance_jac))

    initial = natural if start is None else np.asarray(start, dtype=float)
    result = minimize(energy, np.clip(initial, -angle_limit, angle_limit), jac=True,
                      method="SLSQP", constraints=constraints,
                      bounds=[(-angle_limit, angle_limit)] * segments,
                      options=dict(ftol=2e-13, maxiter=350))
    theta, _, x, y = states(result.x)
    gap = clearance(result.x).min() if walls is not None else np.inf
    return dict(s_mm=np.linspace(0, length_mm, segments + 1), x_mm=np.r_[0., x],
                y_mm=np.r_[offset_mm, y], theta_rad=theta,
                converged=bool(result.success and gap >= -1e-7),
                wall_clearance_mm=float(gap), wall_active=bool(gap < 1e-5),
                iterations=int(result.nit), message=result.message)
