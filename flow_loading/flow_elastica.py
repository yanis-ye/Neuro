"""Precurved strip in an axial stream: planar elastica + slender-body drag.

Separates the two things that change together when the guidewire width changes
in Zhang et al., Science 381, 306 (2023): free curvature kappa0 = 1/R and
bending stiffness B = E w t^3 / 12 (B is proportional to w, hence the 3x).

Model (static, or quasi-static during slow extrusion)
-----------------------------------------------------
Arc length s from the catheter exit (s = 0) to the tip (s = ell), tangent angle
theta(s) from the catheter axis x, which is also the stream direction.

    theta' = kappa0 + m / B                          (precurved constitutive law)
    m'     = -(cos(theta) n_y - sin(theta) n_x)      (moment balance)
    n'     = -f                                      (force balance)
    x' = cos(theta),  y' = sin(theta)

n(s) is the force the distal part exerts on the proximal part.  Clamped exit:
theta(0) = alpha, x(0) = 0, y(0) = e.  Free tip: m(ell) = 0, n(ell) = 0.

Fluid load f per unit length, from resistive-force (slender-body) theory with
the stream U along +x and the strip either held still or sliding along its own
centreline at speed V (extrusion):

    f = zeta_n * w_n * n_hat + zeta_t * w_t * t_hat,
    w_n = -U sin(theta),   w_t = U cos(theta) - V.

zeta_n(U) comes from the force on a ribbon held broadside to the stream
(``normal_force``): a smooth maximum of an intermediate-Reynolds-number cylinder
correlation and the finite-length Stokes slender-body value.  zeta_t = r zeta_n.
In units of B / ell^3 the load depends on one Cauchy number

    eta = zeta_n(U) * U * ell^3 / B = F_n(U) * ell^3 / B,

so every result is a function of (kappa0 * ell, eta, r, V/U, alpha).

The alternative "cross-flow" load (normal force evaluated at the normal speed
U |sin(theta)|) is in ``crossflow_load`` and used as a sensitivity case.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_bvp

# Supplement (Zhang et al. 2023, pp. 2, 6-7): SU-8 guidewire ~10 um thick,
# E = 2 GPa, 25 or 75 um wide, 18 mm device region.  The 0.8 um mesh is
# >1000x more compliant and is ignored for stiffness, not for drag.
E_SU8 = 2.0e9
GUIDE_THICKNESS = 10e-6
DEVICE_LENGTH = 18e-3
WIDTHS = {"25": 25e-6, "75": 75e-6}
# Free radii: paper Fig. 2C means, and our Fig. S6 refits (figureS6/fits.csv).
RADII_PAPER = {"25": 8.5e-3, "75": 18.5e-3}
RADII_S6 = {"25": 8.82e-3, "75": 18.10e-3}
# Width of the drag line when the 900 um mesh stays rolled around the
# guidewire, taken as the catheter lumen (PE-8, ID 200 um).  Scenario value.
MESH_BUNDLE_WIDTH = 200e-6


def bending_stiffness(width, thickness=GUIDE_THICKNESS, modulus=E_SU8):
    """Easy-axis bending stiffness E w t^3 / 12 in N m^2."""
    return modulus * width * thickness**3 / 12


@dataclass(frozen=True)
class Fluid:
    name: str
    mu: float   # dynamic viscosity, Pa s
    rho: float  # density, kg m^-3

    @property
    def nu(self):
        return self.mu / self.rho


WATER_20C = Fluid("water 20 C", 1.002e-3, 998.2)
SALINE_37C = Fluid("saline 37 C", 0.70e-3, 1005.0)
BLOOD = Fluid("blood", 3.5e-3, 1050.0)


def cylinder_cd(re):
    """Drag coefficient of a circular cylinder in cross flow, 1e-4 < Re < 2e5.

    Sucker & Brauer (1975) correlation as reproduced in standard compilations.
    """
    re = np.asarray(re, dtype=float)
    return 1.18 + 6.8 * re**-0.89 + 1.96 * re**-0.5 - 4e-4 * re / (1 + 3.64e-7 * re**2)


def normal_force(speed, width, length, fluid, smooth=4.0):
    """Force per unit length (N/m) on a ribbon of `width` moving broadside.

    Smooth maximum of (i) the cylinder correlation with diameter = width, which
    contains the Oseen (Lamb) limit at low Re and form drag at higher Re, and
    (ii) the finite-length Stokes slender-body value 4 pi mu U / (ln(2L/a) + 1/2)
    with the flat-ribbon equivalent radius a = width / 4.  The larger one wins
    because the shorter of the two cut-off lengths (Oseen length nu/U or the
    body length) controls the logarithm.
    """
    speed = np.abs(np.asarray(speed, dtype=float))
    out = np.zeros_like(speed)
    pos = speed > 0
    if np.any(pos):
        u = speed[pos]
        re = u * width / fluid.nu
        f_cyl = 0.5 * fluid.rho * u**2 * width * cylinder_cd(re)
        a = width / 4
        log_term = math.log(2 * length / a) + 0.5
        if log_term <= 0.5:
            raise ValueError("Body too short for slender-body theory.")
        f_sb = 4 * math.pi * fluid.mu * u / log_term
        out[pos] = (f_cyl**smooth + f_sb**smooth) ** (1 / smooth)
    return out if out.ndim else float(out)


@dataclass(frozen=True)
class Strip:
    """One probe design.  `drag_width` is what the stream sees."""
    label: str
    radius: float        # free radius of curvature, m (signed: + bends to +y)
    stiffness: float     # B, N m^2
    drag_width: float    # m
    drag_scale: float = 1.0   # multiplies the drag law (sensitivity)

    @property
    def kappa0(self):
        return 1.0 / self.radius

    def force(self, speed, length, fluid):
        """Normal force per unit length at normal speed `speed`, N/m."""
        return self.drag_scale * normal_force(speed, self.drag_width, length, fluid)

    def cauchy(self, speed, length, fluid):
        """eta = F_n(U) ell^3 / B."""
        return self.force(speed, length, fluid) * length**3 / self.stiffness

    def elastoviscous_length(self, speed, fluid, length=DEVICE_LENGTH):
        """ell_EV = (B U / F_n(U))^(1/3) = (B / zeta_n U)^(1/3), m."""
        return (self.stiffness / self.force(speed, length, fluid)) ** (1 / 3)


def make_strip(curvature_of, guidewire_of, drag="guidewire", radii=RADII_PAPER, drag_scale=1.0):
    """Design with the curvature of one width and the guidewire of another.

    drag = "guidewire": the stream sees the guidewire width (mesh drag ignored).
    drag = "mesh":      the stream sees a mesh bundle of the same width for both
                        designs, so only B differs between guidewires.
    """
    width = WIDTHS[guidewire_of]
    drag_width = width if drag == "guidewire" else MESH_BUNDLE_WIDTH
    return Strip(label=f"k{curvature_of}/B{guidewire_of}", radius=radii[curvature_of],
                 stiffness=bending_stiffness(width), drag_width=drag_width,
                 drag_scale=drag_scale)


# --------------------------------------------------------------------------
# Loads in units of B / ell^3, vectorised in theta.

def rft_load(eta, r=0.5, v=0.0):
    """Linear resistive-force load (coefficients set by the full stream speed).

    eta: Cauchy number; r = zeta_t / zeta_n; v = V / U (extrusion / stream).
    """
    def load(theta):
        s, c = np.sin(theta), np.cos(theta)
        fn = -eta * s                  # normal component (along n_hat)
        ft = r * eta * (c - v)         # tangential component (along t_hat)
        return ft * c - fn * s, ft * s + fn * c
    return load


def crossflow_load(strip, speed, length, fluid, r=0.5, v=0.0):
    """Cross-flow principle: normal force evaluated at the normal speed U|sin|."""
    scale = length**3 / strip.stiffness

    def load(theta):
        s, c = np.sin(theta), np.cos(theta)
        fn = -np.sign(s) * strip.force(speed * np.abs(s), length, fluid) * scale
        wt = speed * (c - v)
        ft = r * np.sign(wt) * strip.force(np.abs(wt), length, fluid) * scale
        return ft * c - fn * s, ft * s + fn * c
    return load


def no_load(theta):
    z = np.zeros_like(theta)
    return z, z


# --------------------------------------------------------------------------
# Boundary-value solver (dimensionless: sigma = s/ell, lengths / ell).

@dataclass
class Shape:
    k0: float
    sol: object          # scipy solve_bvp result

    def __call__(self, sigma):
        return self.sol.sol(sigma)

    @property
    def tip(self):
        """(x, y, theta) of the tip in units of ell and radians."""
        th, _, _, _, x, y = self.sol.sol(1.0)
        return x, y, th

    @property
    def exit_moment(self):
        return self.sol.sol(0.0)[1]


def arc_guess(k0, alpha=0.0, offset=0.0, n=161):
    s = np.linspace(0, 1, n)
    th = alpha + k0 * s
    if abs(k0) > 1e-12:
        x = (np.sin(th) - math.sin(alpha)) / k0
        y = offset + (math.cos(alpha) - np.cos(th)) / k0
    else:
        x, y = s * math.cos(alpha), offset + s * math.sin(alpha)
    z = np.zeros_like(s)
    return s, np.vstack([th, z, z, z, x, y])


def solve_shape(k0, load=no_load, alpha=0.0, offset=0.0, tip_force=(0.0, 0.0),
                guess=None, tol=1e-7, max_nodes=400000):
    """Solve the clamped-free precurved elastica.  Returns a Shape.

    k0 = kappa0 * ell; load(theta) -> (fx, fy) in B/ell^3; tip_force in B/ell^2.
    guess: a previous Shape (continuation) or None for the unloaded arc.
    """
    def rhs(s, y):
        th, m, nx, ny = y[0], y[1], y[2], y[3]
        fx, fy = load(th)
        return np.vstack([k0 + m, -(np.cos(th) * ny - np.sin(th) * nx),
                          -fx, -fy, np.cos(th), np.sin(th)])

    def bc(ya, yb):
        return np.array([ya[0] - alpha, ya[4], ya[5] - offset,
                         yb[1], yb[2] - tip_force[0], yb[3] - tip_force[1]])

    if guess is None:
        s, y0 = arc_guess(k0, alpha, offset)
    else:
        # Fresh mesh clustered at both ends (where the boundary layers sit),
        # so refinement does not accumulate along a continuation path.
        s = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 301)))
        y0 = guess.sol.sol(s)
    sol = solve_bvp(rhs, bc, s, y0, tol=tol, max_nodes=max_nodes, verbose=0)
    if not sol.success:
        raise RuntimeError(f"solve_bvp failed (k0={k0:.4g}): {sol.message}")
    return Shape(k0=k0, sol=sol)


def continuation(k0, loads, guess=None, **kw):
    """Solve a sequence of loads, each starting from the previous solution."""
    shapes = []
    for load in loads:
        guess = solve_shape(k0, load, guess=guess, **kw)
        shapes.append(guess)
    return shapes


def solve_ramped(k0, eta, r=0.5, v=0.0, guess=None, guess_eta=0.0, steps_per_decade=6, **kw):
    """RFT solution at Cauchy number eta, stepping geometrically from guess_eta."""
    if eta <= 0:
        return solve_shape(k0, rft_load(0.0, r, v), guess=guess, **kw)
    start = guess_eta if (guess is not None and guess_eta > 0) else min(eta, 1e-2)
    n = int(math.ceil(steps_per_decade * abs(math.log10(eta / start)) - 1e-9))
    shape = guess
    for e in (np.geomspace(start, eta, n + 1)[1:] if n > 0 else [eta]):
        shape = solve_shape(k0, rft_load(e, r, v), guess=shape, **kw)
    return shape


# --------------------------------------------------------------------------
# Linearised theory (small angles, RFT), solved independently by Chebyshev
# collocation:  theta''' = -eta theta + r_eff eta (1 - sigma) theta',
#               theta(0) = alpha, theta'(1) = k0, theta''(1) = 0.

def cheb(n):
    """Chebyshev differentiation matrix on n+1 Gauss-Lobatto points in [-1, 1]."""
    x = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.hstack([2, np.ones(n - 1), 2]) * (-1) ** np.arange(n + 1)
    X = np.tile(x, (n + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(n + 1))
    D -= np.diag(D.sum(axis=1))
    return D, x


def linear_response(eta, r=0.5, v=0.0, k0=1.0, alpha=0.0, n=120):
    """Return sigma, theta(sigma), y(sigma)/ell of the linearised problem."""
    D, xc = cheb(n)
    sigma = (1 - xc) / 2            # sigma = 0 at xc = 1 (first node)
    D1 = -2 * D                     # d/dsigma
    D2, D3 = D1 @ D1, D1 @ D1 @ D1
    reff = r * (1 - v)
    A = D3 + eta * np.eye(n + 1) - reff * eta * np.diag(1 - sigma) @ D1
    b = np.zeros(n + 1)
    i0, i1 = 0, n                   # sigma = 0 and sigma = 1 nodes
    rows = [i0, i1, i1 - 1]         # replace three collocation rows with BCs
    A[rows[0]] = np.eye(n + 1)[i0]; b[rows[0]] = alpha
    A[rows[1]] = D1[i1];            b[rows[1]] = k0
    A[rows[2]] = D2[i1];            b[rows[2]] = 0.0
    theta = np.linalg.solve(A, b)
    # y(sigma) = int_0^sigma theta: solve D1 y = theta with y(0) = 0
    Ay = D1.copy(); by = theta.copy()
    Ay[i0] = np.eye(n + 1)[i0]; by[i0] = 0.0
    y = np.linalg.solve(Ay, by)
    order = np.argsort(sigma)
    return sigma[order], theta[order], y[order]


# --------------------------------------------------------------------------
# Probe-level metrics.

def tip_state(strip, speed, length, fluid, r=0.5, v=0.0, model="rft", guess=None,
              guess_eta=0.0):
    """Shape at extruded length `length` (m) in a stream of `speed` (m/s)."""
    k0 = strip.kappa0 * length
    if model == "rft":
        eta = strip.cauchy(speed, length, fluid) if speed > 0 else 0.0
        return solve_ramped(k0, eta, r, v, guess=guess, guess_eta=guess_eta), eta
    if model == "crossflow":
        load = crossflow_load(strip, speed, length, fluid, r, v)
        return solve_shape(k0, load, guess=guess), strip.cauchy(speed, length, fluid)
    raise ValueError(model)


def at_plane(strip, speed, plane, fluid, r=0.5, v=0.0, model="rft", guess=None,
             guess_eta=0.0, xtol=1e-9):
    """Extrude until the tip reaches x = plane (m); return dict of tip metrics.

    Quasi-static: at each extruded length the strip is in equilibrium.
    Newton iteration on ell with dx_tip/d ell ~ cos(theta_tip).
    """
    if abs(plane * strip.kappa0) >= 1:
        raise ValueError("Plane beyond the forward arc.")
    ell = abs(strip.radius) * math.asin(plane / abs(strip.radius))  # unloaded value
    shape, eta = None, None
    for _ in range(40):
        shape, eta = tip_state(strip, speed, ell, fluid, r, v, model, guess, guess_eta)
        x, y, th = shape.tip
        miss = plane - x * ell
        if abs(miss) < xtol:
            break
        guess, guess_eta = shape, eta
        ell += miss / max(math.cos(th), 0.2)
    else:
        raise RuntimeError("Plane iteration did not converge.")
    x, y, th = shape.tip
    return {"ell_m": ell, "eta": eta, "y_m": y * ell, "theta_rad": th,
            "shape": shape}


def arc_lateral(plane, kappa, yaw=0.0, offset=0.0):
    """Unloaded arc: y at the first forward crossing of x = plane (as exit_geometry.py)."""
    sin_exit = math.sin(yaw)
    sin_tip = sin_exit + kappa * plane
    if abs(sin_tip) >= 1:
        raise ValueError("Plane beyond the forward arc.")
    return offset + plane * (2 * sin_exit + kappa * plane) / (
        math.cos(yaw) + math.sqrt(1 - sin_tip**2))


def equivalent_yaw(plane, kappa, y_target):
    """Exit yaw (rad) giving y_target at x = plane for the same strip in still fluid."""
    from scipy.optimize import brentq
    f = lambda a: arc_lateral(plane, kappa, a) - y_target
    return brentq(f, -0.5, 0.5, xtol=1e-14)


def bending_angle_deg(theta_exit, theta_tip):
    """Paper's 'bending angle': 180 deg minus half the total turning."""
    return 180.0 - math.degrees(theta_tip - theta_exit) / 2


def factorial(values):
    """2x2 decomposition of Y(curvature c, guidewire g); c, g in {"25", "75"}.

    Returns total = Y(25,25) - Y(75,75) = curvature + guidewire, where each
    main effect is averaged over the other factor (Shapley split), plus the
    interaction term reported separately.
    """
    y = values
    curv = 0.5 * ((y["25", "25"] - y["75", "25"]) + (y["25", "75"] - y["75", "75"]))
    guide = 0.5 * ((y["25", "25"] - y["25", "75"]) + (y["75", "25"] - y["75", "75"]))
    inter = 0.5 * ((y["25", "25"] - y["75", "25"]) - (y["25", "75"] - y["75", "75"]))
    return {"total": y["25", "25"] - y["75", "75"], "curvature": curv,
            "guidewire": guide, "interaction": inter}
