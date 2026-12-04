"""Exit pose of a precurved strip that is pushed through a straight guide with clearance.

Planar and quasi-static. The strip has uniform natural curvature k = 1/R toward +y.
Inside the guide its centerline must satisfy |w| <= g/2, where g is the slot width
minus the strip thickness (for a ribbon in a round tube, see ribbon_clearance).
The parts outside the guide carry no load, so the bending moment is zero at both
lips. Walls are rigid and frictionless. The exit lip is at x = 0, the guide occupies
-L <= x <= 0, and +x points downstream.

Small-slope theory gives three regimes in s = L^2 / (g R):

* s <= 8, "fits": the natural arc fits in the slot. The pose is not unique; it can
  rattle inside an interval of exit angles and offsets.
* 8 < s <= 24, "three_point": both lips touch the +y wall and the middle touches
  the -y wall. alpha = L/(8R) + 3g/L.
* s > 24, "four_point": each lip touches the +y wall, the strip reaches the -y wall
  a distance a = sqrt(6 g R) inside, and lies straight along it in between.
  alpha = sqrt(1.5 g / R), independent of L and of what happens upstream.

In the last two regimes the centerline leaves the exit on the +y wall, e = +g/2.
The exit angle alpha is measured from the guide axis toward the curvature side.

exit_pose() gives the closed forms. solve_qp() minimizes the discretized bending
energy under the wall bounds and is an independent check, also with an upstream
clamp. exit_pose_nonlinear() solves the large-rotation elastica for the two contact
regimes by shooting; the lip force is normal to the strip at the lip corner.
"""

import math

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares, lsq_linear
from scipy.sparse.linalg import splu


def regime(radius, clearance, length=math.inf):
    if math.isinf(length):
        return "four_point"
    s = length**2 / (clearance * radius)
    return "fits" if s <= 8 else "three_point" if s <= 24 else "four_point"


def _arc_span(alpha, k, length):
    """Peak-to-peak height of y = alpha x + k x^2/2 over -L <= x <= 0, and its max/min."""
    xs = [0.0, -length]
    xv = -alpha / k
    if -length < xv < 0:
        xs.append(xv)
    ys = [alpha * x + 0.5 * k * x * x for x in xs]
    return max(ys) - min(ys), max(ys), min(ys)


def exit_pose(radius, clearance, length=math.inf):
    """Small-slope exit tangent alpha (rad) and exit offset e (mm, from slot center).

    For the "fits" regime alpha and e are the centered values and the dict also holds
    the attainable intervals alpha_min..alpha_max and e_min..e_max.
    """
    if radius <= 0 or clearance <= 0 or length <= 0:
        raise ValueError("Radius, clearance and guide length must be positive")
    k = 1 / radius
    name = regime(radius, clearance, length)
    if name == "four_point":
        a = math.sqrt(6 * clearance * radius)
        return dict(regime=name, alpha=k * a / 2, e=clearance / 2, inner_contact_mm=a,
                    lip_force_per_EI=k / a)
    if name == "three_point":
        force = 3 * k / length - 24 * clearance / length**3
        return dict(regime=name, alpha=k * length / 8 + 3 * clearance / length,
                    e=clearance / 2, inner_contact_mm=length / 2, lip_force_per_EI=force)
    # The natural arc fits. Exit angles are those whose arc spans at most g.
    center = k * length / 2
    def excess(a):
        return _arc_span(a, k, length)[0] - clearance
    wide = center + 2 * clearance / length + k * length
    a_max = brentq(excess, center, wide, xtol=1e-15)
    a_min = brentq(excess, 2 * center - wide, center, xtol=1e-15)
    e_lo, e_hi = math.inf, -math.inf
    for a in np.linspace(a_min, a_max, 401):
        _, top, bottom = _arc_span(a, k, length)
        # e = y(0); every point must stay within +-g/2.
        e_lo = min(e_lo, -clearance / 2 - bottom)
        e_hi = max(e_hi, clearance / 2 - top)
    # Centered placement: both lips at +sag/2 and the middle at -sag/2.
    sag = k * length**2 / 8
    return dict(regime=name, alpha=center, e=sag / 2,
                alpha_min=a_min, alpha_max=a_max, e_min=e_lo, e_max=e_hi,
                inner_contact_mm=math.nan, lip_force_per_EI=0.0)


def ribbon_clearance(inner_diameter, width, thickness):
    """Centerline travel g in a round tube, along the ribbon normal (bending direction)."""
    half = math.sqrt((inner_diameter / 2) ** 2 - (width / 2) ** 2) - thickness / 2
    if half <= 0:
        raise ValueError("The ribbon does not fit in the tube")
    return 2 * half


# ---------------------------------------------------------------- numerical checks

def _pdas(hessian, rhs, lower, upper, fixed, start, max_iter=3000):
    """Primal-dual active set for min 1/2 w'Hw - rhs'w subject to lower <= w <= upper.

    Nodes in `fixed` are held at lower (== upper). `start` must touch the bounds so
    that the first reduced system has no rigid-body null space; its multipliers are
    estimated from the gradient. Returns w and the iteration count.
    """
    hessian = sparse.csr_matrix(hessian)
    scale = float(hessian.diagonal().mean())
    w = np.clip(start, lower, upper)
    w[fixed] = lower[fixed]
    span = np.where(np.isfinite(upper - lower), upper - lower, 1.0)
    touching = (w <= lower + 1e-9 * span) | (w >= upper - 1e-9 * span)
    mult = np.where(touching, rhs - hessian @ w, 0.0)
    previous = []
    for iteration in range(1, max_iter + 1):
        at_upper = (mult + scale * (w - upper) > 0) & np.isfinite(upper) & ~fixed
        at_lower = (mult + scale * (w - lower) < 0) & np.isfinite(lower) & ~fixed
        key = (at_upper.tobytes(), at_lower.tobytes())
        if previous and key == previous[-1]:
            return w, iteration
        if key in previous:
            raise RuntimeError("Active-set iteration cycles")
        previous.append(key)
        active = at_upper | at_lower | fixed
        w = np.where(at_upper, upper, np.where(at_lower, lower, w))
        w[fixed] = lower[fixed]
        free = ~active
        if free.any():
            reduced = hessian[free][:, free].tocsc()
            w[free] = splu(reduced).solve(rhs[free] - hessian[free][:, active] @ w[active])
        mult = rhs - hessian @ w
        mult[free] = 0.0
    raise RuntimeError("Active-set iteration did not settle")


def _primal_active_set(hessian, rhs, lower, upper, fixed, start, max_iter=50000):
    """Feasible primal active-set method, one bound change per step. It cannot cycle
    in practice and is used when the faster primal-dual iteration does."""
    hessian = sparse.csr_matrix(hessian)
    w = np.clip(start, lower, upper)
    w[fixed] = lower[fixed]
    span = np.where(np.isfinite(upper - lower), upper - lower, 1.0)
    at_lo = (w <= lower + 1e-12 * span) & np.isfinite(lower) & ~fixed
    at_hi = (w >= upper - 1e-12 * span) & np.isfinite(upper) & ~fixed & ~at_lo
    mult_tol = 1e-10 * (np.abs(rhs).max() + 1e-300)
    for iteration in range(1, max_iter + 1):
        working = at_lo | at_hi | fixed
        free = ~working
        target = w.copy()
        target[at_lo] = lower[at_lo]
        target[at_hi] = upper[at_hi]
        if free.any():
            reduced = hessian[free][:, free].tocsc()
            target[free] = splu(reduced).solve(rhs[free] - hessian[free][:, working] @ target[working])
        step = target - w
        ratio = np.full(len(w), np.inf)
        up = free & (step > 0) & np.isfinite(upper)
        down = free & (step < 0) & np.isfinite(lower)
        ratio[up] = (upper[up] - w[up]) / step[up]
        ratio[down] = (lower[down] - w[down]) / step[down]
        blocking = int(np.argmin(ratio))
        if ratio[blocking] < 1:
            w = w + max(ratio[blocking], 0.0) * step
            if step[blocking] > 0:
                w[blocking] = upper[blocking]
                at_hi[blocking] = True
            else:
                w[blocking] = lower[blocking]
                at_lo[blocking] = True
            continue
        w = target
        mult = rhs - hessian @ w
        wrong = np.where(at_hi, -mult, 0.0) + np.where(at_lo, mult, 0.0)
        worst = int(np.argmax(wrong))
        if wrong[worst] <= mult_tol:
            return w, iteration
        at_hi[worst] = at_lo[worst] = False
    raise RuntimeError("Primal active-set method did not converge")


def _problem(clearance, length, curvature, step, upstream):
    start = -length - (upstream["length_mm"] if upstream else 0.0)
    n = int(round((0 - start) / step))
    x = np.linspace(start, 0.0, n + 1)
    h = x[1] - x[0]
    kappa = (np.full_like(x, float(curvature)) if np.isscalar(curvature)
             else np.asarray([curvature(v) for v in x], dtype=float))
    rows = n - 1
    idx = np.arange(rows)
    matrix = sparse.csr_matrix(
        (np.tile([1.0, -2.0, 1.0], rows), (np.repeat(idx, 3),
         np.column_stack((idx, idx + 1, idx + 2)).ravel())), shape=(rows, n + 1))
    matrix = matrix * (math.sqrt(h) / h**2)
    target = kappa[1:-1] * math.sqrt(h)
    lower = np.full(n + 1, -np.inf)
    upper = np.full(n + 1, np.inf)
    inside = x >= -length - 1e-12
    lower[inside] = -clearance / 2
    upper[inside] = clearance / 2
    fixed = np.zeros(n + 1, dtype=bool)
    if upstream:
        w0 = upstream["offset_mm"]
        w1 = w0 + math.tan(upstream["angle_rad"]) * h
        for i, value in ((0, w0), (1, w1)):
            lower[i] = upper[i] = value
            fixed[i] = True
    return x, h, kappa, matrix, target, lower, upper, inside, fixed


def solve_qp(clearance, length, curvature, step=0.01, upstream=None, method="pdas"):
    """Minimize sum h (w'' - k)^2 with |w| <= g/2 inside the guide.

    curvature is a number or a function of x. upstream, if given, is a dict with
    length_mm, offset_mm and angle_rad: a clamp at x = -L - length_mm fixes w and w'
    relative to the guide axis, and the strip between clamp and entrance is free.
    method "pdas" uses a sparse primal-dual active-set solve, warm-started from the
    same problem on a grid twice as coarse; "bvls" uses SciPy's dense bounded least
    squares (slow, for cross-checks on coarse grids). Returns x, w, the exit slope
    (dw/dx) and angle, the exit offset, and the contact mask.
    """
    x, h, kappa, matrix, target, lower, upper, inside, fixed = _problem(
        clearance, length, curvature, step, upstream)
    n = len(x) - 1
    if method == "bvls":
        lo, hi = lower.copy(), upper.copy()
        lo[fixed] -= 1e-13
        hi[fixed] += 1e-13
        result = lsq_linear(matrix.toarray(), target, bounds=(lo, hi), method="bvls",
                            tol=1e-14, max_iter=50 * (n + 1))
        w, iterations = result.x, result.nit
    else:
        if not upstream and np.isscalar(curvature) and regime(
                1 / float(curvature), clearance, length) == "fits":
            raise ValueError("The natural arc fits in the slot; the pose is not unique")
        hessian = (matrix.T @ matrix).tocsr()
        rhs = matrix.T @ target
        starts = []
        if n > 400:
            coarse = solve_qp(clearance, length, curvature, 2 * step, upstream)
            starts.append(np.interp(x, coarse["x"], coarse["w"]))
        # The natural arc, centered in the slot, also pins the rigid-body modes.
        shape = 0.5 * kappa[-1] * (x + length / 2) ** 2
        shape -= 0.5 * (shape[inside].max() + shape[inside].min())
        if upstream:
            shape[~inside] = np.interp(x[~inside], [x[0], x[inside][0]],
                                       [upstream["offset_mm"], shape[inside][0]])
        starts.append(shape)
        for guess in starts:
            try:
                w, iterations = _pdas(hessian, rhs, lower, upper, fixed, guess)
                break
            except RuntimeError:
                continue
        else:
            w, iterations = _primal_active_set(hessian, rhs, lower, upper, fixed, starts[0])
            iterations = -iterations  # negative marks the fallback solver
    # One-sided slope at the free exit, corrected for the free-end curvature.
    slope = (w[-1] - w[-2]) / h + 0.5 * h * kappa[-1]
    tol = 1e-9 + 1e-7 * clearance
    contact = inside & ((w >= clearance / 2 - tol) | (w <= -clearance / 2 + tol))
    return dict(x=x, w=w, slope=slope, alpha=math.atan(slope), e=w[-1], contact=contact,
                iterations=iterations, step=h)


def _rhs(c, theta_p, friction=0.0):
    def f(s, z):
        theta, dtheta, x, y = z
        load = math.cos(theta - theta_p) + friction * math.sin(theta_p - theta)
        return [dtheta, c * load, math.cos(theta), math.sin(theta)]
    return f


def exit_pose_nonlinear(radius, clearance, length=math.inf, friction=0.0):
    """Large-rotation elastica for the three- and four-point regimes.

    Between the last interior contact and the exit lip only the lip force acts. It is
    normal to the strip at the lip, so theta'' = (F/EI) cos(theta - theta_P). With
    Coulomb friction mu at the lip (four-point regime only) the lip force gains a
    tangential part -mu F along the strip: positive mu while the strip is pushed out,
    negative while it is pulled back; a stopped strip lies anywhere in between.
    """
    k = 1 / radius
    name = regime(radius, clearance, length)
    if name == "fits":
        raise ValueError("No unique pose when the natural arc fits in the slot")
    if friction and name != "four_point":
        raise ValueError("Lip friction is implemented for the four-point regime only")
    linear = exit_pose(radius, clearance, length)
    opts = dict(rtol=1e-12, atol=1e-14)
    if name == "four_point":
        # Start at the tangent point on the -y wall: theta = theta' = 0. The lip is
        # where the moment vanishes, theta' = k. There, y must equal g.
        def end_state(c, theta_p):
            stop = lambda s, z: z[1] - k
            stop.terminal, stop.direction = True, 1
            sol = solve_ivp(_rhs(c, theta_p, friction), (0, 50 * radius), [0, 0, 0, 0],
                            events=stop, **opts)
            if not sol.t_events[0].size:
                raise RuntimeError("Lip not reached")
            return sol.y_events[0][0]

        def gap(c, theta_p):
            try:
                return end_state(c, theta_p)[3] - clearance
            except RuntimeError:
                # A force too small to restore the lip curvature before the strip
                # curls back: the lip would lie far beyond the wall.
                return 1e3 * clearance

        c0 = linear["lip_force_per_EI"]
        theta_p = linear["alpha"]
        for _ in range(60):
            c = brentq(lambda c: gap(c, theta_p), 0.05 * c0, 20 * c0, xtol=1e-16, rtol=1e-14)
            new = end_state(c, theta_p)[0]
            if abs(new - theta_p) < 1e-14:
                break
            theta_p = new
        state = end_state(c, theta_p)
        return dict(regime=name, alpha=state[0], e=clearance / 2, inner_contact_mm=state[2],
                    lip_force_per_EI=c)

    # Three-point: by symmetry theta = 0 at the middle contact (x = -L/2). The lip is
    # at x = 0 where theta' = k and y - y_mid = g.
    half = length / 2

    def residual(p):
        m0, c, theta_p = p
        stop = lambda s, z: z[2] - half
        stop.terminal, stop.direction = True, 1
        sol = solve_ivp(_rhs(c, theta_p), (0, 3 * half), [0, m0, 0, 0], events=stop, **opts)
        theta, dtheta, _, y = sol.y_events[0][0]
        return [dtheta - k, (y - clearance) / clearance, theta - theta_p]

    c0 = linear["lip_force_per_EI"]
    guess = [k - c0 * half, c0, linear["alpha"]]
    fit = least_squares(residual, guess, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    m0, c, theta_p = fit.x
    return dict(regime=name, alpha=theta_p, e=clearance / 2, inner_contact_mm=half,
                lip_force_per_EI=c, residual=float(np.max(np.abs(fit.fun))))
