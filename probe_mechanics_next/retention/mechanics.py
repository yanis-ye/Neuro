"""Plan C. Nonlinear, overdamped, inextensible planar rod in L, B0 and drag units."""
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import solve
from scipy.optimize import brentq, minimize_scalar

from section import AREA, DRY, EPS, F0, FIELD, L, WET, state

Y, FEED, Q = .2, .30, .15
UM, UN = 1e6*L, 1e6*F0
CYCLES = 3


@dataclass(frozen=True)
class Config:
    group: str
    off_age: float
    k: float
    t50: float = 1.
    cap_mT: float = 1.6
    preload: float = .002
    eps: float = EPS
    wet: float = WET
    dry: float = DRY
    n: int = 32
    rtol: float = 2.e-7
    resolution: int = 40

    @property
    def material(self):
        return self.eps, self.wet, self.dry


def baseline(free, target, compliance, k):
    f = max(0., free-target)/(compliance+1/k)
    return f, free-compliance*f


def feasible(delta, amplitude, budget, compliance, k):
    return amplitude < delta <= budget*(compliance+1/k)-amplitude


def force(overlap, k, unilateral):
    return k*(max(0., overlap) if unilateral else overlap)


@lru_cache(maxsize=32)
def _spline(group, material):
    ages = np.geomspace(.01, 100., 2049)
    return CubicSpline(ages, np.array(state(group, ages, *material)).T)


def history(cfg, start=None):
    """Local time starts at 'start' in t50 units. Never reset hydration on release."""
    age = cfg.off_age if start is None else start
    if cfg.group in ("straight", "fixed") or age >= 100:
        pair = state(cfg.group, age, *cfg.material)
        return lambda t: pair
    curve = _spline(cfg.group, cfg.material)

    def evaluate(t):
        a = age+t/cfg.t50
        return curve(min(a, 100.)) if a >= .01 else state(cfg.group, a, *cfg.material)
    return evaluate


class Rod:
    def __init__(self, n):
        self.h = h = 1/n
        s = (np.arange(n)+.5)*h
        self.d = np.full(n, h)
        self.d[0] /= 2
        w = 1/self.d
        self.K = np.diag(w+np.r_[w[1:], 0])-np.diag(w[1:], 1)-np.diag(w[1:], -1)
        self.W = h*h*(1-np.maximum.outer(s, s))-np.eye(n)*h**3/6
        self.lever = 1-s

    def residual(self, theta, b, c, k, target, q, m, unilateral):
        h = self.h
        sn, cs = np.sin(theta), np.cos(theta)
        overlap = h*sn.sum()-target
        f = m+self.lever*q-force(overlap, k, unilateral)
        g = b*(self.K@theta)-h*cs*f
        # For a uniform natural curvature the linear energy term is -bc theta_last.
        g[-1] -= b*c
        return g, f, sn, cs, (k if overlap > 0 or not unilateral else 0.)

    def hessian(self, b, f, sn, cs, kt):
        return b*self.K + np.diag(self.h*sn*f) + kt*self.h**2*np.outer(cs, cs)

    def rhs(self, theta, b, c, k, target, q, m, unilateral, jac=False):
        g, f, sn, cs, kt = self.residual(theta, b, c, k, target, q, m, unilateral)
        delta = np.subtract.outer(theta, theta)
        D = self.W*np.cos(delta)
        vel = solve(D, -g, assume_a="pos", check_finite=False)
        if not jac:
            return vel
        S = self.W*np.sin(delta)
        dD_vel = S*vel[None, :] - np.diag(S@vel)
        H = self.hessian(b, f, sn, cs, kt)
        return solve(D, -H-dD_vel, assume_a="pos", check_finite=False)

    def integrate(self, initial, prop, duration, k, amplitude=0., omega=0.,
                  load=0., m=0., unilateral=True, rtol=2e-7, resolution=40):
        def terms(t, z, jac=False):
            wave = math.sin(omega*t)
            b, c = prop(t)
            return self.rhs(z, b, c, k, Y+amplitude*wave, load*wave, m, unilateral, jac)
        sol = solve_ivp(terms, (0., duration), initial, method="BDF",
                        jac=lambda t, z: terms(t, z, True), dense_output=True,
                        max_step=2*math.pi/(resolution*omega) if omega else np.inf,
                        rtol=rtol, atol=rtol*.01)
        if not sol.success or not np.isfinite(sol.y).all():
            raise ArithmeticError(sol.message)
        return sol


def static(n, b, c, target, k):
    """Equilibrium on the locally stable branch reached from the natural arc."""
    rod = Rod(n)
    th = c*np.cumsum(rod.d)
    for _ in range(25):
        grad, *parts = rod.residual(th, b, c, k, target, 0., 0., True)
        H = rod.hessian(b, *parts)
        np.linalg.cholesky(H)
        if max(abs(grad)) < 1e-12:
            return th
        step = np.linalg.solve(H, grad)
        # If the natural arc penetrates, the unloaded branch cannot be a
        # solution. Backtrack instead of toggling the active set.
        while np.sin(th-step).mean() < target:
            step *= .5
            if max(abs(step)) < 1e-15:
                raise ArithmeticError("static trial step underflow")
        th -= step
    raise ArithmeticError("static Newton iteration failed")


def alignment(cfg):
    """Shoot for common loaded tip height at switch-off, using one bounded DC field."""
    import guide
    start = FEED/cfg.t50
    duration = cfg.off_age*cfg.t50-FEED
    row = dict(status="before_open", field_mT=None, error_um=None, x_off_um=None,
               contact_tau=None, approach_peak_uN=None)
    if duration <= 0:
        return row, None
    rod = Rod(cfg.n)
    init = guide.angles(cfg.group, start, cfg.n, *cfg.material)
    prop = history(cfg, start)
    target = Y+cfg.preload
    cache = {}

    def miss(field):
        if field not in cache:
            cache[field] = rod.integrate(init, prop, duration, cfg.k,
                                         m=field*.001*AREA/FIELD, rtol=cfg.rtol)
        return np.sin(cache[field].y[:, -1]).mean()-target
    cap = cfg.cap_mT
    bound = cap if miss(0.) < 0 else -cap
    ok = miss(0.)*miss(bound) <= 0.
    command = brentq(miss, min(0., bound), max(0., bound), xtol=2e-10) if ok else bound
    error = miss(command)
    sol = cache[command]
    th = sol.y[:, -1]
    obs = measure(sol, 0., duration, cfg.k, True, 0., 0.)
    touch = obs["return_tau"] if np.sin(init).mean() < Y else 0.
    if ok and cfg.preload == 0 and touch is None:
        # A matched zero-load endpoint may be a rounding error below the plane.
        touch = duration
    row.update(status="matched" if ok else "unreached", field_mT=command, error_um=error*UM,
               x_off_um=UM*np.cos(th).mean(), contact_tau=None if touch is None else FEED+touch,
               approach_peak_uN=obs["peak_uN"])
    if ok and abs(error)*UM > .001:
        raise ArithmeticError(f"unmatched arrival {row}")
    return row, th if ok else None


def measure(sol, left, right, k, unilateral, amplitude, omega):
    """Interpolate threshold crossings and local extrema, including stiff early transients."""
    def value(t):
        return np.sin(sol.sol(t)).mean(axis=0)-Y-amplitude*np.sin(omega*t)
    times = np.union1d(sol.t[(sol.t > left) & (sol.t < right)], np.linspace(left, right, 161))
    z = value(times)
    # Refine extrema before searching signs to catch grazing contact.
    extra = []
    for sign in (-1, 1):
        a = z*sign
        for i in np.flatnonzero((a[1:-1] < a[:-2]) & (a[1:-1] <= a[2:]))+1:
            opt = minimize_scalar(lambda t: sign*value(t), bounds=(times[i-1], times[i+1]),
                                  method="bounded", options={"xatol": 1e-12})
            extra.append(opt.x)
    if extra:
        times = np.union1d(times, extra)
        z = value(times)
    below = z < 0
    idx = np.flatnonzero(below[1:] != below[:-1])
    roots = [brentq(value, times[i], times[i+1], xtol=1.e-13) for i in idx]
    intervals = np.diff([left, *roots, right])
    fraction = intervals[0 if below[0] else 1::2].sum()/(right-left)
    loss = left if below[0] else (roots[0] if roots else None)
    contact = next((t for t, i in zip(roots, idx) if below[i]), None)
    return dict(detached=fraction if unilateral else None,
                tensile=None if unilateral else fraction,
                peak_uN=k*UN*max(0., z.max()),
                min_uN=k*UN*max(0., z.min()) if unilateral else None,
                pull_uN=None if unilateral else k*UN*max(0., -z.min()),
                gap_um=UM*max(0., -z.min()) if unilateral else None,
                loss_tau=loss if unilateral else None, return_tau=contact if unilateral else None)


def follow(cfg, initial, amplitude, omega, unilateral=True, trace=False):
    """Three target periods then three transverse-load periods, without resetting the rod."""
    period = 2*np.pi/omega
    duration = CYCLES*period
    cycles, samples = [], []
    for stage, offset, amp, q in (("motion", 0., amplitude, 0.), ("load", duration, 0., Q)):
        sol = Rod(cfg.n).integrate(initial, history(cfg, cfg.off_age+offset/cfg.t50),
                                   duration, cfg.k, amp, omega, q, unilateral=unilateral,
                                   rtol=cfg.rtol, resolution=cfg.resolution)
        for j in range(CYCLES):
            data = measure(sol, period*j, period*(j+1), cfg.k, unilateral, amp, omega)
            for key in ("loss_tau", "return_tau"):
                if data[key] is not None:
                    data[key] += offset
            cycles.append(dict(stage=stage, cycle=j+1, **data))
        if trace:
            times = np.linspace(0., duration, 120*CYCLES+1)
            tips = np.sin(sol.sol(times)).mean(axis=0)
            for t, y in zip(times, tips):
                target = Y+amp*np.sin(omega*t)
                samples.append(dict(stage=stage, tau=t+offset, y_um=UM*y, target_um=UM*target,
                                    q=q*np.sin(omega*t), force_uN=UN*force(y-target, cfg.k, unilateral)))
        initial = sol.y[:, -1]
    return cycles, samples
