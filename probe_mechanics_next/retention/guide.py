"""Quasistatic feeding between three ideal transverse supports."""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from section import DRY, EPS, F0, GROUPS, L, WET, state

FEED = .4  # center support moves 0.4 L along the material coordinate


@lru_cache(None)
def _gauss(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (x+1)/2, w/2


def _solve(b, c, span, clearance, order):
    """Return center load and engaged arclength in rod units."""
    a = span/2
    b, c = np.broadcast_arrays(b, c)
    q = c*a
    if not (a > 0 and clearance >= 0 and np.all((b > 0) & (q >= 0) & (q < .7))):
        raise ValueError("Require a positive span and rigidity, nonnegative gap and 0 <= c*a < .7.")
    t, w = _gauss(order)
    v = t*(1-t/2)
    active = q/(1+np.sqrt(1-q*q)) > clearance/a
    # p = N*a²/(2*b). A nonzero pressure enforces the center-to-end rise.
    p = np.where(active, np.maximum(1.5*q - 3*clearance/a, 0), 0.)
    for _ in range(10):
        u = q[..., None]*t - p[..., None]*v
        sec = 1/np.sqrt(1-u*u)
        err = np.where(active, (u*sec) @ w - clearance/a, 0.)
        if np.max(np.abs(err)) < 1e-14:
            break
        p = p + err / ((v*sec**3) @ w)
    else:
        raise ArithmeticError("Guide contact residual")
    arc = span * (sec @ w)
    if np.any(arc+FEED > 1+1e-13):
        raise ValueError("Insufficient length for the full stroke.")
    return 2*b*p/a**2, arc


def reaction(b, c, span=.5, clearance=0., order=16):
    """Largest single support load (central, in B0/L²)."""
    return _solve(b, c, span, clearance, order)[0]


def angles(group, age, n, eps=EPS, wet=WET, dry=DRY, span=.5, clearance=0.):
    """Cell midpoint angles after rigid rotation to a horizontal base at opening."""
    b, c = state(group, age, eps, wet, dry)
    force, arc = _solve(b, c, span, clearance, 16)
    s = (np.arange(n)+.5)/n
    if force == 0:
        return c*s
    # At the end of the stroke the distal overhang is longer by FEED.
    center = (1-FEED)/2
    def ode(r, z):
        return np.cos(z[1]), c-force/(2*b)*(span/2-z[0])
    sol = solve_ivp(ode, (0, arc/2), (0., 0.), method="DOP853",
                    rtol=1e-11, atol=1e-13, dense_output=True)
    if not sol.success or abs(sol.y[0, -1]-span/2) > 1e-10:
        raise ArithmeticError("Guide arclength residual")
    r = np.r_[-center, s-center]
    theta = np.sign(r)*(sol.sol(np.minimum(abs(r), arc/2))[1]
                        + c*np.maximum(abs(r)-arc/2, 0.))
    return theta[1:]-theta[0]


def peak(group, feed_age=.30, eps=EPS, wet=WET, dry=DRY, span=.5, clearance=0.):
    """Maximum over the wet feed interval, age in t50 units."""
    if not 0 <= feed_age < np.inf:
        raise ValueError("Invalid wet feed interval.")
    def load(age):
        return reaction(*state(group, age, eps, wet, dry), span, clearance)
    ages = feed_age*np.linspace(0, 1, 129)**2
    loads = load(ages)
    i = int(np.argmax(loads))
    age = ages[i]
    if 0 < i < len(ages)-1:
        result = minimize_scalar(lambda t: -load(t), bounds=(ages[i-1], ages[i+1]),
                                 method="bounded", options={"xatol": 1e-10})
        if result.success and -result.fun > loads[i]:
            age = result.x
    b, c = state(group, age, eps, wet, dry)
    force, arc = _solve(b, c, span, clearance, 16)
    scale = F0*1e6
    small = max(0., 6*b*c/span - 48*b*clearance/span**3)
    return dict(guide_uN=force*scale, peak_age=age, each_end_uN=force*scale/2,
                linear_uN=small*scale, engaged_arc_L=arc,
                quadrature_delta_uN=abs(force-reaction(b, c, span, clearance, 32))*scale)


def main():
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    with (out / "guide.csv").open("w", newline="", encoding="utf-8") as file:
        writer = None
        for group in GROUPS:
            for span in (.35, .50, .58):
                for gap in (0., 25., 75., 125.):
                    for age in (.15, .30, .60):
                        row = dict(group=group, feed_age=age, span_L=span, clearance_um=gap,
                                   **peak(group, age, span=span, clearance=gap*1e-6/L))
                        if writer is None:
                            writer = csv.DictWriter(file, fieldnames=row, lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)


if __name__ == "__main__":
    main()
