"""Closed-form pieces of the branch-selection model.

* carina_clearance: lateral position of the unloaded arc at the carina station
  relative to the carina apex. Without friction its sign decides the branch.
* boundary_offset: the exit offset at which that clearance is zero.
* three_point_exit_angle, catheter_state: exit tilt and offset of a precurved
  rod leaving a straight round lumen (three-point contact, small slopes). This
  is the long-guide ("four_point") limit of ../theory/guide_exit.py.
* ribbon_clearance, loose_offset: how far the flat guide wire can move off the
  lumen axis, along its bending direction, in the PE-8 catheter.
* catheter_boundary_roll: the roll at which such an exit aims at the apex.
* first_contact: where and how steeply the unloaded arc first meets a wall.

Units: micrometres and radians, unless a name ends in _deg.
"""

import math

import numpy as np
from scipy.optimize import brentq

from y_channel import YChannel

LUMEN_UM = 200.0                          # PE-8 inner diameter (supplement p. 2)
GUIDE_THICKNESS_UM = 10.0                 # SU-8 guide wire, both designs (supplement p. 2)
GUIDE_WIDTH_UM = {"T": 25.0, "M": 75.0}   # guide-wire width (supplement pp. 6-7)


def lateral_at(d, kappa, alpha, e):
    """y of the arc at axial distance d from the exit (first forward crossing)."""
    d, kappa, alpha, e = np.broadcast_arrays(*(np.asarray(v, dtype=float)
                                               for v in (d, kappa, alpha, e)))
    s_tip = np.sin(alpha) + kappa * d
    root = np.sqrt(np.clip(1.0 - s_tip**2, 0.0, None))
    y = e + d * (2 * np.sin(alpha) + kappa * d) / (np.cos(alpha) + root)
    return np.where(np.abs(s_tip) < 1.0, y, np.nan)


def carina_clearance(channel: YChannel, e, alpha, kappa):
    """Signed gap (um) between the unloaded arc and the carina apex at x = x_C.

    Positive: the arc passes on the MCA side of the apex.
    """
    c = channel.carina
    return lateral_at(c[0] - channel.x_exit, kappa, alpha, e) - c[1]


def boundary_offset(setback, kappa, alpha, lo=-400.0, hi=400.0):
    """Exit offset e (um) that aims the unloaded arc exactly at the carina apex."""
    g = YChannel(setback=setback)

    def f(e):
        return float(carina_clearance(g, e, alpha, kappa))
    return brentq(f, lo, hi, xtol=1e-9) if f(lo) * f(hi) < 0 else math.nan


def three_point_exit_angle(gap, kappa0):
    """Exit tilt of a rod with natural curvature kappa0 in a long straight
    channel of centreline clearance `gap` (wall-to-wall travel of the centreline).

    Linear theory: the rod lies straight on the far wall upstream, touches it
    at x = -l, and leaves over the near lip at x = 0 with zero moment there.
    Curvature rises linearly from 0 to kappa0 over l = sqrt(6 gap / kappa0), so
    the exit slope is kappa0 l / 2 = sqrt(1.5 gap kappa0). This needs a rod
    longer than 2 l inside the lumen (6.3 mm for T, 8.7 mm for M in PE-8) and
    equals alpha of exit_pose() in ../theory/guide_exit.py for a long guide.
    """
    return np.sqrt(1.5 * gap * np.abs(kappa0)) * np.sign(kappa0)


def ribbon_clearance(inner_diameter, width, thickness):
    """Wall-to-wall travel of a flat ribbon's centreline in a round tube, along
    the ribbon normal (its bending direction). As in ../theory/guide_exit.py."""
    half = math.sqrt((inner_diameter / 2) ** 2 - (width / 2) ** 2) - thickness / 2
    if half <= 0:
        raise ValueError("the ribbon does not fit in the tube")
    return 2 * half


def loose_offset(design):
    """Off-axis travel rho (um) of the guide wire lying on the PE-8 lumen wall.

    Half the ribbon clearance: 94.2 um for T (25 um wide), 87.7 um for M (75 um).
    """
    return 0.5 * ribbon_clearance(LUMEN_UM, GUIDE_WIDTH_UM[design], GUIDE_THICKNESS_UM)


def catheter_state(kappa0, roll_deg, rho):
    """(e, alpha) in the channel plane of a rod leaving a round lumen.

    rho: off-axis travel of the rod centreline (loose_offset(design) when the
    guide wire lies on the lumen wall, 0 when the bundle fills the lumen).
    Roll 0 puts the precurvature toward the MCA side, 180 toward the ACA side;
    e, alpha and the in-plane curvature kappa0*cos(roll) all scale with cos(roll).
    """
    c = math.cos(math.radians(roll_deg))
    return rho * c, float(three_point_exit_angle(2 * rho, kappa0)) * c


def catheter_boundary_roll(setback, kappa0, rho):
    """Roll (deg, 0-180) at which the catheter exit aims the arc at the apex.

    Rolls below it reach the MCA. nan if no roll reaches the MCA.
    """
    g = YChannel(setback=setback)

    def f(phi):
        e, a = catheter_state(kappa0, phi, rho)
        return float(carina_clearance(g, e, a, kappa0 * math.cos(math.radians(phi))))
    return brentq(f, 0.0, 180.0, xtol=1e-9) if f(0.0) > 0 else math.nan


def first_contact(channel: YChannel, e, alpha, kappa, envelope=5.0, s_max=None,
                  step=2.0, chunk=400):
    """Vectorised march along unloaded arcs to the first wall contact.

    Returns dict of arrays: s (arc length), x, y, theta (tip heading), normal
    (unit inward wall normal at the contact), incidence (angle between heading
    and the reversed normal, 0 = head-on), slide (+1 if the tangential part of
    the heading points away from the carina, i.e. forward along that wall),
    feature (index of the nearest boundary edge).
    """
    import dataclasses
    g = channel
    if g.catheter_lumen:
        g = dataclasses.replace(channel, catheter_lumen=False)
    e, alpha, kappa = np.broadcast_arrays(*(np.asarray(v, dtype=float).ravel()
                                            for v in (e, alpha, kappa)))
    n = e.size
    if s_max is None:
        s_max = g.carina_distance() + 1500.0
    s_grid = np.arange(step, s_max + step, step)
    out = {k: np.full(n, np.nan) for k in ("s", "x", "y", "theta", "nx", "ny", "incidence")}
    out["feature"] = np.full(n, -1)
    a_edges, b_edges = g.edges
    for lo in range(0, n, chunk):
        sl = slice(lo, min(lo + chunk, n))
        k, al, ee = kappa[sl, None], alpha[sl, None], e[sl, None]
        s = s_grid[None, :]
        mid = al + 0.5 * k * s
        two = np.where(np.abs(k) > 1e-14, 2 * np.sin(0.5 * k * s) / np.where(k == 0, 1, k), s)
        pts = np.stack([g.x_exit + two * np.cos(mid), ee + two * np.sin(mid)], -1)
        sd = g.signed_distance(pts)
        hit = sd <= envelope
        any_hit = hit.any(1)
        first = np.argmax(hit, 1)
        # Bisection between the last free sample and the first contact sample.
        s_hi = s_grid[first]
        s_lo = np.where(first > 0, s_grid[np.maximum(first - 1, 0)], 0.0)
        kk, aa, e0 = kappa[sl], alpha[sl], e[sl]
        for _ in range(40):
            sm = 0.5 * (s_lo + s_hi)
            p = np.stack([free_arc_scalar(sm, g.x_exit, e0, aa, kk)], 0)[0]
            inside = g.signed_distance(p) > envelope
            s_lo = np.where(inside, sm, s_lo)
            s_hi = np.where(inside, s_hi, sm)
        p = free_arc_scalar(s_hi, g.x_exit, e0, aa, kk)
        _, grad = g.signed_distance(p, return_gradient=True)
        th = aa + kk * s_hi
        t = np.stack([np.cos(th), np.sin(th)], -1)
        cosang = np.clip(-np.einsum("ij,ij->i", t, grad), -1, 1)
        idx = np.arange(sl.start, sl.stop)[any_hit]
        out["s"][idx] = s_hi[any_hit]
        out["x"][idx], out["y"][idx] = p[any_hit, 0], p[any_hit, 1]
        out["theta"][idx] = th[any_hit]
        out["nx"][idx], out["ny"][idx] = grad[any_hit, 0], grad[any_hit, 1]
        out["incidence"][idx] = np.arccos(cosang[any_hit])
        rel = p[:, None, :] - a_edges
        d = b_edges - a_edges
        tt = np.clip(np.einsum("imk,mk->im", rel, d) / np.einsum("mk,mk->m", d, d), 0, 1)
        q = a_edges + tt[..., None] * d
        dist2 = np.einsum("imk,imk->im", p[:, None, :] - q, p[:, None, :] - q)
        out["feature"][idx] = np.argmin(dist2, 1)[any_hit]
    return out


def free_arc_scalar(s, x0, y0, alpha, kappa):
    """free_arc for arrays of (s, y0, alpha, kappa) of equal shape."""
    s, y0, alpha, kappa = np.broadcast_arrays(s, y0, alpha, kappa)
    mid = alpha + 0.5 * kappa * s
    safe = np.where(np.abs(kappa) > 1e-14, kappa, 1.0)
    two = np.where(np.abs(kappa) > 1e-14, 2 * np.sin(0.5 * kappa * s) / safe, s)
    return np.stack([x0 + two * np.cos(mid), y0 + two * np.sin(mid)], -1)
