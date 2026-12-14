"""Coated circular rod. Age is time since first wetting divided by slab t50."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

sys.path.append(str(Path(__file__).resolve().parents[2]))
from swelling_shape import model as slab

L, R, E, M = 6.5e-3, .5e-3, 100e3, 120e3
B0 = E * np.pi * R**4 / 4
F0, K0 = B0 / L**2, B0 / L**3
FIELD = F0 / (np.pi * R**2 * M)
CORE, LEAD, CONTRAST = .8, .1, 7.463
AREA = CORE**2 - LEAD**2
EPS, WET, DRY = .11, .70, 1.20
GROUPS = ("straight", "fixed", "symmetric", "bilayer")
T50 = brentq(lambda u: slab.uptake(u) - .5, 0., 1.)

# x goes from the core interface (0) to the bath (1). Extend the slab's
# zeroth and first moments with the x^2 moment needed for annular bending.
_WEIGHTS = np.column_stack((slab._WEIGHTS, slab._MOMENT_WEIGHTS,
                            slab._WEIGHTS * (1 - 2 / slab._MODES)))
_FULL = np.array([1., .5, 1/3])


def _time(age):
    a = np.asarray(age, dtype=float)
    if np.any(~(a >= 0)):
        raise ValueError("Age must be nonnegative.")
    return T50 * a


def uptake(age):
    """Slab mean fraction, used for the common effective coating modulus."""
    return slab.uptake(_time(age))


def _moments(u):
    values = _FULL - np.exp(-u[..., None] * slab._MODES) @ _WEIGHTS
    # Use half-space erfc integrals at short times, including t=0 exactly.
    if np.any(u < .005):
        t = np.minimum(u, .005)
        m0 = 2 * np.sqrt(t / np.pi)
        early = np.stack((m0, m0 - t, m0 - 2*t + 4/3*t*m0), axis=-1)
        values = np.where((u < .005)[..., None], early, values)
    return np.moveaxis(values, -1, 0)


def _coating(u, wet, dry):
    if not (0 < wet < np.inf and 0 < dry < np.inf):
        raise ValueError("Coating moduli must be finite and positive.")
    m0, m1, m2 = _moments(u)
    h = 1 - CORE
    area = h * (CORE*m0 + h*m1)
    moment = h * (CORE**2*m0 + 2*CORE*h*m1 + h**2*m2)
    return dry + (wet - dry)*m0, area, moment


def state(group, age, eps=EPS, wet=WET, dry=DRY):
    """Return (B/B0, kappa0*L) at scalar or array age. Positive bends toward +y."""
    if group not in GROUPS:
        raise ValueError(f"Unknown group {group!r}")
    u = _time(age)
    if group in ("straight", "fixed"):
        u = np.full_like(u, np.inf)
    eta, _, moment = _coating(u, wet, dry)
    # E is identical on both halves, so the modulus-weighted axis is centered.
    b = CORE**4 + (CONTRAST - 1)*LEAD**4 + (1 - CORE**4)*eta
    strain = eps if group in ("fixed", "bilayer") else 0.
    c = 8/np.pi * (L/R) * eta * strain * moment / b
    return b, c


def axial_strain(age, eps=EPS, wet=WET, dry=DRY):
    """Free mean extension of the bilayer, omitted by the inextensible rod."""
    eta, area, _ = _coating(_time(age), wet, dry)
    stiffness = CORE**2 + (CONTRAST - 1)*LEAD**2 + (1 - CORE**2)*eta
    return eta * eps * area / stiffness
