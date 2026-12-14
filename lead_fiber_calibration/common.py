"""Nominal case of Research Plan B and helpers shared by the analysis scripts.

The fiber modulus (100 kPa) and the lead offset (0.35 mm) are not stated in the
plan. They are the values for which the 3D rod model here reproduces all four
numbers of the plan's 96-segment model (see check_theory.py); please confirm.
"""
import json
import os
import numpy as np
from scipy.optimize import brentq
from rod import rod3d, stiffness3d, section

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')
os.makedirs(RESULTS, exist_ok=True)

LMM = 6.5             # free length, mm
LUM = LMM * 1000.0    # free length, um
TARGET = np.array([0.2, 0.0])   # 1.3 mm lateral, in units of L, along +x
EF_NOM = 100.0        # fiber modulus, kPa (inferred)
EL_NOM = 746.3        # lead modulus, kPa (plan)
A_LEAD = 0.05         # lead radius, mm (d = 100 um)
RE_NOM = 0.35         # lead offset from fiber axis, mm (inferred)
PSI_NOM = np.deg2rad(45.0)  # lead azimuth relative to the target direction
T_PLAN = {('K0', 0.0): 101.67, ('K2', 0.0): 1.53, ('K0', -0.4): 150.96, ('K2', -0.4): 205.47}


def layout(name, Ef=EF_NOM, El=EL_NOM, r=RE_NOM, psi=PSI_NOM, a=A_LEAD):
    """Section of a lead layout; b is normalized by the nominal B0 = EF_NOM*If."""
    if name == 'bare':
        leads = []
    elif name == 'central':
        leads = [dict(a=a, E=El, r=0.0, psi=0.0)]
    elif name == 'eccentric':
        leads = [dict(a=a, E=El, r=r, psi=psi)]
    elif name == 'double':  # equal total area, diametrically opposite
        a2 = a / np.sqrt(2)
        leads = [dict(a=a2, E=El, r=r, psi=psi), dict(a=a2, E=El, r=r, psi=psi + np.pi)]
    else:
        raise ValueError(name)
    sec = section(Ef, leads)
    sec['b'] = sec['b'] * Ef / EF_NOM
    sec['name'] = name
    return sec


def respond(cmd_xy, b2, amag, T, P=None, length=1.0, markers=(), Ctip=None):
    """Tip response of fibers to field commands (batched).

    cmd_xy : (n,2) command, written as the couple a full-area bare fiber would feel
    b2     : (n,2,2) or (2,2) stiffness; amag : (n,) or scalar magnetic area fraction
    T      : (n,) or scalar axial dead load; P : (n,2) lateral dead tip force
    """
    cmd_xy = np.atleast_2d(np.asarray(cmd_xy, float))
    n = cmd_xy.shape[0]
    amag = np.broadcast_to(np.asarray(amag, float), (n,))
    T = np.broadcast_to(np.asarray(T, float), (n,))
    beta = np.c_[amag[:, None] * cmd_xy, np.zeros(n)]
    Pxy = np.zeros((n, 2)) if P is None else np.broadcast_to(np.asarray(P, float), (n, 2))
    F = np.c_[Pxy, T]
    K = stiffness3d(np.broadcast_to(np.asarray(b2, float), (n, 2, 2)))
    return rod3d(beta, F, K, length=length, markers=markers, Ctip=Ctip)


def lateral_error_um(out):
    return np.linalg.norm(out['tip'][:, :2] - TARGET, axis=1) * LUM


_MB = {}


def m_bare():
    """Field (as couple coefficient) that bends the bare fiber 1.3 mm at T = 0."""
    if 'm' not in _MB:
        f = lambda m: respond([[m, 0]], np.eye(2), 1.0, 0.0)['tip'][0, 0] - TARGET[0]
        _MB['m'] = brentq(f, 0.4, 0.9, xtol=1e-14)
    return _MB['m']


def commands_model(sec):
    """K0 bare, K1 magnetic-area, K2 section-matrix commands (T = 0 assumed)."""
    bb = np.array([m_bare(), 0.0])
    return {'K0': bb, 'K1': bb / sec['amag'], 'K2': (sec['b'] @ bb) / sec['amag']}


def dump(name, obj):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))
    with open(os.path.join(RESULTS, name), 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=conv)
