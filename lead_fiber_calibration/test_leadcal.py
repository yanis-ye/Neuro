"""Checks for the Plan B models. Run: python test_leadcal.py  (or pytest)."""
import numpy as np
from rod import G, H, K0, Y, THETA, V_BUCKLE, planar, rod3d, stiffness3d, section, principal
from common import layout, respond, commands_model, lateral_error_um, T_PLAN


def test_closed_forms_match_bvp():
    for v in (0.4, 0.0, -0.4, -2.0):
        b, m = 1.1, 1e-5
        s = planar(m, b=b, T=v * b, n=401, tol=1e-11)
        assert abs(s['y'][-1] / (m / b * G(v)[0]) - 1) < 1e-6
        assert abs(s['theta'][-1] / (m / b * H(v)[0]) - 1) < 1e-6
        assert abs(s['kappa'][0] / (m / b * K0(v)[0]) - 1) < 1e-6
        sm = np.array([0.25, 0.5, 0.75])
        assert np.allclose(np.interp(sm, s['s'], s['y']), m / b * Y(sm, v), rtol=1e-5)


def test_zero_load_limits_and_series_switch():
    for v in (1e-5, -1e-5, 2e-4, -2e-4):
        assert abs(3 * G(v)[0] - 1) < 1e-4 and abs(2 * H(v)[0] - 1) < 1e-4
    for f in (G, H, K0):
        assert abs(f(1.0001e-4)[0] - f(0.9999e-4)[0]) < 1e-8
        assert abs(f(-1.0001e-4)[0] - f(-0.9999e-4)[0]) < 1e-8
    s = np.linspace(0, 1, 11)
    for f in (Y, THETA):
        assert np.allclose(f(s, 1.0001e-4), f(s, 0.9999e-4), atol=1e-8)


def test_buckling_limit():
    assert abs(V_BUCKLE + np.pi**2 / 4) < 1e-15
    assert G(-2.46)[0] > 50 * G(0.0)[0]


def test_shooter_matches_planar_bvp():
    K = stiffness3d(np.eye(2) * 1.08)
    for T in (0.4, 0.0, -0.4):
        p = planar(0.65, b=1.08, T=T, n=401, tol=1e-11)
        o = rod3d(np.array([[0.65, 0, 0]]), np.array([[0, 0, T]]), K, markers=(0.5,))
        assert abs(o['tip'][0, 0] - p['y'][-1]) < 1e-8
        assert abs(o['tip'][0, 2] - p['x'][-1]) < 1e-8
        assert abs(o['tip'][0, 1]) < 1e-14


def test_linear_compliance_is_inverse_second_moment():
    b2 = np.array([[1.10, 0.04], [0.04, 1.02]])
    beta = np.array([[1e-4, 3e-5, 0]])
    o = rod3d(beta, [[0, 0, 0]], stiffness3d(b2))
    assert np.allclose(o['tip'][0, :2], np.linalg.solve(b2, beta[0, :2]) / 3, rtol=1e-3)


def test_mirror_symmetry():
    sec = layout('eccentric')
    o = respond(np.array([[0.6, 0.1], [-0.6, -0.1]]), sec['b'], sec['amag'], -0.3)
    assert np.allclose(o['tip'][0, :2], -o['tip'][1, :2], atol=1e-12)


def test_section_against_quadrature():
    # composite section by brute-force quadrature on a fine grid
    Ef, El, a, r, psi = 100.0, 746.3, 0.05, 0.35, np.deg2rad(45)
    sec = section(Ef, [dict(a=a, E=El, r=r, psi=psi)])
    h = 0.0025
    x = np.arange(-0.5 + h / 2, 0.5, h)
    X, Yg = np.meshgrid(x, x, indexing='ij')
    inside = X**2 + Yg**2 <= 0.25
    p = r * np.array([np.cos(psi), np.sin(psi)])
    lead = (X - p[0])**2 + (Yg - p[1])**2 <= a**2
    E = np.where(lead, El, Ef) * inside
    EA = E.sum() * h * h
    c = np.array([(E * X).sum(), (E * Yg).sum()]) * h * h / EA
    J = np.array([[(E * (X - c[0])**2).sum(), (E * (X - c[0]) * (Yg - c[1])).sum()],
                  [(E * (X - c[0]) * (Yg - c[1])).sum(), (E * (Yg - c[1])**2).sum()]]) * h * h
    b_num = J / (Ef * np.pi * 0.5**4 / 4)
    assert np.allclose(sec['c'], c, atol=3e-4)
    assert np.allclose(sec['b'], b_num, atol=3e-3)


def test_layout_symmetries():
    c = layout('central'); d = layout('double'); e = layout('eccentric')
    assert np.allclose(c['b'], c['b'][0, 0] * np.eye(2)) and np.allclose(c['c'], 0)
    assert np.allclose(d['c'], 0, atol=1e-15)
    w, ang = principal(e['b'])
    assert w[0] > w[1] and abs(np.rad2deg(ang) - 45) < 1e-6
    assert abs(e['amag'] - 0.99) < 1e-12 and abs(d['amag'] - 0.99) < 1e-12


def test_regression_against_plan_numbers():
    sec = layout('eccentric')
    cm = commands_model(sec)
    for (k, T), val in T_PLAN.items():
        e = lateral_error_um(respond(cm[k], sec['b'], sec['amag'], T))[0]
        assert abs(e - val) < 0.05, (k, T, e, val)


def test_second_length_scaling():
    # linear regime, no load: tip at 0.75 L under a 1/0.75^3 field equals the full-length tip
    K = stiffness3d(np.eye(2))
    a = rod3d(np.array([[1e-4, 0, 0]]), [[0, 0, 0]], K)['tip'][0, 0]
    b = rod3d(np.array([[1e-4 / 0.75**3, 0, 0]]), [[0, 0, 0]], K, length=0.75)['tip'][0, 0]
    assert abs(b / a - 1) < 1e-6


def test_tip_only_is_rank_one_in_linear_model():
    # y_tip = u G(v): one number cannot fix (u, v); adding a field level does not help
    u, v, h = 0.6, 0.1, 1e-6
    J = np.array([[G(v)[0], u * (G(v + h)[0] - G(v - h)[0]) / (2 * h)],
                  [1.5 * G(v)[0], 1.5 * u * (G(v + h)[0] - G(v - h)[0]) / (2 * h)]])
    assert np.linalg.svd(J, compute_uv=False)[-1] < 1e-9


if __name__ == '__main__':
    import sys
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn(); print('PASS', name)
            except AssertionError as ex:
                fails += 1; print('FAIL', name, ex)
    print(f'{fails} failed')
    sys.exit(1 if fails else 0)
