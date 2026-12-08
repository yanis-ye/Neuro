"""Checks for curvature_recovery.py.  Run: python -B -m unittest -v test_curvature_recovery"""

import importlib.util
import math
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

import curvature_recovery as cr


class Kernels(unittest.TestCase):
    def test_sls_matches_closed_form(self):
        m = cr.sls(0.18, 600.0)
        th, tp = np.array([30.0, 300.0, 3000.0]), np.array([0.5, 60.0, 900.0])
        for a in th:
            np.testing.assert_allclose(m.deficit(a, tp), cr.sls_closed_form(0.18, 600, a, tp),
                                       rtol=1e-12)
        self.assertAlmostEqual(m.retardation_times()[0], 600 / (1 - 0.18), places=8)

    def test_release_jump_equals_one_minus_g(self):
        # Exact for any linear kernel: the instantaneous springback is M / B0.
        for m in (cr.sls(0.2, 100.0), cr.broad_spectrum(0.02), cr.broad_spectrum(0.04)):
            for th in (1.0, 30.0, 600.0, 3600.0):
                self.assertAlmostEqual(float(m.deficit(th, 0.0)), 1 - float(m.g(th)), places=10)

    def test_eigen_solution_matches_matrix_exponential(self):
        m = cr.broad_spectrum(0.02)
        q0 = -(1 - np.exp(-120.0 / m.tau))
        for t in (0.1, 5.0, 300.0, 1e4):
            eps = m.w @ (expm(m._A * t) @ q0)
            self.assertAlmostEqual(float(-m.deficit(120.0, t)), float(eps), places=10)

    def test_history_matches_direct_ode(self):
        # Boltzmann check: hold 300 s, free 30 s, hold 60 s, free 5 s, integrated as an ODE.
        m = cr.sls(0.18, 200.0)
        eps, _ = m.history([("hold", 300, 1.0), ("free", 30), ("hold", 60, 1.0), ("free", 5)])
        D, tau = 0.18, 200.0

        def free(t, q):          # one arm: eps = D q, q' = (eps - q) / tau
            return [(D * q[0] - q[0]) / tau]
        q = -(1 - math.exp(-300 / tau))
        q = solve_ivp(free, (0, 30), [q], rtol=1e-12, atol=1e-14).y[0, -1]
        q = -1 + (q + 1) * math.exp(-60 / tau)
        q = solve_ivp(free, (0, 5), [q], rtol=1e-12, atol=1e-14).y[0, -1]
        self.assertAlmostEqual(eps[-1], D * q, places=9)

    def test_power_law_fit_and_first_order_formula(self):
        for n in (0.005, 0.01, 0.02, 0.04):
            m = cr.broad_spectrum(n)
            self.assertLess(m.fit_error, 1e-6)
            th, tp = np.array([30.0, 600.0]), np.array([1.0, 10.0, 100.0])
            for a in th:
                exact = m.deficit(a, tp)
                approx = cr.power_law_first_order(n, a, tp)
                # The first-order formula drops O(n^2) terms.
                np.testing.assert_allclose(exact, approx, rtol=3 * n + 1e-3)

    def test_power_law_depends_on_ratio_only(self):
        m = cr.broad_spectrum(0.01)
        a = m.deficit(30.0, 3.0)
        b = m.deficit(300.0, 30.0)
        self.assertAlmostEqual(float(a), float(b), delta=2e-4)
        s = cr.sls(0.18, 600.0)
        self.assertGreater(abs(float(s.deficit(30.0, 3.0) - s.deficit(300.0, 30.0))), 0.02)

    def test_recovery_and_linearity(self):
        m = cr.broad_spectrum(0.02)
        self.assertLess(float(m.deficit(60.0, 1e6)), 1e-3)
        f = 0.6
        eps, _ = m.history([("hold", 120.0, f), ("free", 2.0)])
        self.assertAlmostEqual(-eps[-1], f * float(m.deficit(120.0, 2.0)), places=12)


class Geometry(unittest.TestCase):
    def test_centerline_matches_arc_formula(self):
        s = np.linspace(0, 12, 6001)
        for R, yaw in ((85, 0.0), (185, math.radians(1.5)), (85, math.radians(-1.5))):
            x, y = cr.centerline(s, np.full_like(s, 1 / R), yaw)
            for d in (5.0, 10.0):
                self.assertAlmostEqual(float(np.interp(d, x, y)),
                                       cr.lateral_position(d, 1 / R, yaw), delta=2e-6)

    def test_matches_project_exit_geometry(self):
        here = Path(__file__).resolve().parent
        for p in (here.parent / "neuro interface" / "exit_geometry.py", here.parent / "exit_geometry.py"):
            if p.exists():
                spec = importlib.util.spec_from_file_location("exit_geometry", p)
                eg = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(eg)
                for args in ((10, 1 / 85, math.radians(-1.5), 0.02), (1, 1 / 8.5, 0.0, 0.0)):
                    self.assertAlmostEqual(cr.lateral_position(*args), eg.lateral_position(*args),
                                           places=12)
                return
        self.skipTest("exit_geometry.py not found next to this folder")

    def test_reproduces_preregistered_bench_numbers(self):
        y = lambda R, a: cr.lateral_position(10, 1 / R, math.radians(a))
        self.assertAlmostEqual(y(85, 0) - y(185, 0), 0.320, delta=6e-4)
        self.assertAlmostEqual(y(85, -1.5) - y(185, 1.5), -0.206, delta=6e-4)

    def test_quadratic_yaw_estimator_on_uniform_arc(self):
        s = np.linspace(0, 10.2, 4001)
        for yaw in (-1.5, 0.0, 1.5):
            x, y = cr.centerline(s, np.full_like(s, 1 / 85), math.radians(yaw))
            self.assertAlmostEqual(math.degrees(cr.near_exit_yaw(x, y)), yaw, delta=2e-3)

    def test_bench_release_without_loss_is_the_arc(self):
        elastic = cr.sls(1e-9, 1.0)
        r = cr.bench_release(elastic, 85.0, -1.5)
        self.assertAlmostEqual(r["y10"], r["y10_ref"], delta=1e-6)
        # The tracker's quadratic drops the arc's cubic term: about 0.06 um at 10 mm here.
        self.assertAlmostEqual(r["residual"], 0.0, delta=2e-4)

    def test_device_reference_numbers(self):
        self.assertAlmostEqual(cr.bending_angle_deg(8.5), 119.3, delta=0.05)
        self.assertAlmostEqual(cr.bending_angle_deg(18.5), 152.1, delta=0.05)
        self.assertAlmostEqual(cr.critical_opposed_yaw_deg(1, 8.5, 18.5), 0.91, delta=0.01)


if __name__ == "__main__":
    unittest.main()
