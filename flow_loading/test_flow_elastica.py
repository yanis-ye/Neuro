"""Checks for flow_elastica.py.

Run from the project folder:   python -B -m unittest -v flow_loading.test_flow_elastica
or from this folder:           python -B -m unittest -v test_flow_elastica
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import flow_elastica as fe  # noqa: E402

try:
    import exit_geometry  # noqa: E402  (../exit_geometry.py, the still-fluid arc model)
except ImportError:  # pragma: no cover
    exit_geometry = None


def rel(a, b):
    return abs(a / b - 1.0)


class StillFluidAndBeamLimits(unittest.TestCase):
    """The solver against closed forms that do not involve the fluid."""

    def test_unloaded_extrusion_reproduces_the_free_arc(self):
        for label in ("25", "75"):
            strip = fe.make_strip(label, label)
            for d in (0.5e-3, 1e-3, 2e-3):
                res = fe.at_plane(strip, 0.0, d, fe.SALINE_37C)
                self.assertLess(rel(res["y_m"], fe.arc_lateral(d, strip.kappa0)), 1e-6)
                x, _, th = res["shape"].tip
                self.assertAlmostEqual(x * res["ell_m"], d, delta=1e-9)
                self.assertAlmostEqual(th, strip.kappa0 * res["ell_m"], places=7)

    @unittest.skipIf(exit_geometry is None, "../exit_geometry.py not found")
    def test_arc_formula_is_the_one_in_exit_geometry(self):
        for d, kappa, yaw, offset in ((1.0, 1 / 8.5, 0.0, 0.0), (2.0, 1 / 18.5, 0.012, 0.03),
                                      (1.5, -1 / 9.0, -0.02, -0.01)):
            mm = exit_geometry.lateral_position(d, kappa, yaw, offset)
            self.assertAlmostEqual(fe.arc_lateral(d, kappa, yaw, offset), mm, places=13)

    def test_tip_stiffness_matches_the_supplement(self):
        # SM p. 7: k = 3 B / L^3 = 2.14 and 6.43 uN/m for 25 and 75 um guidewires.
        for label, k_paper in (("25", 2.14e-6), ("75", 6.43e-6)):
            k = 3 * fe.bending_stiffness(fe.WIDTHS[label]) / fe.DEVICE_LENGTH**3
            self.assertLess(rel(k, k_paper), 0.002)
        # The BVP gives the same law: tip force F -> y = F L^3/3B, theta = F L^2/2B.
        f = 1e-4
        x, y, th = fe.solve_shape(0.0, tip_force=(0.0, f)).tip
        self.assertLess(rel(y, f / 3), 1e-5)
        self.assertLess(rel(th, f / 2), 1e-5)

    def test_uniform_load_gives_the_cantilever_formula(self):
        q = 1e-4
        load = lambda th: (np.zeros_like(th), np.full_like(th, q))  # noqa: E731
        x, y, th = fe.solve_shape(0.0, load=load).tip
        self.assertLess(rel(y, q / 8), 1e-5)
        self.assertLess(rel(th, q / 6), 1e-5)

    def test_paper_bending_angles_of_the_free_device(self):
        # 18 mm arcs of R = 8.5 and 18.5 mm: 119.3 and 152.1 deg (Fig. 2C rounding).
        for radius, angle in ((8.5e-3, 119.3), (18.5e-3, 152.1)):
            turn = fe.DEVICE_LENGTH / radius
            self.assertAlmostEqual(fe.bending_angle_deg(0.0, turn), angle, delta=0.05)


class FlowLoadedRod(unittest.TestCase):
    """The nonlinear solver against the independent linear (Chebyshev) solution."""

    def test_nonlinear_matches_linear_theory_at_small_curvature(self):
        k0 = 1e-3
        for r in (0.0, 0.5):
            for eta in (0.1, 1.0, 10.0, 100.0):
                x, y, th = fe.solve_ramped(k0, eta, r=r).tip
                _, th_lin, y_lin = fe.linear_response(eta, r=r, k0=k0, n=160)
                self.assertLess(rel(th, th_lin[-1]), 1e-4, (r, eta))
                self.assertLess(rel(y, y_lin[-1]), 1e-4, (r, eta))

    def test_strong_flow_tip_heading_scales_with_elastoviscous_length(self):
        # theta_tip -> C kappa0 l_EV with l_EV = l eta^(-1/3):  C = 1 exactly for r = 0
        # (boundary-layer solution), C = 1.18293 for r = 0.5 (tension in the stem).
        for r, c in ((0.0, 1.0), (0.5, 1.18293)):
            for eta in (1e4, 1e6):
                _, th, _ = fe.linear_response(eta, r=r, k0=1.0)
                self.assertAlmostEqual(th[-1] * eta ** (1 / 3), c, places=4)
        # Same constants from the nonlinear solver.
        k0 = 1e-3
        for r, c in ((0.0, 1.0), (0.5, 1.18293)):
            x, y, th = fe.solve_ramped(k0, 1e4, r=r).tip
            self.assertAlmostEqual(th / k0 * 1e4 ** (1 / 3), c, places=3)

    def test_lateral_offset_identity_and_hook_cancellation(self):
        # Lateral drag balances: n_y(0) = -(1 - r) eta y_tip at small angles.
        k0, eta = 1e-3, 10.0
        for r in (0.0, 0.5):
            shape = fe.solve_ramped(k0, eta, r=r)
            _, y, _ = shape.tip
            ny0 = shape(0.0)[3]
            self.assertLess(rel(-ny0, (1 - r) * eta * y), 1e-4)
        # Strong flow: without tension the curled tip leaves no net offset;
        # with tension y_tip -> 2 kappa0 l / eta.
        _, _, y = fe.linear_response(1e5, r=0.0, k0=1.0)
        self.assertLess(abs(y[-1] * 1e5), 1e-3)
        _, _, y = fe.linear_response(1e6, r=0.5, k0=1.0)
        self.assertAlmostEqual(y[-1] * 1e6 / 2, 1.0, delta=0.005)

    def test_mirror_symmetry(self):
        a = fe.solve_ramped(1.5, 10.0, r=0.5).tip
        b = fe.solve_ramped(-1.5, 10.0, r=0.5).tip
        self.assertAlmostEqual(a[0], b[0], places=6)
        self.assertAlmostEqual(a[1], -b[1], places=6)
        self.assertAlmostEqual(a[2], -b[2], places=6)

    def test_flow_straightens_monotonically(self):
        last = None
        for eta in (0.0, 0.3, 3.0, 30.0):
            _, y, th = fe.solve_ramped(1.0, eta, r=0.5).tip
            if last is not None:
                self.assertLess(th, last[1])
                self.assertLess(y, last[0])
            last = (y, th)

    def test_extrusion_reaches_the_plane_under_flow(self):
        strip = fe.make_strip("25", "25", drag="mesh")
        res = fe.at_plane(strip, 0.1, 2e-3, fe.SALINE_37C)
        x, _, _ = res["shape"].tip
        self.assertAlmostEqual(x * res["ell_m"], 2e-3, delta=1e-9)
        self.assertLess(res["y_m"], fe.arc_lateral(2e-3, strip.kappa0))


class DragLawAndBookkeeping(unittest.TestCase):

    def test_cylinder_correlation_reference_values(self):
        self.assertTrue(2.4 < fe.cylinder_cd(10.0) < 3.2)
        self.assertTrue(0.9 < fe.cylinder_cd(1e3) < 1.1)

    def test_normal_force_is_a_smooth_maximum(self):
        self.assertEqual(fe.normal_force(0.0, 25e-6, 18e-3, fe.WATER_20C), 0.0)
        speeds = np.geomspace(1e-4, 1.0, 60)
        for width in (25e-6, 75e-6, 200e-6):
            f = fe.normal_force(speeds, width, 18e-3, fe.WATER_20C)
            self.assertTrue(np.all(np.diff(f) > 0))
            # force per speed never falls: makes the cross-flow law the weaker one
            self.assertTrue(np.all(np.diff(f / speeds) >= -1e-15))
            re = speeds * width / fe.WATER_20C.nu
            f_cyl = 0.5 * fe.WATER_20C.rho * speeds**2 * width * fe.cylinder_cd(re)
            f_sb = 4 * math.pi * fe.WATER_20C.mu * speeds / (math.log(2 * 18e-3 / (width / 4)) + 0.5)
            hi = np.maximum(f_cyl, f_sb)
            self.assertTrue(np.all(f >= hi * (1 - 1e-12)))
            self.assertTrue(np.all(f <= hi * 2 ** 0.25 * (1 + 1e-12)))

    def test_drag_partly_offsets_the_threefold_stiffness_ratio(self):
        # chi = eta25 / eta75 = 3 F25 / F75 lies between 1 and 3 when the
        # guidewire alone sees the stream; it is exactly 3 with a shared mesh.
        speeds = np.geomspace(1e-3, 1.0, 31)
        f25 = fe.normal_force(speeds, 25e-6, 18e-3, fe.SALINE_37C)
        f75 = fe.normal_force(speeds, 75e-6, 18e-3, fe.SALINE_37C)
        chi = 3 * f25 / f75
        self.assertTrue(np.all((chi > 1) & (chi < 3)))
        m25, m75 = fe.make_strip("25", "25", "mesh"), fe.make_strip("75", "75", "mesh")
        ratio = m25.cauchy(0.05, 1e-3, fe.SALINE_37C) / m75.cauchy(0.05, 1e-3, fe.SALINE_37C)
        self.assertAlmostEqual(ratio, 3.0, places=12)

    def test_crossflow_normal_load_never_exceeds_the_linear_law(self):
        strip = fe.make_strip("25", "25")
        ell, u = 1e-3, 0.1
        eta = strip.cauchy(u, ell, fe.SALINE_37C)
        theta = np.linspace(-1.4, 1.4, 57)
        n_hat = np.vstack([-np.sin(theta), np.cos(theta)])
        fn_rft = np.sum(np.vstack(fe.rft_load(eta, r=0.5)(theta)) * n_hat, axis=0)
        fn_cf = np.sum(np.vstack(fe.crossflow_load(strip, u, ell, fe.SALINE_37C, r=0.5)(theta)) * n_hat,
                       axis=0)
        self.assertTrue(np.all(np.abs(fn_cf) <= np.abs(fn_rft) * (1 + 1e-12)))
        self.assertTrue(np.all(np.sign(fn_cf) == np.sign(fn_rft)))

    def test_factorial_split_is_exact(self):
        rng = np.random.default_rng(7)
        for _ in range(20):
            vals = {(c, g): rng.normal() for c in ("25", "75") for g in ("25", "75")}
            out = fe.factorial(vals)
            self.assertAlmostEqual(out["total"], out["curvature"] + out["guidewire"], places=12)
        pure = {(c, g): (1.0 if c == "25" else 0.25) for c in ("25", "75") for g in ("25", "75")}
        out = fe.factorial(pure)
        self.assertAlmostEqual(out["curvature"], 0.75)
        self.assertAlmostEqual(out["guidewire"], 0.0)
        self.assertAlmostEqual(out["interaction"], 0.0)

    def test_equivalent_yaw_round_trip(self):
        for d, kappa, yaw in ((1e-3, 1 / 8.5e-3, 0.004), (2e-3, 1 / 18.5e-3, -0.011)):
            y = fe.arc_lateral(d, kappa, yaw)
            self.assertAlmostEqual(fe.equivalent_yaw(d, kappa, y), yaw, places=12)


if __name__ == "__main__":
    unittest.main()
