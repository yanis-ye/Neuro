"""Checks for width_curvature.py.  Run:  python -B -m unittest -v theory_roll_width.test_width_curvature"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import width_curvature as wc  # noqa: E402


class StripTests(unittest.TestCase):
    def test_small_searle_numbers_follow_the_series(self):
        # Moment: K/K_beam = 1 + nu^2 b^2/30.  Residual stress: k/k_T = 1 - (1-nu) b^2/60.
        for nu in (0.22, 0.33):
            for beta in (0.05, 0.1, 0.2):
                self.assertAlmostEqual((wc.stiffness_ratio(beta, nu) - 1) / (nu**2 * beta**2 / 30), 1, delta=0.03)
                self.assertAlmostEqual((wc.free_curvature_ratio(beta, nu)[0] - 1)
                                       / (-(1 - nu) * beta**2 / 60), 1, delta=0.03)

    def test_beam_and_plate_limits(self):
        nu = 0.22
        self.assertAlmostEqual(wc.stiffness_ratio(1e-4, nu), 1, places=9)
        self.assertAlmostEqual(wc.free_curvature_ratio(1e-4, nu)[0], 1, places=9)
        self.assertAlmostEqual(wc.stiffness_ratio(1e5, nu) * (1 - nu**2), 1, delta=0.01)
        self.assertAlmostEqual(wc.free_curvature_ratio(1e5, nu)[0] / (1 + nu), 1, delta=0.01)

    def test_designs_sit_deep_in_the_beam_regime(self):
        for w, (r, _) in wc.PAPER_R_MM.items():
            beta = (w * 1e-3) ** 2 / (r * wc.T_UM * 1e-3)
            self.assertLess(beta, 0.05)
            self.assertLess(abs(wc.free_curvature_ratio(beta, 0.22)[0] - 1), 1e-4)


class GravityAndFitTests(unittest.TestCase):
    def test_weightless_elastica_is_the_intrinsic_circle(self):
        s, x, y = wc.heavy_elastica(18 / 8.5, 0.0, 0.3)
        self.assertAlmostEqual(wc.fit_radius(x, y) * 18, 8.5, places=6)

    def test_small_load_matches_the_linear_cantilever(self):
        gamma = 1e-3
        s, x, y = wc.heavy_elastica(0.0, gamma, 0.0)
        self.assertAlmostEqual(-y[-1] / (gamma / 8), 1, delta=0.01)

    def test_two_point_decomposition_reproduces_both_designs(self):
        a, c = wc.decompose(0.12, 0.05)
        self.assertAlmostEqual(a + c / 25, 0.12, places=12)
        self.assertAlmostEqual(a + c / 75, 0.05, places=12)

    def test_gravity_number_does_not_depend_on_width_for_su8_alone(self):
        self.assertAlmostEqual(wc.gravity_number(25), wc.gravity_number(75), places=12)


if __name__ == "__main__":
    unittest.main()
