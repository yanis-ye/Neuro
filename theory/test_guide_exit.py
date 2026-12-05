"""Checks for guide_exit.py.  python -B -m unittest -v test_guide_exit"""

import math
import unittest

from guide_exit import (exit_pose, exit_pose_nonlinear, regime, ribbon_clearance,
                        solve_qp)


class ClosedForms(unittest.TestCase):
    def test_regime_boundaries_are_continuous(self):
        radius, g = 85.0, 0.06
        for s in (8.0, 24.0):
            length = math.sqrt(s * g * radius)
            below = exit_pose(radius, g, length * (1 - 1e-9))
            above = exit_pose(radius, g, length * (1 + 1e-9))
            self.assertNotEqual(below["regime"], above["regime"])
            self.assertAlmostEqual(below["alpha"], above["alpha"], places=7)

    def test_four_point_is_independent_of_length(self):
        a = exit_pose(185, 0.05, 30)["alpha"]
        b = exit_pose(185, 0.05, math.inf)["alpha"]
        self.assertAlmostEqual(a, b, places=15)
        self.assertAlmostEqual(a, math.sqrt(1.5 * 0.05 / 185), places=15)

    def test_fits_regime_contains_centred_arc(self):
        p = exit_pose(185, 0.12, 12)
        self.assertEqual(p["regime"], "fits")
        self.assertLess(p["alpha_min"], p["alpha"])
        self.assertGreater(p["alpha_max"], p["alpha"])
        self.assertAlmostEqual(p["alpha"], 12 / (2 * 185), places=15)

    def test_ribbon_clearance(self):
        # 25 x 10 um ribbon in a 200 um bore: 2 * (sqrt(100^2 - 12.5^2) - 5) um.
        self.assertAlmostEqual(ribbon_clearance(0.2, 0.025, 0.01),
                               2 * (math.sqrt(0.1**2 - 0.0125**2) - 0.005), places=15)


class Numerics(unittest.TestCase):
    def test_qp_matches_closed_forms(self):
        for radius, g, length in ((85, 0.06, 12), (185, 0.06, 12), (85, 0.12, 15)):
            pose = exit_pose(radius, g, length)
            q = solve_qp(g, length, 1 / radius, step=0.02)
            self.assertAlmostEqual(q["slope"] / pose["alpha"], 1, delta=2e-5)
            self.assertAlmostEqual(q["e"], g / 2, places=9)

    def test_nonlinear_matches_small_slope(self):
        for radius, g, length in ((85, 0.06, 12), (185, 0.09, 18), (8.5, 0.188, math.inf)):
            lin = exit_pose(radius, g, length)["alpha"]
            nl = exit_pose_nonlinear(radius, g, length)["alpha"]
            self.assertAlmostEqual(nl / lin, 1, delta=1e-3)

    def test_four_point_screens_an_upstream_clamp(self):
        k = 1 / 85
        free = exit_pose(85, 0.06, 18)["alpha"]
        # While a stretch of strip still lies flat on the far wall, the exit side
        # cannot feel the clamp at all; when the clamp lifts that stretch, a small
        # coupling returns.
        for turn, tolerance in ((1.5, 1e-4), (-1.5, 1e-2)):
            t = math.radians(turn)
            clamp = dict(length_mm=40, offset_mm=58 * math.sin(t), angle_rad=-t)
            q = solve_qp(0.06, 18, k, step=0.025, upstream=clamp)
            self.assertAlmostEqual(q["slope"] / free, 1, delta=tolerance)

    def test_lip_friction_is_a_small_correction(self):
        base = exit_pose_nonlinear(85, 0.06)["alpha"]
        pushed = exit_pose_nonlinear(85, 0.06, friction=0.4)["alpha"]
        self.assertLess(abs(pushed / base - 1), 2e-3)

    def test_regime_names(self):
        self.assertEqual(regime(185, 0.12, 12), "fits")
        self.assertEqual(regime(185, 0.06, 12), "three_point")
        self.assertEqual(regime(85, 0.06, 12), "four_point")


if __name__ == "__main__":
    unittest.main()
