"""Independent geometric limits and a fixed-station nonlinear regression."""

import unittest
from unittest.mock import patch

import numpy as np

from first_moment.validity import (branch_label, circle_at_station, circle_clearance,
                                   compare_case, nonlinear_at_station, refine_required)
from branch_selection.y_channel import channel_walls


class ValidityTests(unittest.TestCase):
    def test_circle_at_fixed_station_is_not_fixed_arc(self):
        y, arc, angle = circle_at_station(1., .4)
        self.assertAlmostEqual(y, (1-np.sqrt(1-.4**2))/.4)
        self.assertAlmostEqual(arc, np.arcsin(.4)/.4)
        self.assertGreater(arc, 1.)
        self.assertAlmostEqual(np.sin(angle)/.4, 1.)

    def test_straight_yawed_limit_and_signed_curve(self):
        y, arc, _ = circle_at_station(.3, 0., -.02, 10.)
        self.assertAlmostEqual(y, -.02+.3*np.tan(np.deg2rad(10)))
        self.assertAlmostEqual(arc, .3/np.cos(np.deg2rad(10)))
        self.assertAlmostEqual(circle_at_station(.5, -.2)[0], -circle_at_station(.5, .2)[0])
        with self.assertRaises(ValueError):
            circle_at_station(1., 1.)

    def test_analytic_clearance_matches_dense_independent_wall_sample(self):
        x, curvature, offset = 1.7, .2, -.05
        coordinate = np.linspace(0., x, 20001)
        y = offset + curvature*coordinate**2/(1+np.sqrt(1-(curvature*coordinate)**2))
        lower, upper, *_ = channel_walls(coordinate, x-.162)
        reference = np.minimum(y-lower, upper-y).min()
        self.assertAlmostEqual(circle_clearance(x, curvature, offset), reference, delta=2e-6)

    def test_nonlinear_free_circle_converges_at_same_station(self):
        x, curvature, offset = 1., .14, -.02
        expected_y, expected_arc, _ = circle_at_station(x, curvature, offset)
        state = nonlinear_at_station(x, curvature, offset, segments=48)
        self.assertAlmostEqual(state["x_mm"][-1], x, delta=1e-7)
        # Midpoint discretization and optimizer tolerance remain below 1 nm.
        self.assertAlmostEqual(state["y_mm"][-1], expected_y, delta=1e-6)
        self.assertAlmostEqual(state["fed_length_mm"], expected_arc, delta=2e-6)

    def test_contact_is_reported_and_coarse_refinement_preserves_branch(self):
        coarse = compare_case(2.1, .22, .1, segments=24)
        fine = compare_case(2.1, .22, .1, segments=48)
        self.assertEqual(coarse["nonlinear_status"], "converged")
        self.assertEqual(fine["nonlinear_status"], "converged")
        self.assertTrue(coarse["contact_required"])
        self.assertGreaterEqual(coarse["nonlinear_wall_clearance_mm"], -1e-7)
        self.assertEqual(branch_label(coarse["nonlinear_margin_mm"]), branch_label(fine["nonlinear_margin_mm"]))
        self.assertGreater(abs(coarse["linear_minus_nonlinear_um"]), 50)

    def test_explicit_ridge_band(self):
        self.assertEqual(branch_label(.0005), 0)
        self.assertEqual(branch_label(-.002), -1)
        self.assertEqual(branch_label(.002), 1)

    def test_large_angle_free_arc_can_reverse_small_slope_branch(self):
        row = compare_case(.5, 1.16, -.1, segments=48)
        self.assertEqual(row["nonlinear_status"], "converged")
        self.assertFalse(row["contact_required"])
        self.assertLess(row["first_moment_margin_mm"], -.001)
        self.assertGreater(row["nonlinear_margin_mm"], .001)
        self.assertTrue(row["branch_disagreement"])

    def test_failed_refinement_does_not_count_as_verified_branch_flip(self):
        coarse = compare_case(.5, 1.16, -.1, segments=24)
        failed = dict(nonlinear_status="failed", nonlinear_error="deliberate test failure")
        with patch("first_moment.validity.compare_case", return_value=failed):
            result = refine_required(coarse)
        self.assertEqual(result["mesh_status"], "unresolved_after_refinement")
        self.assertEqual(result["attempted_refinement_segments"], "48")
        self.assertEqual(result["failed_refinement_error"], "deliberate test failure")
        self.assertTrue(result["raw_branch_disagreement"])
        self.assertTrue(result["raw_linear_contact_branch_disagreement"])
        self.assertFalse(result["branch_disagreement"])
        self.assertFalse(result["linear_contact_branch_disagreement"])
        self.assertNotIn("refinement_label_agreement", result)


if __name__ == "__main__":
    unittest.main()
