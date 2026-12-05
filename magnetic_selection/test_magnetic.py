"""Tests for the common zero-field geometry, magnetic torque and wall constraints."""

import math
import unittest

import numpy as np

from branch_selection.branch_rules import CARINA_X_MM, CARINA_Y_MM, branch_margin
from branch_selection.contact_elastica import solve_elastica
from exit_geometry import lateral_position
from magnetic_selection.study import (base_and_response, programmed, section_rigidity,
                                      small_slope_response, solve_at_splitter)


class MagneticMechanics(unittest.TestCase):
    def test_passive_rule_broadcasts_and_matches_original_closed_form(self):
        setbacks = np.array([0., 0.6, 1.5])
        yaw = -2.
        k = 1 / 8.82
        e = 0.011
        reference = [lateral_position(d + CARINA_X_MM, k, math.radians(yaw), e) - CARINA_Y_MM
                     for d in setbacks]
        np.testing.assert_allclose(branch_margin(setbacks, k, yaw, e), reference, atol=2e-15)
        self.assertTrue(np.isnan(branch_margin(0., 10.)))

    def test_zero_field_discrete_elastica_matches_original_forward_solution(self):
        for segments in (32, 64):
            state = solve_at_splitter(0.838, "T", 0., offset=0.026, yaw_deg=-2., segments=segments)
            self.assertFalse(state["wall_active"])
            correct = branch_margin(0.838, 1 / 8.82, -2., 0.026)
            self.assertAlmostEqual(state["y_mm"][-1] - CARINA_Y_MM, correct, delta=2e-6)

    def test_transverse_magnetic_torque_matches_small_angle_cantilever(self):
        length = 1.
        ei = section_rigidity(25., True)
        torque = 2.5e-8
        theta_ref = torque * (length * 1e-3)**2 / (2 * ei)
        y_ref = 2 * theta_ref * length / 3
        theta, y = small_slope_response(np.linspace(0., length, 11), ei, torque)
        self.assertAlmostEqual(theta[-1], theta_ref, places=14)
        self.assertAlmostEqual(y[-1], y_ref, places=14)
        for polarity in (-1, 1):
            state = solve_elastica(length, 0., ei, magnetic_N=polarity * torque, segments=32)
            self.assertTrue(state["converged"])
            self.assertAlmostEqual(state["theta_rad"][-1], polarity * theta_ref, delta=2e-6)
            self.assertAlmostEqual(state["y_mm"][-1], polarity * y_ref, delta=2e-6)

    def test_wall_constrains_rod_in_both_polarities(self):
        def walls(x):
            return np.full_like(x, -0.004), np.full_like(x, 0.004), np.zeros_like(x), np.zeros_like(x)

        free = solve_elastica(1., 0., 6.25e-12, magnetic_N=2.5e-7, segments=32)
        self.assertGreater(free["y_mm"][-1], 0.004)
        for polarity in (-1, 1):
            state = solve_elastica(1., 0., 6.25e-12, walls=walls, magnetic_N=polarity * 2.5e-7, segments=32)
            self.assertTrue(state["converged"])
            self.assertTrue(state["wall_active"])
            self.assertGreaterEqual(state["wall_clearance_mm"], -1e-8)
            self.assertAlmostEqual(state["y_mm"][-1], polarity * 0.004, delta=1e-7)

    def test_programmed_remanence_improves_margin_under_equal_budget(self):
        for D in (0., 0.838):
            candidate = programmed("T", D, 0.048)
            self.assertTrue(np.all((0 <= candidate) & (candidate <= 1)))
            self.assertAlmostEqual(candidate.sum(), 2.)
            uniform_response = base_and_response(D, "T", pattern=np.full(4, 0.5))[-1][-1]
            programmed_response = base_and_response(D, "T", pattern=candidate)[-1][-1]
            self.assertGreater(programmed_response, uniform_response)


if __name__ == "__main__":
    unittest.main()
