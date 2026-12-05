import math
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from branch_selection.branch_rules import CARINA_X_MM, CARINA_Y_MM, branch_margin, margin_from_tip_y
from swelling_shape.model import (
    SaltResponse, curvature_fraction, laminate_response, moving_crossing, neutral_axis_lever,
    radius_for_static_crossing, uptake,
)
from swelling_shape.run import equilibrium_sources, laminate_sweep, passive_reference


class MaterialAndDiffusionTests(unittest.TestCase):
    def test_free_energy_reference_and_salt_direction(self):
        model = SaltResponse()
        self.assertAlmostEqual(model.stretch(0)**3, model.water_volume_ratio, places=10)
        self.assertEqual(SaltResponse(chi_per_molar=0).release_strain(1, .15), 0)
        self.assertGreater(model.release_strain(1, .15), 0)

    def test_laminate_matches_symmetric_closed_form_and_integrated_balance(self):
        h, strain = 10, .035
        eps, kappa = laminate_response(h, h, 100, 100, strain)
        self.assertAlmostEqual(eps, strain / 2)
        self.assertAlmostEqual(kappa, 3 * strain / (4 * h / 1000))
        self.assertEqual(laminate_response(10, 20, 3000, .5, 0)[1], 0)

        eps, kappa = laminate_response(10, 20, 3000, 2, strain)
        force, moment = 0, 0
        for lo, hi, elastic_modulus, eigenstrain in ((-.010, 0, 3000, 0), (0, .020, 2, strain)):
            nodes = np.linspace(lo, hi, 1001)
            stress = elastic_modulus * (eps + nodes * kappa - eigenstrain)
            force += np.trapezoid(stress, nodes)
            moment += np.trapezoid(stress * nodes, nodes)
        self.assertAlmostEqual(force, 0, places=11)
        self.assertAlmostEqual(moment, 0, places=9)

    def test_slab_bc_and_depth_moment(self):
        current = uptake(np.r_[0, np.geomspace(.001, 12, 200)])
        self.assertEqual(current[0], 0)
        self.assertTrue(np.all(np.diff(current) > 0))
        self.assertAlmostEqual(current[-1], 1, places=11)
        lever = neutral_axis_lever(10, 10, 3000, 1)
        self.assertAlmostEqual(curvature_fraction(0, lever), 0)
        self.assertGreater(curvature_fraction(.2, lever), uptake(.2))
        self.assertAlmostEqual(curvature_fraction(12, lever), 1, places=11)

        # Independent depth quadrature of the concentration-profile series.
        n = np.arange(80)
        roots = (n + .5) * math.pi
        depth = np.linspace(0, 1, 4001)
        remaining = np.cos(depth[:, None] * roots) @ (
            2 * (-1.)**n / roots * np.exp(-roots**2 * .2))
        moment_ratio = np.trapezoid((1 - remaining) * (depth + lever), depth) / (.5 + lever)
        self.assertAlmostEqual(curvature_fraction(.2, lever), moment_ratio, places=7)


class BranchTests(unittest.TestCase):
    def test_static_limit_and_turn_before_station(self):
        threshold = radius_for_static_crossing(CARINA_X_MM, CARINA_Y_MM)
        self.assertAlmostEqual(threshold, .28744)
        self.assertAlmostEqual(branch_margin(0, 1 / threshold), 0)
        self.assertAlmostEqual(moving_crossing(CARINA_X_MM, threshold, 0)[0], CARINA_Y_MM)
        self.assertIsNone(moving_crossing(CARINA_X_MM, .1, .01))

    def test_moving_profile_matches_direct_beam_integration(self):
        distance, radius, speed_number = CARINA_X_MM, .20, .7

        def shape_derivative(s, state):
            theta, _, _ = state
            return [curvature_fraction(s / (speed_number * distance)) / radius,
                    math.cos(theta), math.sin(theta)]

        def station_event(s, state):
            return state[1] - distance

        station_event.terminal = True
        independent = solve_ivp(shape_derivative, (0, 2 * distance), [0., 0., 0.],
                                events=station_event, rtol=1e-10, atol=1e-12)
        y, length, angle = moving_crossing(distance, radius, speed_number, 321)
        self.assertAlmostEqual(length, independent.t_events[0][0], places=6)
        self.assertAlmostEqual(y, independent.y_events[0][0][2], places=6)
        self.assertAlmostEqual(angle, independent.y_events[0][0][0], places=5)
        self.assertGreater(margin_from_tip_y(moving_crossing(distance, radius, .01)[0]), 0)
        self.assertLess(margin_from_tip_y(moving_crossing(distance, radius, 2)[0]), 0)

    def test_reference_transfer_does_not_cross_in_static_limit(self):
        pva = equilibrium_sources(None)[-1:]
        self.assertAlmostEqual(pva[0]["free_strain"], .1135415011, places=9)
        self.assertTrue(all(row["radius_eq_mm"] > .28744 for row in laminate_sweep(pva)))
        self.assertEqual(len(passive_reference()), 6)
        self.assertTrue(all(row["margin_um"] < 0 for row in passive_reference()))


if __name__ == "__main__":
    unittest.main()
