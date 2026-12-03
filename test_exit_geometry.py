import math
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from exit_geometry import critical_yaw, lateral_position, three_point_bend, touches_wall
from specimen_pairs import compare_pairs


class ExitGeometryTests(unittest.TestCase):
    def test_observed_pairs_keep_reversed_order_and_filter_exclusions(self):
        fits = [dict(width_um=25, sample="a", include="1", radius_mm=8.5),
                dict(width_um=25, sample="b", include="1", radius_mm=25),
                dict(width_um=75, sample="c", include="1", radius_mm=18.5),
                dict(width_um=75, sample="d", include="0", radius_mm=4)]
        for row in fits:
            row["radius_sensitivity_low_mm"] = row["radius_mm"] - 0.5
            row["radius_sensitivity_high_mm"] = row["radius_mm"] + 0.5
        ordinary, reversed_pair = compare_pairs(fits)
        self.assertGreater(ordinary["gap_um_at_0deg"], 0)
        self.assertLess(ordinary["gap_um_at_1deg"], 0)
        self.assertLess(reversed_pair["critical_opposed_yaw_deg_each"], 0)
        self.assertLess(ordinary["sensitivity_low_gap_um_at_1deg"], ordinary["gap_um_at_1deg"])
        self.assertGreater(ordinary["sensitivity_high_gap_um_at_1deg"], ordinary["gap_um_at_1deg"])

    def test_three_point_bend_removes_a_straight_line(self):
        for yaw in np.radians([-5, 0, 5]):
            self.assertAlmostEqual(three_point_bend(10, 0, yaw, 0.8), 0)

    def test_scaled_release_inverts_tip_order_but_retains_curvature_order(self):
        a = math.radians(1.5)
        self.assertLess(lateral_position(10, 1 / 85, -a),
                        lateral_position(10, 1 / 185, a))
        self.assertGreater(three_point_bend(10, 1 / 85, -a),
                           three_point_bend(10, 1 / 185, a))

    def test_unbent_strip_and_exit_offset(self):
        a = math.radians(4)
        self.assertAlmostEqual(lateral_position(2, 0, a, 0.1),
                               0.1 + 2 * math.tan(a))

    def test_contact_can_precede_endpoint(self):
        # The arc dips below the lower wall and returns to y=0 at x=2R sin(5°).
        a = math.radians(-5)
        d = -2 * 8.5 * math.sin(a)
        self.assertAlmostEqual(lateral_position(d, 1 / 8.5, a), 0)
        self.assertTrue(touches_wall(d, 1 / 8.5, a, 0, 0.025))
        self.assertFalse(touches_wall(d, 1 / 8.5, a, 0, 0.1))

    def test_critical_yaw(self):
        for d in (0.5, 1, 1.5, 2):
            a = critical_yaw(d, 8.5, 18.5)
            self.assertGreater(a, 0)
            self.assertAlmostEqual(lateral_position(d, 1 / 8.5, -a),
                                   lateral_position(d, 1 / 18.5, a), places=10)

    def test_independent_arclength_integration(self):
        # Integrate (x,y,theta) from the exit until x=d, independently of y(x).
        for k in (0, 1 / 8.5, 1 / 18.5, -1 / 8.5):
            for a in np.radians([-5, 0, 5]):
                for d in (0.5, 1.0, 2.0):
                    def hit_plane(s, state):
                        return state[0] - d

                    hit_plane.terminal = True
                    result = solve_ivp(
                        lambda s, u: (math.cos(u[2]), math.sin(u[2]), k),
                        (0, 2 * d), (0, 0.03, a), events=hit_plane,
                        rtol=1e-11, atol=1e-13,
                    )
                    measured = result.y_events[0][0][1]
                    self.assertAlmostEqual(measured, lateral_position(d, k, a, 0.03),
                                           places=9)

    def test_turning_arc_rejected(self):
        with self.assertRaises(ValueError):
            lateral_position(10, 1 / 8.5, 0)


if __name__ == "__main__":
    unittest.main()
