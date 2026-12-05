import math
import unittest

import numpy as np

from inverse_design.model import EDGES, Scenarios, fast_margins
from inverse_design.switch_rule import (
    first_moment, minimum_second_length, switch_margins, switch_upper_bound,
)


def poses(size=64, seed=7):
    rng = np.random.default_rng(seed)
    return Scenarios(distance=rng.uniform(0.95, 1.55, size), yaw=np.deg2rad(rng.normal(0, 1.1, size)),
                     offset=rng.normal(0, 0.01, size), roll=np.deg2rad(rng.normal(0, 18, size)),
                     curvature_z=rng.normal(0, 1, size))


class SwitchRuleTests(unittest.TestCase):
    def test_first_moment_closed_form(self):
        distal, proximal = np.linspace(0, 1.7, 1001), np.linspace(1.7, 2.5, 1001)
        numeric = np.trapezoid(0.12*distal, distal) + np.trapezoid(-0.12*proximal, proximal)
        self.assertAlmostEqual(first_moment(2.5, 1.7, 0.12), numeric, places=6)
        self.assertAlmostEqual(first_moment(1.2, 1.7, 0.12), 0.12*1.2**2/2, places=12)

    def test_matches_fast_screen_when_switch_is_a_segment_edge(self):
        scenarios, bound = poses(), 0.14
        for edge_index in (2, 3, 4):
            switch = EDGES[edge_index]
            profile = np.where(EDGES[:-1] < switch, bound, -bound)
            for cv in (0.0, 0.16):
                fast = fast_margins(profile, scenarios, cv)
                rule = switch_margins(switch, bound, scenarios, cv)
                np.testing.assert_allclose(rule[0], fast[0], atol=1e-12)
                np.testing.assert_allclose(rule[1], fast[1], atol=1e-12)

    def test_upper_bound_is_where_the_second_stage_flips(self):
        nominal = Scenarios(np.ones(1), *(np.zeros(1) for _ in range(4)))
        for frame in ("small_slope", "guide_frame"):
            edge = switch_upper_bound(0.14, 1.0, frame)
            below = switch_margins(edge - 1e-6, 0.14, nominal, 0.0, frame)[1][0]
            above = switch_margins(edge + 1e-6, 0.14, nominal, 0.0, frame)[1][0]
            self.assertLess(below, 0)
            self.assertGreater(above, 0)

    def test_minimum_spacing_closes_the_window(self):
        first, bound = 1.7, 0.14
        length = minimum_second_length(first, bound)
        gap = 0.05
        self.assertAlmostEqual(math.sqrt((length**2 + 2*gap/bound)/2), first, places=12)
        self.assertGreater(switch_upper_bound(bound, 1.0, "guide_frame"), switch_upper_bound(bound))


if __name__ == "__main__":
    unittest.main()
