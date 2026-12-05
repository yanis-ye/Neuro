import math
import unittest

import numpy as np

from .model import (
    CARINA_X, EDGES, Scenarios, channel_limits, contact_route, equilibrium, fast_margins,
    free_weights, reaches_target,
)
from .optimize import cma_es, reflect
from .run import HERE, manufacturing, optimizer_scores, wilson


class InverseDesignTests(unittest.TestCase):
    def setUp(self):
        self.nominal = Scenarios(np.array([1.25]), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1))

    def test_unloaded_constant_curvature(self):
        radius = 8.5
        profile = np.full(len(EDGES)-1, 1/radius)
        d = self.nominal.distance[0]+CARINA_X
        expected_y = d*d/(2*radius)
        self.assertAlmostEqual(float(free_weights(d) @ profile), expected_y, places=13)
        solve = equilibrium(profile, 1.25, 0., 0., 1., CARINA_X, 0.06)
        self.assertEqual(solve.contact, 0)
        self.assertAlmostEqual(solve.y[-1], expected_y, places=13)

    def test_fast_and_contact_on_stylized_target_and_controls(self):
        graded = np.array([.13, .13, .11, -.14, -.14])
        uniform = np.full(5, .114)
        for profile, expected in ((graded, True), (uniform, False)):
            p = reaches_target(*fast_margins(profile, self.nominal, 0.))
            self.assertEqual(bool(p[0]), expected)
            for h in (.075, .04):
                verified = contact_route(profile, self.nominal, 0., 0, h)
                self.assertEqual(verified["reaches_target"], expected)
                self.assertGreater(verified["second_contact"], 0)
                self.assertLess(verified["kkt"], 1e-6)
        x = np.linspace(-1.25, 4.6, 40)
        low, high = channel_limits(x, 1)
        self.assertTrue(np.all(low < high))

    def test_matching_fast_objective(self):
        graded = np.array([.13, .13, .11, -.14, -.14])
        direct = fast_margins(graded, self.nominal, .13)
        rate, margin = optimizer_scores(self.nominal, .13)(graded[None, :])
        self.assertEqual(rate[0], reaches_target(*direct)[0])
        self.assertAlmostEqual(margin[0], min(direct[0][0], -direct[1][0]), places=13)

    def test_seeded_cma_adapts_correlated_quadratic(self):
        target = np.linspace(-.5, .6, 5)
        transform = np.eye(5)+.40*np.triu(np.ones((5, 5)), 1)

        def evaluate(candidates):
            transformed = (candidates-target) @ transform
            return -np.sum(transformed**2, axis=1), np.zeros(len(candidates))

        first, _ = cma_es(evaluate, np.zeros(5), 1., 1616, generations=120)
        second, _ = cma_es(evaluate, np.zeros(5), 1., 1616, generations=120)
        self.assertTrue(np.array_equal(first, second))
        self.assertLess(np.linalg.norm(first-target), 5e-4)
        self.assertTrue(np.all(abs(reflect(np.arange(-20., 20.), 1.)) <= 1.))

    def test_s6_curvature_and_intervals(self):
        groups, z, cv, limit = manufacturing(HERE.parent/"figureS6"/"fits.csv")
        self.assertEqual([g["n"] for g in groups], [20, 20])
        self.assertAlmostEqual(1/limit, 7.02497020437721)
        self.assertAlmostEqual(float(np.std(z)), 1.)
        self.assertAlmostEqual(cv, math.sqrt(sum(g["curvature_cv"]**2 for g in groups)/2))
        self.assertEqual(wilson(0, 56)[0], 0.)
        self.assertGreater(wilson(0, 56)[1], 0.)
        self.assertGreater(wilson(56, 56)[0], .9)


if __name__ == "__main__":
    unittest.main()
