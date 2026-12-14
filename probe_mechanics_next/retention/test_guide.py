"""Independent checks for the symmetric three-point guide."""
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from guide import angles, peak, reaction
from section import GROUPS, F0, state


class GuideTests(unittest.TestCase):
    def test_linear_limit_and_opening(self):
        a = 0.25
        b, c = 1.7, 1e-4
        for g in (0, c*a*a/4):
            small = 3*b*c/a - 6*b*g/a**3
            self.assertAlmostEqual(reaction(b, c, clearance=g) / small, 1, 8)
        c = 0.6
        free = c*a*a / (1 + np.sqrt(1-(c*a)**2))
        self.assertEqual(reaction(b, c, clearance=free*1.001), 0)
        self.assertGreater(reaction(b, c, clearance=free*0.999), 0)

    def test_independent_arclength_shoot(self):
        # Solve an IVP in arclength, using the predicted force but no guide quadrature.
        for a, b, c, g in [(0.25, 0.8, 0.5, 0.), (0.29, 1.1, 1.3, 0.01)]:
            load = reaction(b, c, 2*a, g)
            self.assertAlmostEqual(load, reaction(b, c, 2*a, g, order=32), 11)
            def ode(s, u):
                x, y, theta = u
                return np.cos(theta), np.sin(theta), c-load*(a-x)/(2*b)
            sol = solve_ivp(ode, (0, 0.4), np.zeros(3), method="DOP853",
                            events=lambda s, u: u[0]-a, rtol=1e-12, atol=1e-14)
            self.assertAlmostEqual(sol.y_events[0][0, 1], g, 11)

    def test_timing_and_matching(self):
        for group in GROUPS:
            out = peak(group)
            ages = np.linspace(0, .30, 1001)
            b, c = state(group, ages)
            values = reaction(b, c) * F0 * 1e6
            self.assertAlmostEqual(out["guide_uN"], float(np.max(values)), places=5)
        for group in ("straight", "symmetric"):
            self.assertEqual(peak(group)["guide_uN"], 0)
        self.assertLess(peak("bilayer")["guide_uN"], peak("fixed")["guide_uN"])
        self.assertAlmostEqual(peak("bilayer", 80.)["guide_uN"],
                               peak("fixed")["guide_uN"], places=8)

    def test_shape_and_coverage(self):
        n = 500
        s = (np.arange(n)+0.5)/n
        _, c = state("fixed", 0.3)
        np.testing.assert_allclose(angles("fixed", 0.3, n, clearance=0.025), c*s, atol=1e-11)
        th = angles("fixed", 0.3, n)
        self.assertAlmostEqual(th[0], c*s[0], 11)
        self.assertAlmostEqual(th[-1]-th[-2], c/n, 11)
        self.assertLess(th[-1], 0.9*c)
        np.testing.assert_allclose(angles("bilayer", np.inf, n), th, atol=1e-11)
        with self.assertRaises(ValueError):
            reaction(1, .6, span=.60)


if __name__ == "__main__":
    unittest.main()
