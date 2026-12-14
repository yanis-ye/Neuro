"""Section checks against direct radial integration and equilibrium limits."""
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import erfc

import section as sec


class SectionTests(unittest.TestCase):
    def test_scales_and_limits(self):
        self.assertAlmostEqual(sec.FIELD * sec.M * np.pi * sec.R**2, sec.F0)
        self.assertAlmostEqual(sec.AREA, .8**2 - .1**2)
        self.assertAlmostEqual(sec.uptake(1.), .5)
        b, c = sec.state("bilayer", np.array([0., 1., np.inf]))
        np.testing.assert_allclose(b, [1.1187263, .9711263, .8235263], atol=1e-12)
        self.assertEqual(c[0], 0.)
        self.assertAlmostEqual(c[-1], 8 * 13 * .7 * sec.EPS * (1 - .8**3)
                               / (3 * np.pi * .8235263))
        self.assertAlmostEqual(sec.axial_strain(np.inf), .7 * sec.EPS * .18 / .95663)

    def test_controls(self):
        ages = np.array([[0., .5], [2., np.inf]])
        for wet, eps in [(.7, .11), (.55, .08)]:
            b, c = sec.state("bilayer", ages, eps=eps, wet=wet)
            for group, target_b, target_c in (
                ("straight", b[-1, -1], 0.), ("fixed", b[-1, -1], c[-1, -1]),
                ("symmetric", b, 0.),
            ):
                bi, ci = sec.state(group, ages, eps=eps, wet=wet)
                self.assertEqual(bi.shape, ages.shape)
                self.assertEqual(ci.shape, ages.shape)
                np.testing.assert_allclose(bi, target_b)
                np.testing.assert_allclose(ci, target_c)
        self.assertEqual(sec.state("bilayer", 1., eps=0.)[1], 0.)
        self.assertEqual(sec.state("bilayer", 1., eps=-.11)[1],
                         -sec.state("bilayer", 1., eps=.11)[1])

    def test_independent_radial_quadrature(self):
        # z is distance from the bath in coating thicknesses.
        lam = (np.arange(100) + .5) * np.pi
        for u in (1e-8, .004999, .005, .1, 1.):
            def hydration(z):
                if u < .005:
                    return erfc(z / (2 * np.sqrt(u)))
                return 1 - np.sum(2 * np.sin(lam * z) * np.exp(-lam**2 * u) / lam)

            def integral(n):
                return quad(lambda z: hydration(z) * (1 - .2*z)**n, 0, 1,
                            points=[min(1., 14*np.sqrt(u))], epsabs=1e-14)[0]

            age = u / sec.T50
            eta = 1.2 - .5 * integral(0)
            b, c = sec.state("bilayer", age)
            self.assertAlmostEqual(b, .4102463 + .5904 * eta, places=12)
            self.assertAlmostEqual(c, 8 * 13 * eta * sec.EPS * .2 * integral(2)
                                   / (np.pi * b), places=12)
            self.assertAlmostEqual(sec.axial_strain(age), eta * sec.EPS * .2 * integral(1)
                                   / (.70463 + .36 * eta), places=12)

    def test_invalid_inputs(self):
        for age in (-1., np.nan):
            with self.assertRaises(ValueError):
                sec.state("fixed", age)
        with self.assertRaises(ValueError):
            sec.state("unknown", 1.)
        with self.assertRaises(ValueError):
            sec.state("bilayer", 1., wet=0.)

    def test_free_arc_thresholds(self):
        # Roots rounded to the precision quoted in section.md.
        for y, age, eps in [(.20, 2.2050, .088597), (.24, 5.9405, .106988)]:
            for c in (sec.state("bilayer", age)[1],
                      sec.state("bilayer", np.inf, eps=eps)[1]):
                self.assertAlmostEqual((1 - np.cos(c))/c, y, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
