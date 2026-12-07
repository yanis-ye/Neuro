"""Independent limiting cases and published benchmark identities."""

import math
import unittest

import numpy as np

from mechanics_benchmarks.run import (gel_benchmark, gel_energy, gel_stationarity,
                                       magnetic_bvp, magnetic_quadrature, timoshenko_curvature)
from swelling_shape.model import laminate_response


class LiteratureBenchmarks(unittest.TestCase):
    def test_zero_and_small_field_cantilever(self):
        zero, _ = magnetic_bvp(0.)
        self.assertEqual(zero["theta_tip_rad"], 0.)
        self.assertEqual(zero["y_over_L"], 0.)
        self.assertAlmostEqual(zero["x_over_L"], 1.)
        load = 1e-4
        result, _ = magnetic_bvp(load)
        self.assertAlmostEqual(result["theta_tip_rad"], load/2, delta=1e-11)
        self.assertAlmostEqual(result["y_over_L"], load/3, delta=1e-11)

    def test_nonlinear_bvp_matches_first_integral(self):
        for load in (.05, .2, 1., 2., 5.):
            bvp, solution = magnetic_bvp(load)
            integral = magnetic_quadrature(load)
            for key in ("theta_tip_rad", "y_over_L", "x_over_L"):
                self.assertAlmostEqual(bvp[key], integral[key], delta=2e-8)
            theta, derivative = solution.sol(np.linspace(0, 1, 100))
            residual = derivative**2-2*load*(math.sin(bvp["theta_tip_rad"])-np.sin(theta))
            self.assertLess(np.max(abs(residual)), 2e-7)

    def test_timoshenko_matches_unequal_layer_balance(self):
        for m in (.1, 1., 10.):
            for n in (1e-4, .01, 1., 100.):
                for strain in (-.02, 0., .02):
                    reference = timoshenko_curvature(10, 10*m, 100, 100*n, strain)
                    actual = laminate_response(10, 10*m, 100, 100*n, strain)[1]
                    self.assertAlmostEqual(actual, reference, delta=1e-12)
        self.assertAlmostEqual(timoshenko_curvature(10, 10, 1, 1, .02), 3*.02/(4*.01))

    def test_hong_published_free_swelling_is_stable(self):
        result = gel_benchmark()
        self.assertAlmostEqual(result["stretch"], 3.215, delta=.0005)
        self.assertGreater(result["energy_second_derivative"], 0.)
        self.assertLess(result["minimizer_relative_J_difference"], 1e-6)
        self.assertLess(abs(result["existing_model_residual_infinite_chain"]), 1e-12)

    def test_gel_stationarity_is_an_independent_energy_derivative(self):
        for j in (1.2, 3., 15., 33., 100.):
            derivative = np.imag(gel_energy(j+1e-20j))/1e-20
            self.assertAlmostEqual(derivative, gel_stationarity(j), places=12)

    def test_invalid_benchmark_inputs(self):
        for function in (magnetic_bvp, magnetic_quadrature):
            with self.assertRaises(ValueError):
                function(-1.)
        with self.assertRaises(ValueError):
            timoshenko_curvature(0, 10, 1, 1, .02)


if __name__ == "__main__":
    unittest.main()
