"""Independent integral, dimensional and geometry tests for the scaling audit."""

import unittest

import numpy as np
from scipy.integrate import quad

from branch_selection.y_channel import channel_walls
from magnetic_selection.study import section_rigidity, small_slope_response
from magnetic_selection.scaling import (
    Section, magnetic_response, noise_budget, passive_first_wall, curvature_groups,
)


class ScalingTests(unittest.TestCase):
    def test_full_coating_closed_form_and_signed_field(self):
        sec = Section()
        self.assertAlmostEqual(sec.rigidity()/section_rigidity(25., True), 1., places=14)
        for L in (.162, .5, 1.):
            q, ei = sec.torque_density(20), sec.rigidity()*1e6
            y, theta, lam = magnetic_response(L)
            self.assertAlmostEqual(y, q*L**3/(3*ei), places=14)
            self.assertAlmostEqual(theta, q*L**2/(2*ei), places=14)
            self.assertAlmostEqual(lam, 2*theta, places=14)
            np.testing.assert_allclose(magnetic_response(L, -20), [-y, -theta, -lam])

    def test_piecewise_solution_matches_independent_quadrature(self):
        sec = Section()
        for L in (.3, 1., 1.4, 2.5):
            a, q = min(L, 1), sec.torque_density(20)
            def kappa(r):
                return q*min(r, a)/(sec.rigidity(r<a)*1e6)
            theta = quad(kappa, 0, L, points=[a] if a<L else None, epsabs=1e-13)[0]
            y = quad(lambda r:r*kappa(r), 0, L, points=[a] if a<L else None, epsabs=1e-13)[0]
            np.testing.assert_allclose(magnetic_response(L)[:2], (y, theta), rtol=2e-13)

    def test_piecewise_solution_matches_existing_beam_integrator(self):
        sec = Section()
        for L in (.162, .6, 1.0, 1.63, 2.4):
            x = np.unique(np.r_[np.linspace(0,L,21), max(0.,L-1.)])
            coated = L-(x[1:]+x[:-1])/2 < 1
            ei = np.where(coated, sec.rigidity(), sec.rigidity(False))
            angle, y = small_slope_response(x, ei, coated*sec.torque_density(20))
            np.testing.assert_allclose(magnetic_response(L)[:2], (y[-1], angle[-1]), rtol=2e-13)

    def test_coating_boundary_is_continuous_and_long_length_quadratic(self):
        eps = 1e-7
        left, right = magnetic_response(1-eps)[0], magnetic_response(1+eps)[0]
        self.assertLess(abs(right-left), 1e-8)
        y2, y3, y4 = [magnetic_response(L)[0] for L in (2, 3, 4)]
        expected = Section().torque_density(20)/(2*Section().rigidity(False)*1e6)
        self.assertAlmostEqual((y3-y2)/5, expected, places=14)
        self.assertAlmostEqual((y4-y3)/7, expected, places=14)

    def test_width_cancellation_and_complete_tenfold_similarity(self):
        for L in (.162, 1.5):
            base = magnetic_response(L)
            np.testing.assert_allclose(base, magnetic_response(L, section=Section(width_um=75)), rtol=2e-14)
            scale = Section(width_um=250, substrate_um=100, magnetic_um=50)
            y, angle, lam = magnetic_response(10*L, magnet_length_mm=10, section=scale)
            np.testing.assert_allclose((y/10, angle, lam), base, rtol=2e-14)

    def test_passive_wall_onset_uses_fork_geometry_not_straight_pipe(self):
        for group in curvature_groups().values():
            k = group["mean_curvature_per_mm"]
            result = passive_first_wall(k)
            L, D = result["axial_L_mm"], result["setback_D_mm"]
            x = np.unique(np.r_[np.linspace(0, L, 3000), D])
            y = k*x*x/(1+np.sqrt(1-(k*x)**2))
            lo, hi, *_ = channel_walls(x, D)
            self.assertAlmostEqual(float(np.min(hi-y)), 0., places=12)
            self.assertGreaterEqual(float(np.min(y-lo)), 0.)
            self.assertGreater(L, result["straight_parent_contact_x_mm"])

    def test_noise_uses_curvature_sd_and_independent_variances(self):
        sigma, terms = noise_budget(2., .01, offset_sd_mm=.003, yaw_sd_deg=0)
        self.assertAlmostEqual(sigma**2, .003**2+.02**2, places=14)
        self.assertAlmostEqual(float(sum(terms)), sigma**2, places=14)
        for bad in (0., -1., float("nan")):
            with self.assertRaises(ValueError):
                magnetic_response(bad)


if __name__ == "__main__":
    unittest.main()
