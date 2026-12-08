"""Independent identities and stochastic checks for the first-moment model."""

import math
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from first_moment.model import lateral_budget, noise_budget
from inverse_design.model import EDGES, free_weights
from magnetic_selection.study import small_slope_response
from inverse_design.model import Scenarios, fast_margins, reaches_target
from exit_geometry import lateral_position
from magnetic_selection.scaling import Section, magnetic_response, curvature_groups
from magnetic_selection.scaling import noise_budget as magnetic_noise


class FirstMomentTests(unittest.TestCase):
    def test_uniform_curvature_and_pose(self):
        result = lateral_budget(1.2, .11, offset_mm=.02, yaw_deg=2, roll_deg=30)
        expected = .02+1.2*math.tan(math.radians(2))+.11*1.2**2/2*math.cos(math.radians(30))
        self.assertAlmostEqual(result["total_mm"], expected, places=14)

    def test_zero_and_superposition(self):
        self.assertEqual(lateral_budget(1.)["total_mm"], 0.)
        kw = dict(edges_mm=[0., .3, .9, 1.4], stiffness_N_m2=[6e-12, 6.3e-12, 7e-12])
        k, sw, q = [.1, -.2, .04], [.01, .03, -.02], [2e-7, -1e-7, 0.]
        both = lateral_budget(1.2, k, swelling_per_mm=sw, magnetic_N=q, **kw)
        separate = sum(lateral_budget(1.2, **params, **kw)["total_mm"] for params in (
            dict(curvature_per_mm=k), dict(swelling_per_mm=sw), dict(magnetic_N=q)))
        self.assertAlmostEqual(both["total_mm"], separate, places=14)

    def test_piecewise_profile_matches_existing_inverse_model(self):
        profile = np.array([.14, .14, .08, -.14, -.14])
        for length in (.162, 1.45, 2.5, 6.6):
            got = lateral_budget(length, profile, edges_mm=EDGES)["total_mm"]
            self.assertAlmostEqual(got, free_weights(length)@profile, places=14)

    def test_full_length_magnetic_couple(self):
        length, ei, torque = 1.3, 6.4e-12, 2.5e-7
        got = lateral_budget(length, magnetic_N=torque, stiffness_N_m2=ei)
        self.assertAlmostEqual(got["magnetic_mm"], torque*length**3/(3*ei*1e6), places=14)
        self.assertAlmostEqual(got["tip_slope"], torque*length**2/(2*ei*1e6), places=14)

    def test_nonuniform_magnet_matches_existing_beam_in_opposite_coordinates(self):
        x = np.array([0., .3, .7, 1.4])
        ei = np.array([6e-12, 6.3e-12, 8e-12])
        q = np.array([0., 2e-7, -1e-7])
        angle, y = small_slope_response(x, ei, q)
        got = lateral_budget(1.4, edges_mm=1.4-x[::-1], magnetic_N=q[::-1],
                             stiffness_N_m2=ei[::-1])
        self.assertAlmostEqual(got["total_mm"], y[-1], places=14)
        self.assertAlmostEqual(got["tip_slope"], angle[-1], places=14)

    def test_independent_ode_for_a_distal_coating(self):
        length, coat, q, ei = 1.5, .8, 2.5e-7, 6.4e-12
        def equation(x, state):
            return [state[1], q*min(length-x, coat)/(ei*1e6)]
        ode = solve_ivp(equation, (0, length), [0., 0.], rtol=1e-11, atol=1e-13,
                        max_step=.002)
        got = lateral_budget(length, edges_mm=[0., coat, length],
                             magnetic_N=[q, 0.], stiffness_N_m2=ei)
        self.assertAlmostEqual(got["total_mm"], ode.y[0, -1], delta=1e-10)

    def test_common_model_matches_finite_laminate_magnetic_scaling(self):
        section = Section()
        for length in (.162, .5, 1., 1.5, 2.5):
            edges = [0., length] if length <= 1 else [0., 1., length]
            rigidity = [section.rigidity()] if length <= 1 else [section.rigidity(), section.rigidity(False)]
            torque = [section.torque_density(20.)] if length <= 1 else [section.torque_density(20.), 0.]
            got = lateral_budget(length, edges_mm=edges, magnetic_N=torque, stiffness_N_m2=rigidity)
            self.assertAlmostEqual(got["total_mm"], magnetic_response(length)[0], places=14)

    def test_common_noise_matches_magnetic_table_without_roll(self):
        for group in curvature_groups().values():
            for length in (.162, .5, 1., 1.5, 2.):
                common = noise_budget(length, group["mean_curvature_per_mm"]*length**2/2,
                                      offset_sd_mm=.010, yaw_sd_deg=1.1,
                                      curvature_cv=group["curvature_cv"])
                independent, _ = magnetic_noise(length, group["sd_curvature_per_mm"])
                self.assertAlmostEqual(common["sigma_mm"], independent, places=14)

    def test_roll_variance_is_not_zero_at_zero_mean_roll(self):
        got = noise_budget(1., .06, roll_sd_deg=18.)
        self.assertGreater(got["contributions_mm2"]["roll"], 0.)
        self.assertLess(got["mean_shape_mm"], .06)
        self.assertEqual(noise_budget(1., .06)["sigma_mm"], 0.)

    def test_gaussian_moments_match_monte_carlo(self):
        rng = np.random.default_rng(120601)
        n = 250000
        c, sw, cv, swcv, m, mcv = .1, .02, .16, .10, .015, .2
        phi = np.deg2rad(rng.normal(12., 18., n))
        samples = ((c*(1+cv*rng.normal(size=n))+sw*(1+swcv*rng.normal(size=n)))*np.cos(phi)
                   + m*(1+mcv*rng.normal(size=n)))
        got = noise_budget(1., c, curvature_cv=cv, roll_sd_deg=18., roll_mean_deg=12.,
                           swelling_moment_mm=sw, swelling_cv=swcv,
                           magnetic_moment_mm=m, magnetic_cv=mcv)
        self.assertAlmostEqual(samples.mean(), got["mean_shape_mm"], delta=1e-4)
        self.assertAlmostEqual(samples.var(), got["variance_mm2"], delta=3e-6)

    def test_pose_covariance_can_cancel(self):
        sd = .01
        got = noise_budget(1., 0., offset_sd_mm=sd, yaw_sd_deg=math.degrees(sd),
                           offset_yaw_correlation=-1.)
        self.assertAlmostEqual(got["variance_mm2"], 0., places=18)

    def test_inclined_arc_curvature_has_secant_cubed_factor(self):
        yaw, curvature, distance = math.atan(.4), .1, 1e-3
        exact = lateral_position(distance, curvature, yaw, 0.)
        projected_curvature = 2*(exact-distance*math.tan(yaw))/distance**2
        self.assertAlmostEqual(projected_curvature, curvature/math.cos(yaw)**3, delta=1e-5)

    def test_uniform_curvature_can_follow_a_biased_two_stage_route(self):
        # Regression for the plan's overly broad "sign change is necessary" claim.
        scenario = Scenarios(np.array([1.55]), np.deg2rad([1.1]), np.array([.025]),
                             np.zeros(1), np.zeros(1))
        first, second = fast_margins(np.full(5, .015), scenario, 0.)
        self.assertTrue(reaches_target(first, second)[0])
        self.assertAlmostEqual(second[0], -.003125, places=10)

    def test_reject_invalid_inputs(self):
        for params in (dict(length_mm=0), dict(length_mm=1, edges_mm=[0, .5]),
                       dict(length_mm=1, stiffness_N_m2=0),
                       dict(length_mm=1, curvature_per_mm=math.nan),
                       dict(length_mm=1, edges_mm=[0., 1., .9])):
            with self.assertRaises(ValueError):
                lateral_budget(**params)
        with self.assertRaises(ValueError):
            noise_budget(1., .1, offset_yaw_correlation=1.1)


if __name__ == "__main__":
    unittest.main()
