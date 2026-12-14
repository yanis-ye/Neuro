"""Independent limits and regression checks for the post-release equations."""
import unittest
import numpy as np
from mechanics import (Config, Rod, alignment, baseline, feasible, measure,
                       history, force, static, Y)
from section import state, F0


class Limits(unittest.TestCase):
    def test_strict_contact_and_inclusive_cap(self):
        self.assertFalse(feasible(.02, .02, .05, 1., 20.))
        self.assertTrue(feasible(.03, .02, .05, .95, 20.))
        self.assertFalse(feasible(.02001, .02, .04, .95, 20.))
        self.assertEqual(baseline(.18, .2, .4, 20), (0., .18))
        f, y = baseline(.25, .2, .45, 20)
        self.assertAlmostEqual(f, .1)
        self.assertAlmostEqual(y, .205)

    def test_small_angle_and_free_circle(self):
        b, c = .84, .0005
        f, _ = baseline(c/2, .0001, 1/(3*b), 20)
        for n in (16, 64):
            theta = static(n, b, c, .0001, 20)
            # Exact discrete compliance: h^2 sum d_i (n-i)^2 / b.
            fd, _ = baseline(c/2, .0001, (1/3+1/(6*n*n))/b, 20)
            self.assertLess(abs(20*(np.sin(theta).mean()-.0001)-fd), 1e-10)
            self.assertLess(abs(f-fd), .0003/n**2)
        b, c = state("fixed", 1)
        theta = static(32, b, c, .4, 20)
        np.testing.assert_allclose(theta, c*(np.arange(32)+.5)/32, atol=1e-11)

    def test_full_detachment_and_pulling_control(self):
        self.assertEqual(force(-.1, 20, True), 0.)
        self.assertEqual(force(-.1, 20, False), -2.)
        rod = Rod(12)
        cfg = Config("straight", 1., 20., n=12)
        sol = rod.integrate(np.zeros(12), history(cfg), .5, 20, amplitude=.04, omega=20)
        self.assertEqual(abs(sol.y).max(), 0.)
        rec = measure(sol, 0., .5, 20, True, .04, 20)
        self.assertEqual(rec["detached"], 1.)
        self.assertEqual(rec["peak_uN"], 0.)
        self.assertAlmostEqual(rec["gap_um"], 1560., places=4)

    def test_stiff_surface_newton_crossing(self):
        # A full Newton step on this case alternates between free and loaded states.
        b, c = state("fixed", np.inf)
        theta = static(32, b, c, .16, 60)
        self.assertGreater(np.sin(theta).mean(), .16)
        g = Rod(32).residual(theta, b, c, 60, .16, 0., 0., True)[0]
        self.assertLess(max(abs(g)), 1e-11)

    def test_matched_terminal_state(self):
        np.testing.assert_allclose(state("fixed", 0), state("bilayer", np.inf))
        a = static(32, *state("fixed", 0), Y, 20)
        b = static(32, *state("bilayer", np.inf), Y, 20)
        np.testing.assert_allclose(a, b)
        self.assertGreater((np.sin(a).mean()-Y)*20*F0, 0)

    def test_jacobian_both_branches(self):
        rod = Rod(10)
        th = np.linspace(.02, .5, 10)
        v = np.cos(np.arange(10))
        for y in (.1, .4):
            def term(theta, jac=False):
                return rod.rhs(theta, .86, .4, 20, y, .15, -.03, True, jac)
            diff = (term(th+1e-6*v)-term(th-1e-6*v))/2e-6
            np.testing.assert_allclose(term(th, True)@v, diff, rtol=2e-6, atol=2e-5)

    def test_prearrival_unreachable_and_matched(self):
        for cfg, status in [(Config("fixed", .5, 20, t50=.45), "before_open"),
                            (Config("straight", 1., 20, cap_mT=.4), "unreached"),
                            (Config("bilayer", .5, 20), "matched")]:
            row, theta = alignment(cfg)
            self.assertEqual(row["status"], status)
            if status == "matched":
                self.assertLess(abs(row["error_um"]), .001)
                self.assertAlmostEqual(np.sin(theta).mean(), Y+cfg.preload, places=7)
            else:
                self.assertIsNone(theta)

    def test_dissipation_without_forcing(self):
        r = Rod(16)
        cfg = Config("fixed", 1., 20., n=16)
        b, c = state("fixed", 0)
        sol = r.integrate(np.zeros(16), history(cfg), 1., 20)
        dth = np.diff(sol.y, axis=0, prepend=np.zeros_like(sol.y[:1]))
        en = .5*b*np.sum((dth-r.d[:, None]*c)**2/r.d[:, None], axis=0)
        en += 10*np.maximum(0, np.sin(sol.y).mean(axis=0)-Y)**2
        self.assertLess(np.diff(en).max(), 1e-9)
        np.testing.assert_allclose(sol.y[:, -1], static(16, b, c, Y, 20), atol=1e-7)

    def test_history_interpolation(self):
        cfg = Config("bilayer", .5, 20)
        prop = history(cfg)
        for t in np.geomspace(.0001, 100, 25):
            np.testing.assert_allclose(prop(t), state("bilayer", .5+t), atol=1e-9, rtol=0)


if __name__ == "__main__":
    unittest.main()
