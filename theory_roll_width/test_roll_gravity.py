"""Checks for roll_gravity.py.  Run:  python -B -m unittest -v theory_roll_width.test_roll_gravity"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import roll_gravity as rg  # noqa: E402

DEG = math.pi / 180


class KinematicsTests(unittest.TestCase):
    def test_closed_form_helix_matches_frame_integration(self):
        rng = np.random.default_rng(3)
        for _ in range(12):
            kappa = rng.uniform(1 / 300, 1 / 60)
            twist = rng.uniform(-0.02, 0.02)
            frame = rg.rotation(*rng.uniform(-0.2, 0.2, 3))
            origin = rng.uniform(-0.3, 0.3, 3)

            def rhs(_, u):
                t, n, b = u[3:6], u[6:9], u[9:12]
                return np.concatenate([t, kappa * n, -kappa * t + twist * b, -twist * n])

            u0 = np.concatenate([origin, frame[:, 0], frame[:, 1], frame[:, 2]])
            sol = solve_ivp(rhs, (0, 15), u0, rtol=1e-12, atol=1e-13, dense_output=True)
            for s in (2.0, 7.5, 15.0):
                np.testing.assert_allclose(
                    rg.centreline(s, kappa, frame, origin, twist)[0], sol.sol(s)[:3], atol=1e-9)

    def test_planar_formula_is_the_existing_exit_model(self):
        from exit_geometry import lateral_position
        for yaw in (-2.0, 0.0, 1.5):
            for radius in (85, 185):
                self.assertAlmostEqual(rg.planar_y(10, 1 / radius, yaw * DEG),
                                       lateral_position(10, 1 / radius, yaw * DEG), places=12)

    def test_error_free_release_reproduces_the_planar_prediction(self):
        for strip in rg.RADII_MM:
            for yaw in rg.YAW_SETTINGS_DEG:
                r = rg.readout(rg.Release(rg.RADII_MM[strip], yaw_deg=yaw))
                self.assertLess(abs(r["res_y10"]), 3e-4)   # mm; 0.2 um bias of the quadratic yaw fit
                self.assertLess(abs(r["res_G"]), 1e-5)   # mm
                self.assertAlmostEqual(r["fitted_yaw_deg"], yaw, delta=2e-3)

    def test_roll_scales_the_bend_by_cos_and_lifts_it_by_sin(self):
        y_bend = rg.planar_y(10, 1 / 85, 0)
        for roll in (2, 5, 10):
            e = rg.effect("T", 0.0, roll_deg=roll)
            self.assertAlmostEqual(e["y10"], -1e3 * y_bend * (1 - math.cos(roll * DEG)), places=6)
            self.assertAlmostEqual(e["z10_um"], 1e3 * y_bend * math.sin(roll * DEG), places=6)

    def test_orders_of_yaw_roll_and_pitch(self):
        y_bend = rg.planar_y(10, 1 / 85, 0)
        h = 0.05
        yaw_slope = (rg.readout(rg.Release(85, yaw_deg=h))["y10"]
                     - rg.readout(rg.Release(85, yaw_deg=-h))["y10"]) / (2 * h * DEG)
        self.assertAlmostEqual(yaw_slope / 10, 1, delta=0.02)      # first order, ~d
        small = 0.5
        roll2 = 2 * rg.effect("T", 0.0, roll_deg=small)["y10"] / 1e3 / (small * DEG) ** 2
        pitch2 = 2 * rg.effect("T", 0.0, pitch_deg=small)["y10"] / 1e3 / (small * DEG) ** 2
        self.assertAlmostEqual(roll2 / y_bend, -1, delta=0.01)      # y'' = -y_bend
        self.assertAlmostEqual(pitch2 / (2 * y_bend), 1, delta=0.02)  # y'' = +2 y_bend
        self.assertAlmostEqual(rg.effect("T", 0.0, pitch_deg=2)["z10_um"],
                               1e4 * math.tan(2 * DEG), delta=0.5)

    def test_heave_is_invisible_to_a_telecentric_camera(self):
        e = rg.effect("T", 1.5, heave_mm=0.8)
        for key in ("y10", "G", "res_y10", "res_G"):
            self.assertAlmostEqual(e[key], 0.0, places=9)


class LimitTests(unittest.TestCase):
    def test_slot_roll_limit_fills_the_slot(self):
        for t_mm, clears in rg.SLOT_CLEARANCE_MM.items():
            for clear in clears:
                roll = rg.slot_roll_limit(clear, t_mm)
                self.assertAlmostEqual(rg.apparent_band_width(roll, t_mm), clear, places=10)

    def test_cantilever_formula_against_direct_integration(self):
        length, q, ei = 10.2, 4.9e-4, 3.0e-7
        s = np.linspace(0, length, 4001)
        curvature = q * ((length - s) * 1e-3) ** 2 / 2 / ei          # 1/m
        slope = np.concatenate([[0], np.cumsum((curvature[1:] + curvature[:-1]) / 2 * np.diff(s) * 1e-3)])
        defl = np.concatenate([[0], np.cumsum((slope[1:] + slope[:-1]) / 2 * np.diff(s) * 1e-3)])
        self.assertAlmostEqual(rg.cantilever_deflection(length, length, q, ei),
                               1e3 * defl[-1], delta=1e-9)

    def test_gravity_is_negligible_for_a_standing_strip(self):
        g = (0.10, *rg.MATERIALS["APET"])
        e = rg.effect("T", 0.0, gravity=g)
        self.assertLess(abs(e["y10"]), 1e-6)
        self.assertLess(abs(e["z10_um"]), 0.02)
        rolled = rg.effect("T", 0.0, roll_deg=5, gravity=g)["y10"] - rg.effect("T", 0.0, roll_deg=5)["y10"]
        self.assertLess(abs(rolled), 0.25)


if __name__ == "__main__":
    unittest.main()
