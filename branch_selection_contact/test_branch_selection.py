"""Fast checks of the branch-selection model (about 10 s).

    python -B -m unittest -v test_branch_selection
"""

import importlib.util
import math
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from branch_rules import (GUIDE_THICKNESS_UM, GUIDE_WIDTH_UM, LUMEN_UM, carina_clearance,
                          catheter_boundary_roll, catheter_state, first_contact, lateral_at,
                          loose_offset, ribbon_clearance, three_point_exit_angle)
from contact_elastica import ContactElastica
from make_figures import p_mca, wilson, wrapped_mass
from validate_solver import design_radii
from y_channel import YChannel, free_arc


class Geometry(unittest.TestCase):
    def test_carina_closed_form(self):
        g = YChannel()
        bm, ba = math.radians(72.0), math.radians(27.0)
        x = 100 * (math.cos(ba) + math.cos(bm)) / math.sin(bm + ba)
        y = 100 * (math.sin(bm) - math.sin(ba)) / math.sin(bm + ba)
        np.testing.assert_allclose(g.carina, [x, y], atol=1e-9)
        self.assertAlmostEqual(y, 50.326, places=3)

    def test_corners_and_exit(self):
        g = YChannel()
        self.assertAlmostEqual(g.corner_mca[0], (-100 + 200 * math.cos(math.radians(72)))
                               / math.sin(math.radians(72)), places=9)
        self.assertAlmostEqual(g.corner_mca[1], 200.0)
        self.assertAlmostEqual(g.x_exit, g.corner_mca[0])     # P_L comes first
        self.assertAlmostEqual(YChannel(setback=750.0).carina_distance(),
                               g.carina_distance() + 750.0, places=9)

    def test_signed_distance(self):
        g = YChannel(setback=1000.0, catheter_lumen=False)
        x0 = g.x_exit
        self.assertAlmostEqual(float(g.signed_distance([x0 + 100, 150.0])), 50.0, places=9)
        self.assertLess(float(g.signed_distance([x0 + 100, 250.0])), 0)
        # Just beyond the carina apex, inside the solid wedge between the branches.
        self.assertLess(float(g.signed_distance(g.carina + [20.0, 0.0])), 0)
        self.assertEqual(g.branch_of(g.carina + 300 * g.u_mca), "MCA")
        self.assertEqual(g.branch_of(g.carina + 300 * g.u_aca), "ACA")


class Rules(unittest.TestCase):
    def test_lateral_at_matches_arc(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            d = rng.uniform(50, 2000)
            kappa = rng.uniform(-1 / 8000, 1 / 8000)
            alpha = math.radians(rng.uniform(-15, 15))
            e = rng.uniform(-95, 95)
            s = brentq(lambda s: free_arc(s, 0.0, e, alpha, kappa)[0] - d, 0, 3 * d)
            y = free_arc(s, 0.0, e, alpha, kappa)[1]
            self.assertAlmostEqual(float(lateral_at(d, kappa, alpha, e)), float(y), places=7)

    def test_clearance_sign_is_branch_of_free_arc(self):
        # Away from walls, the unloaded arc passes the carina on the side the sign says.
        g = YChannel()
        for e, a, side in ((95.0, 0.0, 1), (-95.0, 0.0, -1), (0.0, 0.3, 1), (0.0, -0.3, -1)):
            self.assertEqual(np.sign(float(carina_clearance(g, e, a, 1 / 8820))), side)

    def test_first_contact_is_on_the_arc(self):
        g = YChannel()
        fc = first_contact(g, [95.0, 0.0], [0.18, 0.0], [1 / 8820, 1 / 8820])
        for k in range(2):
            p = free_arc(fc["s"][k], g.x_exit, [95.0, 0.0][k], [0.18, 0.0][k], 1 / 8820)
            self.assertAlmostEqual(float(np.hypot(*(p - [fc["x"][k], fc["y"][k]]))), 0, places=6)
            self.assertAlmostEqual(float(g.signed_distance(p)), 5.0, places=4)

    def test_three_point_angle(self):
        # Exit tilt for the 190 um clearance of the 200 um lumen: T ~10.3, M ~7.2 deg.
        r = design_radii()
        self.assertAlmostEqual(math.degrees(three_point_exit_angle(190.0, 1 / r["T"])), 10.30, 1)
        self.assertAlmostEqual(math.degrees(three_point_exit_angle(190.0, 1 / r["M"])), 7.19, 1)

    def test_ribbon_clearance(self):
        # 10 um thick guide wire in the 200 um PE-8 lumen: the wider M wire has less room.
        self.assertAlmostEqual(2 * loose_offset("T"), 188.431, places=3)
        self.assertAlmostEqual(2 * loose_offset("M"), 175.405, places=3)
        self.assertAlmostEqual(ribbon_clearance(200.0, 0.0, 10.0), 190.0)
        r = design_radii()
        self.assertAlmostEqual(math.degrees(three_point_exit_angle(2 * loose_offset("T"),
                                                                   1 / r["T"])), 10.26, 2)
        self.assertAlmostEqual(math.degrees(three_point_exit_angle(2 * loose_offset("M"),
                                                                   1 / r["M"])), 6.91, 2)

    def test_matches_guide_slot_model(self):
        # Same closed forms as ../theory/guide_exit.py, when that folder is present.
        path = Path(__file__).resolve().parent.parent / "theory" / "guide_exit.py"
        if not path.exists():
            self.skipTest("../theory/guide_exit.py not present")
        spec = importlib.util.spec_from_file_location("guide_exit", path)
        ge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ge)
        r = design_radii()
        for d, w in GUIDE_WIDTH_UM.items():
            g = ribbon_clearance(LUMEN_UM, w, GUIDE_THICKNESS_UM)
            self.assertAlmostEqual(g, ge.ribbon_clearance(LUMEN_UM, w, GUIDE_THICKNESS_UM),
                                   places=9)
            pose = ge.exit_pose(r[d], g)
            self.assertEqual(pose["regime"], "four_point")
            self.assertAlmostEqual(pose["alpha"], float(three_point_exit_angle(g, 1 / r[d])),
                                   places=12)
            self.assertAlmostEqual(pose["e"], loose_offset(d), places=9)

    def test_catheter_boundary_roll(self):
        r = design_radii()
        for d in ("T", "M"):
            phi = catheter_boundary_roll(0.0, 1 / r[d], loose_offset(d))
            e, a = catheter_state(1 / r[d], phi, loose_offset(d))
            k = math.cos(math.radians(phi)) / r[d]
            self.assertAlmostEqual(float(carina_clearance(YChannel(), e, a, k)), 0.0, places=6)
        self.assertGreater(catheter_boundary_roll(0.0, 1 / r["T"], loose_offset("T")),
                           catheter_boundary_roll(0.0, 1 / r["M"], loose_offset("M")))

    def test_centred_exit_window(self):
        # With a centred exit, T can reach the MCA only once the arc can rise y_C
        # by the carina: d_C^2 - ... = 2 R y_C - y_C^2.
        r = design_radii()
        g = YChannel()
        y_c, d0 = g.carina[1], g.carina_distance()
        for d in ("T", "M"):
            d_min = math.sqrt(2 * r[d] * y_c - y_c ** 2) - d0
            self.assertTrue(math.isnan(catheter_boundary_roll(d_min - 5, 1 / r[d], 0.0)))
            self.assertTrue(math.isfinite(catheter_boundary_roll(d_min + 5, 1 / r[d], 0.0)))


class Statistics(unittest.TestCase):
    def test_wilson(self):
        np.testing.assert_allclose(wilson(4, 5), (0.3755, 0.9638), atol=1e-4)
        np.testing.assert_allclose(wilson(0, 11), (0.0, 0.2588), atol=1e-4)

    def test_roll_mass(self):
        self.assertAlmostEqual(wrapped_mass(90.0, 0.0, None), 0.5)
        self.assertAlmostEqual(wrapped_mass(180.0, 0.0, 30.0), 1.0, places=6)
        self.assertAlmostEqual(wrapped_mass(30.0, 0.0, 30.0), 0.6827, places=3)
        self.assertAlmostEqual(wrapped_mass(30.0, 180.0, 30.0), 2 * norm.sf(5.0), places=8)

    def test_uniform_roll_cannot_exceed_half(self):
        # Under uniform roll a design reaches the MCA for at most half the rolls.
        self.assertLessEqual(p_mca(8820.0, 0.0, 1e5), 0.5 + 1e-9)


class Solver(unittest.TestCase):
    def run_case(self, design, setback, e, alpha_deg, roll=0):
        g = YChannel(setback=setback)
        kappa = math.cos(math.radians(roll)) / design_radii()[design]
        sim = ContactElastica(g, kappa, e=e, alpha=math.radians(alpha_deg),
                              ds=5.0 if setback <= 500 else 10.0)
        return sim.feed()

    def test_catheter_at_junction(self):
        res = self.run_case("T", 0.0, 95.0, 10.3)
        self.assertEqual(res.outcome, "MCA")
        self.assertLess(res.max_violation, 0.05)            # penetration below the envelope
        self.assertEqual(self.run_case("T", 0.0, 0.0, 0.0).outcome, "ACA")

    def test_setback_separates_designs(self):
        self.assertEqual(self.run_case("T", 1000.0, 0.0, 0.0).outcome, "MCA")
        self.assertEqual(self.run_case("M", 1000.0, 0.0, 0.0).outcome, "ACA")

    def test_free_flight_matches_first_contact(self):
        g = YChannel()
        sim = ContactElastica(g, 1 / 8820, e=95.0, alpha=0.18)
        fc = first_contact(sim.g, 95.0, 0.18, 1 / 8820)
        self.assertAlmostEqual(sim.free_flight_length(step=0.25), float(fc["s"][0]), delta=0.3)

    def test_friction_needs_single_segment_feed(self):
        sim = ContactElastica(YChannel(), 1 / 8820, mu=0.5)
        with self.assertRaises(ValueError):
            sim.feed(push=2)


if __name__ == "__main__":
    unittest.main()
