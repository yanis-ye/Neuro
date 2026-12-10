"""Acceptance checks against existing exact APIs and independent input artifacts."""

import csv
import math
from pathlib import Path
import unittest
import tempfile

import numpy as np

from setback_design.model import equal_margin_optimum,pose_tolerance_limit,s6_groups
from dimensionless_window.model import (
    small_slope,exact_pair,s6_pairs,relative_margin_deficit,relative_error_threshold,
    equal_margin_eps_upper,
)


class DimensionlessWindowTests(unittest.TestCase):
    def test_1_limiting_pair_margin_matches_linear_and_offset_inversion(self):
        pair=s6_pairs()["limiting"]
        rt,rm=pair["radius_T_mm"],pair["radius_M_mm"]
        groups=s6_groups()
        self.assertEqual(rt,max(groups["T"]["radii_mm"]))
        self.assertEqual(rm,min(groups["M"]["radii_mm"]))
        result=exact_pair(rt,rm)
        closed=small_slope(rt/rm,.05/rt,rt)
        reference=equal_margin_optimum(rt,rm,linear=True)
        self.assertAlmostEqual(closed["margin_um"],reference["minimum_margin_um"],delta=1e-9)
        self.assertAlmostEqual(closed["L_opt_mm"],reference["axial_L_mm"],delta=1e-12)
        self.assertAlmostEqual(closed["margin_um"],5.297,delta=.001)
        self.assertAlmostEqual(result["exact"]["minimum_margin_um"],5.319,delta=.001)
        offset=pose_tolerance_limit(groups,"offset")
        self.assertAlmostEqual(result["exact"]["minimum_margin_um"],offset["limit"]*1e3,delta=1e-9)
        self.assertAlmostEqual(result["pose"]["offset_alone_um"],offset["limit"]*1e3,delta=1e-9)
        self.assertTrue(result["baseline_wall_check"]["interior_optimum_before_first_contact"])

    def test_2_yaw_alone_closed_angle_matches_exact_within_half_percent(self):
        pair=s6_pairs()["limiting"]
        result=exact_pair(pair["radius_T_mm"],pair["radius_M_mm"])
        closed=result["small_slope"]["yaw_deg"]
        exact=result["pose"]["yaw_alone_deg"]
        self.assertAlmostEqual(closed,.2769,delta=.0001)
        self.assertAlmostEqual(exact,.2772,delta=.0001)
        self.assertLess(abs(closed-exact)/exact,.005)
        self.assertAlmostEqual(math.degrees(result["small_slope"]["yaw_rad"]),closed,places=13)

    def test_3_mean_radius_and_mean_curvature_are_distinct(self):
        expected={"mean_radius":(17.30,17.24),"mean_curvature":(16.57,16.51)}
        for name,(exact_expected,closed_expected) in expected.items():
            pair=s6_pairs()[name]
            result=exact_pair(pair["radius_T_mm"],pair["radius_M_mm"],include_pose=False)
            self.assertAlmostEqual(result["exact"]["minimum_margin_um"],exact_expected,delta=.005)
            self.assertAlmostEqual(result["small_slope"]["margin_um"],closed_expected,delta=.005)
        self.assertNotEqual(s6_pairs()["mean_radius"],s6_pairs()["mean_curvature"])

    def test_4_dense_dimensionless_grid_and_one_five_percent_thresholds(self):
        # 8,019 exact existing-solver evaluations, not a fitted error model.
        for c in np.linspace(.1,.99,81):
            for eps in np.linspace(.002,.1,99):
                reference=equal_margin_optimum(1.,1/c,a_mm=eps,d0_mm=0.)
                closed=small_slope(c,eps)["margin_um"]
                measured=(reference["minimum_margin_um"]-closed)/reference["minimum_margin_um"]
                self.assertGreater(measured,0.)
                self.assertLess(measured,eps)
                self.assertAlmostEqual(measured,relative_margin_deficit(c,eps),delta=2e-10)
        for c in (.1,.5,.808,.99):
            for target in (.01,.05):
                eps=relative_error_threshold(c,target)
                reference=equal_margin_optimum(1.,1/c,a_mm=eps,d0_mm=0.)["minimum_margin_um"]
                error=abs(reference-small_slope(c,eps)["margin_um"])/reference
                self.assertAlmostEqual(error,target,delta=1e-10)

    def test_5_d0_translation_a_scaling_and_existing_geometry_table(self):
        pair=s6_pairs()["limiting"]
        rt,rm=pair["radius_T_mm"],pair["radius_M_mm"]
        base=exact_pair(rt,rm,d0_mm=.162)
        for d0 in (.130,.162,.200):
            result=exact_pair(rt,rm,d0_mm=d0)
            delta=d0-.162
            self.assertAlmostEqual(result["exact"]["minimum_margin_um"],base["exact"]["minimum_margin_um"],delta=1e-10)
            self.assertAlmostEqual(result["pose"]["yaw_alone_deg"],base["pose"]["yaw_alone_deg"],delta=1e-10)
            self.assertAlmostEqual(result["window"]["physical_width_mm"],base["window"]["physical_width_mm"],delta=1e-11)
            for key in ("raw_lower_D_mm","raw_upper_D_mm","physical_lower_D_mm","physical_upper_D_mm"):
                self.assertAlmostEqual(result["window"][key],base["window"][key]-delta,delta=1e-11)
        one=small_slope(rt/rm,.05/rt,rt)
        two=small_slope(rt/rm,.10/rt,rt)
        self.assertAlmostEqual(two["margin_um"],2*one["margin_um"],delta=1e-12)
        self.assertAlmostEqual(two["yaw_rad"],math.sqrt(2)*one["yaw_rad"],delta=1e-12)
        path=Path(__file__).resolve().parents[1]/"setback_design/results/geometry_sensitivity.csv"
        pair=s6_pairs()["mean_curvature"]
        with path.open(encoding="utf-8-sig",newline="") as stream:
            for row in csv.DictReader(stream):
                result=exact_pair(pair["radius_T_mm"],pair["radius_M_mm"],
                                  a_mm=float(row["a_mm"]),d0_mm=float(row["d0_mm"]),include_pose=False)
                key="raw_lower_D_mm" if row["design"]=="T" else "raw_upper_D_mm"
                self.assertAlmostEqual(result["window"][key],float(row["Dstar_mm"]),delta=1e-12)

    def test_domain_and_negative_setback_do_not_silently_claim_physical_optimum(self):
        for c,eps in ((0.,.01),(1.,.01),(.5,0.),(.5,float("nan"))):
            with self.assertRaises(ValueError):small_slope(c,eps)
        with self.assertRaises(ValueError):exact_pair(1.,2.,a_mm=1.)
        with self.assertRaises(ValueError):exact_pair(1.,2.,a_mm=.9,include_pose=False)
        boundary=equal_margin_eps_upper(.5)
        with self.assertRaises(ValueError):exact_pair(1.,2.,a_mm=boundary,include_pose=False)
        self.assertGreater(exact_pair(1.,2.,a_mm=boundary-.01,d0_mm=0.,include_pose=False)
                           ["exact"]["minimum_margin_um"],0.)
        clipped=exact_pair(1.,2.,a_mm=.05,d0_mm=.4)
        self.assertLess(clipped["exact"]["setback_mm"],0.)
        self.assertFalse(clipped["interior_optimum_admissible"])
        self.assertTrue(clipped["window"]["clipped_at_zero"])
        self.assertEqual(clipped["window"]["physical_lower_D_mm"],0.)
        self.assertLess(clipped["window"]["physical_width_mm"],clipped["window"]["raw_width_mm"])
        self.assertFalse(clipped["baseline_wall_check"]["applicable"])
        self.assertLess(clipped["pose"]["offset_alone_um"],clipped["exact"]["minimum_margin_um"])

    def test_registered_comparison_detects_a_changed_new_module_csv(self):
        from research_plan.run_theory_stage import MODULES, TEST_MODULES
        from research_plan.compare_outputs import compare
        self.assertIn(("dimensionless_window.run", "dimensionless_window"), MODULES)
        self.assertIn("dimensionless_window.test_model", TEST_MODULES)
        folders=tuple(f"{folder}/results" for _,folder in MODULES)
        with tempfile.TemporaryDirectory(prefix="dimensionless_compare_") as temp:
            root=Path(temp)
            for name in ("reference", "candidate"):
                folder=root/name/"dimensionless_window/results"
                folder.mkdir(parents=True)
                (folder/"probe.csv").write_text("margin\n1.0\n",encoding="utf-8")
            report=compare(root/"reference",root/"candidate",folders=folders)
            self.assertEqual(len(report),1)
            self.assertTrue(report[0]["equal"])
            (root/"candidate/dimensionless_window/results/probe.csv").write_text(
                "margin\n2.0\n",encoding="utf-8")
            report=compare(root/"reference",root/"candidate",folders=folders)
            self.assertEqual(report[0]["path"],"dimensionless_window/results/probe.csv")
            self.assertFalse(report[0]["equal"])


if __name__=="__main__":
    unittest.main()
