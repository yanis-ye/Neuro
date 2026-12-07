"""Independent geometry/domain and deterministic robustness checks for Q1/Q2."""

import math
import unittest

import numpy as np
from scipy.optimize import brentq

from branch_selection.contact_elastica import solve_elastica
from branch_selection.y_channel import channel_walls
from setback_design.model import (
    critical_setback, maximum_radius, projected_tip, pose_critical_setback,
    bounded_tip_interval, upper_roll_interval, s6_groups, specimen_interval,
    equal_margin_optimum, gaussian_tolerance,
    passive_contact_setback, pose_tolerance_limit,
)


class SetbackRules(unittest.TestCase):
    def test_threshold_against_parametric_circle_and_inverse(self):
        for radius in (.30, 8.82, 18.10, 30.):
            theta=math.acos(1-.05/radius)
            reference=radius*math.sin(theta)-.162
            self.assertAlmostEqual(critical_setback(radius),reference,places=12)
            D=critical_setback(radius)
            if D>=0:
                self.assertAlmostEqual(maximum_radius(D),radius,places=12)
                self.assertAlmostEqual(projected_tip(D,1/radius),.050,places=12)

    def test_domain_excludes_backward_branch_and_too_tight_arc(self):
        for radius in (.02,.05):
            with self.assertRaises(ValueError):
                critical_setback(radius)
        with self.assertRaises(ValueError):
            maximum_radius(0.,a_mm=.20,d0_mm=.162)
        with self.assertRaises(ValueError):
            projected_tip(0.,10.)
        self.assertLess(critical_setback(.10),0.)
        # The inverse radius is not a license to use every smaller radius.
        self.assertLess(.10,maximum_radius(0.))

    def test_pose_crossing_against_parametric_circle(self):
        for yaw in (-2.,0.,2.):
            for roll in (0.,30.):
                radius,offset=8.7,.003
                D=pose_critical_setback(radius,yaw_deg=yaw,offset_mm=offset,roll_deg=roll)
                eff=radius/math.cos(math.radians(roll))
                psi=math.radians(yaw)
                theta=math.acos(math.cos(psi)-(.05-offset)/eff)
                self.assertAlmostEqual(D+.162,eff*(math.sin(theta)-math.sin(psi)),places=12)
                self.assertAlmostEqual(projected_tip(D,1/radius,yaw_deg=yaw,
                                                    offset_mm=offset,roll_deg=roll),.05,places=12)

    def test_deterministic_corners_bound_brute_pose_grid(self):
        for D in (.8,1.1):
            low,high=bounded_tip_interval(D,.12,offset_bound_mm=.005,yaw_bound_deg=.4,roll_bound_deg=30.)
            values=[projected_tip(D,.12,offset_mm=e,yaw_deg=yaw,roll_deg=roll)
                    for e in np.linspace(-.005,.005,5)
                    for yaw in np.linspace(-.4,.4,11)
                    for roll in np.linspace(-30,30,13)]
            self.assertAlmostEqual(low,min(values),places=13)
            self.assertAlmostEqual(high,max(values),places=13)

    def test_roll_interval_has_forward_limit_for_tight_radius(self):
        interval=upper_roll_interval(.10,0.)
        self.assertGreater(interval["min_abs_roll_deg"],0.)
        middle=(interval["min_abs_roll_deg"]+interval["max_abs_roll_deg"])/2
        self.assertGreater(projected_tip(0.,10.,roll_deg=middle),.05)
        self.assertFalse(interval["min_included"])
        self.assertIsNone(upper_roll_interval(20.,.5))

    def test_s6_uses_curvature_cv_not_radius_cv(self):
        groups=s6_groups()
        self.assertEqual([groups[n]["n"] for n in ("T","M")],[20,20])
        self.assertAlmostEqual(groups["M"]["curvature_cv"],.1978865615663579,places=12)
        self.assertGreater(groups["M"]["radius_cv"],.24)
        self.assertLess(groups["M"]["radius_of_mean_curvature_mm"],groups["M"]["mean_radius_mm"])

    def test_specimen_interval_guarantees_every_bounded_case(self):
        groups=s6_groups()
        opts=dict(offset_bound_mm=.002,yaw_bound_deg=.1,roll_bound_deg=10.)
        interval=specimen_interval(groups,**opts)
        self.assertTrue(interval["nonempty"])
        self.assertTrue(interval["wall_certified_for_entire_interval"])
        D=(interval["lower_D_mm"]+interval["upper_D_mm"])/2
        for name,g in groups.items():
            for radius in g["radii_mm"]:
                low,high=bounded_tip_interval(D,1/radius,**opts)
                if name=="T":
                    self.assertGreater(low,.05)
                else:
                    self.assertLess(high,.05)
        self.assertFalse(specimen_interval(groups,yaw_bound_deg=1.)["nonempty"])

    def test_tolerance_limits_invert_the_pose_boxes(self):
        groups=s6_groups()
        alone=pose_tolerance_limit(groups,"offset")
        # With offset alone, the window closes when the bound equals the best worst-specimen margin.
        weakest=equal_margin_optimum(max(groups["T"]["radii_mm"]),min(groups["M"]["radii_mm"]))
        self.assertAlmostEqual(alone["limit"]*1e3,weakest["minimum_margin_um"],places=6)
        self.assertAlmostEqual(alone["collapse_D_mm"],weakest["setback_mm"],places=5)
        for axis,fixed in (("yaw",{}),("roll",{}),("offset",dict(yaw_bound_deg=.1,roll_bound_deg=10.))):
            found=pose_tolerance_limit(groups,axis,**fixed)
            key=dict(offset="offset_bound_mm",yaw="yaw_bound_deg",roll="roll_bound_deg")[axis]
            inside=specimen_interval(groups,**{**fixed,key:.999*found["limit"]})
            outside=specimen_interval(groups,**{**fixed,key:1.001*found["limit"]})
            self.assertTrue(inside["nonempty"])
            self.assertFalse(outside["nonempty"])
        # The published box rows must agree with the inverted limit.
        combined=pose_tolerance_limit(groups,"offset",yaw_bound_deg=.1,roll_bound_deg=10.)["limit"]
        self.assertGreater(combined,.002)
        self.assertLess(combined,.005)

    def test_splitter_interval_does_not_imply_wall_clearance(self):
        groups={"T":{"radii_mm":[1.]},"M":{"radii_mm":[100.]}}
        interval=specimen_interval(groups)
        self.assertTrue(interval["nonempty"])
        self.assertFalse(interval["wall_certified_for_entire_interval"])
        self.assertEqual(interval["interval_kind"],"splitter_sign_and_forward_arc_only")
        D=.7
        self.assertLess(interval["lower_D_mm"],D)
        self.assertGreater(interval["upper_D_mm"],D)
        y=projected_tip(D,1.)
        _,upper,*_=channel_walls(np.asarray(D+.162),D)
        self.assertGreater(y-float(upper),.24)

    def test_s6_wall_certificate_against_centerline_and_pose_sweeps(self):
        groups=s6_groups()
        for e,yaw,roll in ((0.,0.,0.),(.002,.1,10.),(0.,.2,0.)):
            interval=specimen_interval(groups,offset_bound_mm=e,yaw_bound_deg=yaw,roll_bound_deg=roll)
            self.assertTrue(interval["wall_certified_for_entire_interval"])
            certified=interval["wall_certificate_margin_mm"]
            self.assertGreater(certified,0.)
            for D in np.linspace(interval["lower_D_mm"],interval["upper_D_mm"],5):
                x=np.unique(np.r_[np.linspace(0,D+.162,201),D])
                lower,upper,*_=channel_walls(x,D)
                for group in groups.values():
                    for radius in group["radii_mm"]:
                        for ee,pp,rr in ((-e,-yaw,roll),(e,yaw,0.)):
                            k=math.cos(math.radians(rr))/radius
                            p=math.radians(pp)
                            sintip=math.sin(p)+k*x
                            yy=ee+x*(math.sin(p)+sintip)/(math.cos(p)+np.sqrt(1-sintip*sintip))
                            self.assertGreaterEqual(float(np.min(yy-lower)),certified-1e-12)
                            self.assertGreaterEqual(float(np.min(upper-yy)),certified-1e-12)

    def test_equal_margin_is_local_maximin_and_not_probability_claim(self):
        rt,rm=8.82,18.10
        result=equal_margin_optimum(rt,rm)
        D=result["setback_mm"]
        margin=lambda d:min(projected_tip(d,1/rt)-.05,.05-projected_tip(d,1/rm))
        self.assertAlmostEqual(margin(D)*1e3,result["minimum_margin_um"],places=12)
        self.assertGreater(margin(D),margin(D-.01))
        self.assertGreater(margin(D),margin(D+.01))
        self.assertLess(abs(D-equal_margin_optimum(rt,rm,linear=True)["setback_mm"]),.002)
        for level,lower in ((.90,.80),(.95,.90)):
            tol=gaussian_tolerance(D,s6_groups(),marginal_level=level)
            self.assertAlmostEqual(tol["joint_lower_bound_without_independence"],lower)
            self.assertIsNotNone(tol["yaw_sd_limit_deg"])

    def test_nonlinear_free_arc_refines_toward_exact_axial_boundary(self):
        radius=8.7
        D=critical_setback(radius)+.01
        L=D+.162
        errors=[]
        for n in (24,48):
            arc=radius*math.asin(L/radius)
            state=solve_elastica(arc,1/radius,6.25e-12,segments=n,
                                 walls=lambda x:channel_walls(x,D))
            self.assertTrue(state["converged"])
            self.assertFalse(state["wall_active"])
            errors.append(abs(state["y_mm"][-1]-projected_tip(D,1/radius)))
            self.assertLess(abs(state["x_mm"][-1]-L),2e-6)
        self.assertLess(errors[1],errors[0]/3)

    def test_wall_onset_matches_dense_free_arc_and_actual_fork(self):
        for radius in (5.,8.7,18.1):
            D=passive_contact_setback(radius)
            x=np.unique(np.r_[np.linspace(0,D+.162,4001),D])
            y=radius-np.sqrt(radius*radius-x*x)
            low,high,*_=channel_walls(x,D)
            self.assertAlmostEqual(float(np.min(high-y)),0.,places=11)
            self.assertGreater(float(np.min(y-low)),0.)


if __name__=="__main__":
    unittest.main()
