"""Independent low-dimensional optima, exact geometry and dependence checks."""

import unittest

import numpy as np

from inverse_design.multistage import (GUARD_MM,cell_averages,corners,curvature_limit,exact_free_shape,
                                      free_at_station,guard_noise_scale,local_contact,material_grid,
                                      moment_matrix,noise_diagnostic,optimize,route,signed_margins,sign_changes)


class MultistageTests(unittest.TestCase):
    def test_two_variable_lp_matches_exhaustive_grid_and_analytic_optimum(self):
        edges=np.array([0.,1.,2.]);r=route([1.,1.4],[1,-1],ridges=[.03,-.03])
        result=optimize(r,edges,.2)
        grid=np.linspace(-.2,.2,101);profiles=np.stack(np.meshgrid(grid,grid),-1).reshape(-1,2)
        values=r.signs*(profiles@moment_matrix(r.lengths,edges).T-r.ridges)
        exhaustive=float(values.min(axis=1).max())
        self.assertAlmostEqual(result["margin"],exhaustive,places=12)
        self.assertAlmostEqual(result["margin"],.018,places=12)
        np.testing.assert_allclose(result["profile"],[.096,-.2],atol=1e-12)
        self.assertEqual(result["interior_count"],1)  # Not all curvature cells saturate.

    def test_guard_noise_scale_brackets_the_guard(self):
        edges=material_grid();bound=curvature_limit();r=route([1.2,1.8,2.5],[1,-1,1])
        found=guard_noise_scale(r,edges,bound)
        s=found["scale"]
        def margin(value):
            return optimize(r,edges,bound,corners(.1*value,.005*value,.5*value))["margin"]
        self.assertAlmostEqual(margin(s),GUARD_MM,places=9)
        self.assertGreater(margin(.99*s),GUARD_MM)
        self.assertLess(margin(1.01*s),GUARD_MM)
        self.assertAlmostEqual(found["offset_halfwidth_um"],5*s,places=9)
        self.assertAlmostEqual(found["yaw_halfwidth_deg"],.5*s,places=12)

    def test_weights_match_independent_piecewise_quadrature(self):
        edges=np.array([0.,.3,.8,1.4]);profile=np.array([.12,-.07,.03]);length=1.1
        manual=0.
        for lo,hi,k in zip(edges[:-1],edges[1:],profile):
            if lo<length:
                points=np.linspace(lo,min(hi,length),1001)
                manual+=np.trapezoid(k*points,points)
        self.assertAlmostEqual((moment_matrix([length],edges)@profile).item(),manual,places=12)

    def test_bounded_common_noise_and_neighbor_constraints_hold(self):
        r=route([1.2,1.8,2.5],[1,-1,1]);edges=material_grid()
        result=optimize(r,edges,.142,corners(.1,.005,.5),neighbor_gradient=.6)
        z=np.random.default_rng(42).uniform(-1,1,(300,3))
        for s,e,y in z:
            self.assertGreaterEqual(signed_margins(result["profile"],r,edges,(1+.1*s,.005*e,.5*y)).min(),result["margin"]-1e-10)
        centers=(edges[:-1]+edges[1:])/2
        self.assertTrue(np.all(abs(np.diff(result["profile"][result["used"]]))<=.6*np.diff(centers[result["used"]])+1e-10))

    def test_alternating_targets_do_not_necessitate_curvature_sign_changes(self):
        r=route([1.,1.5,2.],[1,-1,1],offsets=[0.,-.2,0.]);edges=material_grid()
        profile=np.full(len(edges)-1,.08)
        np.testing.assert_allclose(signed_margins(profile,r,edges),[.005,.075,.125],atol=1e-12)
        self.assertEqual(sign_changes(profile),0)

    def test_exact_constant_curvature_geometry_at_fixed_axial_station(self):
        edges=np.array([0.,2.]);profile=np.array([.2]);state=free_at_station(1.,edges,profile)
        self.assertAlmostEqual(state[-1,2],(1-np.sqrt(1-.2**2))/.2,places=11)
        self.assertAlmostEqual(state[-1,0],np.arcsin(.2)/.2,places=11)
        self.assertAlmostEqual(state[-1,1],1.,places=11)

    def test_piecewise_geometry_matches_independent_dense_integration(self):
        edges=np.array([0.,.4,.9,1.5]);profile=np.array([.12,-.1,.04]);arc=1.2
        shape=exact_free_shape(arc,edges,profile)
        s=np.linspace(0.,arc,120001);r=arc-s
        k=profile[np.minimum(np.searchsorted(edges[1:],r,side="right"),2)]
        ds=s[1]-s[0];theta=np.r_[0.,np.cumsum((k[1:]+k[:-1])*ds/2)]
        reference=np.array([np.trapezoid(np.cos(theta),s),np.trapezoid(np.sin(theta),s)])
        np.testing.assert_allclose(shape[-1,1:3],reference,atol=2e-6)
        averages=cell_averages(arc,edges,profile,19)
        self.assertAlmostEqual(averages.sum()*arc/19,profile@np.diff(np.minimum(edges,arc)),places=12)

    def test_same_direction_local_contact_retains_signed_guard(self):
        edges=np.array([0.,3.]);profile=np.array([.14])
        a=local_contact(2.,edges,profile,segments=32);b=local_contact(2.,edges,profile,segments=64)
        self.assertGreater(b["y_mm"][-1]-.035,.005)
        self.assertTrue(b["wall_active"])
        self.assertLess(abs(a["y_mm"][-1]-b["y_mm"][-1]),.001)

    def test_marginal_product_fails_for_identical_correlated_stages(self):
        r=route([1.,1.],[1,1]);edges=np.array([0.,2.]);result=noise_diagnostic(r,edges,np.array([.08]),size=65536,seed=5)
        self.assertAlmostEqual(result["joint_mc"],result["marginal_mc"][0],places=12)
        self.assertAlmostEqual(result["joint_mc"],result["marginal_analytic"][0],delta=.005)
        self.assertGreater(result["joint_mc"]-result["product_of_marginals"],.15)

    def test_invalid_targets_and_short_material_grid_rejected(self):
        with self.assertRaises(ValueError):route([1.],[0])
        with self.assertRaises(ValueError):moment_matrix([2.],np.array([0.,1.]))
        with self.assertRaises(ValueError):corners(1.)

    def test_unexposed_cells_are_removed_from_the_lp(self):
        edges=material_grid();r=route([1.,1.4],[1,-1])
        result=optimize(r,edges,.14)
        self.assertEqual(result["matrix"].shape[1],int(result["used"].sum())+1)
        self.assertTrue(np.all(result["profile"][~result["used"]]==0.))
        self.assertEqual(result["sign_changes"],sign_changes(result["profile"][result["used"]]))


if __name__ == "__main__":
    unittest.main()
