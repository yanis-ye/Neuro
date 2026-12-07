import unittest
import numpy as np
from scipy.special import ndtr

from design_screening.study import (setback, loss_budget, required_fields, retention_factor, compensation)
from magnetic_selection.scaling import Section, magnetic_response
from swelling_shape.model import laminate_response


class ScreeningTests(unittest.TestCase):
    def test_loss_conversion_is_exact_radius_rescaling(self):
        k, f=.1,.19
        result=loss_budget(k,f,1.2)
        self.assertAlmostEqual(result['setback_after_mm'], (0.05*(2/(k*(1-f))-.05))**.5-.162)
        self.assertAlmostEqual(result['precompensation_factor']*(1-f),1.)
        self.assertEqual(loss_budget(k,0,1.)['setback_shift_mm'],0.)

    def test_setback_matches_circle_and_rejects_turn(self):
        k=.1
        L=setback(k)+.162
        self.assertAlmostEqual((1-np.sqrt(1-(k*L)**2))/k,.05)
        with self.assertRaises(ValueError): setback(21.)

    def test_both_command_requirements_not_snr_only(self):
        L,k,sd=1.3,.1,.015
        result=required_fields(L,k,sd)
        B=result['symmetric_command_field_mT']
        dy=1e3*magnetic_response(L,B)[0]
        margin=result['passive_margin_um']
        sigma=result['sigma_y_um']
        self.assertGreaterEqual(ndtr((margin+dy)/sigma),.9-1e-14)
        self.assertGreaterEqual(ndtr((-margin+dy)/sigma),.9-1e-14)
        self.assertAlmostEqual(min(ndtr((margin+dy)/sigma),ndtr((-margin+dy)/sigma)),.9,places=12)

    def test_modulus_sensitivity_and_width_cancel(self):
        a=required_fields(1.3,.1,.015,Section(width_um=25))
        b=required_fields(1.3,.1,.015,Section(width_um=75))
        self.assertAlmostEqual(a['symmetric_command_field_mT'],b['symmetric_command_field_mT'])
        soft=required_fields(1.3,.1,.015,Section(substrate_Pa=2e9))
        self.assertLess(soft['symmetric_command_field_mT'],a['symmetric_command_field_mT'])

    def test_coating_changes_original_curvature(self):
        self.assertAlmostEqual(retention_factor(10,10,100,100),1/8)
        self.assertAlmostEqual(retention_factor(10,.001,3000,.001),1.,delta=1e-9)
        self.assertLess(retention_factor(10,20,3000,10),1.)

    def test_equilibrium_compensation_keeps_stiffening(self):
        k=.1
        result=compensation(k,.13,5.,1.)
        target=retention_factor(10,5,3000,1)*.87*k+laminate_response(10,5,3000,1,.11354150114694739)[1]
        self.assertAlmostEqual(result['equilibrium_curvature_per_mm'],target)
        self.assertAlmostEqual(result['tau_s'],(5e-6)**2/3e-10)

    def test_transient_passage_not_stable_restoration(self):
        result=compensation(.1,.13,20.,10.)
        self.assertFalse(result['equilibrium_within_2pct'])
        self.assertIsNotNone(result['local_material_band_exit_s'])
        self.assertGreater(result['local_material_band_exit_s'],result['local_material_band_entry_s'])
        with self.assertRaises(ValueError): loss_budget(.1,1,1)


if __name__=='__main__': unittest.main()
