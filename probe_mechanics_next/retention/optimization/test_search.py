import unittest

from search import design, evaluate, compare, material_grid


class SearchTests(unittest.TestCase):
    def test_controlled_clock(self):
        for half in (.25, 1., 1.5):
            cfg = design("bilayer", .11, .7, 1.2, half, 2.)
            self.assertAlmostEqual(cfg.off_age*cfg.t50, 2.)
        self.assertIn((.11,.7), material_grid())

    def test_strict_contact_and_dual_caps(self):
        a = dict(status="matched", guide=200., floor=1., motion=22., load=18.)
        b = dict(a, guide=510., motion=23., load=19.)
        ref = dict(a, guide=570., motion=24., load=18.)
        self.assertTrue(compare(a,b,ref)["passed"])
        for change in (dict(guide=510.), dict(floor=0.), dict(motion=23.01),
                       dict(load=18.01), dict(status="unreached")):
            self.assertFalse(compare(dict(a, **change),b,ref)["passed"])

    def test_control_after_timing_error(self):
        from confirm import start, blocks
        cfg = design("bilayer", .11,.7,1.2,1.,2.,n=16)
        aim, _ = start(cfg)
        _, early = start(design("bilayer", .11,.7,1.2,1.,1.9,n=16),aim["field_mT"])
        self.assertGreater(abs(early["error_um"]), .01)
        self.assertEqual(len(blocks(cfg,aim["theta"],.02,19,count=2)), 2)

    def test_unchanged_reference(self):
        from guard import inspect_point
        x=inspect_point(dict(floor=1.,guide=240.,motion=23.,load=18.,fixed_guide=578.,
                             fixed_motion=23.96,fixed_load=18.54))
        self.assertAlmostEqual(x["reserve"], .54)
        self.assertEqual(x["vs_original"], 1)

    def test_previous_result(self):
        r = evaluate(design("bilayer", .11,.7,1.2,1.,2.,n=32))
        self.assertAlmostEqual(r["guide"], 271.338, places=2)
        self.assertAlmostEqual(r["motion"], 15.281, places=2)
        self.assertAlmostEqual(r["off_motion"], .55496, places=4)
        self.assertEqual(r["floor"], 0.)

if __name__ == "__main__":
    unittest.main()
