"""Audit generated tables without integrating the rod again."""
import csv
import unittest
from pathlib import Path
import math

OUT = Path(__file__).parent / "results"


def read(name):
    with (OUT/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Outputs(unittest.TestCase):
    def test_arrival_gate(self):
        rows = read("delivery.csv")
        main = [r for r in rows if r["scenario"] == "nominal"]
        self.assertEqual(len(main), 24)
        self.assertTrue(all(r["status"] == "matched" and abs(float(r["error_um"])) < .001 for r in main))
        self.assertEqual({r["status"] for r in read("failures.csv")}, {"before_open", "unreached"})
        self.assertTrue(all(abs(float(r["field_mT"])) <= float(r["cap_mT"]) for r in rows if r["field_mT"]))
        for r in rows:
            if r["status"] == "before_open":
                self.assertFalse(r["guide_uN"] or r["peak_age"])
            if r["status"] == "matched":
                self.assertTrue(r["contact_tau"])
                self.assertLessEqual(float(r["contact_tau"]), float(r["off_age"])*float(r["t50"])+1e-8)

    def test_cycle_grid(self):
        rows = read("cycles.csv")
        self.assertEqual(len(rows), 4*3*2*3*15*2*6)
        keys = set()
        for r in rows:
            key = tuple(r[k] for k in ("group","off_age","k","amplitude","omega","contact","stage","cycle"))
            keys.add(key)
            self.assertTrue(math.isfinite(float(r["peak_uN"])) and float(r["peak_uN"]) >= 0)
            if r["contact"] == "unilateral":
                self.assertTrue(0 <= float(r["detached"]) <= 1+1e-12)
                self.assertFalse(r["pull_uN"])
                self.assertGreaterEqual(float(r["gap_um"]), 0)
                if float(r["detached"]) > 0:
                    self.assertTrue(r["loss_tau"])
            else:
                self.assertFalse(r["detached"] or r["gap_um"])
                self.assertTrue(0 <= float(r["tensile"]) <= 1+1e-12)
        self.assertEqual(len(keys), len(rows))
        self.assertEqual({int(r["omega"]) for r in rows}, {2, *range(13, 26), 100})

    def test_pairing_and_splits(self):
        pairs = read("paired.csv")
        self.assertEqual(len(pairs), 3*2*3*15*2)
        for p in pairs:
            self.assertAlmostEqual(float(p["delta_detached"]),
                float(p["bilayer_detached"])-float(p["fixed_detached"]), places=8)
            self.assertEqual(p["split"]=="primary", float(p["k"])==20 and float(p["amplitude"])<.04)

    def test_events_and_controls(self):
        events = read("events.csv")
        self.assertEqual(len(events), 1080)
        for r in events:
            if r["status"] == "continuous":
                self.assertFalse(r["first_loss_tau"] or r["first_return_tau"])
                self.assertEqual(float(r["gap_um"]), 0)
            elif r["status"] == "returned":
                self.assertLess(float(r["first_loss_tau"]), float(r["first_return_tau"]))
                self.assertLessEqual(float(r["first_return_tau"]), float(r["end_tau"]))
            else:
                self.assertEqual(r["status"], "censored")
                self.assertFalse(r["first_return_tau"])
                self.assertTrue(r["first_loss_tau"])
        self.assertEqual(len(read("saturated.csv")), 90)
        for r in read("saturated.csv"):
            self.assertEqual(int(r["contact_within_budget"]),
                             int(float(r["min_uN"]) > 0 and float(r["peak_uN"]) <= 25))
        linear = [r for r in read("static.csv") if float(r["scale"])==.001 and int(r["n"])==256]
        self.assertEqual(len(linear), 12)
        self.assertLess(max(abs(float(r["relative_diff"])) for r in linear), 1e-5)

    def test_waiting_protocol(self):
        look = read("waiting.csv")
        self.assertTrue(len(look) >= 30)
        for r in look:
            ok = float(r["min_uN"]) > 0 and float(r["peak_uN"]) <= 25
            self.assertEqual(int(r["pass_both"]), int(ok))
            if ok:
                self.assertEqual(float(r["detached"]), 0.)
            if float(r["off_age"]) in (.5, 1., 2.):
                self.assertGreater(float(r["detached"]), 0.)

    def test_refinement(self):
        checks = read("convergence.csv")
        self.assertTrue(len(checks) >= 24)
        for r in checks:
            if r["check"] == "time":
                self.assertLess(float(r["detached_diff"]), .001)
                self.assertLess(float(r["peak_diff_uN"]), .1)
            else:
                self.assertLess(float(r["detached_diff"]), .015)
                self.assertLess(float(r["peak_diff_uN"]), 2.)

if __name__ == "__main__":
    unittest.main()
