"""Cross-check exported results without rerunning the grid search."""
import csv
import unittest
from pathlib import Path

OUT = Path(__file__).parent / "results"


def read(name):
    with (OUT/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class RecordedResults(unittest.TestCase):
    def test_grid_size_and_strict_rule(self):
        for filename, count in (("materials",75),("screen",720),("timing",135),("verified",24),
                                ("drift",164),("repeat",48),("envelope",104),
                                ("offsets",90),("tolerance",27),("endurance",72)):
            table = read(filename+".csv")
            self.assertEqual(len(table), count)
            for r in table:
                self.assertAlmostEqual(float(r["age"])*float(r["half"]), float(r["switch"]), places=7)
                if "passed" in r:
                    yes = all(float(r[c])>0 for c in ("guide_margin","floor")) and all(
                        float(r[c])>=0 for c in ("motion_margin","load_margin"))
                    self.assertEqual(yes,bool(int(r["passed"])))
                if "vs_original" in r:
                    yes = all(float(r[c])<=float(r["fixed_"+c]) for c in ("motion","load"))
                    self.assertEqual(bool(int(r["vs_original"])),yes and float(r["floor"])>0
                                     and float(r["guide"])<float(r["fixed_guide"]))

    def test_no_hidden_reaiming(self):
        for name in ("drift.csv","tolerance.csv","endurance.csv"):
            commands = {}
            for r in read(name):
                self.assertEqual(commands.setdefault(r["label"],r["field_mT"]),r["field_mT"])

    def test_nominal_and_extended(self):
        table = read("verified.csv")
        for r in table:
            self.assertEqual(int(r["passed"]), int(r["label"]!="old_2"))
            if r["n"]=="96":
                ref = next(x for x in table if x["label"]==r["label"] and x["n"]=="64")
                for c in ("floor","motion","load"):
                    self.assertLess(abs(float(r[c])-float(ref[c])),.002)
        repeat = [r for r in read("repeat.csv") if r["label"]=="middle"]
        self.assertEqual(len(repeat),12)
        self.assertTrue(all(float(r["floor"])>.8 and float(r["gap_um"])==0 for r in repeat))
        self.assertTrue(all(int(r["vs_original"]) for r in read("endurance.csv")))
        tol = read("tolerance.csv")
        self.assertEqual(sum(int(r["vs_original"]) for r in tol),27)
        self.assertEqual(sum(int(r["passed"]) for r in tol),18)
        self.assertEqual(len({(r["de"],r["dh"],r["dt"]) for r in tol}),27)


if __name__=="__main__":
    unittest.main()
