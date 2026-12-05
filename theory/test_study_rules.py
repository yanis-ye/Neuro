"""Checks for study_rules.py.  python -B -m unittest -v test_study_rules"""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import mc_power as MC
import study_rules as SR

HERE = Path(__file__).resolve().parent
RUNS = MC.AB.manifest(MC.ROOT / "release_10x" / "runs.csv")


def session(scenario, bounds, seed, relax=0.0):
    rng = np.random.default_rng(seed)
    return MC.simulate(RUNS, MC.SCENARIOS[scenario], MC.BOUND_SETS[bounds], rng, relax)


class RoundTrip(unittest.TestCase):
    def test_csv_and_command_line_match_direct_scoring(self):
        measured, pairs, direct = session("slot_g0.06_L18_2.5deg", "subpixel", 3)
        strips = {}
        for m in measured:
            strips[m["strip_id"]] = (m["group"], m["radius_mm"], 0.04 * m["radius_mm"])
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = [{k: v for k, v in m.items() if not k.startswith(("pred_g_", "g_resid"))}
                   for m in measured]
            MC.AB.write_csv(tmp / "measurements.csv", out)
            MC.AB.write_csv(tmp / "pairs.csv", pairs)
            with (tmp / "specimens.csv").open("w", encoding="utf-8") as f:
                f.write("strip_id,group,radius_mm,radius_bound_mm\n")
                for sid, (grp, r, b) in strips.items():
                    f.write(f"{sid},{grp},{r!r},{b!r}\n")
            bounds = {k: MC.BOUND_SETS["subpixel"][k] for k in
                      ("y_bound_mm", "g_bound_mm", "yaw_bound_deg", "offset_bound_mm")}
            (tmp / "bounds.json").write_text(json.dumps(bounds), encoding="utf-8")
            parsed = SR._parse(MC.AB.read_csv(tmp / "measurements.csv"))
            parsed_pairs = SR._parse(MC.AB.read_csv(tmp / "pairs.csv"))
            planned = {m["run_id"]: math.copysign(2.5, m["nominal_yaw_deg"])
                       if m["nominal_yaw_deg"] else 0.0 for m in measured}
            again = SR.summarize(parsed, parsed_pairs, strips, bounds, planned, None)
            fresh = SR.summarize([dict(m) for m in measured], pairs, strips, bounds,
                                 planned, None)
            for key in ("phenomenon", "model", "endpoint_misfit_strips", "bend_misfit_strips",
                        "model_conflict_pairs", "strips_favouring_arc", "exit_tilt"):
                self.assertEqual(again[key], fresh[key], key)
            p = subprocess.run([sys.executable, "-B", str(HERE / "study_rules.py"),
                                "--analysis", str(tmp), "--specimens",
                                str(tmp / "specimens.csv"), "--bounds",
                                str(tmp / "bounds.json")], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            written = json.loads((tmp / "study_verdict.json").read_text(encoding="utf-8"))
            self.assertEqual(written["phenomenon"], fresh["phenomenon"])
            self.assertEqual(written["model"], fresh["model"])
            self.assertNotIn("exit_tilt", written)
            # Same session with a frozen contact plan: the exit-tilt rule now runs.
            p = subprocess.run([sys.executable, "-B", str(HERE / "predict_exit_plan.py"),
                                "--runs", str(MC.ROOT / "release_10x" / "runs.csv"),
                                "--specimens", str(tmp / "specimens.csv"), "--clearance",
                                "0.06", "--guide-length", "18", "--opposed-magnitude", "2.5",
                                "--out", str(tmp / "plan")], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            bounds["setting_bound_deg"] = 0.06
            (tmp / "bounds.json").write_text(json.dumps(bounds), encoding="utf-8")
            p = subprocess.run([sys.executable, "-B", str(HERE / "study_rules.py"),
                                "--analysis", str(tmp), "--specimens",
                                str(tmp / "specimens.csv"), "--bounds",
                                str(tmp / "bounds.json"), "--contact-plan",
                                str(tmp / "plan")], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            written = json.loads((tmp / "study_verdict.json").read_text(encoding="utf-8"))
            self.assertEqual(written["exit_tilt"], "supported")
            self.assertEqual(written["setting_bound_source"], "bounds")
            for pair in written["exit_tilt_pairs"]:
                self.assertAlmostEqual(pair["observed_T_minus_M_deg"] - pair["observed_low_deg"],
                                       2 * (bounds["yaw_bound_deg"] + bounds["setting_bound_deg"]))
        self.assertEqual(direct["phenomenon"], "supported")

    def test_tilt_preflight_checks_the_observed_lower_bound_for_independent_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            specimens, plan, bounds = tmp / "specimens.csv", tmp / "plan", tmp / "bounds.json"
            MC.AB.write_csv(specimens, [dict(strip_id=f"{group}{pair}", group=group,
                                             radius_mm=radius, radius_bound_mm=0.2)
                                        for pair in range(1, 4)
                                        for group, radius in (("T", 85), ("M", 185))])
            p = subprocess.run([sys.executable, "-B", str(HERE / "predict_exit_plan.py"),
                                "--runs", str(MC.ROOT / "release_10x" / "runs.csv"),
                                "--specimens", str(specimens), "--clearance", "0.06",
                                "--clearance-bound", "0.01", "--guide-length", "18",
                                "--out", str(plan)], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            cases = ((0.15, None, 0.40, 0), (0.08, 0.05, 0.26, 3), (0.08, 0.08, 0.32, 0))
            for yaw, setting_input, half_width, expected_count in cases:
                with self.subTest(yaw=yaw, setting=setting_input):
                    config = dict(yaw_bound_deg=yaw)
                    if setting_input is not None:
                        config["setting_bound_deg"] = setting_input
                    bounds.write_text(json.dumps(config), encoding="utf-8")
                    p = subprocess.run([sys.executable, "-B", str(HERE / "study_rules.py"),
                                        "--tilt-preflight", "--bounds", str(bounds),
                                        "--contact-plan", str(plan)], capture_output=True, text=True)
                    self.assertEqual(p.returncode, 0, p.stderr)
                    result = json.loads(p.stdout)
                    self.assertEqual(result["yaw_bound_deg"], yaw)
                    setting = 0.05 if setting_input is None else setting_input
                    self.assertEqual(result["setting_bound_deg"], setting)
                    source = "planned_default" if setting_input is None else "bounds"
                    self.assertEqual(result["setting_bound_source"], source)
                    self.assertAlmostEqual(result["observation_half_width_deg"], half_width)
                    self.assertEqual(result["required_supported_pairs"], 2)
                    self.assertEqual(result["guaranteed_positive_pairs"], expected_count)
                    self.assertEqual([row["pair_id"] for row in result["pairs"]], ["P1", "P2", "P3"])
                    for row in result["pairs"]:
                        low, high = row["predicted_low_deg"], row["predicted_high_deg"]
                        self.assertAlmostEqual(low, 0.54568, places=5)
                        self.assertAlmostEqual(high, 0.65187, places=5)
                        self.assertAlmostEqual(row["possible_readout_low_deg"], low - half_width)
                        self.assertAlmostEqual(row["possible_readout_high_deg"], high + half_width)
                        self.assertAlmostEqual(row["worst_case_observed_lower_deg"], low - 2 * half_width)
                        self.assertAlmostEqual(row["yaw_bound_limit_deg"], low / 4 - setting)
                        self.assertEqual(row["guaranteed_positive"], bool(expected_count))


class Rules(unittest.TestCase):
    def test_bend_check_flags_relaxed_curvature(self):
        _, _, ok = session("slot_g0.06_L18_2.5deg", "subpixel", 11)
        _, _, relaxed = session("slot_g0.06_L18_2.5deg", "subpixel", 11, relax=0.2)
        self.assertEqual(ok["model"], "no_deviation_detected")
        self.assertEqual(relaxed["model"], "deviation_detected")
        self.assertGreaterEqual(len(relaxed["bend_misfit_strips"]), 2)
        self.assertTrue(all(v == -1 for v in relaxed["bend_misfit_strips"].values()))

    def test_exit_tilt_conflict_when_strips_leave_along_setting(self):
        _, _, v = session("slot_g0.06_L18_compensated_no_tilt", "subpixel", 5)
        self.assertEqual(v["exit_tilt"], "contradicted")
        _, _, w = session("slot_g0.06_L18_compensated", "subpixel", 5)
        self.assertEqual(w["exit_tilt"], "supported")

    def test_strip_needs_four_releases_of_one_sign(self):
        rows = [dict(run_id=f"r{i}", strip_id="T1", status="ok", residual_resolved=True,
                     residual_mm=s) for i, s in enumerate((0.1, 0.1, 0.1, -0.1, -0.1, 0.0))]
        self.assertEqual(SR.misfit_strips(rows), {})
        rows[3]["residual_mm"] = 0.1
        self.assertEqual(SR.misfit_strips(rows), {"T1": 1})

    def test_blocks_need_conflict_in_both_reloads(self):
        base = dict(pair_id="P1", endpoint_verdict="contrary", bend_verdict="retained",
                    joint_observation="contrary")
        one = [dict(base, reload=1, model_endpoint_verdict="reversal"),
               dict(base, reload=2, model_endpoint_verdict="unresolved")]
        two = [dict(base, reload=1, model_endpoint_verdict="reversal"),
               dict(base, reload=2, model_endpoint_verdict="reversal")]
        self.assertFalse(SR.blocks(one)[0]["model_conflict"])
        self.assertTrue(SR.blocks(two)[0]["model_conflict"])


if __name__ == "__main__":
    unittest.main()
