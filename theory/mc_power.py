"""Monte Carlo of the 36-release design, scored by the unmodified analyze_batch logic.

Each simulated experiment draws six strips, their exit poses from the clearance
model (guide_exit.py), measurement errors, and the bounds a session would enter in
bounds.json. measured_row() and compare() from ../release_10x/analyze_batch.py then
produce the same verdicts the real report would, and study_rules.summarize() applies
the study-level rules written for the session. Run:  python -B mc_power.py

Assumptions are listed in SCENARIOS and BOUND_SETS; every number here is simulated.
"""

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "release_10x"))
import analyze_batch as AB  # noqa: E402
from exit_geometry import lateral_position  # noqa: E402
from guide_exit import exit_pose  # noqa: E402
from predict_exit_plan import tilt_difference_range  # noqa: E402
from study_rules import summarize  # noqa: E402

OUT = HERE / "results"
TARGET_R = {"T": 85.0, "M": 185.0}
D = 10.0

# Bounds a session might enter. Errors are Gaussian with SD = bound / 3: each of
# y(0), y(5), y(10) gets a per-frame common part plus an independent part, sized so
# that y has SD y_bound / 3 and G = y10 - 2 y5 + y0 has SD g_bound / 3. The exit
# offset is y(0), as in track_release, so offset_bound equals y_bound.
BOUND_SETS = {
    # Shipped tracker (binary centre, free quadratic tangent). Yaw bound from the
    # synthetic p99 plus reference uncertainty; positions from the manual's targets.
    "shipped_0.020": dict(y_bound_mm=0.030, g_bound_mm=0.050, yaw_bound_deg=0.75,
                          offset_bound_mm=0.030, radius_rel=(0.03, 0.05)),
    "shipped_0.0115": dict(y_bound_mm=0.020, g_bound_mm=0.040, yaw_bound_deg=0.45,
                           offset_bound_mm=0.020, radius_rel=(0.03, 0.05)),
    # Grey-level (sub-pixel) centre, as in raster_errors.py, with reference error.
    "subpixel": dict(y_bound_mm=0.020, g_bound_mm=0.030, yaw_bound_deg=0.15,
                     offset_bound_mm=0.020, radius_rel=(0.03, 0.05)),
    "subpixel_tight_R": dict(y_bound_mm=0.020, g_bound_mm=0.030, yaw_bound_deg=0.10,
                             offset_bound_mm=0.020, radius_rel=(0.02, 0.03)),
}

# Design scenarios. clearance None = exit tangent equals the setting (plan of 12-03).
# compensate: each setting is the planned actual angle minus the clearance tilt that
# guide_exit predicts from the measured radius and measured clearance.
# tilt_scale: multiplies the true clearance tilt and offset (0 = the clearance model is
# wrong and the strip leaves along the setting).
SCENARIOS = {
    "plan_as_assumed": dict(clearance=None, guide=None, magnitude=1.5),
    "slot_g0.06_L12": dict(clearance=0.06, guide=12, magnitude=1.5),
    "slot_g0.06_L18": dict(clearance=0.06, guide=18, magnitude=1.5),
    "slot_g0.06_L18_2.0deg": dict(clearance=0.06, guide=18, magnitude=2.0),
    "slot_g0.06_L18_2.5deg": dict(clearance=0.06, guide=18, magnitude=2.5),
    "slot_g0.06_L18_compensated": dict(clearance=0.06, guide=18, magnitude=1.5,
                                       compensate=True),
    "slot_g0.06_L18_compensated_no_tilt": dict(clearance=0.06, guide=18, magnitude=1.5,
                                               compensate=True, tilt_scale=0.0),
    "slot_g0.12_L12": dict(clearance=0.12, guide=12, magnitude=1.5),
}

STRIP_CV = 0.10          # forming spread of radii around the targets
SET_SD_DEG = 0.05        # turntable setting repeatability
RELOAD_SD_DEG = {"four_point": 0.03, "three_point": 0.10}  # from upstream_clamp.csv
OFFSET_SD_MM = 0.005     # guide/pivot repeatability of the lip position
CLEARANCE_BOUND_MM = 0.01  # bound on the measured clearance (slot width - thickness)
CLEARANCE_SD_MM = CLEARANCE_BOUND_MM / 3


def strip_table(runs):
    return sorted({r["strip_id"] for r in runs})


def simulate(runs, scenario, bounds_cfg, rng, relax=0.0):
    """One experiment. relax > 0 makes the released arc less curved than measured."""
    strips_true, strips = {}, {}
    rel = dict(zip(("T", "M"), bounds_cfg["radius_rel"]))
    for sid in strip_table(runs):
        group = sid[0]
        r_true = TARGET_R[group] * float(np.clip(1 + STRIP_CV * rng.standard_normal(), 0.7, 1.3))
        sd = rel[group] / 3
        r_meas = r_true * (1 + sd * rng.standard_normal())
        strips_true[sid] = r_true
        strips[sid] = (group, r_meas, rel[group] * r_meas)
    bounds = {k: bounds_cfg[k] for k in ("y_bound_mm", "g_bound_mm", "yaw_bound_deg",
                                          "offset_bound_mm")}
    sd_a = bounds["yaw_bound_deg"] / 3
    sd_i = bounds["g_bound_mm"] / (3 * math.sqrt(6))
    sd_c = math.sqrt(max(0.0, (bounds["y_bound_mm"] / 3) ** 2 - sd_i ** 2))
    g = scenario["clearance"]
    g_measured = None if g is None else g + CLEARANCE_SD_MM * rng.standard_normal()
    observations, planned = {}, {}
    for r in runs:
        r_true = strips_true[r["strip_id"]]
        label = r["nominal_yaw_deg"]
        target = math.copysign(scenario["magnitude"], label) if label else 0.0
        if scenario.get("compensate"):
            r_meas = strips[r["strip_id"]][1]
            target -= math.degrees(exit_pose(r_meas, g_measured, scenario["guide"])["alpha"])
        planned[r["run_id"]] = target
        setting = target + SET_SD_DEG * rng.standard_normal()
        if g is None:
            alpha_c, e = 0.0, 0.0
        else:
            pose = exit_pose(r_true, g, scenario["guide"])
            if pose["regime"] == "fits":
                alpha_c = rng.uniform(pose["alpha_min"], pose["alpha_max"])
                e = rng.uniform(pose["e_min"], pose["e_max"])
            else:
                alpha_c = pose["alpha"] + math.radians(
                    RELOAD_SD_DEG[pose["regime"]] * rng.standard_normal())
                e = pose["e"]
            alpha_c *= scenario.get("tilt_scale", 1.0)
            e *= scenario.get("tilt_scale", 1.0)
        e += OFFSET_SD_MM * rng.standard_normal()
        alpha = math.radians(setting) + alpha_c
        k_release = (1 - relax) / r_true
        y = {s: lateral_position(s, k_release, alpha, e) for s in (0, 5, 10)}
        common = sd_c * rng.standard_normal()
        ym = {s: y[s] + common + sd_i * rng.standard_normal() for s in y}
        observations[r["run_id"]] = dict(
            frame=0, y0_mm=ym[0], y5_mm=ym[5], y10_mm=ym[10],
            g_mm=ym[10] - 2 * ym[5] + ym[0], e_mm=ym[0],
            yaw_deg=math.degrees(alpha) + sd_a * rng.standard_normal(), tip_x_mm=10.2)
    AB.observe = lambda args, row: (observations[row["run_id"]], "ok")
    measured = [AB.measured_row(None, r, strips, bounds) for r in runs]
    pairs = AB.compare(measured, bounds)
    predicted = None
    if g is not None:
        predicted = {}
        for pair in sorted({r["pair_id"] for r in runs}):
            ids = {strips[r["strip_id"]][0]: r["strip_id"] for r in runs
                   if r["pair_id"] == pair}
            predicted[pair] = tilt_difference_range(
                *strips[ids["T"]][1:], *strips[ids["M"]][1:], g_measured,
                CLEARANCE_BOUND_MM, scenario["guide"])
    verdict = summarize(measured, pairs, strips, bounds, planned, predicted)
    return measured, pairs, verdict


JOINT_STATES = ("reversal_and_bend_retained", "unresolved", "contrary", "mixed", "incomplete")


def run_all(n=2000, seed=7):
    runs = AB.manifest(ROOT / "release_10x" / "runs.csv")
    rng = np.random.default_rng(seed)
    summary = []
    cases = [(s, b, 0.0) for s in SCENARIOS for b in BOUND_SETS]
    # Model failure: the released arc is 20 % less curved than the strip measured free.
    cases += [(s, b, 0.2) for s in ("slot_g0.06_L18", "slot_g0.06_L18_2.5deg",
                                    "slot_g0.06_L18_compensated")
              for b in ("shipped_0.020", "shipped_0.0115", "subpixel")]
    for scenario_name, bound_name, relax in cases:
        scenario, cfg = SCENARIOS[scenario_name], BOUND_SETS[bound_name]
        tallies = Counter()
        for _ in range(n):
            measured, pairs, v = simulate(runs, scenario, cfg, rng, relax)
            for p in pairs:
                tallies["pr_n"] += 1
                tallies["pr_endpoint_reversal"] += p["endpoint_verdict"] == "reversal"
                tallies["pr_endpoint_contrary"] += p["endpoint_verdict"] == "contrary"
                tallies["pr_bend_retained"] += p["bend_verdict"] == "retained"
                tallies["pr_model_reversal"] += p["model_endpoint_verdict"] == "reversal"
                tallies["pr_joint"] += p["joint_observation"] == "reversal_and_bend_retained"
                states = (p["model_endpoint_verdict"], p["endpoint_verdict"])
                tallies["pr_model_conflict"] += (states[0] != states[1] and all(
                    x in ("reversal", "contrary") for x in states))
            for b in v["blocks"]:
                tallies["blocks_" + b["joint_observation"]] += 1
            tallies["study_primary"] += v["phenomenon"] == "supported"
            tallies["study_not_supported"] += v["phenomenon"] == "not_supported"
            tallies["study_any_contrary"] += v["pairs_contrary"] > 0
            tallies["study_model_decisive"] += v["pairs_model_predicts_reversal"] >= 2
            tallies["study_misfit"] += len(v["endpoint_misfit_strips"]) >= 2
            tallies["study_bend_misfit"] += len(v["bend_misfit_strips"]) >= 2
            tallies["study_model_deviation"] += v["model"] == "deviation_detected"
            tallies["study_arc_beats_straight"] += v["arc_over_straight"] == "arc"
            tallies["study_exit_tilt_supported"] += v["exit_tilt"] == "supported"
            tallies["study_exit_tilt_contradicted"] += v["exit_tilt"] == "contradicted"
        row = dict(scenario=scenario_name, bounds=bound_name, relax=relax, experiments=n,
                   **{k: cfg[k] for k in ("y_bound_mm", "g_bound_mm", "yaw_bound_deg",
                                          "offset_bound_mm")},
                   radius_rel_T=cfg["radius_rel"][0], radius_rel_M=cfg["radius_rel"][1])
        for key in ("endpoint_reversal", "endpoint_contrary", "bend_retained",
                    "model_reversal", "joint", "model_conflict"):
            row[f"per_release_pair_{key}"] = tallies[f"pr_{key}"] / tallies["pr_n"]
        for state in JOINT_STATES:
            row[f"mean_blocks_{state}"] = tallies["blocks_" + state] / n
        for key in ("primary", "not_supported", "any_contrary", "model_decisive", "misfit",
                    "bend_misfit", "model_deviation", "arc_beats_straight",
                    "exit_tilt_supported", "exit_tilt_contradicted"):
            row[f"study_{key}"] = tallies[f"study_{key}"] / n
        summary.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                          if k.startswith(("scenario", "bounds", "relax", "per_", "study_",
                                           "mean_blocks"))}), flush=True)
    OUT.mkdir(exist_ok=True)
    with (OUT / "mc_power.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return summary


if __name__ == "__main__":
    run_all(n=int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
