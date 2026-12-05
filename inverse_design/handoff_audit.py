"""Cross-design second-stage calibration check, separate from design selection."""

import csv
import math
from pathlib import Path

import numpy as np


FALLBACK_MM = 0.075
RIDGE_PENALTY = 10.


def family(design):
    return "Segmented" if design.startswith("CMA") else design


def features(row, profiles):
    return [float(row[k]) for k in ("fast_second_mm", "fast_first_mm", "setback_mm", "yaw_deg", "offset_mm")] + [
        float(row["curvature_scale"])*profiles[row["design"]][-1]]


def residual_predictor(rows, profiles):
    x = np.array([features(row, profiles) for row in rows])
    y = np.array([float(row["second_margin_mm"])-float(row["fast_second_mm"]) for row in rows])
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1.
    a = (x-mean)/scale
    penalty = RIDGE_PENALTY*np.eye(a.shape[1])
    coefficients = np.linalg.solve(a.T @ a+penalty, a.T @ (y-y.mean()))
    return lambda row: y.mean()+((features(row, profiles)-mean)/scale) @ coefficients


def check(rows, profiles):
    selected = [row for row in rows if math.isfinite(float(row["fast_second_mm"]))
                and math.isfinite(float(row["second_margin_mm"]))]
    families = list(dict.fromkeys(family(row["design"]) for row in selected))
    checks = []
    for held_family in families:
        training = [row for row in selected if row["panel"] == "random" and family(row["design"]) != held_family]
        # Scenario IDs are common across designs. Opposite-fold fits exclude the
        # same pose draw as well as the entire design family being evaluated.
        fit_for_fold = [residual_predictor([r for r in training if int(r["sample"]) % 2 != fold], profiles)
                        for fold in (0, 1)]
        fit_for_stress = residual_predictor(training, profiles)
        for row in selected:
            if family(row["design"]) != held_family:
                continue
            fit = fit_for_fold[int(row["sample"]) % 2] if row["panel"] == "random" else fit_for_stress
            fast, reference = float(row["fast_second_mm"]), float(row["second_margin_mm"])
            needs_contact = abs(fast) <= FALLBACK_MM
            checks.append(dict(family=held_family, panel=row["panel"], fast=(fast < 0) == (reference < 0),
                               corrected=(fast+fit(row) < 0) == (reference < 0), needs_contact=needs_contact))
    summary = []
    for label in [*families, "All families"]:
        for panel in ("random", "ridge stress"):
            sample = [q for q in checks if q["panel"] == panel and (label == q["family"] or label == "All families")]
            count, fast, corrected = len(sample), sum(q["fast"] for q in sample), int(sum(q["corrected"] for q in sample))
            fallback = sum(q["needs_contact"] for q in sample)
            corrected_by_fallback = sum(q["needs_contact"] and not q["fast"] for q in sample)
            summary.append(dict(family=label, panel=panel, n=count, fast_correct=fast, ridge_correct=corrected,
                                fallback_mm=FALLBACK_MM, flagged_for_contact=fallback,
                                fast_errors_flagged=corrected_by_fallback,
                                correct_with_contact_fallback=fast+corrected_by_fallback))
    return summary


def export(destination, rows, profiles):
    report = check(rows, profiles)
    with (destination/"handoff_audit.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)


def main():
    destination = Path(__file__).resolve().parent/"results"
    profiles = {}
    with (destination/"profiles.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            profiles.setdefault(row["design"], []).append(float(row["nominal_curvature_per_mm"]))
    with (destination/"contact_validation.csv").open(encoding="utf-8", newline="") as stream:
        export(destination, list(csv.DictReader(stream)), profiles)


if __name__ == "__main__":
    main()
