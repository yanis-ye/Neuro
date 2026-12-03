"""Geometric comparisons of the retained Fig. S6 shapes, not independent trials."""

import csv
import math
from itertools import product
from pathlib import Path

import numpy as np

from exit_geometry import critical_yaw, lateral_position


def compare_pairs(fits, plane_mm=1.0):
    included = [r for r in fits if r["include"].strip() == "1"]
    narrow = [r for r in included if int(r["width_um"]) == 25]
    wide = [r for r in included if int(r["width_um"]) == 75]
    if not narrow or not wide:
        raise ValueError("Both guidewire widths need at least one accepted trace.")

    rows = []
    for a, b in product(narrow, wide):
        r1, r2 = (float(v["radius_mm"]) for v in (a, b))
        # Positive yaw tolerance means the narrower guidewire is more curved.
        direction = np.sign(r2 - r1)
        threshold = direction * critical_yaw(plane_mm, min(r1, r2), max(r1, r2))
        row = {
            "sample25": a["sample"], "sample75": b["sample"],
            "R25_mm": r1, "R75_mm": r2, "plane_mm": plane_mm,
            "critical_opposed_yaw_deg_each": math.degrees(threshold),
        }
        for yaw_deg in (0, 0.5, 1.0, 1.5):
            yaw = math.radians(yaw_deg)
            row[f"gap_um_at_{yaw_deg:g}deg"] = 1000 * (
                lateral_position(plane_mm, 1 / r1, -yaw)
                - lateral_position(plane_mm, 1 / r2, yaw))
        # Stress-test the 1-degree result using each specimen's image-analysis
        # envelope. These are numerical choices, not statistical intervals.
        yaw = math.radians(1)
        for key, a_end, b_end in (("low", "high", "low"), ("high", "low", "high")):
            ra = float(a[f"radius_sensitivity_{a_end}_mm"])
            rb = float(b[f"radius_sensitivity_{b_end}_mm"])
            row[f"sensitivity_{key}_gap_um_at_1deg"] = 1000 * (
                lateral_position(plane_mm, 1 / ra, -yaw)
                - lateral_position(plane_mm, 1 / rb, yaw))
        rows.append(row)
    return rows


def main():
    root = Path(__file__).resolve().parent
    with (root / "figureS6" / "fits.csv").open(encoding="utf-8-sig") as f:
        rows = compare_pairs(list(csv.DictReader(f)))
    output = root / "results"
    output.mkdir(exist_ok=True)
    with (output / "specimen_pairs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for name in [k for k in rows[0] if k.startswith("gap_um")]:
        gaps = [r[name] for r in rows]
        print(name, "positive pairs:", np.count_nonzero(np.array(gaps) > 0),
              "/", len(gaps), "median (um):", round(float(np.median(gaps)), 3))
    roots = [r["critical_opposed_yaw_deg_each"] for r in rows]
    print("descriptive 10/50/90 percentiles (degrees):", np.percentile(roots, [10, 50, 90]))
    for key in ("low", "high"):
        print(key, "sensitivity count at 1 degree:",
              sum(r[f"sensitivity_{key}_gap_um_at_1deg"] > 0 for r in rows))


if __name__ == "__main__":
    main()
