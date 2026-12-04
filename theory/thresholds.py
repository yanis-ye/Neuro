"""Largest bounds for which each pre-registered comparison can still be decided.

Uses the same worst-case constructions as analyze_batch.py:
  observed endpoint  |dy| > 2 * y_bound
  observed bend      dG > 2 * g_bound
  model endpoint     corner interval over R +- b_R, alpha +- yaw_bound, e +- offset_bound
                     for T and M must exclude zero.
Strips are taken at the target radii and with the two radii 10 % closer together
(T larger, M smaller: smaller aligned gap and bend difference) or 10 % farther apart
(T smaller, M larger: smaller opposed gap). Run:  python -B thresholds.py
"""

import csv
import itertools
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from exit_geometry import lateral_position, three_point_bend  # noqa: E402
from guide_exit import exit_pose  # noqa: E402

D = 10.0
OUT = HERE / "results"


def y(radius, alpha, e):
    return lateral_position(D, 1 / radius, alpha, e)


def model_interval(rT, rM, aT, aM, e, yaw_b, off_b, relT, relM):
    a = math.radians(yaw_b)
    tc = [y(r, aa, ee) for r, aa, ee in itertools.product(
        (rT * (1 - relT), rT * (1 + relT)), (aT - a, aT + a), (e - off_b, e + off_b))]
    mc = [y(r, aa, ee) for r, aa, ee in itertools.product(
        (rM * (1 - relM), rM * (1 + relM)), (aM - a, aM + a), (e - off_b, e + off_b))]
    return min(tc) - max(mc), max(tc) - min(mc)


def rows():
    out = []
    for (case, rT, rM), (slot, g, length), magnitude in itertools.product(
            (("target radii", 85.0, 185.0), ("radii 10% closer", 93.5, 166.5),
             ("radii 10% farther", 76.5, 203.5)),
            (("no clearance", None, None), ("g 0.06, L 18", 0.06, 18.0),
             ("g 0.06, L 12", 0.06, 12.0)),
            (1.5, 2.0, 2.5)):
        if g is None:
            cT = cM = 0.0
            e = 0.0
        else:
            cT, cM = exit_pose(rT, g, length)["alpha"], exit_pose(rM, g, length)["alpha"]
            e = g / 2
        t = math.radians(magnitude)
        aligned = y(rT, cT, e) - y(rM, cM, e)
        opposed = y(rT, cT - t, e) - y(rM, cM + t, e)
        dG = (three_point_bend(D, 1 / rT, cT - t, e) - three_point_bend(D, 1 / rM, cM + t, e))
        row = dict(radii=case, R_T=rT, R_M=rM, slot=slot, opposed_magnitude_deg=magnitude,
                   aligned_dy_mm=aligned, opposed_dy_mm=opposed, opposed_dG_mm=dG,
                   max_y_bound_mm=min(abs(aligned), abs(opposed)) / 2,
                   max_g_bound_mm=dG / 2)
        # Largest yaw bound that keeps the predicted opposed interval below zero,
        # for three offset bounds and two radius-bound settings.
        for off_b, (relT, relM) in itertools.product((0.01, 0.02, 0.03), ((0.03, 0.05), (0.02, 0.03))):
            lo, hi = 0.0, 3.0
            if model_interval(rT, rM, cT - t, cM + t, e, 0.0, off_b, relT, relM)[1] >= 0:
                best = 0.0
            else:
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    if model_interval(rT, rM, cT - t, cM + t, e, mid, off_b, relT, relM)[1] < 0:
                        lo = mid
                    else:
                        hi = mid
                best = lo
            row[f"max_yaw_bound_deg_off{off_b:g}_R{int(relT*100)}-{int(relM*100)}pct"] = best
        out.append(row)
    return out


def main():
    data = rows()
    OUT.mkdir(exist_ok=True)
    with (OUT / "thresholds.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    for r in data:
        keys = [k for k in r if k.startswith("max_yaw")]
        print(f"{r['radii']:17s} {r['slot']:13s} ±{r['opposed_magnitude_deg']:.1f}°  "
              f"aligned {r['aligned_dy_mm']:+.3f} opposed {r['opposed_dy_mm']:+.3f} "
              f"dG {r['opposed_dG_mm']:.3f} | y_b<{r['max_y_bound_mm']:.3f} g_b<"
              f"{r['max_g_bound_mm']:.3f} | yaw_b< " + " ".join(f"{r[k]:.2f}" for k in keys))


if __name__ == "__main__":
    main()
