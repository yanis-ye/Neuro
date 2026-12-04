"""Freeze clearance-model predictions for a bench session before any release is seen.

Uses the measured strip radii (specimens.csv), the run manifest (runs.csv) and the
measured slot: clearance g = slot width - strip thickness, and guide length L.
For every planned release it predicts the actual exit tangent (setting + alpha_c),
the exit offset (+g/2 from the slot centre line), y(10), G, and, per pair and reload,
the aligned and opposed differences that analyze_batch.py will later score.

    python -B predict_exit_plan.py --runs ../release_10x/session_01/runs.csv \\
        --specimens ../release_10x/session_01/specimens.csv \\
        --clearance 0.06 --clearance-bound 0.01 --guide-length 18 \\
        --out ../release_10x/session_01/contact_plan

With --compensate, each release is set to its planned angle minus the clearance tilt
predicted for its strip, so that the predicted exit tangent equals the planned angle;
the setting to use is in the setting_deg column. Without it, the setting is the label
itself, or +-(--opposed-magnitude) for the opposed labels when that option is given.

Ranges are worst-case over the radius bound and the clearance bound. The model is
planar, quasi-static and frictionless; see guide_exit.py. The pivot of the turntable
can move the slot centre line; the offset here is relative to that line.
"""

import argparse
import csv
import itertools
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "release_10x"))
from analyze_batch import manifest, specimens  # noqa: E402
from exit_geometry import lateral_position, three_point_bend  # noqa: E402
from guide_exit import exit_pose  # noqa: E402

D = 10.0


def pose_range(radius, r_bound, g, g_bound, length):
    """Exit tangent (rad) and offset (mm) over the corner cases, plus the regimes."""
    alphas, offsets, regimes = [], [], set()
    for r, gg in itertools.product((radius - r_bound, radius, radius + r_bound),
                                   (g - g_bound, g, g + g_bound)):
        if gg <= 0:
            raise ValueError("Clearance bound exceeds the clearance")
        p = exit_pose(r, gg, length)
        regimes.add(p["regime"])
        alphas += [p.get("alpha_min", p["alpha"]), p.get("alpha_max", p["alpha"])]
        offsets += [p.get("e_min", p["e"]), p.get("e_max", p["e"])]
    nominal = exit_pose(radius, g, length)
    return nominal, min(alphas), max(alphas), min(offsets), max(offsets), regimes


def tilt_difference_range(t_radius, t_bound, m_radius, m_bound, g, g_bound, length):
    """T minus M clearance tilt (deg) over the corner cases. Both strips pass through
    the same slot and come from the same sheet, so they share one clearance value."""
    def span(radius, bound, gg):
        out = []
        for r in (radius - bound, radius, radius + bound):
            p = exit_pose(r, gg, length)
            out += [p.get("alpha_min", p["alpha"]), p.get("alpha_max", p["alpha"])]
        return min(out), max(out)
    diffs = []
    for gg in (g - g_bound, g, g + g_bound):
        (tl, th), (ml, mh) = span(t_radius, t_bound, gg), span(m_radius, m_bound, gg)
        diffs += [tl - mh, th - ml]
    return math.degrees(min(diffs)), math.degrees(max(diffs))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--specimens", type=Path, required=True)
    parser.add_argument("--clearance", type=float, required=True, help="g in mm")
    parser.add_argument("--clearance-bound", type=float, default=0.01, help="mm")
    parser.add_argument("--guide-length", type=float, required=True, help="L in mm")
    parser.add_argument("--opposed-magnitude", type=float,
                        help="planned magnitude for the opposed labels (deg); default: the label")
    parser.add_argument("--compensate", action="store_true",
                        help="subtract each strip's predicted clearance tilt from its setting")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit("Output folder is not empty; frozen predictions are never overwritten.")
    args.out.mkdir(parents=True, exist_ok=True)
    runs = manifest(args.runs)
    strips = specimens(args.specimens)

    per_run = []
    for r in runs:
        group, radius, rb = strips[r["strip_id"]]
        label = r["nominal_yaw_deg"]
        target = (math.copysign(args.opposed_magnitude, label)
                  if label and args.opposed_magnitude else label)
        nominal, a_lo, a_hi, e_lo, e_hi, regimes = pose_range(
            radius, rb, args.clearance, args.clearance_bound, args.guide_length)
        setting_deg = target - math.degrees(nominal["alpha"]) if args.compensate else target
        setting = math.radians(setting_deg)
        alpha = setting + nominal["alpha"]
        corners = [lateral_position(D, 1 / rr, setting + aa, ee) for rr, aa, ee in
                   itertools.product((radius - rb, radius + rb), (a_lo, a_hi), (e_lo, e_hi))]
        per_run.append(dict(
            run_id=r["run_id"], pair_id=r["pair_id"], strip_id=r["strip_id"], group=group,
            reload=r["reload"], nominal_yaw_deg=label,
            planned_exit_deg=target, setting_deg=setting_deg,
            radius_mm=radius, radius_bound_mm=rb, regime=nominal["regime"],
            regimes_over_bounds="/".join(sorted(regimes)),
            pred_exit_tangent_deg=math.degrees(alpha),
            pred_exit_tangent_low_deg=math.degrees(setting + a_lo),
            pred_exit_tangent_high_deg=math.degrees(setting + a_hi),
            pred_clearance_tilt_deg=math.degrees(nominal["alpha"]),
            pred_e_mm=nominal["e"], pred_e_low_mm=e_lo, pred_e_high_mm=e_hi,
            pred_y10_mm=lateral_position(D, 1 / radius, alpha, nominal["e"]),
            pred_y10_low_mm=min(corners), pred_y10_high_mm=max(corners),
            pred_g_mm=three_point_bend(D, 1 / radius, alpha, nominal["e"])))
    write(args.out / "contact_plan_runs.csv", per_run)

    cells = {(p["pair_id"], p["reload"], p["group"], p["nominal_yaw_deg"]): p for p in per_run}
    labels = sorted({p["nominal_yaw_deg"] for p in per_run})
    pairs = []
    for pair, reload in sorted({(p["pair_id"], p["reload"]) for p in per_run}):
        row = dict(pair_id=pair, reload=reload)
        for name, (lt, lm) in {"aligned": (0, 0), "opposed": (labels[0], labels[-1])}.items():
            t, m = cells.get((pair, reload, "T", lt)), cells.get((pair, reload, "M", lm))
            if t is None or m is None:
                continue
            row[f"{name}_pred_dy_mm"] = t["pred_y10_mm"] - m["pred_y10_mm"]
            row[f"{name}_pred_dy_low_mm"] = t["pred_y10_low_mm"] - m["pred_y10_high_mm"]
            row[f"{name}_pred_dy_high_mm"] = t["pred_y10_high_mm"] - m["pred_y10_low_mm"]
            if name == "aligned":
                row["aligned_pred_exit_T_minus_M_deg"] = (t["pred_clearance_tilt_deg"]
                                                          - m["pred_clearance_tilt_deg"])
                lo, hi = tilt_difference_range(
                    *strips[t["strip_id"]][1:], *strips[m["strip_id"]][1:], args.clearance,
                    args.clearance_bound, args.guide_length)
                row["aligned_pred_tilt_T_minus_M_low_deg"] = lo
                row["aligned_pred_tilt_T_minus_M_high_deg"] = hi
            else:
                row["opposed_pred_dG_mm"] = t["pred_g_mm"] - m["pred_g_mm"]
        pairs.append(row)
    write(args.out / "contact_plan_pairs.csv", pairs)
    print(f"Wrote {len(per_run)} release and {len(pairs)} pair predictions to {args.out}")


if __name__ == "__main__":
    main()
