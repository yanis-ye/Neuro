"""Measure a static reference in one photo or video frame. Errors are measured minus reference."""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2

from calibrate_camera import read_frame
from track_release import Plane, render_overlay, save_image, trace, write_csv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from exit_geometry import lateral_position


def measure(args):
    if not all(math.isfinite(v) for v in (args.time, args.yaw, args.offset,
                                           args.gate_mm, args.max_width_mm)):
        raise ValueError("Time, pose and silhouette settings must be finite.")
    if args.time < 0 or min(args.gate_mm, args.max_width_mm) <= 0:
        raise ValueError("Time must be nonnegative and silhouette dimensions positive.")
    if args.threshold is not None and not 0 <= args.threshold <= 255:
        raise ValueError("Threshold must be an integer from 0 to 255.")
    if math.isnan(args.radius) or args.radius == 0:
        raise ValueError("Use a nonzero signed radius in mm, or inf for a straight strip.")

    curvature = 1 / args.radius
    reference = {f"y{x}_mm": lateral_position(x, curvature, math.radians(args.yaw),
                                               args.offset) for x in (0, 5, 10)}
    reference.update(e_mm=args.offset, yaw_deg=args.yaw,
                     g_mm=reference["y10_mm"] - 2*reference["y5_mm"] + reference["y0_mm"])
    frame = read_frame(args.source, args.time)
    calibration = json.loads(args.calibration.read_text(encoding="utf-8-sig"))
    plane = Plane(calibration, frame.shape)
    gray = plane.rectify(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    # A fixed reference line can continue off-screen. End its analysis just
    # past the held-out plane; no tip or release event is measured here.
    cropped = gray.copy()
    cutoff = min(math.ceil(plane.uv(10.3, 0)[0]), plane.bounds[2])
    cropped[:, cutoff:] = 255
    observed, profile = trace(cropped, plane, args)
    ready = observed["status"] == "ok" and all(k in observed for k in reference)
    reason = "" if ready else observed["status"]
    if not ready and reason == "ok":
        reason = "missing_section_or_exit_fit"

    row = dict(source=str(args.source.resolve()), time_s=args.time,
               calibration=str(args.calibration.resolve()), radius_mm=args.radius,
               control_status="measured" if ready else "unmeasurable", reason=reason,
               yaw_method="subpixel" if args.subpixel_yaw else "binary",
               threshold=observed["threshold"], fit_rms_mm=observed.get("fit_rms_mm", ""))
    for key, expected in reference.items():
        row[key] = observed.get(key, "")
        row["reference_"+key] = expected
        row["error_"+key] = observed[key] - expected if ready else ""
    args.out.mkdir(exist_ok=True, parents=True)
    save_image(args.out/"overlay.png", render_overlay(gray, plane, [], profile))
    write_csv(args.out/"control.csv", row.keys(), [row])
    if not ready:
        raise ValueError(f"Reference frame is unmeasurable ({reason}). Inspect overlay.png.")
    print(f"Measured static control. Signed errors in {args.out/'control.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="still image or video")
    parser.add_argument("--time", type=float, default=0, help="video time in seconds")
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True,
                        help="one directory per control image or annotated frame")
    parser.add_argument("--yaw", type=float, required=True, metavar="DEG",
                        help="independent reference tangent relative to the fixed x axis")
    parser.add_argument("--offset", type=float, required=True, metavar="MM",
                        help="independent reference y coordinate at the outlet")
    parser.add_argument("--radius", type=float, default=math.inf, metavar="MM",
                        help="signed reference radius; omitted or inf for a straight reference")
    parser.add_argument("--threshold", type=int, help="dark foreground threshold (default Otsu)")
    parser.add_argument("--subpixel-yaw", action="store_true", help="Refine near-exit yaw using gray-level centroids")
    parser.add_argument("--gate-mm", type=float, default=1.5)
    parser.add_argument("--max-width-mm", type=float, default=1.3)
    try:
        measure(parser.parse_args())
    except (ValueError, OSError, KeyError, ZeroDivisionError, cv2.error) as exc:
        parser.exit(2, f"control_frame: {exc}\n")


if __name__ == "__main__":
    main()
