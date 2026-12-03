"""Fit distal free-shape radii from ordered centerline picks on still photographs.

Use one independent trace per image. In Fiji open the unresized image, reset its
spatial scale to pixels, zoom in, and use Segmented Line to click the middle of
the strip about every 0.4–0.6 mm. Start 15–16 mm proximal to the tip and end
on the tip (double-click). File > Save As > XY Coordinates exports the ordered
vertices. Pass that TXT and the independent photo's calibration JSON. For
already rectified coordinates, supply a CSV with x_mm,y_mm (+y up).
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares


FIELDS = ("trace_id", "window", "requested_mm", "span_mm", "n_points", "max_gap_mm",
          "status", "radius_mm", "signed_kappa_per_mm", "rms_radial_mm", "max_abs_radial_mm",
          "chord_mm", "fitted_sagitta_mm", "radius_change_vs_primary_mm")


def read_traces(path, calibration):
    with path.open(encoding="utf-8-sig", newline="") as source:
        first = source.readline()
        source.seek(0)
        rows = [row for row in csv.reader(source, delimiter="\t" if "\t" in first else ",") if row]
    if not rows:
        raise ValueError("Empty coordinate file")
    names = [col.strip().lower() for col in rows[0]]
    if {"x_mm", "y_mm"} <= set(names):
        cols, pixels = ("x_mm", "y_mm"), False
    elif {"u", "v"} <= set(names):
        cols, pixels = ("u", "v"), True
    elif names == ["x", "y"]:
        cols, pixels = ("x", "y"), True
    else:
        if len(names) != 2:
            raise ValueError("Use x_mm,y_mm, u,v, or Fiji's two-column pixel export")
        # A headerless Fiji export contains two raw pixel coordinates per line.
        for coordinate in names:
            float(coordinate)
        names = ["u", "v"]
        rows.insert(0, names)
        cols, pixels = ("u", "v"), True
    if pixels != (calibration is not None):
        raise ValueError("Pixel picks require --calibration; world-mm picks must omit it")
    grouped = {}
    for i, row in enumerate(rows[1:], start=2):
        if len(row) != len(names):
            raise ValueError(f"Wrong column count on line {i}")
        rec = dict(zip(names,row))
        key = rec.get("trace_id",path.stem).strip()
        if not key:
            raise ValueError(f"Empty trace_id on line {i}")
        grouped.setdefault(key,[]).append([float(rec[c]) for c in cols])
    if not grouped:
        raise ValueError("No centerline points")
    grouped = {key:np.asarray(points, dtype=float) for key,points in grouped.items()}
    if any(not np.isfinite(points).all() for points in grouped.values()):
        raise ValueError("Coordinates must be finite")
    if pixels:
        config = json.loads(calibration.read_text(encoding="utf-8-sig"))
        corners = np.asarray(config["corners_px"], dtype=np.float32)
        left, top, w, h = [float(config[k]) for k in ("x_left_mm","y_top_mm","width_mm","height_mm")]
        if (corners.shape != (4,2) or not np.isfinite(corners).all() or
                not np.isfinite([left,top,w,h]).all() or min(w,h) <= 0 or
                not cv2.isContourConvex(corners) or cv2.contourArea(corners, oriented=True) < 16):
            raise ValueError("Invalid four-corner planar calibration")
        world = np.float32([(left,top),(left+w,top),(left+w,top-h),(left,top-h)])
        transform = cv2.getPerspectiveTransform(corners,world)
        for key, points in grouped.items():
            if any(cv2.pointPolygonTest(corners,tuple(p),False) < 0 for p in points):
                raise ValueError(f"{key}: a pick falls outside the calibrated rectangle")
            grouped[key] = cv2.perspectiveTransform(points[None],transform)[0]
    return grouped


def fit_window(points):
    # Local, dimensionless chord frame. The radial-distance formula below
    # remains finite as curvature approaches zero (the straight-line limit).
    d = points[-1]-points[0]
    chord = np.linalg.norm(d)
    if chord < 1e-9:
        return dict(status="coincident_endpoints")
    axis = d/chord
    normal = np.array([-axis[1],axis[0]])
    xy = (points - (points[0]+points[-1])/2) @ np.column_stack((axis,normal)) / chord
    if np.any(np.diff(xy[:,0]) < -0.01):
        return dict(status="backtracking_or_nonminor_arc", chord_mm=chord)

    def residual(params):
        height, angle, curvature = params
        n = np.array([np.sin(angle), np.cos(angle)])
        disp = xy - height*n
        # For a circle centered at (height+1/curvature)*n, this equals
        # the signed orthogonal distance, expressed in units of chord length.
        return ((2*(disp@n)-curvature*np.sum(disp**2,axis=1))
                / (1+np.linalg.norm(n-curvature*disp,axis=1)))

    result = least_squares(residual, [np.mean(xy[:,1]), 0, 0], x_scale="jac",
                           ftol=1e-13, xtol=1e-13, gtol=1e-13)
    if not result.success:
        return dict(status="fit_did_not_converge", chord_mm=chord)
    k = result.x[2]/chord
    errors = result.fun*chord
    rms = np.sqrt(np.mean(errors**2))
    summary = dict(chord_mm=chord, signed_kappa_per_mm=k,
                   rms_radial_mm=rms, max_abs_radial_mm=max(abs(errors)))
    if abs(k)*chord < 1e-8:
        return dict(summary, status="straight_within_numerical_precision",fitted_sagitta_mm=0)
    radius = 1/abs(k)
    if chord > 2*radius:
        return dict(summary, status="chord_exceeds_fitted_diameter")
    sagitta = (chord/2)**2 / (radius+np.sqrt(radius**2-(chord/2)**2))
    # This is a within-trace geometric diagnostic. It cannot bound optical,
    # calibration or specimen uncertainties that need independent measurements.
    status = "sagitta_below_twice_fit_rms" if sagitta <= 2*rms else "fit"
    return dict(summary, status=status, radius_mm=radius, fitted_sagitta_mm=sagitta)


def analyze(points, trace_id, primary, checks):
    if len(points)<2:
        raise ValueError(f"{trace_id}: need multiple ordered centerline picks")
    ds = np.linalg.norm(np.diff(points,axis=0),axis=1)
    if np.any(ds <= 1e-10):
        raise ValueError(f"{trace_id}: remove repeated adjacent picks")
    to_tip = np.r_[np.cumsum(ds[::-1])[::-1],0]
    rows = []
    for length in dict.fromkeys([primary,*checks]):
        row = dict(trace_id=trace_id, window="primary" if length==primary else "sensitivity",
                   requested_mm=length)
        # Use the nearest picked vertex, without creating synthetic endpoint
        # data. Report the actual polyline span for every fit.
        i = int(np.argmin(abs(to_tip-length)))
        row.update(span_mm=to_tip[i], n_points=len(points)-i,
                   max_gap_mm=float(ds[i:].max()) if i<len(ds) else 0)
        if to_tip[0] < length*(1-0.001):
            row["status"] = "insufficient_trace_length"
        elif len(points)-i < 6:
            row["status"] = "too_few_picks"
        else:
            row.update(fit_window(points[i:]))
        rows.append(row)
    for row in rows:
        if "radius_mm" in row and "radius_mm" in rows[0]:
            row["radius_change_vs_primary_mm"] = row["radius_mm"]-rows[0]["radius_mm"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("points", type=Path)
    parser.add_argument("--calibration", type=Path, help="Independent free-shape photo calibration for raw pixel picks")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window-mm", type=float, default=10)
    parser.add_argument("--check-mm", type=float, nargs="*", default=[8,14])
    args = parser.parse_args()
    try:
        if any(not np.isfinite(w) or w<=0 for w in [args.window_mm,*args.check_mm]):
            raise ValueError("Window lengths must be positive and finite")
        if args.out.resolve() in [p.resolve() for p in [args.points,args.calibration] if p]:
            raise ValueError("Choose an output file distinct from your inputs")
        rows = []
        for name, points in read_traces(args.points,args.calibration).items():
            rows.extend(analyze(points,name,args.window_mm,args.check_mm))
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            if row["window"] == "primary":
                print(f"{row['trace_id']}: {row['status']}, R = {row.get('radius_mm','unresolved')} mm")
    except (ValueError, OSError, KeyError, cv2.error) as err:
        parser.exit(2, f"measure_radius: {err}\n")


if __name__ == "__main__":
    main()
