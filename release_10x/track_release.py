"""Track a dark, backlit strip in a stationary planar release video.

Coordinates are in the fixed laboratory frame (millimeters, +x downstream, +y up).
See --help for video inspection, calibration fields and the stationary-pose rule.
"""

import argparse
import csv
import json
import math
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np


FIELDS = ("frame", "time_s", "status", "tip_x_mm", "tip_y_mm", "y0_mm", "y5_mm",
          "y10_mm", "g_mm", "yaw_deg", "e_mm", "fit_e_mm", "fit_rms_mm", "threshold")


def save_image(path, pixels):
    ok, encoded = cv2.imencode(".png", pixels)
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    encoded.tofile(str(path))


class Plane:
    def __init__(self, config, frame_shape):
        self.corners = np.asarray(config["corners_px"], dtype=np.float32)
        height, width = frame_shape[:2]
        if "frame_size_px" in config and list(config["frame_size_px"]) != [width, height]:
            raise ValueError("Calibration image size differs from the video. Check camera setup and crop.")
        if self.corners.shape != (4, 2) or not np.isfinite(self.corners).all():
            raise ValueError("corners_px must be four finite [u,v] pairs in UL,UR,LR,LL order")
        if (np.any(self.corners < 0) or np.any(self.corners > [width-1, height-1])
                or not cv2.isContourConvex(self.corners)
                or cv2.contourArea(self.corners, oriented=True) < 16):
            raise ValueError("Calibration corners must be in frame and clockwise in image coordinates")
        if "px_per_mm" in config and "mm_per_px" in config:
            if not np.isclose(config["px_per_mm"] * config["mm_per_px"], 1):
                raise ValueError("px_per_mm disagrees with mm_per_px")
        self.scale = float(config["px_per_mm"] if "px_per_mm" in config else 1/config["mm_per_px"])
        left, top, w, h = (float(config[key]) for key in
                           ("x_left_mm", "y_top_mm", "width_mm", "height_mm"))
        if not np.isfinite([left, top, w, h, self.scale]).all() or min(w, h, self.scale) <= 0:
            raise ValueError("Calibration dimensions and resolution must be positive and finite")
        if not left <= 0 < 10 < left+w or not top-h < 0 < top:
            raise ValueError("Calibration rectangle must contain the outlet and extend beyond x=10")
        # Align the nominal outlet with an integer rectified pixel. Mapping of the
        # four physical corner coordinates is still exact at the requested scale.
        self.u0 = math.ceil(-left*self.scale)
        self.v0 = math.ceil(top*self.scale)
        dst = np.float32([self.uv(x,y) for x,y in
                          [(left,top), (left+w,top), (left+w,top-h), (left,top-h)]])
        self.size = (math.ceil(float(dst[2,0]))+1, math.ceil(float(dst[2,1]))+1)
        if math.prod(self.size) > 24_000_000:
            raise ValueError("Rectified image is too large. Reduce px_per_mm.")
        self.homography = cv2.getPerspectiveTransform(self.corners, dst)
        xmin, ymin, xmax, ymax = map(float, config.get("roi_mm", [left,top-h,left+w,top]))
        xmin, ymin = max(left, xmin, -0.35), max(top-h,ymin)
        xmax, ymax = min(left+w,xmax), min(top,ymax)
        if not xmin <= 0 < 10 < xmax or not ymin < 0 < ymax:
            raise ValueError("roi_mm must include the outlet and the target in its interior")
        x1,y1 = self.uv(xmin,ymax)
        x2,y2 = self.uv(xmax,ymin)
        self.bounds = math.ceil(x1-1e-7), math.ceil(y1-1e-7), math.floor(x2+1e-7), math.floor(y2+1e-7)

    def uv(self, x, y):
        return self.u0 + x*self.scale, self.v0 - y*self.scale

    def rectify(self, img):
        return cv2.warpPerspective(img, self.homography, self.size, flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def exit_window(x):
    return (x >= 0.3-1e-8) & (x <= 3.0+1e-8)


def subpixel_exit(gray, plane, x, y, thickness):
    """Refine near-exit center points using a local gray-level centroid."""
    half = math.ceil(np.median(thickness) / 2) + 3
    u = np.rint(plane.u0 + x * plane.scale).astype(int)
    center = np.rint(plane.v0 - y * plane.scale).astype(int)
    _, v1, _, v2 = plane.bounds
    valid = (center - half - 10 >= v1) & (center + half + 10 <= v2)
    v, u = center[valid, None], u[valid, None]
    band = v + np.arange(-half, half + 1)
    flanks = v + np.r_[np.arange(-half - 10, -half - 3), np.arange(half + 4, half + 11)]
    baseline = np.median(gray[flanks, u], axis=1, keepdims=True)
    weights = np.maximum(baseline - gray[band, u], 0)
    mass = weights.sum(axis=1)
    usable = (mass > 0) & (weights.max(axis=1) >= 10)
    y_refined = (plane.v0 - (weights[usable] * band[usable]).sum(axis=1) / mass[usable]) / plane.scale
    return x[valid][usable], y_refined


def near_exit(x, y):
    # A quadratic absorbs the leading curvature term. No downstream section
    # (5 or 10 mm) enters this estimate of the tangent at the outlet.
    mask = exit_window(x)
    xx, yy = x[mask], y[mask]
    if len(xx) < 8 or xx[-1]-xx[0] < 2.5:
        return {}
    design = np.column_stack((np.ones(len(xx)), xx, xx**2))
    weights = np.ones(len(xx))
    for _ in range(4):
        root = np.sqrt(weights)
        coef = np.linalg.lstsq(design*root[:,None], yy*root, rcond=None)[0]
        residual = yy-design@coef
        mad = np.median(abs(residual-np.median(residual)))
        weights = np.minimum(1.0, max(0.015, 2*mad)/np.maximum(abs(residual), 1e-10))
    return dict(yaw_deg=float(np.degrees(np.arctan(coef[1]))), fit_e_mm=float(coef[0]),
                fit_rms_mm=float(np.sqrt(np.mean(residual**2))))


def trace(gray, plane, args):
    x1,v1,x2,v2 = plane.bounds
    roi = gray[v1:v2+1,x1:x2+1]
    mode = cv2.THRESH_BINARY_INV | (cv2.THRESH_OTSU if args.threshold is None else 0)
    threshold, mask = cv2.threshold(roi, args.threshold or 0, 255, mode)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    row = dict(status="empty", threshold=float(threshold))
    u0, v0 = plane.u0-x1, plane.v0-v1
    scale = plane.scale
    guard = max(1, int(np.ceil(0.20*scale)))
    candidates = []
    min_area = max(4, int(scale**2 * 0.025))
    for component in range(1,count):
        u, v, width, height, area = stats[component]
        if area < min_area or u > u0+guard or u+width-1 < u0:
            continue
        start = max(0, u0-guard)
        gate = labels[max(0, int(v0-args.gate_mm*scale)):int(v0+args.gate_mm*scale)+1,
                      start:u0+guard+1]
        if np.any(gate == component):
            candidates.append(component)
    if not candidates:
        if np.any(stats[1:,cv2.CC_STAT_AREA] >= min_area):
            row["status"] = "unanchored_or_wrong_direction"
        return row, None
    if len(candidates) > 1:
        row["status"] = "ambiguous_outlet"
        return row, None
    component = candidates[0]
    u, v, width, height, _ = stats[component]
    if v == 0 or v+height == roi.shape[0] or u+width == roi.shape[1]:
        row["status"] = "clipped"
        return row, None
    # One connected, x-monotone silhouette. Multiple disjoint runs in a
    # downstream column indicate a fork, a folded strip, or foreground clutter.
    silhouette = labels[v:v+height,u:u+width] == component
    top = np.argmax(silhouette, axis=0)
    bottom = height - 1 - np.argmax(silhouette[::-1], axis=0)
    thickness = bottom-top+1
    x = (np.arange(u,u+width)-u0)/scale
    y = (v0-v-(top+bottom)*0.5)/scale
    downstream = x >= 0
    if x[-1] < 0.25:
        row["status"] = "too_short_or_wrong_direction"
        return row, None
    voids = thickness-silhouette.sum(axis=0)
    if (np.any(voids[downstream] > max(1, round(0.09*scale))) or
            np.any(thickness[downstream] > args.max_width_mm*scale+1)):
        row["status"] = "ambiguous_silhouette"
        return row, None
    row.update(status="ok", tip_x_mm=float(x[-1]), tip_y_mm=float(y[-1]))
    for section in (0,5,10):
        if x[0] <= section <= x[-1]:  # deliberately never extrapolate
            row[f"y{section}_mm"] = float(np.interp(section,x,y))
    if "y0_mm" in row:
        row["e_mm"] = row["y0_mm"]
    if all(f"y{s}_mm" in row for s in (0,5,10)):
        row["g_mm"] = row["y10_mm"] - 2*row["y5_mm"] + row["y0_mm"]
    if getattr(args, "subpixel_yaw", False):
        near = exit_window(x)
        if np.any(near):
            row.update(near_exit(*subpixel_exit(gray, plane, x[near], y[near], thickness[near])))
    else:
        row.update(near_exit(x, y))
    return row, (x, y)


def inspect_planes(img, plane):
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    x1,v1,x2,v2 = plane.bounds
    cv2.rectangle(out, (x1,v1), (x2,v2), (120,175,100), 1)
    for section in (0,5,10):
        u = round(plane.uv(section,0)[0])
        cv2.line(out,(u,v1),(u,v2),(190,115,30),1)
    return out


def render_overlay(gray, plane, tips, profile):
    out = inspect_planes(gray, plane)
    for x,y in tips:
        u,v = plane.uv(x,y)
        cv2.circle(out,(round(u),round(v)),1,(10,110,225),-1)
    if profile is not None:
        u,v = plane.uv(*profile)
        pts = np.rint(np.column_stack((u,v))).astype("int32")
        cv2.polylines(out, [pts], False,(20,205,40),1,cv2.LINE_AA)
    return out


def write_csv(path, names, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def analyze(cap, frame0, fps, plane, args):
    rows, tips = [], []
    window = deque()
    selected = None
    profile = None
    overlay_gray = None
    overlay_frame = 0
    saw_below = False
    first_tracked_tip = None
    furthest = -math.inf
    backtracked = False
    stop_tip = None
    stop_seen = False
    stop_obscured = False
    advanced_after_stop = False
    saw_target = False
    saw_complete_target = False
    passed_target = False
    saw_hold_time = False
    initial = frame0
    index = 0
    while True:
        if index == 0:
            frame = initial
        else:
            ok, frame = cap.read()
            if not ok:
                break
        if index % args.stride == 0:
            gray = plane.rectify(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
            row, line = trace(gray, plane, args)
            row.update(frame=index, time_s=index/fps)
            rows.append(row)
            if overlay_gray is None:
                overlay_gray = gray
            if line is not None:
                tips.append((row["tip_x_mm"], row["tip_y_mm"]))
                if selected is None:
                    overlay_gray, overlay_frame = gray, index
            if selected is None:
                tip = row.get("tip_x_mm", -math.inf)
                if np.isfinite(tip):
                    if first_tracked_tip is None:
                        first_tracked_tip = tip
                    backtracked |= furthest-tip > args.backtrack_mm+1e-8
                    furthest = max(furthest, tip)
                saw_below |= 0 < tip < 10
                passed_target |= tip > 10.4+1e-8
                in_target = 10 <= tip <= 10.4+1e-8
                saw_target |= in_target
                after_stop = args.hold_from_frame is None or index >= args.hold_from_frame
                if args.hold_from_frame is not None and after_stop:
                    if not stop_seen:
                        stop_seen = True
                        stop_tip = row.get("tip_x_mm")
                        stop_obscured = stop_tip is None
                    if stop_tip is not None:
                        advanced_after_stop |= tip-stop_tip > args.settle_range_mm+1e-8
                eligible = (after_stop and "g_mm" in row and "yaw_deg" in row and in_target
                            and row["fit_rms_mm"] <= args.max_fit_rms_mm)
                saw_complete_target |= eligible
                approach = saw_below and first_tracked_tip < 10
                if (eligible and approach and not passed_target and not backtracked
                        and not advanced_after_stop and not stop_obscured):
                    window.append(row)
                    # Smallest contiguous sequence spanning at least hold_s.
                    while len(window)>1 and row["time_s"]-window[1]["time_s"] >= args.hold_s:
                        window.popleft()
                    if row["time_s"]-window[0]["time_s"]+1e-10 >= args.hold_s and len(window)>=3:
                        saw_hold_time = True
                        stable = all(np.ptp([r[k] for r in window]) <= args.settle_range_mm+1e-10
                                     for k in ("tip_x_mm","y0_mm","y5_mm","y10_mm"))
                        if stable:
                            # Use the last actual frame in the first qualifying
                            # interval, whose pixels and measured line are in hand.
                            selected = row.copy()
                            selected.update(hold_start_frame=window[0]["frame"], hold_end_frame=index,
                                            window_start_frame=window[0]["frame"], window_end_frame=index,
                                            hold_frames=len(window), observed_approach=bool(saw_below))
                            profile = line
                            overlay_gray = gray
                            overlay_frame = index
                else:
                    window.clear()
        index += 1
    if selected is None:
        reason = ("no_settled_window" if saw_hold_time or saw_complete_target else
                  "unmeasurable_sections_or_yaw" if saw_target else
                  "target_not_observed")
        if passed_target:
            reason += "_before_overrun"
        if first_tracked_tip is not None and first_tracked_tip >= 10:
            reason = "no_observed_approach"
        elif backtracked:
            reason = "retraction_before_settled_pose"
        elif args.hold_from_frame is not None and not stop_seen:
            reason = "feed_stop_outside_analyzed_video"
        elif stop_obscured:
            reason = "feed_stop_tip_obscured"
        elif advanced_after_stop:
            reason = "tip_advanced_after_feed_stop"
        selected = dict(status="rejected", reason=reason)
    else:
        selected["reason"] = ""
    selected.update(video=str(args.video.resolve()), calibration=str(args.calibration.resolve()),
                    fps=fps, decoded_frames=index, analyzed_frames=len(rows),
                    overlay_frame=overlay_frame,
                    first_tracked_tip_x_mm=first_tracked_tip,
                    hold_from_frame=args.hold_from_frame,
                    status_counts=dict(Counter(row["status"] for row in rows)),
                    settings=dict(stride=args.stride, threshold=args.threshold, hold_s=args.hold_s,
                                  yaw_method="subpixel" if args.subpixel_yaw else "binary",
                                  settle_range_mm=args.settle_range_mm, gate_mm=args.gate_mm,
                                  max_width_mm=args.max_width_mm, max_fit_rms_mm=args.max_fit_rms_mm,
                                  backtrack_mm=args.backtrack_mm,
                                  stationary_metrics=["tip_x_mm","y0_mm","y5_mm","y10_mm"],
                                  target_tip_window_mm=[10.0,10.4]))
    write_csv(args.out/"frames.csv", FIELDS, rows)
    centers = [] if profile is None else (dict(x_mm=x, y_mm=y) for x,y in zip(*profile))
    write_csv(args.out/"centerline.csv", ("x_mm","y_mm"), centers)
    save_image(args.out/"overlay.png", render_overlay(overlay_gray,plane,tips,profile))
    (args.out/"trial.json").write_text(json.dumps(selected, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(selected, ensure_ascii=True))


def run(args):
    if args.hold_from_frame is not None and args.hold_from_frame < 0:
        raise ValueError("Feed-stop frame must be a nonnegative index")
    if args.stride<1 or min(args.hold_s,args.settle_range_mm,args.gate_mm,args.max_width_mm,
                            args.max_fit_rms_mm,args.backtrack_mm)<=0:
        raise ValueError("Stride, hold duration and tolerances must be positive")
    if args.threshold is not None and not 0 < args.threshold < 255:
        raise ValueError("Threshold must be an integer between 1 and 254")
    cap = cv2.VideoCapture(str(args.video))
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Could not decode the video: {args.video}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Missing a usable video frame rate")
        if args.probe:
            print(json.dumps(dict(width=frame.shape[1],height=frame.shape[0],fps=fps,
                                  frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))))
            return
        if args.out is None:
            raise ValueError("Specify --out DIRECTORY")
        plane = None
        if args.calibration:
            config = json.loads(args.calibration.read_text(encoding="utf-8-sig"))
            plane = Plane(config, frame.shape)
        if args.sample is not None:
            if args.sample < 0:
                raise ValueError("Sample time must be nonnegative")
            if args.sample > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, round(args.sample*fps))
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("Sample time is outside the decodable video")
            args.out.mkdir(parents=True, exist_ok=True)
            save_image(args.out/"sample_raw.png",frame)
            if plane:
                gray = plane.rectify(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
                save_image(args.out/"sample_rectified.png",inspect_planes(gray,plane))
            return
        if plane is None:
            raise ValueError("Specify --calibration FILE to track the video")
        args.out.mkdir(parents=True, exist_ok=True)
        analyze(cap, frame, fps, plane, args)
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, help="JSON: corners_px (UL,UR,LR,LL), "
                        "x_left_mm,y_top_mm,width_mm,height_mm,px_per_mm, optional roi_mm [xmin,ymin,xmax,ymax]")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--probe", action="store_true", help="Print dimensions, frame rate and frame count")
    parser.add_argument("--sample", type=float, metavar="SECONDS", help="Save a raw frame and optional rectification preview")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--threshold", type=int, help="Dark-foreground intensity cutoff (default Otsu per frame)")
    parser.add_argument("--subpixel-yaw", action="store_true", help="Refine near-exit yaw using gray-level centroids")
    parser.add_argument("--hold-s", type=float, default=0.25)
    parser.add_argument("--hold-from-frame", type=int, metavar="INDEX", help="First frame at or after independently observed feed stop (zero-based)")
    parser.add_argument("--backtrack-mm", type=float, default=0.30, help="Reject a pre-selection pullback exceeding this distance from the tracked maximum")
    parser.add_argument("--settle-range-mm", type=float, default=0.12, help="Allowed peak-to-peak span in tip x, y(0), y(5), y(10)")
    parser.add_argument("--gate-mm", type=float, default=1.5, help="Outlet gate half-height in mm")
    parser.add_argument("--max-width-mm", type=float, default=1.3, help="Maximum observed vertical silhouette thickness")
    parser.add_argument("--max-fit-rms-mm", type=float, default=0.10, help="Maximum near-exit centerline fit residual")
    try:
        run(parser.parse_args())
    except (ValueError, OSError, KeyError, ZeroDivisionError, cv2.error) as exc:
        parser.exit(2, f"track_release: {exc}\n")


if __name__ == "__main__":
    main()
