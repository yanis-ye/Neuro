"""Map a calibration frame to the water-plane coordinate system, in mm."""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np


LABELS = ["upper left", "upper right", "lower right", "lower left",
          "nominal outlet (0,0)", "independent mark (10,0)"]


def read_frame(path, seconds):
    # imdecode handles Unicode Windows paths on older OpenCV builds.
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    else:
        stream = cv2.VideoCapture(str(path.resolve()))
        try:
            stream.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
            ok, frame = stream.read()
            if not ok:
                frame = None
        finally:
            stream.release()
    if frame is None:
        raise ValueError(f"Cannot read frame at {seconds:g} s from {path}")
    return frame


def click_points(frame):
    scale = min(1.0, 1200 / frame.shape[1], 720 / frame.shape[0])
    shown = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    points = []
    title = "Water-plane calibration"

    def mouse(event, x, y, flags, user_data):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(LABELS):
            points.append((x / scale, y / scale))
        if event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, mouse)
    try:
        while True:
            display = shown.copy()
            for i, (x, y) in enumerate(points):
                location = (round(x * scale), round(y * scale))
                cv2.drawMarker(display, location, (0, 128, 255), markerSize=15)
                cv2.putText(display, str(i + 1), location, 0, 0.65, (0, 30, 160), 2)
            message = ("Click " + LABELS[len(points)] if len(points) < len(LABELS)
                       else "Enter to accept")
            cv2.rectangle(display, (0, 0), (display.shape[1], 29), (25, 25, 25), -1)
            cv2.putText(display, message + "   |   right click: undo   Esc: cancel",
                        (6, 21), 0, 0.52, (255, 255, 255), 1)
            cv2.imshow(title, display)
            key = cv2.waitKey(30) & 255
            if key in (10, 13) and len(points) == len(LABELS):
                return points
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Calibration cancelled")
    finally:
        cv2.destroyAllWindows()


def calibrate(points, image_shape, left, top, width, height, px_per_mm, tolerance):
    pts = np.asarray(points, np.float32)
    h, w = image_shape[:2]
    if (pts.shape != (6, 2) or not np.isfinite(pts).all()
            or not np.isfinite([left, top, width, height, px_per_mm, tolerance]).all()
            or min(width, height, px_per_mm, tolerance) <= 0):
        raise ValueError("Need six finite pixel coordinates and positive dimensions.")
    if ((pts < 0).any() or (pts[:, 0] >= w).any() or (pts[:, 1] >= h).any()
            or not cv2.isContourConvex(pts[:4]) or cv2.contourArea(pts[:4], oriented=True) <= 0):
        raise ValueError("Check image coordinates, corner order, and camera mirroring.")
    if not (left < 0 and left + width > 10 and top > 0 and top - height < 0):
        raise ValueError("The calibration rectangle must contain both check marks.")
    world = np.float32([(left, top), (left + width, top),
                        (left + width, top - height), (left, top - height)])
    transform = cv2.getPerspectiveTransform(pts[:4], world)
    check = cv2.perspectiveTransform(pts[4:][None, :, :], transform)[0]
    errors = np.linalg.norm(check - [(0, 0), (10, 0)], axis=1)
    if max(errors) > tolerance:
        raise ValueError(f"Held-out check errors {errors.round(4)} mm exceed {tolerance} mm. "
                         "Recheck the target, view and landmarks.")
    if not (left <= -0.3 and left + width >= 14 and top >= 2.5 and top - height <= -2.5):
        raise ValueError("The tracking ROI x=-0.3..14, y=-2.5..2.5 mm must fit inside the target.")
    return dict(corners_px=pts[:4].tolist(), x_left_mm=left, y_top_mm=top,
                width_mm=width, height_mm=height, px_per_mm=px_per_mm,
                roi_mm=[-0.3, -2.5, 14, 2.5], frame_size_px=[w, h],
                check_points_px=pts[4:].tolist(), check_errors_mm=errors.tolist(),
                max_check_error_mm=tolerance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="calibration photo or fixed-camera video")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--time", type=float, default=0)
    parser.add_argument("--points", type=Path, help="CSV with u,v in the six landmark order")
    parser.add_argument("--left", type=float, default=-5)
    parser.add_argument("--top", type=float, default=6)
    parser.add_argument("--width", type=float, default=22)
    parser.add_argument("--height", type=float, default=12)
    parser.add_argument("--px-per-mm", type=float, default=60)
    parser.add_argument("--max-error", type=float, default=0.04)
    args = parser.parse_args()
    frame = read_frame(args.source, args.time)
    if args.points:
        with args.points.open(encoding="utf-8-sig", newline="") as f:
            points = [(float(p["u"]), float(p["v"])) for p in csv.DictReader(f)]
    else:
        points = click_points(frame)
    record = calibrate(points, frame.shape, args.left, args.top, args.width, args.height,
                       args.px_per_mm, args.max_error)
    record["source"] = str(args.source.resolve())
    record["source_time_s"] = args.time
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("Held-out error (outlet, 10-mm mark), mm:", record["check_errors_mm"])
    print(args.out.resolve())


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, cv2.error) as err:
        sys.exit(str(err))
