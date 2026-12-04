"""How precisely can track_release.py read a known arc from a rendered top view?

Renders an edge-on strip (dark band, 0.10 mm thick) on a bright background in the
already rectified frame, with antialiased edges, optical blur and sensor noise, and
runs the unmodified trace() / near_exit() from ../release_10x/track_release.py.
Errors are measured minus true, for y(0), y(5), y(10), G, e and the exit tangent.

This isolates pixel sampling, blur, noise and the software's own estimators. It
does not include lens or homography error, refraction, depth (parallax) or
transparency artefacts of real PET; those enter the bounds through the bench
controls. Run:  python -B raster_errors.py
"""

import csv
import math
import sys
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "release_10x"))
from exit_geometry import lateral_position  # noqa: E402
from track_release import trace  # noqa: E402

OUT = HERE / "results"
TRACE_ARGS = Namespace(threshold=None, gate_mm=1.5, max_width_mm=1.3)
SUPER = 8  # supersampling factor for area-exact rendering


class RectifiedPlane:
    """The attributes trace() reads from track_release.Plane, for x in [-1, 12] mm."""

    def __init__(self, scale):
        self.scale = scale
        self.u0, self.v0 = round(1.0 * scale), round(3.0 * scale)
        self.size = (round(13 * scale) + 1, round(6 * scale) + 1)
        x1, v1 = self.uv(-0.35, 2.5)
        x2, v2 = self.uv(11.5, -2.5)
        self.bounds = (math.ceil(x1), math.ceil(v1), math.floor(x2), math.floor(v2))

    def uv(self, x, y):
        return self.u0 + x * self.scale, self.v0 - y * self.scale


def centerline(x, radius, alpha, e):
    x = np.asarray(x, dtype=float)
    y = np.array([lateral_position(v, 1 / radius, alpha, e) if v >= 0 else e + v * math.tan(alpha)
                  for v in x])
    theta = np.where(x >= 0, np.arcsin(np.clip(math.sin(alpha) + np.maximum(x, 0) / radius, -1, 1)),
                     alpha)
    return y, theta


def render(plane, radius, alpha, e, thickness, tip, blur_px, noise, levels, rng):
    background, strip_level = levels
    width, height = plane.size
    yy, xx = np.indices((height, width))
    image = (background + 6 * xx / width - 4 * yy / height).astype(np.float64)
    xs = np.linspace(-0.6, tip, 1800)
    ys, theta = centerline(xs, radius, alpha, e)
    half = thickness / 2
    top = np.column_stack((xs - half * np.sin(theta), ys + half * np.cos(theta)))
    bottom = np.column_stack((xs + half * np.sin(theta), ys - half * np.cos(theta)))
    poly = np.vstack((top, bottom[::-1]))
    pixels = np.column_stack(plane.uv(poly[:, 0], poly[:, 1]))
    # Exact-enough area coverage: fill at SUPER x resolution inside the strip's
    # bounding rows, then box-average back to camera pixels.
    v_lo = max(int(math.floor(pixels[:, 1].min())) - 2, 0)
    v_hi = min(int(math.ceil(pixels[:, 1].max())) + 3, height)
    fine = np.zeros(((v_hi - v_lo) * SUPER, width * SUPER), dtype=np.uint8)
    shifted = (pixels - [0, v_lo]) * SUPER + (SUPER - 1) / 2
    cv2.fillPoly(fine, [np.round(shifted * 16).astype(np.int32)], 1, cv2.LINE_8, shift=4)
    cover = np.zeros((height, width))
    cover[v_lo:v_hi] = fine.reshape(v_hi - v_lo, SUPER, width, SUPER).mean(axis=(1, 3))
    image = image * (1 - cover) + strip_level * cover
    if blur_px > 0:
        image = cv2.GaussianBlur(image, (0, 0), blur_px)
    image += rng.normal(0, noise, image.shape)
    return np.clip(np.round(image), 0, 255).astype(np.uint8)


def truth(radius, alpha, e):
    y = {s: lateral_position(s, 1 / radius, alpha, e) for s in (0, 5, 10)}
    return dict(y0_mm=y[0], y5_mm=y[5], y10_mm=y[10], g_mm=y[10] - 2 * y[5] + y[0],
                e_mm=e, yaw_deg=math.degrees(alpha))


def subpixel_centerline(image, plane, x, y_binary, thickness_mm=0.10):
    """Grey-level centroid of the dark band in each tracked column (candidate estimator).

    The binary centre from trace() is quantized to half a pixel; weighting the band's
    darkness removes most of that staircase."""
    img = image.astype(np.float64)
    half = int(math.ceil(0.5 * thickness_mm * plane.scale)) + 3
    out = np.full(len(x), np.nan)
    for i, (xv, yv) in enumerate(zip(x, y_binary)):
        u = int(round(plane.u0 + xv * plane.scale))
        vc = plane.v0 - yv * plane.scale
        v_lo, v_hi = int(math.floor(vc - half)), int(math.ceil(vc + half))
        if v_lo - 10 < 0 or v_hi + 10 >= img.shape[0]:
            continue
        column = img[:, u]
        background = np.median(np.r_[column[v_lo - 10:v_lo - 3], column[v_hi + 4:v_hi + 11]])
        vs = np.arange(v_lo, v_hi + 1)
        weights = np.clip(background - column[vs], 0, None)
        if weights.sum() <= 0:
            continue
        out[i] = (plane.v0 - (weights @ vs) / weights.sum()) / plane.scale
    return out


def tangent_quadratic(x, y, lo=0.3, hi=3.0):
    m = (x >= lo) & (x <= hi) & np.isfinite(y)
    coef = np.polyfit(x[m], y[m], 2)
    return math.atan(coef[1]), coef[2]


def tangent_known_curvature(x, y, radius, lo=0.3, hi=3.0):
    """Fit e and alpha of the exact arc with the independently measured radius."""
    from scipy.optimize import least_squares
    m = (x >= lo) & (x <= hi) & np.isfinite(y)
    xs, ys = x[m], y[m]
    k = 1 / radius
    a0, e0 = tangent_quadratic(x, y, lo, hi)

    def resid(p):
        e, a = p
        return np.array([lateral_position(v, k, a, e) for v in xs]) - ys

    fit = least_squares(resid, [e0, a0], xtol=1e-12, ftol=1e-12)
    return fit.x[1], fit.x[0]


CONDITIONS = [
    # name, px/mm, blur sigma (px), noise (grey levels), (background, strip grey)
    ("50px_sharp", 50, 0.6, 3, (215, 60)),
    ("50px_blurred", 50, 1.4, 3, (215, 60)),
    ("50px_lowcontrast", 50, 1.0, 4, (215, 150)),
    ("87px_sharp", 87, 0.6, 3, (215, 60)),
    ("87px_blurred", 87, 1.4, 3, (215, 60)),
    ("87px_lowcontrast", 87, 1.0, 4, (215, 150)),
]


def run(draws=200, seed=20261204):
    rng = np.random.default_rng(seed)
    rows = []
    for name, scale, blur, noise, levels in CONDITIONS:
        plane = RectifiedPlane(scale)
        for i in range(draws):
            radius = float(rng.choice([85.0, 185.0])) * rng.uniform(0.9, 1.1)
            alpha = math.radians(rng.uniform(-1.0, 4.5))
            e = rng.uniform(-0.05, 0.10)
            tip = rng.uniform(10.05, 10.35)
            image = render(plane, radius, alpha, e, 0.10, tip, blur, noise, levels, rng)
            measured, profile = trace(image, plane, TRACE_ARGS)
            row = dict(condition=name, px_per_mm=scale, blur_px=blur, noise=noise,
                       contrast=levels[0] - levels[1], draw=i, R_mm=radius,
                       alpha_deg=math.degrees(alpha), e_true_mm=e, status=measured["status"])
            ok = measured["status"] == "ok" and all(k in measured for k in
                                                     ("y10_mm", "g_mm", "yaw_deg"))
            for key, value in truth(radius, alpha, e).items():
                row[f"err_{key}"] = (measured[key] - value) if ok else math.nan
            row["fit_rms_mm"] = measured.get("fit_rms_mm", math.nan)
            if ok:
                px, py = profile
                sub = subpixel_centerline(image, plane, px, py)
                true_alpha = math.degrees(alpha)
                # Candidate estimators (not in the shipped software).
                a, _ = tangent_quadratic(px, sub)
                row["err_yaw_subpixel_quadratic_deg"] = math.degrees(a) - true_alpha
                for label, r_used in (("", radius), ("_R+5pct", radius * 1.05)):
                    a, _ = tangent_known_curvature(px, py, r_used)
                    row[f"err_yaw_binary_knownR{label}_deg"] = math.degrees(a) - true_alpha
                    a, _ = tangent_known_curvature(px, sub, r_used)
                    row[f"err_yaw_subpixel_knownR{label}_deg"] = math.degrees(a) - true_alpha
                a, _ = tangent_known_curvature(px, sub, radius, 0.3, 4.5)
                row["err_yaw_subpixel_knownR_0p3to4p5_deg"] = math.degrees(a) - true_alpha
                for sec in (0, 5, 10):
                    yv = float(np.interp(sec, px, sub))
                    row[f"err_y{sec}_subpixel_mm"] = yv - lateral_position(sec, 1 / radius, alpha, e)
                row["err_g_subpixel_mm"] = (row["err_y10_subpixel_mm"] - 2 * row["err_y5_subpixel_mm"]
                                            + row["err_y0_subpixel_mm"])
            rows.append(row)
    return rows


def summarize(rows):
    keys = ["err_y0_mm", "err_y5_mm", "err_y10_mm", "err_g_mm", "err_e_mm", "err_yaw_deg",
            "err_y0_subpixel_mm", "err_y10_subpixel_mm", "err_g_subpixel_mm",
            "err_yaw_subpixel_quadratic_deg", "err_yaw_binary_knownR_deg",
            "err_yaw_subpixel_knownR_deg", "err_yaw_subpixel_knownR_0p3to4p5_deg",
            "err_yaw_binary_knownR_R+5pct_deg", "err_yaw_subpixel_knownR_R+5pct_deg"]
    summary = []
    for name, *_ in CONDITIONS:
        subset = [r for r in rows if r["condition"] == name]
        good = [r for r in subset if r["status"] == "ok" and math.isfinite(r["err_y10_mm"])]
        out = dict(condition=name, draws=len(subset), tracked=len(good))
        for key in keys:
            values = np.array([r[key] for r in good])
            out[f"{key}_mean"] = float(values.mean())
            out[f"{key}_sd"] = float(values.std(ddof=1))
            out[f"{key}_p99_abs"] = float(np.percentile(np.abs(values), 99))
            out[f"{key}_max_abs"] = float(np.abs(values).max())
        # Same-section difference between two independent strips (Delta y).
        y10 = np.array([r["err_y10_mm"] for r in good])
        diff = y10[: len(y10) // 2 * 2].reshape(-1, 2) @ np.array([1.0, -1.0])
        out["err_dy10_pair_sd"] = float(diff.std(ddof=1))
        summary.append(out)
    return summary


def main():
    rows = run()
    summary = summarize(rows)
    OUT.mkdir(exist_ok=True)
    for name, data in (("raster_errors.csv", rows), ("raster_error_summary.csv", summary)):
        with (OUT / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for s in summary:
        print(f"{s['condition']:18s} yaw sd/p99 (deg): shipped {s['err_yaw_deg_sd']:.3f}/"
              f"{s['err_yaw_deg_p99_abs']:.3f}  subpix-quad {s['err_yaw_subpixel_quadratic_deg_sd']:.3f}/"
              f"{s['err_yaw_subpixel_quadratic_deg_p99_abs']:.3f}  binary-knownR "
              f"{s['err_yaw_binary_knownR_deg_sd']:.3f}/{s['err_yaw_binary_knownR_deg_p99_abs']:.3f}  "
              f"subpix-knownR {s['err_yaw_subpixel_knownR_deg_sd']:.3f}/"
              f"{s['err_yaw_subpixel_knownR_deg_p99_abs']:.3f}  subpix-knownR-4.5mm "
              f"{s['err_yaw_subpixel_knownR_0p3to4p5_deg_sd']:.3f}/"
              f"{s['err_yaw_subpixel_knownR_0p3to4p5_deg_p99_abs']:.3f}  R+5% bias "
              f"{s['err_yaw_subpixel_knownR_R+5pct_deg_mean']:+.3f}")
        print(f"{'':18s} y10 sd subpix {1000*s['err_y10_subpixel_mm_sd']:.1f} um, "
              f"G sd subpix {1000*s['err_g_subpixel_mm_sd']:.1f} um (p99 "
              f"{1000*s['err_g_subpixel_mm_p99_abs']:.1f}), y0 sd subpix "
              f"{1000*s['err_y0_subpixel_mm_sd']:.1f} um")
        print(f"{s['condition']:18s} tracked {s['tracked']}/{s['draws']}  "
              f"y10 sd {1000*s['err_y10_mm_sd']:.1f} um (p99 {1000*s['err_y10_mm_p99_abs']:.1f}, "
              f"bias {1000*s['err_y10_mm_mean']:+.1f})  e sd {1000*s['err_e_mm_sd']:.1f} um  "
              f"G sd {1000*s['err_g_mm_sd']:.1f} um (p99 {1000*s['err_g_mm_p99_abs']:.1f})  "
              f"yaw sd {s['err_yaw_deg_sd']:.3f} deg (p99 {s['err_yaw_deg_p99_abs']:.3f}, "
              f"bias {s['err_yaw_deg_mean']:+.3f})")


if __name__ == "__main__":
    main()
