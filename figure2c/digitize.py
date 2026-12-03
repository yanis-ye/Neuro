"""Reanalyse the two public Fig. 2C insets. Requires numpy and Pillow."""

from csv import DictWriter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
# Source-image (x,y) of upper left of bundled lossless 185 x 178 crop.
ORIGIN = np.array([1251, 28])
# Row number and x intervals below use crop-local pixels.
WINDOWS = {25: (15, 75), 75: (119, 158)}
SOURCE = Image.open(ROOT / "published_fig2.jpg").crop((1251, 28, 1436, 206)).convert("RGB")
LUMA = np.asarray(SOURCE.convert("L"), dtype=float)


def scale_width():
    # Width at half intensity on the three central rows of the 1 mm bar.
    # Linear interpolation avoids assigning whole pixels to both edges.
    widths = []
    for y in [166, 167, 168]:
        vals = LUMA[y, 156:180]
        xs = np.arange(156, 180)
        threshold = (np.median(vals[:4]) + np.max(vals)) / 2
        above = np.flatnonzero(vals > threshold)
        lo, hi = above[0], above[-1]
        left = np.interp(threshold, vals[lo - 1:lo + 1], xs[lo - 1:lo + 1])
        right = np.interp(threshold, vals[hi:hi + 2][::-1], xs[hi:hi + 2][::-1])
        widths.append(right - left)
    return np.median(widths)


def trace(width, start, stop, fraction=0.20):
    x0, x1 = WINDOWS[width]
    pixels = np.arange(x0, x1)
    centers = []
    for y in range(start, stop):
        row = LUMA[y, x0:x1]
        background = np.median(row)
        cutoff = background + fraction * (row.max() - background)
        weights = np.maximum(row - cutoff, 0)
        centers.append((np.average(pixels, weights=weights), y))
    return np.array(centers)


def fit_circle(points):
    # Center coordinates before algebraic initialization. Then minimize signed
    # radial distances (all retained rows receive equal weight).
    mean = points.mean(axis=0)
    x, y = (points - mean).T
    A = np.column_stack((2*x, 2*y, np.ones_like(x)))
    a, b, k = np.linalg.lstsq(A, x*x + y*y, rcond=None)[0]
    center = mean + [a, b]
    radius = np.sqrt(k + a*a + b*b)
    for _ in range(30):
        delta = center - points
        distances = np.linalg.norm(delta, axis=1)
        errors = distances - radius
        J = np.column_stack((delta / distances[:, None], -np.ones(len(points))))
        step = np.linalg.lstsq(J, -errors, rcond=None)[0]
        center += step[:2]
        radius += step[2]
        if np.linalg.norm(step) < 1e-8:
            break
    return center, radius


def write_csv(filename, rows):
    with (ROOT / filename).open("w", newline="", encoding="utf-8") as f:
        writer = DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def get_font(size):
    for name in ["arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def analyze():
    px_per_mm = scale_width()
    summary, samples, analyses = [], [], []
    for width in WINDOWS:
        primary = trace(width, 24, 173)
        center, radius = fit_circle(primary)
        errors = np.linalg.norm(primary - center, axis=1) - radius
        candidate_radii = []
        for lower, upper in [(24, 173), (29, 168), (34, 163), (24, 158), (39, 173)]:
            for fraction in [0.1, 0.2, 0.4]:
                pts = trace(width, lower, upper, fraction)
                _, r = fit_circle(pts)
                candidate_radii.append(r)
        # Deviation of a smooth alternative from the fitted circle. Same
        # samples and arbitrary smoothing degree, for shape diagnosis only.
        x, y = primary.T
        cubic_x = np.polynomial.Polynomial.fit(y, x, 3)(y)
        arc_x = center[0] + np.sqrt(radius**2 - (y-center[1])**2)
        row = dict(width_um=width, rows=len(primary), px_per_mm=px_per_mm,
                   radius_px=radius, radius_mm=radius/px_per_mm,
                   rms_radial_px=np.sqrt(np.mean(errors**2)),
                   max_abs_radial_px=np.max(abs(errors)),
                   max_abs_horizontal_circle_cubic_px=np.max(abs(arc_x-cubic_x)),
                   smallest_R_mm_with_windows_threshold_scale=min(candidate_radii)/(px_per_mm+1),
                   largest_R_mm_with_windows_threshold_scale=max(candidate_radii)/(px_per_mm-1))
        summary.append(row)
        for i, (local_x, local_y) in enumerate(primary):
            samples.append(dict(width_um=width, x_original_px=local_x+ORIGIN[0],
                                y_original_px=local_y+ORIGIN[1], radial_error_px=errors[i]))
        analyses.append((width, primary, arc_x, errors, row))
    write_csv("centerlines.csv", samples)
    write_csv("fit_summary.csv", summary)
    draw_overlay(analyses)
    for row in summary:
        print(row)


def draw_overlay(analyses):
    canvas = Image.new("RGB", (920, 566), "white")
    pen = ImageDraw.Draw(canvas)
    pen.text((18, 12), "Free shapes in Zhang et al., Fig. 2C", fill="#222222", font=get_font(27))
    pen.text((18, 55), "Published insets", fill="#333333", font=get_font(18))
    pen.text((420, 55), "Row centers and fitted circles", fill="#333333", font=get_font(18))
    scale = 2
    zoom = SOURCE.resize((SOURCE.width*scale, SOURCE.height*scale), Image.Resampling.NEAREST)
    canvas.paste(zoom, (18, 90))
    canvas.paste(zoom, (420, 90))
    for width, pts, arc_x, _, row in analyses:
        # Draw continuous circle and discrete image samples in different colors.
        y = pts[:, 1]
        pen.line([(420+scale*x, 90+scale*v) for x,v in zip(arc_x, y)],
                 fill="#ffaf45", width=2)
        for x, v in pts[::6]:
            px, py = 420+scale*x, 90+scale*v
            pen.ellipse((px-2,py-2,px+2,py+2), fill="#57eaf0")
    pen.text((18, 459), "Cyan dots: sampled projected centerline (every sixth row shown).", fill="#222222", font=get_font(17))
    pen.text((18, 484), "Orange: circle fitted to 149 rows per inset. White scale bar: 1 mm.", fill="#222222", font=get_font(17))
    pen.text((18, 523), "Source: Zhang et al., Science (2023), doi:10.1126/science.adh3916, Fig. 2C (PMC copy).",
             fill="#444444", font=get_font(16))
    canvas.save(ROOT / "overlay.png")


if __name__ == "__main__":
    analyze()
