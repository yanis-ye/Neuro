"""Trace the 40 Figure S6 profiles in the native embedded PDF image."""
import csv
import sys
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "figure2c"))
from digitize import fit_circle, get_font


def scale(g, rows):
    widths = []
    xs = np.arange(3510, 3606)
    for y in rows:
        v = g[y, xs]
        t = (np.median(v[:10]) + np.max(v)) / 2
        a, b = np.flatnonzero(v > t)[[0,-1]]
        l = np.interp(t, v[a-1:a+1], xs[a-1:a+1])
        r = np.interp(t, v[b:b+2][::-1], xs[b:b+2][::-1])
        widths.append(r-l)
    return float(np.median(widths))


def trace(crop):
    # The center of the ribbon bends to the right in every cropped image.
    # A boundary mask removes bright slanted crop corners in two panels.
    g = np.asarray(crop, dtype=float)
    smooth = np.asarray(crop.filter(ImageFilter.GaussianBlur(3.0)), dtype=float)
    h,w = g.shape
    ys = np.arange(int(.13*h), int(.87*h), 3)
    scores = []
    for y in ys:
        v = smooth[y].copy()
        v[:int(.07*w)] = 0
        v[int(.865*w):] = 0
        bright = np.flatnonzero(g[y] > 245)
        if len(bright) > 20 and np.all(g[y,-5:] > 230):
            # locate left boundary of contiguous bright region at right
            last_dark = np.flatnonzero(g[y,:] < 150)
            v[max(1,last_dark[-1]-8):] = 0
        v -= np.median(v)
        # Cap the reward so a handful of saturated dust spots cannot dominate.
        v = np.clip(v / max(np.max(v), 5), 0, 1)
        scores.append(v)
    scores = np.array(scores)
    positions = np.arange(w)
    best = scores[0].copy()
    records = []
    shifts = np.arange(-5,6)
    for obs in scores[1:]:
        paths = np.array([np.roll(best, shift)-.018*abs(shift) for shift in shifts])
        sel = paths.argmax(axis=0)
        records.append(shifts[sel])
        best = paths[sel,positions]+obs
    loc = best.argmax()
    xs = [loc]
    for back in reversed(records):
        loc -= back[loc]
        xs.append(loc)
    xs = np.array(xs[::-1])
    # Use the raw bright trace around the ridge for a subpixel row center.
    points = []
    for y,x in zip(ys,xs):
        ix = np.arange(max(0,x-10),min(w,x+11))
        v = g[y,ix].copy()
        v = np.maximum(v - np.median(g[y]) - .15*(v.max()-np.median(g[y])),0)
        points.append((np.average(ix, weights=v) if v.sum() else x,y))
    return np.array(points)


def fit_window(pts, height, lo, hi):
    short = pts[(pts[:,1]>=lo*height)&(pts[:,1]<=hi*height)]
    c,r = fit_circle(short)
    e = np.linalg.norm(short-c,axis=1)-r
    return short, c,r,np.sqrt(np.mean(e**2))


def main():
    pdf = PdfReader(HERE.parent / "reference" / "Science_2023_adh3916_SM.pdf")
    native = pdf.pages[13].images[0].image.convert("RGB")
    assert native.size == (3750,3750)
    gray = native.convert("L")
    g = np.asarray(gray)
    scales = {25:scale(g,range(1500,1517)),75:scale(g,range(3650,3669))}
    col_starts = [225,564,905,1248,1582,1925,2267,2609,2949,3290]
    bounds = [(228,879),(893,1544),(1724,2699),(2713,3691)]
    result = []
    sheet = Image.new("RGB",(1200,1150),"white")
    pen = ImageDraw.Draw(sheet)
    pen.text((14,5),"Figure S6 | 40 projected free profiles in water",font=get_font(23), fill="#111111")
    pen.text((14,37),"Cyan dots: traced rows. Orange: circle over central 15–83% of tile height. Radius in mm.",font=get_font(16), fill="#222222")
    for row,(y0,y1) in enumerate(bounds):
        width = 25 if row < 2 else 75
        group_px_per_mm = scales[width]
        for col,x0 in enumerate(col_starts):
            width_px = 320
            height = y1-y0
            box = (x0,y0,x0+width_px,y1)
            crop = gray.crop(box)
            pts = trace(crop)
            primary,c,r,rms = fit_window(pts,height,.15,.83)
            # Repeat at the same physical longitudinal span for both groups.
            half_fraction=4*group_px_per_mm/height
            _,_,r_equal_span,_ = fit_window(pts,height,.49-half_fraction,.49+half_fraction)
            # Sensitivity to trimming bright/dim portions and to bar width.
            radii = [fit_window(pts,height,lo,hi)[2] for lo,hi in
                     [(.15,.83),(.20,.78),(.13,.80),(.18,.86)]]
            low = min(radii)/(group_px_per_mm+1)
            high = max(radii)/(group_px_per_mm-1)
            sample=(row%2)*10+col+1
            result.append(dict(width_um=width,sample=sample,radius_mm=r/group_px_per_mm,
                include=1,rms_px=rms,px_per_mm=group_px_per_mm,radius_centered_8mm_span_mm=r_equal_span/group_px_per_mm,
                radius_sensitivity_low_mm=low,radius_sensitivity_high_mm=high))
            # An unwarped thumbnail preserves aspect ratios for visual QA.
            factor=.24
            thumb=native.crop(box).resize((round(width_px*factor),round(height*factor)),Image.Resampling.LANCZOS)
            xoff=15+col*119
            yoff=[100,337,582,874][row]
            sheet.paste(thumb,(xoff,yoff))
            pen.text((xoff,yoff-27),f"{width}/{sample:02}",font=get_font(15),fill="#222222")
            for x,y in primary[::4]:
                u,v=xoff+factor*x,yoff+factor*y
                pen.ellipse((u-1,v-1,u+1,v+1),fill="#5ee6f4")
            y=primary[:,1]
            arc_x=c[0] + np.sqrt(np.maximum(r*r - (y-c[1])**2,0))
            # Dashed arc keeps both the path and fitted shape visible.
            for j in range(0,len(y)-2,6):
                pen.line([(xoff+factor*arc_x[k],yoff+factor*y[k]) for k in (j,j+1,j+2)],fill="#ffac52",width=1)
            pen.text((xoff,yoff+thumb.height+2),f"R {r/group_px_per_mm:.1f}",font=get_font(14),fill="#222222")
    with (HERE/"fits.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=result[0].keys())
        writer.writeheader()
        writer.writerows(result)
    sheet.save(HERE/"qa.png")
    for width in scales:
        rows = [v for v in result if v["width_um"]==width and v["include"]]
        r=np.array([s["radius_mm"] for s in rows])
        print(width, "scale",scales[width],"n",len(r),"mean",r.mean(),"sd",r.std(ddof=1),"range",r.min(),r.max())
        print("rms",np.round([s["rms_px"] for s in rows],1))

if __name__ == "__main__":
    main()
