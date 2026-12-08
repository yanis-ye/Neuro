"""Sweep the stream speed and split the narrow-minus-wide difference into a
curvature part and a guidewire (stiffness + drag) part.

    python -B run_flow_sweep.py            # writes results/*.csv, *.png, summary.json

Inputs: paper radii (Fig. 2C means) and the 40 Fig. S6 refits in
../figureS6/fits.csv.  All flow speeds are scenarios; the paper reports none.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

import flow_elastica as fe

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SPEEDS = np.r_[0.0, np.geomspace(1e-3, 1.0, 31)]          # m/s
DEVICE_SPEEDS = np.r_[0.0, np.geomspace(1e-4, 1.0, 41)]   # the 18 mm shape reacts earlier
PLANES = (0.5e-3, 1e-3, 2e-3)                               # m
DESIGNS = (("25", "25"), ("75", "75"), ("25", "75"), ("75", "25"))
DRAGS = ("guidewire", "mesh")
VARIANTS = {
    # name: (fluid, model, r, radii, drag_scale)
    "baseline":   (fe.SALINE_37C, "rft", 0.5, fe.RADII_PAPER, 1.0),
    "no_tension": (fe.SALINE_37C, "rft", 0.0, fe.RADII_PAPER, 1.0),
    "crossflow":  (fe.SALINE_37C, "crossflow", 0.5, fe.RADII_PAPER, 1.0),
    "blood":      (fe.BLOOD, "rft", 0.5, fe.RADII_PAPER, 1.0),
    "drag_x0.5":  (fe.SALINE_37C, "rft", 0.5, fe.RADII_PAPER, 0.5),
    "drag_x2":    (fe.SALINE_37C, "rft", 0.5, fe.RADII_PAPER, 2.0),
    "S6_radii":   (fe.SALINE_37C, "rft", 0.5, fe.RADII_S6, 1.0),
}
MARK_SPEEDS = (0.02, 0.05, 0.1, 0.2)                        # for summary tables


# ---------------------------------------------------------------- evidence

def flow_evidence():
    """Speed scales implied by the sources; each row says what it constrains."""
    area = lambda d: math.pi * d**2 / 4
    a_cat, a_ica = area(200e-6), area(400e-6)
    mlh = 1e-6 / 3600                                  # m^3/s per mL/h
    # Poiseuille through the 30 cm PE-8 line, water at 20 C, per bar.
    q_bar = math.pi * (200e-6) ** 4 * 1e5 / (128 * fe.WATER_20C.mu * 0.30)
    # JoVE protocol: 10-50 uL per 4 mm of mesh through a 400 um needle
    # = 2.5-12.5 uL/mm = 20-100 lumen volumes per mm.  Same ratio in PE-8.
    lumen_ratio = (2.5e-9 / 1e-3 / a_ica, 12.5e-9 / 1e-3 / a_ica)
    vol_per_m = [r * a_cat for r in lumen_ratio]       # m^3 per m of probe
    q_movie = [4e-3 * v for v in vol_per_m]            # at 4 mm/s advance
    rows = [
        dict(source="Movie S2 (open bath), tip advance, assuming real-time 5 fps",
             quantity="probe speed, not fluid speed", low=4e-3, high=2.5e-2,
             note="mean ~4 mm/s over 2.2-8.0 s; bursts ~2.5 cm/s"),
        dict(source="Schuhmann et al. JoVE 2018 step 3.9-3.10, 400 um needle",
             quantity="mean speed in a 400 um channel", low=10 * mlh / a_ica,
             high=30 * mlh / a_ica, note="10 mL/h typical, 20-30 mL/h to start"),
        dict(source="JoVE volume per mm scaled to PE-8, x Movie S2 advance",
             quantity="mean speed in a 400 um parent channel",
             low=q_movie[0] / a_ica, high=q_movie[1] / a_ica,
             note=f"Q = {q_movie[0]*1e9:.1f}-{q_movie[1]*1e9:.1f} uL/s; "
                  f"catheter exit {q_movie[0]/a_cat:.2f}-{q_movie[1]/a_cat:.2f} m/s"),
        dict(source="Poiseuille, 30 cm PE-8 (ID 200 um), per bar of syringe pressure",
             quantity="mean speed in a 400 um channel, per bar", low=q_bar / a_ica,
             high=q_bar / a_ica,
             note=f"{q_bar*1e9:.1f} uL/s per bar; catheter exit {q_bar/a_cat:.2f} m/s per bar"),
        dict(source="Fall et al. Ann Biomed Eng 2026, rat ICA PC-MRI (Table 1)",
             quantity="blood speed, mean-max", low=0.091, high=0.246,
             note="absent during implantation: CCA ligated, OD 355 um catheter in ICA"),
    ]
    return rows


# ---------------------------------------------------------------- sweeps

def plane_sweep(strip, plane, fluid, model, r, speeds=SPEEDS):
    rows, guess, geta = [], None, 0.0
    for u in speeds:
        res = fe.at_plane(strip, u, plane, fluid, r=r, model=model, guess=guess,
                          guess_eta=geta if model == "rft" else 0.0)
        guess, geta = res["shape"], res["eta"]
        yaw = fe.equivalent_yaw(plane, strip.kappa0, res["y_m"])
        rows.append(dict(U_m_s=u, ell_mm=res["ell_m"] * 1e3, eta=res["eta"],
                         y_um=res["y_m"] * 1e6, theta_deg=math.degrees(res["theta_rad"]),
                         equivalent_yaw_deg=math.degrees(yaw)))
    return rows


def run_planes():
    rows = []
    for variant, (fluid, model, r, radii, scale) in VARIANTS.items():
        planes = PLANES if variant == "baseline" else PLANES[1:]
        for drag in DRAGS:
            for plane in planes:
                for c, g in DESIGNS:
                    strip = fe.make_strip(c, g, drag, radii, scale)
                    for row in plane_sweep(strip, plane, fluid, model, r):
                        rows.append(dict(variant=variant, drag=drag, plane_mm=plane * 1e3,
                                         curvature_of=c, guidewire_of=g, **row))
        print("planes done:", variant, flush=True)
    return rows


def decompose(plane_rows):
    index = {}
    for r in plane_rows:
        key = (r["variant"], r["drag"], r["plane_mm"], r["U_m_s"])
        index.setdefault(key, {})[(r["curvature_of"], r["guidewire_of"])] = r
    out = []
    for (variant, drag, plane, u), cells in sorted(index.items()):
        zero = index[(variant, drag, plane, 0.0)]
        for metric in ("y_um", "theta_deg"):
            parts = fe.factorial({k: v[metric] for k, v in cells.items()})
            base = fe.factorial({k: v[metric] for k, v in zero.items()})["total"]
            out.append(dict(variant=variant, drag=drag, plane_mm=plane, U_m_s=u,
                            metric=metric, zero_flow_total=base,
                            eta_25=cells["25", "25"]["eta"], eta_75=cells["75", "75"]["eta"],
                            **parts,
                            retained=parts["total"] / base,
                            curvature_norm=parts["curvature"] / base,
                            guidewire_norm=parts["guidewire"] / base,
                            guidewire_to_curvature=parts["guidewire"] / parts["curvature"]))
    return out


def run_device():
    rows, shapes = [], {}
    for drag in DRAGS:
        for c, g in DESIGNS:
            strip = fe.make_strip(c, g, drag)
            guess, geta = None, 0.0
            for u in DEVICE_SPEEDS:
                shape, eta = fe.tip_state(strip, u, fe.DEVICE_LENGTH, fe.SALINE_37C,
                                          guess=guess, guess_eta=geta)
                guess, geta = shape, eta
                x, y, th = shape.tip
                rows.append(dict(drag=drag, curvature_of=c, guidewire_of=g, U_m_s=u, eta=eta,
                                 tip_x_mm=x * fe.DEVICE_LENGTH * 1e3,
                                 tip_y_mm=y * fe.DEVICE_LENGTH * 1e3,
                                 tip_angle_deg=math.degrees(th),
                                 bending_angle_deg=fe.bending_angle_deg(0.0, th),
                                 elastoviscous_mm=(strip.elastoviscous_length(u, fe.SALINE_37C) * 1e3
                                                   if u > 0 else float("inf"))))
                for target in (0.0, 1e-3, 1e-2, 1e-1):
                    if math.isclose(u, target, rel_tol=1e-9, abs_tol=1e-12):
                        s = np.linspace(0, 1, 181)
                        th_s, _, _, _, xs, ys = shape(s)
                        shapes[f"{drag}|{c}|{g}|{target:g}"] = (xs * 18, ys * 18)
            print("device done:", drag, c, g, flush=True)
    return rows, shapes


def run_specimens():
    """Fig. S6 specimens, each with its own radius and its group's guidewire."""
    with (ROOT.parent / "figureS6" / "fits.csv").open(encoding="utf-8-sig") as f:
        fits = [r for r in csv.DictReader(f) if r["include"].strip() == "1"]
    speeds = SPEEDS[::2]
    per = []
    for drag in DRAGS:
        for plane in PLANES[1:]:
            for r in fits:
                w = r["width_um"]
                strip = fe.Strip(label=f"S6-{w}-{r['sample']}", radius=float(r["radius_mm"]) * 1e-3,
                                 stiffness=fe.bending_stiffness(fe.WIDTHS[w]),
                                 drag_width=fe.WIDTHS[w] if drag == "guidewire" else fe.MESH_BUNDLE_WIDTH)
                for row in plane_sweep(strip, plane, fe.SALINE_37C, "rft", 0.5, speeds):
                    per.append(dict(drag=drag, plane_mm=plane * 1e3, width_um=w,
                                    sample=r["sample"], R_mm=float(r["radius_mm"]), **row))
            print("specimens done:", drag, plane, flush=True)
    summary = []
    for drag in DRAGS:
        for plane in (1.0, 2.0):
            for u in speeds:
                sel = [p for p in per if p["drag"] == drag and p["plane_mm"] == plane
                       and p["U_m_s"] == u]
                narrow = [p for p in sel if p["width_um"] == "25"]
                wide = [p for p in sel if p["width_um"] == "75"]
                n = len(narrow) * len(wide)
                y_keep = sum(a["y_um"] > b["y_um"] for a in narrow for b in wide)
                t_keep = sum(a["theta_deg"] > b["theta_deg"] for a in narrow for b in wide)
                summary.append(dict(drag=drag, plane_mm=plane, U_m_s=u, pairs=n,
                                    y_order_kept=y_keep, theta_order_kept=t_keep))
    return per, summary


def crossing_speed(dec, variant, drag, plane, metric, level):
    """Smallest swept U at which |guidewire| reaches `level` x curvature part."""
    rows = sorted((r for r in dec if r["variant"] == variant and r["drag"] == drag
                   and r["plane_mm"] == plane and r["metric"] == metric and r["U_m_s"] > 0),
                  key=lambda r: r["U_m_s"])
    prev = None
    for r in rows:
        ratio = -r["guidewire_to_curvature"]
        if ratio >= level:
            if prev is None:
                return r["U_m_s"]
            # log-linear interpolation between grid points
            (u0, q0), (u1, q1) = prev, (r["U_m_s"], ratio)
            t = (level - q0) / (q1 - q0)
            return float(10 ** (math.log10(u0) + t * (math.log10(u1) - math.log10(u0))))
        prev = (r["U_m_s"], ratio)
    return None


def bench_check():
    """Is the 10x still-water PET bench ever flow-loaded at d = 10 mm?"""
    strip = fe.Strip("PET", 85e-3, fe.bending_stiffness(1.5e-3, 0.10e-3, 2.5e9), 1.5e-3)
    return {f"{u:g}": strip.cauchy(u, 10e-3, fe.WATER_20C) for u in (0.01, 0.03, 0.1, 0.3)}


# ---------------------------------------------------------------- output

def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    evidence = flow_evidence()
    write_csv(OUT / "flow_evidence.csv", evidence)
    planes = run_planes()
    write_csv(OUT / "plane_sweep.csv", planes)
    dec = decompose(planes)
    write_csv(OUT / "decomposition.csv", dec)
    device, shapes = run_device()
    write_csv(OUT / "device_18mm.csv", device)
    np.savez(OUT / "device_shapes.npz", **{k: np.vstack(v) for k, v in shapes.items()})
    per, pair_summary = run_specimens()
    write_csv(OUT / "specimens_flow.csv", per)
    write_csv(OUT / "specimen_pairs_flow.csv", pair_summary)

    summary = {"crossing_speeds_m_s": {}, "at_speeds": {}, "bench_eta_d10mm": bench_check(),
               "elastoviscous_mm": {}}
    for variant in VARIANTS:
        for drag in DRAGS:
            for plane in (1.0, 2.0):
                for metric in ("y_um", "theta_deg"):
                    key = f"{variant}|{drag}|{plane:g}mm|{metric}"
                    summary["crossing_speeds_m_s"][key] = {
                        f"{lvl:g}": crossing_speed(dec, variant, drag, plane, metric, lvl)
                        for lvl in (0.25, 0.5, 1.0)}
                    for u in MARK_SPEEDS:
                        near = min((r for r in dec if r["variant"] == variant and r["drag"] == drag
                                    and r["plane_mm"] == plane and r["metric"] == metric
                                    and r["U_m_s"] > 0),
                                   key=lambda r: abs(math.log(r["U_m_s"] / u)))
                        summary["at_speeds"][f"{key}|U~{u:g}"] = {
                            k: near[k] for k in ("U_m_s", "zero_flow_total", "total", "curvature",
                                                 "guidewire", "interaction", "retained",
                                                 "eta_25", "eta_75")}
    for drag in DRAGS:
        for c, g in DESIGNS[:2]:
            strip = fe.make_strip(c, g, drag)
            summary["elastoviscous_mm"][f"{drag}|{c}"] = {
                f"{u:g}": strip.elastoviscous_length(u, fe.SALINE_37C) * 1e3
                for u in (0.005, 0.02, 0.05, 0.1, 0.2)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    import make_figures
    make_figures.main()


if __name__ == "__main__":
    main()
