"""Out-of-plane tolerances of the 10x release bench.

The free strip beyond the exit is an unloaded rod with constant curvature
kappa about its thin axis and an optional intrinsic twist tau, so its
centreline is a circle (tau = 0) or a helix.  The exit frame is the nominal
frame turned by yaw (about z), pitch (about y) and roll (about the exit
tangent).  Gravity is added as a linear cantilever deflection, and the camera
as a paraxial pinhole calibrated in the plane z = 0.  Every observable is read
the way release_10x reads it: y at the first crossings of image x = 0, d/2, d,
and the exit yaw from a quadratic fit over image x = 0.3-3.0 mm.

Axes follow release_10x/台架操作手册.md: x along the guide slot towards the
tip, y towards the precurved side, z up; the camera looks down -z.

Run from the project folder:  python -B theory_roll_width/roll_gravity.py
"""

import csv
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

DEG = math.pi / 180

# Bench values from release_10x/台架操作手册.md (sections 1, 2 and 4).
D_MM = 10.0                    # observation section
RADII_MM = {"T": 85.0, "M": 185.0}
YAW_SETTINGS_DEG = (-1.5, 0.0, 1.5)
STRIP_W_MM = 1.5               # strip width; vertical when the strip stands
STRIP_T_MM = (0.10, 0.15)      # sheet thickness range named in the manual
SLOT_CLEARANCE_MM = {0.10: (0.16, 0.22), 0.15: (0.21, 0.27)}  # 0.15 scaled as manual says
PIXEL_MM = (0.0115, 0.020)
FREE_LENGTH_MM = 10.2          # tip held at x = 10.18-10.22 mm
R_FIT_CLAMP_MM, R_FIT_WINDOW_MM = 20.0, 12.0   # section 3, step 2-3
CAMERA_AXIS_XY_MM = (6.0, 0.0)  # centre of the calibrated rectangle x -5..17, y -6..6
CAMERA_HEIGHTS_MM = (50.0, 100.0, 200.0)       # paraxial object distance, assumed range
BUDGETS_UM = (2.0, 5.0)        # allowance for one systematic effect; 5 um = 1/4 of 0.02 mm

# Materials.  APET: specific gravity 1.33 (Spartech TDS, ASTM D792; Oadby A-PET,
# ISO 1183-1) and tensile modulus 2.4 GPa (Oadby A-PET, ISO 527-2).  The scan
# below also covers biaxially oriented PET (about 1.39 g/cm3, 4-5 GPa).
RHO_WATER = 997.0              # kg/m3, 25 C
G = 9.81
N_WATER = 1.333
NU_PET = 0.38
MATERIALS = {"APET": (1330.0, 2.4e9), "APET_soft": (1330.0, 2.0e9), "BoPET": (1390.0, 4.5e9)}


# ----------------------------------------------------------------- kinematics
def rotation(yaw=0.0, pitch=0.0, roll=0.0):
    """Exit frame, columns: tangent t, curvature direction n, width direction b.

    Positive yaw turns t towards +y, positive pitch turns t towards +z, and
    positive roll turns n towards +z.  Angles in radians.
    """
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def centreline(s, kappa, frame, origin=(0.0, 0.0, 0.0), twist=0.0):
    """Points (mm) at arc lengths s.  s < 0 continues straight inside the slot.

    Constant curvature kappa and torsion (= intrinsic twist) tau give a helix,
    r = t (k^2 sin(ws)/w + tau^2 s)/w^2 + n k (1 - cos ws)/w^2
        + b k tau (s - sin(ws)/w)/w^2,  w = sqrt(k^2 + tau^2).
    """
    s = np.atleast_1d(np.asarray(s, dtype=float))
    t, n, b = frame.T
    out = np.outer(np.minimum(s, 0.0), t)
    sf = np.maximum(s, 0.0)
    w = math.hypot(kappa, twist)
    if w == 0:
        out += np.outer(sf, t)
    else:
        sw = np.sin(w * sf) / w
        out += (np.outer((kappa**2 * sw + twist**2 * sf) / w**2, t)
                + np.outer(kappa * (1 - np.cos(w * sf)) / w**2, n)
                + np.outer(kappa * twist * (sf - sw) / w**2, b))
    return out + np.asarray(origin, dtype=float)


def project(points, height_mm=None, axis_xy=CAMERA_AXIS_XY_MM):
    """Calibrated top-view (x, y) of 3-D points.  None means telecentric.

    A point raised by z is seen at the paraxial apparent distance
    H - z/n_water, so its image scales by H/(H - z/n) about the optical axis.
    """
    p = np.asarray(points, dtype=float)
    if height_mm is None:
        return p[:, :2].copy()
    k = height_mm / (height_mm - p[:, 2] / N_WATER)
    c = np.asarray(axis_xy, dtype=float)
    return c + (p[:, :2] - c) * k[:, None]


# -------------------------------------------------------------------- gravity
def strip_section(t_mm, w_mm=STRIP_W_MM):
    """Area (m2), weak and strong second moments (m4), St Venant J (m4)."""
    t, w = t_mm * 1e-3, w_mm * 1e-3
    j = w * t**3 / 3 * (1 - 0.630 * t / w)
    return t * w, w * t**3 / 12, t * w**3 / 12, j


def gravity_load(t_mm, rho=MATERIALS["APET"][0], w_mm=STRIP_W_MM):
    """Net weight in water per unit length, N/m."""
    return (rho - RHO_WATER) * G * strip_section(t_mm, w_mm)[0]


def cantilever_deflection(s_mm, length_mm, load, stiffness):
    """Uniform load, clamped at s = 0, free at L.  Returns mm."""
    s, length = np.asarray(s_mm) * 1e-3, length_mm * 1e-3
    return 1e3 * load * s**2 * (6 * length**2 - 4 * length * s + s**2) / (24 * stiffness)


class Release:
    """One strip at rest after leaving the exit, as the top camera sees it."""

    def __init__(self, radius_mm, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0,
                 twist_deg=0.0, offset_mm=0.0, heave_mm=0.0, height_mm=None,
                 gravity=None):
        """twist_deg is the intrinsic twist accumulated over D_MM of arc.

        gravity: None, or (thickness_mm, rho, E) to add the cantilever sag of
        the FREE_LENGTH_MM free part under its net weight in water.
        """
        self.kappa = 1.0 / radius_mm
        self.frame = rotation(yaw_deg * DEG, pitch_deg * DEG, roll_deg * DEG)
        self.twist = twist_deg * DEG / D_MM
        self.origin = (0.0, offset_mm, heave_mm)
        self.height = height_mm
        self.gravity = gravity

    def points(self, s):
        p = centreline(s, self.kappa, self.frame, self.origin, self.twist)
        if self.gravity is not None:
            t_mm, rho, modulus = self.gravity
            _, i_weak, i_strong, _ = strip_section(t_mm)
            q = gravity_load(t_mm, rho)
            _, n, b = self.frame.T
            down = np.array([0.0, 0.0, -1.0])
            sf = np.clip(np.atleast_1d(s), 0.0, FREE_LENGTH_MM)
            p = (p + np.outer(cantilever_deflection(sf, FREE_LENGTH_MM, q * down @ n,
                                                    modulus * i_weak), n)
                 + np.outer(cantilever_deflection(sf, FREE_LENGTH_MM, q * down @ b,
                                                  modulus * i_strong), b))
        return p

    def image(self, s):
        return project(self.points(s), self.height)

    def arc_at(self, x_image):
        return brentq(lambda s: self.image(s)[0, 0] - x_image, -6.0, 25.0, xtol=1e-14)

    def read_y(self, x_image):
        return self.image(self.arc_at(x_image))[0, 1]

    def height_at(self, x_image):
        return self.points(self.arc_at(x_image))[0, 2]

    def fitted_yaw(self, window=(0.3, 3.0)):
        s = np.linspace(self.arc_at(window[0]), self.arc_at(window[1]), 200)
        xy = self.image(s)
        slope = np.polyfit(xy[:, 0], xy[:, 1], 2)[1]
        return math.atan(slope)


def planar_y(d, kappa, yaw):
    """y(d) - e of the planar arc; same formula as exit_geometry.lateral_position."""
    sin_tip = math.sin(yaw) + kappa * d
    return d * (2 * math.sin(yaw) + kappa * d) / (math.cos(yaw) + math.sqrt(1 - sin_tip**2))


def readout(release, d=D_MM):
    y0, y5, y10 = (release.read_y(x) for x in (0.0, d / 2, d))
    yaw = release.fitted_yaw()
    k = release.kappa
    return {
        "y10": y10, "G": y10 - 2 * y5 + y0, "fitted_yaw_deg": yaw / DEG,
        # The frozen prediction: measured e = y(0), measured yaw, true R.
        "res_y10": y10 - (y0 + planar_y(d, k, yaw)),
        "res_G": (y10 - 2 * y5 + y0) - (planar_y(d, k, yaw) - 2 * planar_y(d / 2, k, yaw)),
        "z10": release.height_at(d),
    }


@lru_cache(maxsize=None)
def _cached_readout(radius_mm, items):
    return readout(Release(radius_mm, **dict(items)))


def effect(strip, yaw_deg, **errors):
    """Change caused by the errors, in um, relative to the same release
    without the errors (same camera, so only the errors' effect remains)."""
    camera = {k: v for k, v in errors.items() if k == "height_mm"}
    base = _cached_readout(RADII_MM[strip], tuple(sorted(dict(yaw_deg=yaw_deg, **camera).items())))
    hit = _cached_readout(RADII_MM[strip], tuple(sorted(dict(yaw_deg=yaw_deg, **errors).items())))
    out = {k: 1e3 * (hit[k] - base[k]) for k in ("y10", "G", "res_y10", "res_G")}
    out["z10_um"] = 1e3 * hit["z10"]
    out["fitted_yaw_change_deg"] = hit["fitted_yaw_deg"] - base["fitted_yaw_deg"]
    return out


def worst_effect(name, size, observables=("y10", "G", "res_y10", "res_G"), **fixed):
    """Largest |effect| over T/M, the three yaw settings and +/- error sign."""
    worst = 0.0
    for strip in RADII_MM:
        for yaw in YAW_SETTINGS_DEG:
            for sign in (1, -1):
                e = effect(strip, yaw, **{name: sign * size}, **fixed)
                worst = max(worst, *(abs(e[k]) for k in observables))
    return worst


def pair_effect(name, size, **fixed):
    """Largest |change| in Delta y = y_T(10) - y_M(10) for the aligned and the
    reversal pairs, error applied to T, M or both with either sign."""
    worst = 0.0
    for yaw_t, yaw_m in ((0.0, 0.0), (-1.5, 1.5)):
        for st in (-1, 0, 1):
            for sm in (-1, 0, 1):
                if st == sm == 0:
                    continue
                dt = effect("T", yaw_t, **{name: st * size}, **fixed)["y10"] if st else 0.0
                dm = effect("M", yaw_m, **{name: sm * size}, **fixed)["y10"] if sm else 0.0
                worst = max(worst, abs(dt - dm))
    return worst


def tolerance(func, budget_um, upper):
    """Smallest error size at which func(size) reaches the budget (bisection)."""
    grid = np.linspace(upper / 60, upper, 60)
    values = np.array([func(x) for x in grid])
    above = np.nonzero(values >= budget_um)[0]
    if not len(above):
        return math.inf
    i = above[0]
    lo = 0.0 if i == 0 else grid[i - 1]
    return brentq(lambda x: func(x) - budget_um, lo, grid[i], xtol=1e-6)


# ------------------------------------------------------------ geometric limits
def slot_roll_limit(clear_mm, t_mm, w_mm=STRIP_W_MM):
    """Largest roll that fits a slot of lateral clear width clear_mm (degrees)."""
    return brentq(lambda a: w_mm * math.sin(a) + t_mm * math.cos(a) - clear_mm,
                  0.0, math.pi / 2) / DEG


def apparent_band_width(roll_deg, t_mm, w_mm=STRIP_W_MM):
    """Top-view width of the strip's silhouette (mm), orthographic."""
    a = abs(roll_deg) * DEG
    return t_mm * math.cos(a) + w_mm * math.sin(a)


# ----------------------------------------------------------------- reporting
def gravity_rows():
    rows = []
    for material, (rho, modulus) in MATERIALS.items():
        for t_mm in STRIP_T_MM:
            area, i_weak, i_strong, j = strip_section(t_mm)
            q = gravity_load(t_mm, rho)
            shear = modulus / (2 * (1 + NU_PET))
            for case, length in (("release, tip at x=10.2", FREE_LENGTH_MM),
                                 ("radius photo, clamp 20 mm", R_FIT_CLAMP_MM)):
                weak = cantilever_deflection(length, length, q, modulus * i_weak)
                strong = cantilever_deflection(length, length, q, modulus * i_strong)
                # Lateral-torsional buckling of a cantilever under its own weight
                # (Timoshenko & Gere): (qL)cr = 12.85 sqrt(EI_weak GJ)/L^2.
                l_m = length * 1e-3
                q_cr = 12.85 * math.sqrt(modulus * i_weak * shear * j) / l_m**3
                # Mean extra curvature over the distal fit window when gravity
                # loads the weak axis: q l^2 / (6 EI).
                window = min(R_FIT_WINDOW_MM, length) * 1e-3
                dk = q * window**2 / (6 * modulus * i_weak)
                rows.append({
                    "material": material, "rho_kg_m3": rho, "E_GPa": modulus / 1e9,
                    "t_mm": t_mm, "case": case, "free_length_mm": length,
                    "net_weight_N_per_m": q,
                    "gravity_number_weak": q * l_m**3 / (modulus * i_weak),
                    "elastogravity_length_weak_mm": 1e3 * (modulus * i_weak / q) ** (1 / 3),
                    "sag_standing_strong_axis_um": 1e3 * strong,
                    "sag_y_standing_roll5deg_um": 1e3 * weak * math.sin(5 * DEG) * math.cos(5 * DEG),
                    "sag_lying_flat_weak_axis_um": 1e3 * weak,
                    "weight_over_LTB_critical": q / q_cr,
                    "fit_window_curvature_change_flat_pct_of_M":
                        100 * dk / (1e3 / RADII_MM["M"]),
                })
    return rows


def gravity_torsion_twist_deg(t_mm=0.10, radius_mm=RADII_MM["T"], material="APET"):
    """Twist at the tip from the weight acting at the curved arc's lateral offset."""
    rho, modulus = MATERIALS[material]
    _, _, _, j = strip_section(t_mm)
    q = gravity_load(t_mm, rho)
    gj = modulus / (2 * (1 + NU_PET)) * j
    s = np.linspace(0, FREE_LENGTH_MM, 2001) * 1e-3
    y = s**2 / (2 * radius_mm * 1e-3)
    torque = np.array([np.trapezoid(q * (y[i:] - y[i]), s[i:]) for i in range(len(s))])
    return np.trapezoid(torque / gj, s) / DEG


def sensitivity_rows():
    rows = []
    for name, sizes in (("yaw_deg", (0.01, 0.03, 0.1, 0.3, 1.0)),
                        ("roll_deg", (1, 2, 3, 4.6, 5, 7.5, 10)),
                        ("pitch_deg", (0.5, 1, 2, 3, 5)),
                        ("twist_deg", (2, 5, 10, 20))):
        for size in sizes:
            for strip in RADII_MM:
                for yaw in YAW_SETTINGS_DEG:
                    if name == "yaw_deg":
                        base = readout(Release(RADII_MM[strip], yaw_deg=yaw))
                        hit = readout(Release(RADII_MM[strip], yaw_deg=yaw + size))
                        e = {k: 1e3 * (hit[k] - base[k]) for k in ("y10", "G", "res_y10", "res_G")}
                        e["z10_um"] = 0.0
                    else:
                        e = effect(strip, yaw, **{name: size})
                    rows.append({"error": name, "size": size, "strip": strip,
                                 "yaw_setting_deg": yaw, "camera": "telecentric",
                                 "dy10_um": e["y10"], "dG_um": e["G"],
                                 "prediction_residual_y10_um": e["res_y10"],
                                 "prediction_residual_G_um": e["res_G"],
                                 "z10_um": e["z10_um"]})
    for height in CAMERA_HEIGHTS_MM:
        for name, sizes in (("heave_mm", (0.1, 0.25, 0.5, 1.0)), ("pitch_deg", (1, 2, 3))):
            for size in sizes:
                for strip in RADII_MM:
                    for yaw in YAW_SETTINGS_DEG:
                        e = effect(strip, yaw, height_mm=height, **{name: size})
                        rows.append({"error": name, "size": size, "strip": strip,
                                     "yaw_setting_deg": yaw, "camera": f"pinhole H={height:g} mm",
                                     "dy10_um": e["y10"], "dG_um": e["G"],
                                     "prediction_residual_y10_um": e["res_y10"],
                                     "prediction_residual_G_um": e["res_G"],
                                     "z10_um": e["z10_um"]})
    return rows


def tolerance_rows():
    rows = []
    for name, upper in (("roll_deg", 30.0), ("pitch_deg", 15.0), ("twist_deg", 60.0)):
        for budget in BUDGETS_UM:
            single = tolerance(lambda x: worst_effect(name, x), budget, upper)
            pair = tolerance(lambda x: pair_effect(name, x), budget, upper)
            rows.append({"error": name, "camera": "telecentric", "budget_um": budget,
                         "tolerance_single_strip": single, "tolerance_pair_delta_y": pair})
    for height in CAMERA_HEIGHTS_MM:
        for name, upper in (("heave_mm", 5.0), ("pitch_deg", 15.0)):
            for budget in BUDGETS_UM:
                single = tolerance(lambda x: worst_effect(name, x, height_mm=height), budget, upper)
                pair = tolerance(lambda x: pair_effect(name, x, height_mm=height), budget, upper)
                rows.append({"error": name, "camera": f"pinhole H={height:g} mm",
                             "budget_um": budget, "tolerance_single_strip": single,
                             "tolerance_pair_delta_y": pair})
    # Yaw for comparison: it moves y(10) at first order, about d per radian.
    for budget in BUDGETS_UM:
        rows.append({"error": "yaw_deg (for comparison)", "camera": "telecentric",
                     "budget_um": budget,
                     "tolerance_single_strip": budget * 1e-3 / D_MM / DEG,
                     "tolerance_pair_delta_y": budget * 1e-3 / D_MM / DEG / 2})
    return rows


def write_csv(rows, path):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = {"yaw_deg": INK, "roll_deg": "#257de0", "pitch_deg": "#f47230", "twist_deg": "#00b894"}
HEIGHT_RAMP = {50.0: "#0f4a96", 100.0: "#257de0", 200.0: "#84b9f3"}


def plot(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "font.size": 9.5})
    angles = np.linspace(0.05, 10, 120)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.4), layout="constrained")
    series = [("yaw_deg", "-", "yaw (first order)"), ("roll_deg", "-", "roll"),
              ("pitch_deg", "--", "pitch"), ("twist_deg", ":", "intrinsic twist over 10 mm")]
    ax1.axvspan(2.30, 4.60, color=GRID, lw=0)
    ax1.text(3.45, 1.4e-2, "roll allowed\nby the slot", ha="center", va="bottom", fontsize=8, color=INK2)
    base_t = readout(Release(RADII_MM["T"]))["y10"]
    for name, style, label in series:
        if name == "yaw_deg":
            vals = [abs(1e3 * (readout(Release(RADII_MM["T"], yaw_deg=a))["y10"] - base_t))
                    for a in angles]
        else:
            vals = [abs(effect("T", 0.0, **{name: a})["y10"]) for a in angles]
        ax1.plot(angles, vals, color=SERIES[name], ls=style, lw=2, label=label)
    for b in BUDGETS_UM:
        ax1.axhline(b, color=AXIS, lw=0.8, ls="--")
        ax1.text(0.6, b * 1.12, f"{b:g} µm budget", va="bottom", fontsize=8, color=INK2)
    ax1.axhline(1e3 * PIXEL_MM[0], color=AXIS, lw=0.8)
    ax1.text(0.6, 1e3 * PIXEL_MM[0] * 1.12, "one pixel at 0.0115 mm/px", fontsize=8, color=INK2)
    ax1.set(yscale="log", ylim=(1e-2, 3e3), xlim=(0, 11),
            xlabel="Error angle (°)", ylabel="|change in y(10)| (µm)",
            title="A   Strip T (R = 85 mm), section d = 10 mm")
    ax1.legend(frameon=False, fontsize=8, loc="lower right")

    for name, style, label in series[1:3]:
        ax2.plot(angles, [effect("T", 0.0, **{name: a})["z10_um"] for a in angles],
                 color=SERIES[name], ls=style, lw=2, label=label)
    ax2.axhline(500, color=AXIS, lw=0.8, ls="--")
    ax2.text(0.3, 525, "±0.5 mm shim check in the manual (§4.6)", fontsize=8, color=INK2)
    ax2.set(xlabel="Error angle (°)", ylabel="Centreline height at x = 10 mm (µm)",
            title="B   Out-of-plane height, strip T", ylim=(0, 1800), xlim=(0, 10.5))
    ax2.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.93))

    heaves = np.linspace(0, 1.5, 61)
    for height in CAMERA_HEIGHTS_MM:
        ax3.plot(heaves, [max(abs(effect(st, y, heave_mm=h, height_mm=height)[k])
                              for st in RADII_MM for y in YAW_SETTINGS_DEG
                              for k in ("y10", "G", "res_y10", "res_G"))
                          for h in heaves],
                 color=HEIGHT_RAMP[height], lw=2, label=f"camera distance H = {height:g} mm")
    for b in BUDGETS_UM:
        ax3.axhline(b, color=AXIS, lw=0.8, ls="--")
    ax3.set(xlabel="Strip mid-plane above the calibration plane (mm)",
            ylabel="Worst |change| in y(10), G or residual (µm)",
            title="C   Heave seen through a pinhole camera", xlim=(0, 1.5))
    ax3.legend(frameon=False, fontsize=8)
    for ax in (ax1, ax2, ax3):
        ax.spines[["top", "right"]].set_visible(False)
        ax.title.set_color(INK)
        ax.title.set_fontsize(10.5)
        ax.title.set_ha("left")
        ax.title.set_position((0.0, 1.0))
    fig.savefig(path, dpi=180)
    plt.close(fig)


# Suggested bench limits for each camera distance; the combined worst case
# applies all of them at once, with both signs, to both strips and all yaws.
# Roll 4.6 deg is the widest slot in the manual (0.22 mm for t = 0.10 mm) and
# twist 3.4 deg the most a cylindrical mould can give strip T over 10 mm.
RECOMMENDED = {50.0: dict(roll_deg=4.6, pitch_deg=1.0, twist_deg=3.4, heave_mm=0.15),
               100.0: dict(roll_deg=4.6, pitch_deg=1.5, twist_deg=3.4, heave_mm=0.4),
               200.0: dict(roll_deg=4.6, pitch_deg=2.0, twist_deg=3.4, heave_mm=0.8)}


def combined_rows(gravity=(STRIP_T_MM[0], *MATERIALS["APET"])):
    rows = []
    for height, limits in RECOMMENDED.items():
        worst = 0.0
        for strip in RADII_MM:
            for yaw in YAW_SETTINGS_DEG:
                for sr, sp, st, sh in np.ndindex(2, 2, 2, 2):
                    sign = lambda i: 1 - 2 * i
                    e = effect(strip, yaw, roll_deg=sign(sr) * limits["roll_deg"],
                               pitch_deg=sign(sp) * limits["pitch_deg"],
                               twist_deg=sign(st) * limits["twist_deg"],
                               heave_mm=sign(sh) * limits["heave_mm"], height_mm=height,
                               gravity=gravity)
                    worst = max(worst, *(abs(e[k]) for k in ("y10", "G", "res_y10", "res_G")))
        rows.append({"camera_distance_mm": height, **limits,
                     "worst_change_um_all_limits_together": worst,
                     "z10_um_at_pitch_limit": 1e3 * D_MM * math.tan(limits["pitch_deg"] * DEG)})
    return rows


def forming_twist_limit_deg(radius_mm, length_mm=D_MM):
    """Largest twist a straight strip can take from a cylindrical mould.

    A strip laid at angle psi to the mould's circumference gets curvature
    cos^2(psi)/R and twist sin(psi)cos(psi)/R, at most 1/(2R) at psi = 45 deg.
    """
    return length_mm / (2 * radius_mm) / DEG


def slot_pitch_limit_deg(height_clear_mm, slot_length_mm, w_mm=STRIP_W_MM):
    """Pitch possible if the strip rose off the slot floor at one end."""
    return math.atan((height_clear_mm - w_mm) / slot_length_mm) / DEG


def main():
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    write_csv(sensitivity_rows(), out / "angle_sensitivity.csv")
    tol = tolerance_rows()
    write_csv(tol, out / "tolerances.csv")
    grav = gravity_rows()
    write_csv(grav, out / "gravity.csv")
    limits = []
    for t_mm, clears in SLOT_CLEARANCE_MM.items():
        for clear in clears:
            roll = slot_roll_limit(clear, t_mm)
            limits.append({"t_mm": t_mm, "slot_clear_width_mm": clear,
                           "max_roll_in_slot_deg": roll,
                           "band_width_at_limit_mm": apparent_band_width(roll, t_mm),
                           "band_width_at_0deg_mm": t_mm,
                           "band_growth_per_deg_px_at_0.0115": STRIP_W_MM * DEG / PIXEL_MM[0],
                           "band_growth_per_deg_px_at_0.020": STRIP_W_MM * DEG / PIXEL_MM[1]})
    write_csv(limits, out / "slot_roll_limits.csv")
    combined = combined_rows()
    write_csv(combined, out / "combined_limits.csv")
    plot(out / "roll_gravity.png")

    print("Roll 5 deg, strip T, yaw 0:", effect("T", 0.0, roll_deg=5))
    print("Pitch 2 deg, strip T, yaw 0:", effect("T", 0.0, pitch_deg=2))
    print("Gravity-induced twist at the tip (deg):", gravity_torsion_twist_deg())
    print("Largest forming twist over 10 mm (deg): T %.2f, M %.2f"
          % (forming_twist_limit_deg(RADII_MM["T"]), forming_twist_limit_deg(RADII_MM["M"])))
    print("Slot pitch play (deg): %.2f-%.2f" % (slot_pitch_limit_deg(1.65, 18), slot_pitch_limit_deg(1.85, 12)))
    for rows in (tol, limits, combined):
        for r in rows:
            print({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                   for k, v in r.items()})
    for r in grav:
        if r["material"] == "APET":
            print({k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v)
                   for k, v in r.items()})


if __name__ == "__main__":
    main()
