"""Why do the 25- and 75-um guidewires curl to different free radii?

Tests the plate-to-beam (Searle / anticlastic) explanation on the two designs
of Zhang et al., Science 381, 306 (2023), and puts the other candidates on the
same footing: gravity on the 18-mm device region, a thickness difference, and
a bending moment that does not scale with guidewire width.

Inputs, Science supplementary materials (SM): guidewire SU-8 2010 spun at
3000 rpm, "~10-um guide wire layer" (p. 2, step 8); "thickness t = 10 um,
width b = 25 or 75 um", L = 18 mm, "E = 2 GPa" (pp. 6-7); "guidewire
thicknesses are all ~10 um" and the curl is "due to the residue stress of
SU-8 after release" (Fig. S6, p. 14); mesh ribbons 0.8 um x 10 um (p. 7).
Main text (PMC11412271): the guidewire is "placed over the middle ribbon" of
the 900-um-wide device region.  Radii: paper means (Fig. 2C, N = 20 each) and
our refits of the 40 Fig. S6 profiles in ../figureS6/fits.csv.

Run from the project folder:  python -B theory_roll_width/width_curvature.py
"""

import csv
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

T_UM = 10.0
WIDTHS_UM = (25.0, 75.0)
LENGTH_MM = 18.0
E_SU8 = 2.0e9                  # Pa, value used in the SM
E_SU8_HARDBAKED = 4.95e9       # Pa, SU-8 hard-baked at 200 C (MEMSCyclopedia), stiffer bound
NU_SU8 = (0.22, 0.33)          # 0.22: MEMSCyclopedia and MIT 6.777 tables; 0.33 as a high check
PAPER_R_MM = {25.0: (8.5, 1.3), 75.0: (18.5, 4.2)}
RHO_SU8 = 1190.0               # kg/m3, MIT 6.777 table (Roch 2003); resin 1200
RHO_WATER = 997.0
G = 9.81
EXTRA_LOAD_UM2 = 500.0         # illustrative SU-8-equivalent area of mesh + metal, see note


# ------------------------------------------------- anticlastic strip (Searle)
def _gl(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def strip_moment(kappa, width, thickness, nu, kappa_t=0.0, modulus=1.0):
    """Bending moment of a long strip held at longitudinal curvature kappa.

    Linear shallow-shell (Donnell) strip: transverse deflection w(y) with
    D w'''' + E h kappa^2 w = 0, free edges M_y = Q_y = 0, axial force zero.
    kappa_t is an isotropic eigencurvature (residual-stress gradient); 0 gives
    the applied-moment problem.  Returns the moment of the whole strip; by the
    envelope theorem it is dU/dkappa at the optimal w.
    """
    h, b, e = thickness, width, modulus
    d = e * h**3 / (12 * (1 - nu**2))
    m_edge = kappa_t - nu * (kappa - kappa_t)            # w'' required at the edges
    lam = (3 * (1 - nu**2)) ** 0.25 * math.sqrt(abs(kappa) / h)
    half = b / 2
    if lam * half < 1e-3:                                 # beam limit, w'' = m_edge
        def w2(y): return np.full_like(y, m_edge)
        def wh(y): return m_edge * (y**2 - b**2 / 12) / 2
    else:
        u = lam * half
        # Scaled basis: cosh(ly)/cosh(u) and sinh(ly)/cosh(u) stay bounded.
        def ch(y): return np.exp(lam * np.abs(y) - u) * (1 + np.exp(-2 * lam * np.abs(y))) / (1 + np.exp(-2 * u))
        def sh(y): return np.sign(y) * np.exp(lam * np.abs(y) - u) * (1 - np.exp(-2 * lam * np.abs(y))) / (1 + np.exp(-2 * u))
        ce, se = ch(half), sh(half)
        c, s = math.cos(u), math.sin(u)
        # w = A ch c + B sh s ; derivatives of f1 = ch*cos, f2 = sh*sin
        mat = np.array([[-2 * lam**2 * se * s, 2 * lam**2 * ce * c],
                        [-2 * lam**3 * (ce * s + se * c), 2 * lam**3 * (se * c - ce * s)]])
        a_coef, b_coef = np.linalg.solve(mat, [m_edge, 0.0])

        def wh(y):
            return a_coef * ch(y) * np.cos(lam * y) + b_coef * sh(y) * np.sin(lam * y)

        def w2(y):
            return 2 * lam**2 * (-a_coef * sh(y) * np.sin(lam * y) + b_coef * ch(y) * np.cos(lam * y))
    # Quadrature on [0, b/2] (integrand even), refined near the edge layer.
    edge = min(half, 30 / lam) if lam > 0 else half
    y1, w1 = _gl(0.0, half - edge, 200) if half - edge > 0 else (np.array([]), np.array([]))
    y2, w2q = _gl(half - edge, half, 400)
    y = np.concatenate([y1, y2])
    wq = np.concatenate([w1, w2q])
    integrand = (d * ((kappa - kappa_t) + nu * (w2(y) - kappa_t)) + e * h * kappa * wh(y) ** 2)
    return 2 * float(np.sum(wq * integrand))


def stiffness_ratio(searle, nu):
    """Applied moment: secant stiffness over the beam value E h^3 b / 12."""
    width, thickness = 1.0, 1.0
    kappa = searle * thickness / width**2
    return strip_moment(kappa, width, thickness, nu) / (kappa * width * thickness**3 / 12)


def free_curvature_ratio(searle_t, nu):
    """Isotropic eigencurvature kappa_t: free curvature / kappa_t, and the
    Searle number evaluated with the free curvature."""
    width, thickness = 1.0, 1.0
    kappa_t = searle_t * thickness / width**2
    k = brentq(lambda x: strip_moment(x, width, thickness, nu, kappa_t),
               0.5 * kappa_t, (1.5 + nu) * kappa_t, xtol=kappa_t * 1e-14)
    return k / kappa_t, k * width**2 / thickness


def searle_rows(fits):
    rows = []
    for w in WIDTHS_UM:
        r_paper, sd = PAPER_R_MM[w]
        radii = np.array([r for width, r in fits if width == w])
        for label, r_mm in (("paper mean", r_paper), ("refit mean", radii.mean()),
                            ("refit smallest R", radii.min()), ("refit largest R", radii.max())):
            beta = (w * 1e-3) ** 2 / (r_mm * T_UM * 1e-3)
            row = {"width_um": w, "radius_case": label, "R_mm": r_mm, "t_um": T_UM,
                   "searle_w2_over_Rt": beta, "sqrt_searle": math.sqrt(beta),
                   "width_over_thickness": w / T_UM}
            for nu in NU_SU8:
                ell = math.sqrt(r_mm * 1e3 * T_UM) / (3 * (1 - nu**2)) ** 0.25
                row[f"edge_layer_um_nu{nu}"] = ell
                row[f"stiffness_change_pct_nu{nu}"] = 100 * (stiffness_ratio(beta, nu) - 1)
                row[f"free_curvature_change_pct_nu{nu}"] = 100 * (free_curvature_ratio(beta, nu)[0] - 1)
            rows.append(row)
    return rows


# --------------------------------------------------------------- observations
def load_fits(path):
    with path.open(encoding="utf-8") as f:
        return [(float(r["width_um"]), float(r["radius_mm"]))
                for r in csv.DictReader(f) if r["include"] == "1"]


def ratio_bootstrap(fits, n=20000, seed=7):
    rng = np.random.default_rng(seed)
    k25 = 1 / np.array([r for w, r in fits if w == 25.0])
    k75 = 1 / np.array([r for w, r in fits if w == 75.0])
    boot = (rng.choice(k25, (n, k25.size)).mean(1) / rng.choice(k75, (n, k75.size)).mean(1))
    return k25.mean() / k75.mean(), np.percentile(boot, [2.5, 97.5]), k25, k75


def decompose(k25, k75, w1=25.0, w2=75.0):
    """kappa(w) = a + c/w through the two designs (exactly determined)."""
    c = (k25 - k75) / (1 / w1 - 1 / w2)
    return k75 - c / w2, c


# ------------------------------------------------- gravity on the device region
def gravity_number(width_um, extra_um2=0.0, modulus=E_SU8, length_mm=LENGTH_MM):
    """q L^3 / EI for bending through the thickness (weak axis)."""
    area = (width_um * T_UM + extra_um2) * 1e-12
    q = (RHO_SU8 - RHO_WATER) * G * area
    ei = modulus * width_um * 1e-6 * (T_UM * 1e-6) ** 3 / 12
    return q * (length_mm * 1e-3) ** 3 / ei


def heavy_elastica(kappa0_l, gamma, theta0):
    """Planar precurved cantilever under its weight, lengths scaled by L.

    theta' = kappa0 + mu,  mu' = gamma (1 - s) cos(theta),  theta(0) = theta0,
    mu(1) = 0, gravity along -Y.  Returns s, X, Y.
    """
    def shoot(mu0):
        sol = solve_ivp(lambda s, u: [kappa0_l + u[1], gamma * (1 - s) * math.cos(u[0]),
                                      math.cos(u[0]), math.sin(u[0])],
                        (0, 1), [theta0, mu0, 0.0, 0.0], rtol=1e-11, atol=1e-12,
                        dense_output=True)
        return sol

    mu0 = brentq(lambda m: shoot(m).y[1, -1], -3 * gamma - 1, 3 * gamma + 1, xtol=1e-13)
    s = np.linspace(0, 1, 801)
    sol = shoot(mu0).sol(s)
    return s, sol[2], sol[3]


def fit_radius(x, y):
    """Algebraic circle fit refined by least squares on radial residuals."""
    a = np.column_stack([x, y, np.ones_like(x)])
    sol = np.linalg.lstsq(a, -(x**2 + y**2), rcond=None)[0]
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r = math.sqrt(cx**2 + cy**2 - sol[2])
    for _ in range(50):
        d = np.hypot(x - cx, y - cy)
        jac = np.column_stack([(cx - x) / d, (cy - y) / d, -np.ones_like(x)])
        step = np.linalg.lstsq(jac, -(d - r), rcond=None)[0]
        cx, cy, r = cx + step[0], cy + step[1], r + step[2]
        if np.max(np.abs(step)) < 1e-14:
            break
    return r


ORIENTATIONS = {"clamp horizontal, curl up": (0.0, 1), "clamp horizontal, curl down": (0.0, -1),
                "hanging, clamp above": (-math.pi / 2, 1), "standing, clamp below": (math.pi / 2, 1)}


def gravity_rows(radii=(8.5, 18.5), window=(0.15, 0.83)):
    rows = []
    for w, r_mm in zip(WIDTHS_UM, radii):
        for extra in (0.0, EXTRA_LOAD_UM2):
            gamma = gravity_number(w, extra)
            for name, (theta0, sign) in ORIENTATIONS.items():
                s, x, y = heavy_elastica(sign * LENGTH_MM / r_mm, gamma, theta0)
                keep = (s >= window[0]) & (s <= window[1])
                r_fit = fit_radius(x[keep], y[keep]) * LENGTH_MM
                rows.append({"width_um": w, "intrinsic_R_mm": r_mm,
                             "extra_load_um2_SU8_equiv": extra, "gravity_number": gamma,
                             "orientation": name, "apparent_R_mm": r_fit,
                             "apparent_over_intrinsic": r_fit / r_mm})
    return rows


# ------------------------------------------------------------------ outputs
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"


def gravity_ratio_range(grav):
    """Range of the factor by which gravity alone would change kappa25/kappa75
    if both designs were photographed in the same orientation."""
    factors = []
    for extra in sorted({r["extra_load_um2_SU8_equiv"] for r in grav}):
        for name in ORIENTATIONS:
            pick = {r["width_um"]: r["apparent_over_intrinsic"] for r in grav
                    if r["orientation"] == name and r["extra_load_um2_SU8_equiv"] == extra}
            factors.append(pick[75.0] / pick[25.0])
    return min(factors), max(factors)


def plot(path, rows, observed, ci, gravity_range):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "font.size": 9.5})
    betas = np.logspace(-3, 4.5, 160)
    nu = NU_SU8[0]
    stiff = np.array([stiffness_ratio(b, nu) for b in betas])
    free = [free_curvature_ratio(b, nu) for b in betas]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.15, 1]})

    ax1.axvspan(1, 100, color=GRID, lw=0)
    ax1.text(10, 1.235, "beam-to-plate transition", ha="center", fontsize=8, color=INK2)
    ax1.plot(betas, 1 / stiff, color=BLUE, lw=2, label="per unit applied moment")
    ax1.plot([f[1] for f in free], [f[0] for f in free], color=ORANGE, lw=2, ls="--",
             label="free curl from isotropic residual stress")
    designs = [r for r in rows if r["radius_case"] == "paper mean"]
    for r in designs:
        ax1.axvline(r["searle_w2_over_Rt"], color=AXIS, lw=0.8)
        ax1.text(r["searle_w2_over_Rt"] * 1.12, 0.875, f'{r["width_um"]:g} µm', fontsize=8,
                 color=INK2)
    ax1.set(xscale="log", xlim=(1e-3, 10**4.5), ylim=(0.84, 1.25),
            xlabel="Searle number  w² / (R t)",
            ylabel="Longitudinal curvature / narrow-beam value",
            title=f"A   Strip with free edges (linear shallow-shell solution, ν = {nu})")
    ax1.legend(frameon=False, fontsize=8, loc="upper left")

    items = [("Searle effect at the two designs", None, None,
              free_curvature_ratio(designs[0]["searle_w2_over_Rt"], nu)[0]
              / free_curvature_ratio(designs[1]["searle_w2_over_Rt"], nu)[0]),
             ("Searle effect fully developed (any widths)", 1 / (1 + nu), 1 / (1 - nu**2), None),
             ("Gravity, both photographed the same way", *gravity_range, None),
             ("Observed: Fig. S6 refits, 95% bootstrap", ci[0], ci[1], observed),
             ("Observed: paper mean radii", None, None, 18.5 / 8.5)]
    for i, (label, lo, hi, point) in enumerate(items):
        y = len(items) - 1 - i
        color = BLUE if label.startswith("Observed") else INK2
        if lo is not None:
            ax2.plot([lo, hi], [y, y], color=color, lw=6 if point is None else 1.5,
                     solid_capstyle="round", alpha=0.55 if point is None else 1)
            if point is None:
                ax2.text(hi + 0.05, y, f"{lo:.2f}–{hi:.2f}", va="center", fontsize=8.5, color=INK)
        if point is not None:
            ax2.plot([point], [y], "o", ms=8, color=color, mec="white", mew=2)
            ax2.text(point + 0.06, y + 0.18, f"{point:.5f}" if i == 0 else f"{point:.2f}",
                     fontsize=8.5, color=INK)
        ax2.text(0.02, y + 0.32, label, transform=ax2.get_yaxis_transform(), fontsize=8.5,
                 color=INK2)
    ax2.axvline(1, color=AXIS, lw=0.8)
    ax2.set(xlim=(0.6, 2.6), ylim=(-0.6, len(items) - 0.3), yticks=[],
            xlabel="κ(25 µm) / κ(75 µm)", title="B   What each mechanism can do to the ratio")
    ax2.spines["left"].set_visible(False)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.title.set_color(INK)
        ax.title.set_fontsize(10.5)
        ax.title.set_ha("left")
        ax.title.set_position((0.0, 1.0))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_csv(rows, path):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    here = Path(__file__).resolve().parent
    out = here / "results"
    out.mkdir(exist_ok=True)
    fits = load_fits(here.parent / "figureS6" / "fits.csv")

    searle = searle_rows(fits)
    write_csv(searle, out / "searle_by_design.csv")

    observed, ci, k25, k75 = ratio_bootstrap(fits)
    a_refit, c_refit = decompose(k25.mean(), k75.mean())
    a_paper, c_paper = decompose(1 / 8.5, 1 / 18.5)
    rng = np.random.default_rng(11)
    boot = np.array([decompose(rng.choice(k25, k25.size).mean(), rng.choice(k75, k75.size).mean())
                     for _ in range(20000)])
    force_un = c_refit * 1e-3 * E_SU8 * (T_UM * 1e-6) ** 2 / 6 * 1e6     # c in 1/mm * um -> N, then uN
    hypotheses = [{
        "quantity": "observed kappa25/kappa75, refit means (95% bootstrap)",
        "value": observed, "low": ci[0], "high": ci[1]},
        {"quantity": "kappa25/kappa75 from paper mean radii", "value": 18.5 / 8.5, "low": "", "high": ""},
        {"quantity": "thickness ratio t75/t25 needed if kappa ~ 1/t", "value": observed,
         "low": ci[0], "high": ci[1]},
        {"quantity": "thickness ratio t75/t25 needed if kappa ~ 1/t^2", "value": math.sqrt(observed),
         "low": math.sqrt(ci[0]), "high": math.sqrt(ci[1])},
        {"quantity": "width-independent part a (1/mm), refit; R = 1/a", "value": a_refit,
         "low": np.percentile(boot[:, 0], 2.5), "high": np.percentile(boot[:, 0], 97.5)},
        {"quantity": "1/w part c (um/mm), refit", "value": c_refit,
         "low": np.percentile(boot[:, 1], 2.5), "high": np.percentile(boot[:, 1], 97.5)},
        {"quantity": "share of kappa from the 1/w part, 25 um", "value": c_refit / 25 / k25.mean(),
         "low": "", "high": ""},
        {"quantity": "share of kappa from the 1/w part, 75 um", "value": c_refit / 75 / k75.mean(),
         "low": "", "high": ""},
        {"quantity": "R (mm) predicted for a 50-um guidewire, refit", "value": 1 / (a_refit + c_refit / 50),
         "low": "", "high": ""},
        {"quantity": "R (mm) predicted for a 50-um guidewire, paper means",
         "value": 1 / (a_paper + c_paper / 50), "low": "", "high": ""},
        {"quantity": "layer force F = c E t^2 / 6 (uN) behind the 1/w part", "value": force_un,
         "low": "", "high": ""},
        {"quantity": "stress (MPa) if F sits in 100-nm Au, 20 um total width",
         "value": force_un * 1e-6 / (0.1e-6 * 20e-6) / 1e6, "low": "", "high": ""},
        {"quantity": "stress (MPa) if F sits in the 0.8-um ribbon, 25 um wide",
         "value": force_un * 1e-6 / (0.8e-6 * 25e-6) / 1e6, "low": "", "high": ""},
    ]
    for w in WIDTHS_UM:
        hypotheses.append({"quantity": f"gravity number qL^3/EI, SU-8 only, {w:g} um",
                           "value": gravity_number(w), "low": gravity_number(w, modulus=E_SU8_HARDBAKED),
                           "high": ""})
        hypotheses.append({"quantity": f"gravity number with {EXTRA_LOAD_UM2:g} um2 extra load, {w:g} um",
                           "value": gravity_number(w, EXTRA_LOAD_UM2), "low": "", "high": ""})
    write_csv(hypotheses, out / "width_hypotheses.csv")
    grav = gravity_rows()
    write_csv(grav, out / "paper_scale_gravity.csv")
    g_lo, g_hi = gravity_ratio_range(grav)
    hypotheses.append({"quantity": "factor on kappa25/kappa75 from gravity, same orientation for both",
                       "value": "", "low": g_lo, "high": g_hi})
    write_csv(hypotheses, out / "width_hypotheses.csv")
    plot(out / "width_searle.png", searle, observed, ci, (g_lo, g_hi))

    for r in searle:
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    for r in hypotheses:
        print(r)
    for r in grav:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
