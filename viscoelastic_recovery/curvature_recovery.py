"""Free-curvature loss and recovery of a pre-curved strip that is held straight, then released.

Linear viscoelastic beam in pure bending at small strain (here < 0.1 %):

    M(t) = B0 * integral g(t - s) dchi(s),   chi = kappa - kappa0,   g(t) = E(t) / E(0+)

kappa0 is the stress-free curvature and B0 the instantaneous bending stiffness.  The strip is
held at kappa0 * (1 - f) (f = 1 means fully straight) for t_h, released (M = 0) and observed
t' later.  The retained fraction is kappa / kappa0 = 1 - f * delta(t_h, t').  delta depends on
g(t) and the two times only.  Thickness, width and kappa0 drop out, so a 10x bench strip and
the device lose the same fraction when g(t) and the times are the same.

Two kernels are compared.
  SLS (Zener)       g = 1 - D (1 - exp(-t/tau))
                    delta = D (1 - exp(-t_h/tau)) exp(-(1 - D) t' / tau)       (closed form)
  broad spectrum    g = (1 + t/t0) ** -n
                    delta ~= n ln(1 + t_h/t')   for small n and t' >> t0       (first order)
Both are evaluated exactly with a normalized generalized-Maxwell (Prony) solver.

Run:  python -B curvature_recovery.py   (writes ./results/)
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import nnls


# --------------------------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------------------------

class Prony:
    """g(t) = w_inf + sum_i w_i exp(-t / tau_i), with g(0) = 1 and w_inf > 0."""

    def __init__(self, weights, taus, label=""):
        w = np.atleast_1d(np.asarray(weights, float))
        tau = np.atleast_1d(np.asarray(taus, float))
        keep = w > 1e-14
        w, tau = w[keep], tau[keep]
        if (tau <= 0).any() or w.sum() >= 1:
            raise ValueError("Need positive times and a positive long-time modulus.")
        self.w, self.tau, self.w_inf, self.label = w, tau, 1.0 - w.sum(), label
        # Zero moment: eps = w.q and q_i' = (eps - q_i) / tau_i, i.e. q' = A q.
        # With p = sqrt(w tau) and s = sqrt(w / tau), diag(p) A diag(p)^-1 = s s^T - diag(1/tau),
        # which is symmetric and negative definite because sum(w) < 1.
        self._s = np.sqrt(w / tau)
        self._p = np.sqrt(w * tau)
        lam, U = np.linalg.eigh(np.outer(self._s, self._s) - np.diag(1.0 / tau))
        self._lam, self._U = lam, U
        self._A = (np.outer(np.ones_like(w), w) - np.eye(len(w))) / tau[:, None]

    def g(self, t):
        t = np.asarray(t, float)
        return self.w_inf + np.exp(-t[..., None] / self.tau) @ self.w

    def retardation_times(self):
        """Time constants of free recovery (s), longest first."""
        return np.sort(-1.0 / self._lam)[::-1]

    # ---- single hold then release, vectorized over material points --------------------------
    def deficit(self, t_hold, t_free):
        """delta for f = 1: hold straight for t_hold, then free for t_free (both in s)."""
        t_hold, t_free = np.broadcast_arrays(np.asarray(t_hold, float),
                                             np.asarray(t_free, float))
        q = -(1.0 - np.exp(-t_hold[..., None] / self.tau))      # dashpot strains at release
        z = (q * self._p) @ self._U                              # U^T diag(p) q
        z = z * np.exp(t_free[..., None] * self._lam)
        eps = z @ (self._U.T @ self._s)                          # w.q = s^T U z
        return -eps

    # ---- arbitrary sequence of phases (few evaluations; uses the matrix exponential) --------
    def history(self, phases, q=None):
        """phases: list of ("hold", seconds, f) or ("free", seconds).

        Returns the curvature change eps (units of kappa0) at the end of each phase and the
        dashpot strains.  eps = -f during a hold.
        """
        q = np.zeros_like(self.w) if q is None else np.array(q, float)
        out = []
        for ph in phases:
            if ph[0] == "hold":
                _, dt, f = ph
                q = -f + (q + f) * np.exp(-dt / self.tau)
                out.append(-f)
            elif ph[0] == "free":
                _, dt = ph
                q = expm(self._A * dt) @ q
                out.append(float(self.w @ q))
            else:
                raise ValueError(ph)
        return out, q


def sls(delta, tau, label=""):
    return Prony([delta], [tau], label or f"SLS D={delta:g}, tau={tau:g} s")


def broad_spectrum(n, t0=1e-3, t_max=1e6, per_decade=4, label=""):
    """Prony fit to g = (1 + t/t0)^-n over [t0/100, t_max]; relative error of 1 - g < 1e-6."""
    lo, hi = math.log10(t0) - 1, math.log10(t_max) + 1
    taus = np.logspace(lo, hi, int(round(per_decade * (hi - lo))) + 1)
    t = np.logspace(math.log10(t0) - 2, math.log10(t_max), 800)
    relaxed = 1.0 - (1.0 + t / t0) ** -n
    phi = 1.0 - np.exp(-t[:, None] / taus[None, :])
    w, _ = nnls(phi / relaxed[:, None], np.ones_like(t))
    model = Prony(w, taus, label or f"power law n={n:g}")
    fit = 1.0 - model.g(t)
    model.fit_error = float(np.max(np.abs(fit - relaxed) / relaxed))
    model.n, model.t0 = n, t0
    return model


def sls_closed_form(D, tau, t_hold, t_free):
    return D * (1 - np.exp(-np.asarray(t_hold) / tau)) * np.exp(-(1 - D) * np.asarray(t_free) / tau)


def power_law_first_order(n, t_hold, t_free, t0=1e-3):
    t_hold, t_free = np.asarray(t_hold, float), np.asarray(t_free, float)
    return n * np.log((1 + (t_hold + t_free) / t0) / (1 + t_free / t0))


# --------------------------------------------------------------------------------------------
# Material scenarios.  Sources are listed in README.md; values marked "assumed" are not data.
# --------------------------------------------------------------------------------------------

SU8_SLS = dict(D=0.18, tau=600.0)        # Namazu et al. MEMS 2005 via Wenzel et al. JAP 2009
SU8_SLS_RANGE = (0.13, 0.22)             # 1 - E_inf/E0 from E0 3.1-3.2, E_inf 2.5-2.7 GPa
SU8_37C_SPEEDUP = (1.0, 3.0, 10.0)       # assumed: tau(22 C) / tau(37 C); no 37 C data found
SU8_N = (0.01, 0.02, 0.03)               # broad spectrum; 0.03 ~ same 18 % drop from 1 to 600 s
PET_N = (0.005, 0.01, 0.02, 0.04)        # assumed range; 0.04 ~ Kodak core-set retention, long holds


def scenario_models():
    models = {f"PET n={n:g}": broad_spectrum(n) for n in PET_N}
    models.update({f"SU-8 n={n:g}": broad_spectrum(n) for n in SU8_N})
    for a in SU8_37C_SPEEDUP:
        models[f"SU-8 SLS tau={SU8_SLS['tau']/a:g} s"] = sls(SU8_SLS["D"], SU8_SLS["tau"] / a)
    return models


# --------------------------------------------------------------------------------------------
# Geometry shared with ../neuro interface/exit_geometry.py (reimplemented to stay standalone)
# --------------------------------------------------------------------------------------------

def lateral_position(d, curvature, yaw, offset=0.0):
    """Uniform arc: y at the first forward crossing of x = d (yaw in radians)."""
    s0 = math.sin(yaw)
    s1 = s0 + curvature * d
    if abs(s1) >= 1:
        raise ValueError("plane beyond the forward arc")
    return offset + d * (2 * s0 + curvature * d) / (math.cos(yaw) + math.sqrt(1 - s1 ** 2))


def centerline(s, kappa, yaw, offset=0.0):
    """Integrate an arbitrary curvature profile kappa(s) from the exit (s = 0)."""
    theta = yaw + np.concatenate(([0.0], np.cumsum(0.5 * (kappa[1:] + kappa[:-1]) * np.diff(s))))
    x = np.concatenate(([0.0], np.cumsum(0.5 * (np.cos(theta[1:]) + np.cos(theta[:-1])) * np.diff(s))))
    y = offset + np.concatenate(([0.0], np.cumsum(0.5 * (np.sin(theta[1:]) + np.sin(theta[:-1])) * np.diff(s))))
    return x, y


def near_exit_yaw(x, y):
    """Same estimator as release_10x/track_release.py: quadratic on 0.3 <= x <= 3.0 mm."""
    m = (x >= 0.3 - 1e-8) & (x <= 3.0 + 1e-8)
    coef = np.polyfit(x[m], y[m], 2)
    return math.atan(coef[1])


def bench_release(model, radius, yaw_deg, dwell=30.0, speed=0.2, t_obs=1.0, tip=10.2,
                  f=1.0, npts=4001):
    """Centerline at the analysed frame of one release in release_10x.

    Material now at arc length s from the exit left the slot (tip - s)/speed seconds after the
    push began.  It was held for dwell + (tip - s)/speed and has been free for s/speed + t_obs.
    """
    s = np.linspace(0.0, tip, npts)
    delta = f * model.deficit(dwell + (tip - s) / speed, s / speed + t_obs)
    kappa = (1.0 - delta) / radius
    yaw = math.radians(yaw_deg)
    x, y = centerline(s, kappa, yaw)
    xr, yr = centerline(s, np.full_like(s, 1.0 / radius), yaw)
    at = lambda xx, yy, d: float(np.interp(d, xx, yy))
    y10, g = at(x, y, 10), at(x, y, 10) - 2 * at(x, y, 5) + y[0]
    y10_ref = at(xr, yr, 10)
    g_ref = y10_ref - 2 * at(xr, yr, 5) + yr[0]
    a_est = near_exit_yaw(x, y)
    pred = lateral_position(10, 1.0 / radius, a_est, y[0])      # software's conditional prediction
    return dict(s=s, delta=delta, y10=y10, g=g, y10_ref=y10_ref, g_ref=g_ref,
                yaw_est_deg=math.degrees(a_est), residual=y10 - pred)


# --------------------------------------------------------------------------------------------
# Device geometry: Zhang et al. 2023, 18 mm device region, radii 8.5 / 18.5 mm (Fig. 2C)
# --------------------------------------------------------------------------------------------

DEVICE_RADII = {"25um": 8.5, "75um": 18.5}
DEVICE_LENGTH = 18.0


def bending_angle_deg(radius, length=DEVICE_LENGTH):
    """Paper's angle for a uniform arc: 180 deg minus half the turned angle."""
    return 180.0 - math.degrees(length / radius) / 2


def critical_opposed_yaw_deg(d, tight, mild):
    from scipy.optimize import brentq
    gap = lambda a: lateral_position(d, 1 / tight, -a) - lateral_position(d, 1 / mild, a)
    return math.degrees(brentq(gap, 0, math.radians(15), xtol=1e-14))


def time_to_recover(model, t_hold, level):
    """t' at which delta first falls below level (s); inf if beyond 30 days."""
    from scipy.optimize import brentq
    h = lambda lt: float(model.deficit(t_hold, 10 ** lt)) - level
    if h(-3) <= 0:
        return 0.0
    if h(6.4) > 0:
        return math.inf
    return 10 ** brentq(h, -3, 6.4, xtol=1e-6)


# --------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------

def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def free_strip_table(models):
    """Bench check 1: hold a strip straight, take it out, photograph its free shape."""
    rows = []
    for name, m in models.items():
        if not name.startswith("PET"):
            continue
        for th in (30, 120, 600):
            for tp in (3, 10, 30, 60, 300, 600):
                d = float(m.deficit(th, tp))
                rows.append(dict(model=name, hold_s=th, since_release_s=tp,
                                 curvature_loss_pct=round(100 * d, 3),
                                 first_order_pct=round(100 * float(power_law_first_order(m.n, th, tp)), 3),
                                 R85_reads_mm=round(85 / (1 - d), 2),
                                 R185_reads_mm=round(185 / (1 - d), 2)))
    return rows


def bench_release_tables(models):
    """Bench check 2: the 36-run observables relative to fully recovered arcs.

    Returns per-strip rows (aligned exit) and per-pair rows (the two preregistered contrasts).
    """
    strips, pairs = [], []
    for name, m in models.items():
        if not name.startswith("PET"):
            continue
        for dwell in (30, 120, 600):
            for v in (0.2, 0.5):
                case = {}
                for grp, R in (("T", 85.0), ("M", 185.0)):
                    for yaw in (-1.5, 0.0, 1.5):
                        case[grp, yaw] = bench_release(m, R, yaw, dwell=dwell, speed=v)
                for grp, R in (("T", 85.0), ("M", 185.0)):
                    r0 = case[grp, 0.0]
                    strips.append(dict(
                        model=name, dwell_s=dwell, push_mm_s=v, strip=grp, R_mm=R,
                        loss_first_3mm_pct=round(100 * r0["delta"][r0["s"] <= 3.0].mean(), 2),
                        loss_last_3mm_pct=round(100 * r0["delta"][r0["s"] >= 7.2].mean(), 2),
                        y10_arc_um=round(1000 * r0["y10_ref"], 1),
                        y10_shift_um=round(1000 * (r0["y10"] - r0["y10_ref"]), 2),
                        G_arc_um=round(1000 * r0["g_ref"], 1),
                        G_shift_um=round(1000 * (r0["g"] - r0["g_ref"]), 2),
                        yaw_estimate_deg=round(r0["yaw_est_deg"], 4),
                        residual_vs_software_prediction_um=round(1000 * r0["residual"], 2)))
                um = lambda a, b, key: round(1000 * (case[a][key] - case[b][key]), 1)
                pairs.append(dict(
                    model=name, dwell_s=dwell, push_mm_s=v,
                    dy_aligned_um=um(("T", 0.0), ("M", 0.0), "y10"),
                    dy_aligned_arc_um=um(("T", 0.0), ("M", 0.0), "y10_ref"),
                    dy_opposed_um=um(("T", -1.5), ("M", 1.5), "y10"),
                    dy_opposed_arc_um=um(("T", -1.5), ("M", 1.5), "y10_ref"),
                    dG_opposed_um=um(("T", -1.5), ("M", 1.5), "g"),
                    dG_opposed_arc_um=um(("T", -1.5), ("M", 1.5), "g_ref")))
    return strips, pairs


def device_table(models):
    """Device: SU-8 strip held straight in the catheter for t_h, observed t' after release."""
    rows = []
    for name, m in models.items():
        if not name.startswith("SU-8"):
            continue
        for th_min in (1, 5, 10, 30, 60):
            th = 60.0 * th_min
            for tp in (0.5, 10.0, 60.0, 600.0):
                d = float(m.deficit(th, tp))
                r25, r75 = (DEVICE_RADII[k] / (1 - d) for k in ("25um", "75um"))
                gap = 1000 * (lateral_position(1, 1 / r25, 0) - lateral_position(1, 1 / r75, 0))
                rows.append(dict(
                    model=name, hold_min=th_min, since_release_s=tp,
                    curvature_loss_pct=round(100 * d, 2),
                    R25_eff_mm=round(r25, 2), R75_eff_mm=round(r75, 2),
                    angle25_deg=round(bending_angle_deg(r25), 1),
                    angle75_deg=round(bending_angle_deg(r75), 1),
                    gap_1mm_um=round(gap, 1),
                    critical_yaw_1mm_deg=round(critical_opposed_yaw_deg(1, r25, r75), 3),
                    recover_to_5pct_s=round(time_to_recover(m, th, 0.05), 1),
                    recover_to_2pct_s=round(time_to_recover(m, th, 0.02), 1)))
    return rows


def retry_table(models):
    """Withdraw, reload and re-inject (supplement p. 4): two holds separated by a short release."""
    rows = []
    for name, m in models.items():
        if not name.startswith("SU-8"):
            continue
        for first_min, free_s, second_s in ((10, 30, 60), (10, 30, 300), (30, 60, 120)):
            eps1, _ = m.history([("hold", 60.0 * first_min, 1.0), ("free", 0.5)])
            eps2, _ = m.history([("hold", 60.0 * first_min, 1.0), ("free", free_s),
                                 ("hold", second_s, 1.0), ("free", 0.5)])
            rows.append(dict(model=name, first_hold_min=first_min, free_between_s=free_s,
                             second_hold_s=second_s,
                             loss_at_attempt1_pct=round(-100 * eps1[-1], 2),
                             loss_at_attempt2_pct=round(-100 * eps2[-1], 2)))
    return rows


# --------------------------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------------------------

def plot(models, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    c1, c2, c3, c4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"     # fixed categorical order
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": muted,
                         "ytick.color": muted, "axes.edgecolor": "#b3b3b3"})
    fig, axs = plt.subplots(2, 2, figsize=(10.8, 8.4), layout="constrained")

    # A: free strip after three holds, PET n = 0.01 (solid) and 0.02 (dashed)
    ax = axs[0, 0]
    tp = np.logspace(0, 3.3, 200)
    for th, c, name in ((30, c1, "30 s"), (120, c2, "2 min"), (600, c3, "10 min")):
        for n, ls in ((0.01, "-"), (0.02, "--")):
            ax.plot(tp, 100 * models[f"PET n={n:g}"].deficit(th, tp), ls=ls, color=c, lw=2)
        ax.plot([], [], color=c, lw=2, label=f"held {name}")
    ax.plot([], [], color=muted, ls="-", lw=2, label="n = 0.01")
    ax.plot([], [], color=muted, ls="--", lw=2, label="n = 0.02")
    ax.set(xscale="log", xlabel="time since taken out of the slot, t' (s)",
           ylabel="curvature loss (%)", title="A  PET strip photographed after a hold")
    ax.legend(frameon=False, fontsize=8.5, ncol=2)

    # B: which kernel - plot against t'/t_h
    ax = axs[0, 1]
    ratio = np.logspace(-2, 1.5, 200)
    pl = models["PET n=0.01"]
    demo = sls(0.05, 100.0)
    for th, c, name in ((30, c1, "30 s"), (120, c2, "2 min"), (600, c3, "10 min")):
        ax.plot(ratio, 100 * demo.deficit(th, ratio * th), color=c, lw=2, ls=":")
    ax.plot(ratio, 100 * pl.deficit(600, ratio * 600), color=ink, lw=2.4)
    ax.plot([], [], color=ink, lw=2.4, label="power law n = 0.01, all three holds")
    ax.plot([], [], color=muted, lw=2, ls=":", label="SLS D = 0.05, tau = 100 s (illustrative)")
    for th, c, name in ((30, c1, "30 s"), (120, c2, "2 min"), (600, c3, "10 min")):
        ax.plot([], [], color=c, lw=2, ls=":", label=f"SLS, held {name}")
    ax.set(xscale="log", xlabel="t' / t_h (time since release over hold time)",
           ylabel="curvature loss (%)", title="B  One curve means broad spectrum; a fan means one tau")
    ax.legend(frameon=False, fontsize=8.2)

    # C: bias of y(10) in the 36-run protocol vs dwell
    ax = axs[1, 0]
    dwell = np.logspace(1, np.log10(600), 14)
    for n, c in zip(PET_N, (c1, c2, c3, c4)):
        b = [-1000 * (lambda r: r["y10"] - r["y10_ref"])(bench_release(models[f"PET n={n:g}"], 85.0, 0.0,
             dwell=d, speed=0.2)) for d in dwell]
        ax.plot(dwell, b, color=c, lw=2, marker="o", ms=4, label=f"PET n = {n:g}")
    ax.axhspan(20, 30, color="#d9d9d9", alpha=0.6, lw=0)
    ax.text(590, 25, "target error bound 20-30 um", ha="right", va="center",
            fontsize=8.5, color=muted)
    ax.axvline(30, color=muted, lw=1, ls="--")
    ax.text(31, 88, "planned 30 s", fontsize=8.5, color=muted)
    ax.set(xscale="log", xlabel="dwell in the slot before pushing (s)",
           ylabel="shortfall of tight strip's y(10) (um)",
           title="C  36-run test: R = 85 mm strip, 0.2 mm/s, read 1 s after stop")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 0.93))

    # D: device
    ax = axs[1, 1]
    th = np.logspace(np.log10(30), np.log10(3600), 120)
    for n, c in zip(SU8_N, (c1, c2, c3)):
        ax.plot(th / 60, 100 * models[f"SU-8 n={n:g}"].deficit(th, 0.5), color=c, lw=2,
                label=f"broad spectrum n = {n:g}")
    for a, ls in zip(SU8_37C_SPEEDUP, ("-", "--", ":")):
        m = models[f"SU-8 SLS tau={SU8_SLS['tau']/a:g} s"]
        ax.plot(th / 60, 100 * m.deficit(th, 0.5), color=c4, ls=ls, lw=2,
                label=f"SLS D = 0.18, tau = {SU8_SLS['tau']/a:g} s")
    ax.text(0.98, 0.04, "25 um design bending angle:\n0 % -> 119 deg, 10 % -> 125 deg, 20 % -> 131 deg",
            transform=ax.transAxes, ha="right", fontsize=8.3, color=muted)
    ax.set_ylim(0, 31)
    ax.set(xscale="log", xlabel="time held straight in the catheter (min)",
           ylabel="curvature loss 0.5 s after release (%)",
           title="D  SU-8 device when the tip reaches the first branch")
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    for a in axs.flat:
        a.grid(color=grid, lw=0.8)
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent
    out = root / "results"
    out.mkdir(exist_ok=True)
    models = scenario_models()
    write_csv(out / "free_strip_recovery.csv", free_strip_table(models))
    strips, pairs = bench_release_tables(models)
    write_csv(out / "bench_release_strips.csv", strips)
    write_csv(out / "bench_release_pairs.csv", pairs)
    write_csv(out / "device_su8.csv", device_table(models))
    write_csv(out / "device_retry.csv", retry_table(models))
    plot(models, out / "curvature_recovery.png")
    for name, m in models.items():
        extra = f", fit error {m.fit_error:.1e}" if hasattr(m, "fit_error") else ""
        print(f"{name}: g(30 s)={m.g(30.0):.4f}, g(600 s)={m.g(600.0):.4f}{extra}")


if __name__ == "__main__":
    main()
