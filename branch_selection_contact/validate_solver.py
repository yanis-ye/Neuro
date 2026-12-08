"""Independent checks of the contact-elastica solver. Writes results/check_*.csv.

    python validate_solver.py            # all checks (about 30 min on 4 cores)
    python validate_solver.py grid bvp   # selected checks, run in this order

bvp      discrete solver vs a continuous shooting solution (tip on a wall)
lumen    exit angle from a long lumen vs the three-point closed form
random   144 random frictionless cases vs the carina-clearance rule
grid     a 9 x 9 (e, alpha) grid in every phase-map panel, solver vs rule
         (coarse resolution: 2x segment length, two segments per feed step)
recheck  grid disagreements again at the standard resolution
catheter exits a precurved rod takes in a round lumen (loose or centred), all rolls
friction Coulomb friction mu = 0, 0.5, 1 near the boundary and at 1 mm setback
"""

import csv
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

from branch_rules import (carina_clearance, catheter_boundary_roll, catheter_state,
                          first_contact, loose_offset, three_point_exit_angle)
from contact_elastica import ContactElastica
from y_channel import YChannel

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
RADIUS_UM = {}


def design_radii():
    """Mean central-arc radii (um) of the retained Fig. S6 fits."""
    if not RADIUS_UM:
        with (HERE.parent / "figureS6" / "fits.csv").open(encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if r["include"].strip() == "1"]
        for w, name in ((25, "T"), (75, "M")):
            RADIUS_UM[name] = 1000 * float(np.mean([float(r["radius_mm"]) for r in rows
                                                     if int(r["width_um"]) == w]))
    return RADIUS_UM


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote results/{name} ({len(rows)} rows)", flush=True)


# ---------------------------------------------------------------- bvp
def _shoot(base, alpha, kappa, length, q, nrm, h, guess):
    def rhs(s, u, p):
        x, y, th, m = u
        return [math.cos(th), math.sin(th), m + kappa,
                -(math.cos(th) * p[1] - math.sin(th) * p[0])]

    def resid(z):
        sol = solve_ivp(rhs, (0, length), [base[0], base[1], alpha, z[0]], args=(z[1] * nrm,),
                        rtol=1e-11, atol=1e-12)
        x, y, th, m = sol.y[:, -1]
        return [m, (np.array([x, y]) - q) @ nrm - h]

    z = fsolve(resid, guess, xtol=1e-13)
    sol = solve_ivp(rhs, (0, length), [base[0], base[1], alpha, z[0]], args=(z[1] * nrm,),
                    rtol=1e-11, atol=1e-12, dense_output=True)
    return z, sol


def check_bvp():
    rows = []
    g = YChannel()
    kappa = 1 / design_radii()["T"]
    for ds in (5.0, 2.5):
        for e, a_deg, extra in ((95, 10.3, 40), (60, 0.0, 60), (40, 0.0, 40)):
            sim = ContactElastica(g, kappa, e=e, alpha=math.radians(a_deg), ds=ds)
            l0 = sim.free_flight_length()
            theta = sim.relax(sim.initial_shape(l0 - 2 * ds))
            while theta.size * ds < l0 + extra:
                theta = sim.relax(np.concatenate([[sim.alpha + 0.5 * kappa * ds], theta]))
            r = sim.nodes(theta)
            idx, _, nrm_all, lam = sim.contact_state(theta)
            nrm = nrm_all[-1]
            q = r[-1] - sim.g.signed_distance(r[-1:])[0] * nrm
            m0 = (theta[1] - theta[0]) / ds - kappa
            z, sol = _shoot(sim.base, sim.alpha, kappa, theta.size * ds, q, nrm, sim.h,
                            [m0, lam.sum()])
            cont = sol.sol(np.arange(theta.size + 1) * ds)[:2].T
            rows.append(dict(ds_um=ds, e_um=e, alpha_deg=a_deg, length_um=theta.size * ds,
                             contact_nodes=len(idx), tip_x_um=r[-1, 0], tip_y_um=r[-1, 1],
                             tip_x_bvp_um=cont[-1, 0], tip_y_bvp_um=cont[-1, 1],
                             max_shape_error_um=float(np.max(np.linalg.norm(cont - r, axis=1))),
                             tip_force_discrete=float(lam.sum()), tip_force_bvp=float(z[1])))
            print(rows[-1], flush=True)
    write("check_bvp.csv", rows)


# ---------------------------------------------------------------- lumen
def _lumen_job(job):
    radius, lumen = job
    g = YChannel(lumen_diameter=lumen, upstream_length=7000.0)
    sim = ContactElastica(g, 1 / radius, clamp="lumen", ds=10.0)
    start = g.upstream_length - 110.0
    res = sim.feed(start_length=start, max_length=start + 120.0)
    gap = 2 * (lumen / 2 - sim.h)
    return dict(radius_um=radius, lumen_um=lumen, lip_offset_um=lumen / 2 - sim.h,
                exit_offset_um=res.exit_offset, exit_angle_deg=math.degrees(res.exit_angle),
                three_point_deg=math.degrees(float(three_point_exit_angle(gap, 1 / radius))),
                contact_span_um=math.sqrt(6 * gap * radius))


def check_lumen(pool):
    r = design_radii()
    rows = pool.map(_lumen_job, [(r[d], lum) for d in ("T", "M") for lum in (200.0, 110.0)])
    for row in rows:
        print(row, flush=True)
    write("check_lumen.csv", rows)


# ---------------------------------------------------------------- random
def _feed_job(job):
    design, roll, setback, e, a_deg, mu, *opt = job
    fast = bool(opt and opt[0])
    tag = opt[1] if len(opt) > 1 else ""
    g = YChannel(setback=setback)
    kappa = math.cos(math.radians(roll)) / design_radii()[design]
    a = math.radians(a_deg)
    t0 = time.time()
    if fast:    # coarse grid check: 2x coarser segments, two segments per feed step
        ds, push = (10.0 if setback <= 500 else 20.0), 2
    else:
        ds, push = (5.0 if setback <= 500 else 10.0), 1
    sim = ContactElastica(g, kappa, e=e, alpha=a, ds=ds, mu=mu)
    res = sim.feed(push=push)
    clr = float(carina_clearance(g, e, a, kappa))
    fc = first_contact(g, e, a, kappa)
    return dict(tag=tag, design=design, roll_deg=roll, setback_um=setback, e_um=round(e, 3),
                alpha_deg=round(a_deg, 3), mu=mu, ds_um=ds, push=push,
                clearance_um=round(clr, 3),
                rule="MCA" if clr > 0 else "ACA", solver=res.outcome,
                first_contact_um=res.first_contact_length, fed_length_um=res.length,
                first_incidence_deg=round(math.degrees(fc["incidence"][0]), 2),
                max_penetration_um=max(res.max_violation, 0.0),
                seconds=round(time.time() - t0, 1))


def _run(pool, jobs, name):
    rows = []
    for i, row in enumerate(pool.imap_unordered(_feed_job, jobs, chunksize=1)):
        rows.append(row)
        print(i, {k: row[k] for k in ("design", "roll_deg", "setback_um", "e_um", "alpha_deg",
                                      "mu", "clearance_um", "rule", "solver")}, flush=True)
    rows.sort(key=lambda r: (r["mu"], r["setback_um"], r["roll_deg"], r["design"],
                             r["alpha_deg"], r["e_um"]))
    write(name, rows)
    agree = sum(r["rule"] == r["solver"] for r in rows)
    print(f"{name}: solver agrees with the clearance rule in {agree}/{len(rows)}", flush=True)
    return rows


def check_random(pool):
    rng = np.random.default_rng(7)
    radii = design_radii()
    jobs = []
    for setback in (0.0, 250.0, 500.0, 1000.0):
        for i in range(40 if setback < 1000 else 24):
            design = "T" if i % 2 == 0 else "M"
            roll = float(rng.choice([0, 45, 90, 135, 180]))
            a_deg = float(rng.uniform(-15, 15))
            g = YChannel(setback=setback)
            kappa = math.cos(math.radians(roll)) / radii[design]
            if i % 4 < 2:   # half of the cases within 15 um of the boundary
                base = float(carina_clearance(g, 0.0, math.radians(a_deg), kappa))
                e = float(rng.uniform(-15, 15)) - base
            else:
                e = float(rng.uniform(-95, 95))
            jobs.append((design, roll, setback, float(np.clip(e, -95, 95)), a_deg, 0.0))
    _run(pool, jobs, "check_random.csv")


def check_grid(pool):
    """Solver vs rule across each whole panel, not only at the boundary.

    At roll 90 the in-plane curvature vanishes, so T and M coincide and only
    T is run.
    """
    jobs = []
    for roll in (0, 90, 180):
        for setback in (0.0, 500.0, 1000.0, 2000.0):
            for design in (("T",) if roll == 90 else ("T", "M")):
                for e in np.linspace(-95.0, 95.0, 9):
                    for a_deg in np.linspace(-15.0, 15.0, 9):
                        jobs.append((design, roll, setback, float(e), float(a_deg), 0.0,
                                     True))
    _run(pool, jobs, "check_grid.csv")


def check_recheck(pool):
    """Re-run grid disagreements at the standard resolution (push = 1).

    All of them for setbacks up to 1 mm; at 2 mm only e = -95, 0, 95 um and
    the cases within 15 um of the boundary, because those runs take ~1 min.
    """
    with (OUT / "check_grid.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["rule"] != r["solver"]]
    jobs = []
    for r in rows:
        sb, e = float(r["setback_um"]), float(r["e_um"])
        if sb > 1000 and abs(float(r["clearance_um"])) >= 15 and e not in (-95.0, 0.0, 95.0):
            continue
        jobs.append((r["design"], int(r["roll_deg"]), sb, e, float(r["alpha_deg"]), 0.0,
                     False, f"fast:{r['solver']}"))
    _run(pool, jobs, "check_grid_recheck.csv")


def check_catheter(pool):
    """Exit states a precurved rod actually takes in a round 200 um lumen.

    loose: the guide wire lies on the lumen wall (rho = loose_offset: 94.2 um
    for T, 87.7 um for M) and leaves at the three-point angle; centred: the
    bundle fills the lumen (rho = 0). Rolls
    every 15 deg, plus 3 deg either side of each boundary roll.
    """
    radii = design_radii()
    jobs = []
    for setback in (0.0, 500.0, 1000.0, 1500.0):
        for design in ("T", "M"):
            k0 = 1 / radii[design]
            for tag, rho in (("loose", loose_offset(design)), ("centred", 0.0)):
                phis = [float(p) for p in range(0, 181, 15)]
                star = catheter_boundary_roll(setback, k0, rho)
                if math.isfinite(star):
                    phis += [p for p in (star - 3.0, star + 3.0) if 0 <= p <= 180]
                for phi in phis:
                    e, a = catheter_state(k0, phi, rho)
                    jobs.append((design, phi, setback, e, math.degrees(a), 0.0, False, tag))
    _run(pool, jobs, "check_catheter.csv")


def check_friction(pool):
    jobs = []
    for mu in (0.0, 0.5, 1.0):
        for e in (44, 47, 49, 50, 51, 53, 56):
            jobs.append(("T", 0, 0.0, float(e), 0.0, mu))
        for e, a in ((80, -10.0), (85, -10.0), (20, 10.0), (25, 10.0), (-60, 14.0), (-55, 14.0)):
            jobs.append(("T", 0, 0.0, float(e), a, mu))
        for design in ("T", "M"):
            jobs.append((design, 0, 1000.0, 0.0, 0.0, mu))
    _run(pool, jobs, "check_friction.csv")


CHECKS = {"bvp": check_bvp, "lumen": check_lumen, "random": check_random,
          "grid": check_grid, "recheck": check_recheck, "catheter": check_catheter,
          "friction": check_friction}


def main(argv):
    names = argv or list(CHECKS)
    unknown = [n for n in names if n not in CHECKS]
    if unknown:
        sys.exit(f"unknown check(s): {unknown}; choose from {list(CHECKS)}")
    t0 = time.time()
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        for name in names:
            t1 = time.time()
            CHECKS[name]() if name == "bvp" else CHECKS[name](pool)
            print(f"{name}: {time.time() - t1:.0f} s", flush=True)
    print(f"finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
