"""Branch boundaries in the (e, alpha) plane from the full solver, by bisection.

For each panel (roll, setback, design) and each exit angle alpha, the solver
is run at exit offsets around the closed-form boundary e_rule, the bracket is
widened until the outcome changes, and the switch is bisected to 0.5 um.
Writes results/solver_boundaries.csv (about 11 min on 4 cores).

    python map_boundaries.py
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

from branch_rules import boundary_offset
from contact_elastica import ContactElastica
from validate_solver import design_radii
from y_channel import YChannel

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
E_MAX = 95.0
ROLLS = (0, 90, 180)
SETBACKS = (0.0, 500.0, 1000.0)
ALPHAS = np.linspace(-15.0, 15.0, 13)


def outcome(design, roll, setback, e, a_deg):
    g = YChannel(setback=setback)
    kappa = math.cos(math.radians(roll)) / design_radii()[design]
    sim = ContactElastica(g, kappa, e=e, alpha=math.radians(a_deg),
                          ds=5.0 if setback <= 500 else 10.0)
    return sim.feed().outcome


def scan_line(job):
    """Solver switch along e at fixed alpha. MCA lies at larger e."""
    design, roll, setback, a_deg = job
    t0 = time.time()
    kappa = math.cos(math.radians(roll)) / design_radii()[design]
    e_rule = boundary_offset(setback, kappa, math.radians(a_deg))
    runs = {}

    def at(e):
        e = float(np.clip(e, -E_MAX, E_MAX))
        if e not in runs:
            runs[e] = outcome(design, roll, setback, e, a_deg)
        return runs[e]

    guess = float(np.clip(e_rule, -E_MAX, E_MAX)) if math.isfinite(e_rule) else 0.0
    lo, hi = guess - 4.0, guess + 4.0
    # Widen until lo gives ACA and hi gives MCA, or the window edge is reached.
    step = 8.0
    while at(lo) == "MCA" and lo > -E_MAX:
        lo -= step
        step *= 2
    step = 8.0
    while at(hi) != "MCA" and hi < E_MAX:
        hi += step
        step *= 2
    lo, hi = max(lo, -E_MAX), min(hi, E_MAX)
    if at(lo) == "MCA":
        e_solver, kind = -math.inf, "all MCA"
    elif at(hi) != "MCA":
        e_solver, kind = math.inf, "no MCA"
    else:
        # Keep the bracket tight: move lo up to the highest non-MCA run below hi.
        lo = max(e for e, o in runs.items() if o != "MCA" and e < hi)
        hi = min(e for e, o in runs.items() if o == "MCA" and e > lo)
        while hi - lo > 0.5:
            mid = 0.5 * (lo + hi)
            if at(mid) == "MCA":
                hi = mid
            else:
                lo = mid
        e_solver, kind = 0.5 * (lo + hi), "switch"
    # Non-monotonic lines: any MCA below the switch or non-MCA above it.
    flips = sum(1 for e, o in runs.items()
                if (e < e_solver and o == "MCA") or (e > e_solver and o != "MCA"))
    jams = sum(o == "jam" for o in runs.values())
    return dict(design=design, roll_deg=roll, setback_um=setback, alpha_deg=round(a_deg, 3),
                e_rule_um=round(e_rule, 3), e_solver_um=round(e_solver, 3), kind=kind,
                shift_um=round(e_solver - e_rule, 3) if kind == "switch" else math.nan,
                runs=len(runs), jams=jams, out_of_order=flips,
                seconds=round(time.time() - t0, 1))


def main():
    jobs = [(d, roll, sb, float(a)) for roll in ROLLS for sb in SETBACKS
            for d in (("T",) if roll == 90 else ("T", "M")) for a in ALPHAS]
    rows = []
    t0 = time.time()
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        for i, row in enumerate(pool.imap_unordered(scan_line, jobs, chunksize=1)):
            rows.append(row)
            print(i, row, flush=True)
    rows.sort(key=lambda r: (r["roll_deg"], r["setback_um"], r["design"], r["alpha_deg"]))
    OUT.mkdir(exist_ok=True)
    with (OUT / "solver_boundaries.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote results/solver_boundaries.csv ({len(rows)} lines) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
