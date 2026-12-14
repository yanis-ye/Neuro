"""Finite-grid design search. Absolute times use T = zeta L^4/B0."""
import csv
import os
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np
import guide
from section import state
from mechanics import Config, FEED, alignment, follow

OUT = HERE / "results"
BASE = (.110, .70)
WORKERS = min(9, os.cpu_count() or 1)
DRY_RATIOS = (.9, 1.2, 1.5)
HALVES = (.25, .35, .50, .75, 1., 1.5)
AGES = (2., 3., 4., 5., 6., 7., 8., 10.)


def save(filename, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".11g") if isinstance(v, (float, np.floating)) else v
                             for k,v in row.items()})
    print(filename, len(rows), flush=True)


def design(group, eps, wet, dry, half, switch, k=20, n=16, rtol=2e-6, resolution=32):
    return Config(group, switch/half, k, t50=half, eps=eps, wet=wet, dry=dry,
                  n=n, rtol=rtol, resolution=resolution)


def metrics(cycles):
    return dict(floor=min(r["min_uN"] for r in cycles),
                motion=max(r["peak_uN"] for r in cycles[:3]),
                load=max(r["peak_uN"] for r in cycles[3:]),
                off_motion=np.mean([r["detached"] for r in cycles[:3]]),
                off_load=np.mean([r["detached"] for r in cycles[3:]]),
                gap_um=max(r["gap_um"] for r in cycles))


def evaluate(cfg, amp=.02, omega=19):
    approach, theta = alignment(cfg)
    row = dict(eps=cfg.eps, wet=cfg.wet, dry=cfg.dry, half=cfg.t50, age=cfg.off_age,
               switch=cfg.off_age*cfg.t50, status=approach["status"],
               guide=guide.peak(cfg.group, FEED/cfg.t50, *cfg.material)["guide_uN"],
               field_mT=approach["field_mT"], floor=None, motion=None, load=None,
               off_motion=None, off_load=None, gap_um=None)
    if theta is not None:
        row.update(metrics(follow(cfg, theta, amp, omega)[0]))
    return row


def compare(candidate, matched, original):
    out = dict(guide_margin=None, motion_margin=None, load_margin=None, passed=0)
    if any(v["status"] != "matched" for v in (candidate, matched, original)):
        return out
    for name in ("guide", "motion", "load"):
        out[name+"_margin"] = min(matched[name],original[name])-candidate[name]
    out["passed"] = int(out["guide_margin"]>0 and candidate["floor"]>0
                        and min(out["motion_margin"],out["load_margin"]) >= 0)
    return out


def material_grid():
    # Bound final free curvature, then test performance dynamically.
    for wet, m in product((.50,.60,.70,.80,.90), range(90,141)):
        eps = m/1000
        if .475 <= state("fixed", np.inf, eps, wet)[1] <= .545:
            yield eps, wet


def shortlist(rows):
    ref = next(r for r in rows if (r["eps"],r["wet"])==BASE)
    choices = [BASE]
    for wet in sorted({r["wet"] for r in rows}):
        possible = [r for r in rows if r["wet"]==wet and r["status"]=="matched"
                    and r["floor"]>0 and r["motion"]<=ref["motion"] and r["load"]<=ref["load"]]
        if possible:
            best = max(possible, key=lambda r:r["floor"])
            key = best["eps"],wet
            if key not in choices:
                choices.append(key)
    return choices


def main():
    with Pool(WORKERS) as pool:
        # Fixed rods at 2T are a screen only. Re-align all controls at actual
        # switch time for every shortlisted confirmation.
        refs = pool.map(evaluate, [design("fixed",e,w,1.2,1.,2.) for e,w in material_grid()])
        save("materials.csv",refs)
        caps = {(r["eps"],r["wet"]):r for r in refs}
        selected = shortlist(refs)
        print("wet candidates", selected, flush=True)
        tasks = [design("bilayer",e,w,d,h,h*a)
                 for (e,w),d,h,a in product(selected,DRY_RATIOS,HALVES,AGES)]
        rows = []
        for i,r in enumerate(pool.imap(evaluate,tasks,chunksize=1),1):
            test = compare(r,caps[r["eps"],r["wet"]],caps[BASE])
            rows.append(dict(**r,**test))
            if i%100==0:
                print(i,"/",len(tasks),flush=True)
        save("screen.csv",rows)


if __name__=="__main__":
    main()
