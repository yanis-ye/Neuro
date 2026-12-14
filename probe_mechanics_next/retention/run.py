"""Run from this directory. Pool jobs never write files themselves."""
import os
for lib in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[lib] = "1"

import csv
from dataclasses import asdict
from itertools import product
from multiprocessing import Pool
from pathlib import Path
import numpy as np

import guide
from section import GROUPS, state
from mechanics import Config, FEED, alignment, follow

OUT = Path(__file__).parent / "results"
AGES = (.5, 1., 2.)
K = (20, 60)
AMPS = (.01, .02, .04)
OMEGAS = (2, *range(13, 26), 100)
WORKERS = min(9, os.cpu_count() or 1)


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})
    print(name, len(rows), flush=True)


def scenarios():
    for g, a, k in product(GROUPS, AGES, K):
        yield "nominal", Config(g, a, k)
    for name, changes in (("fast_uptake", dict(t50=.45)), ("slow_uptake", dict(t50=2.)),
                          ("weak_field", dict(cap_mT=.4)), ("touch_only", dict(preload=0.)),
                          ("low_strain", dict(eps=.055)), ("high_strain", dict(eps=.14)),
                          ("soft_wet", dict(wet=.5)), ("stiff_wet", dict(wet=.9))):
        for g, a in product(GROUPS if name in ("weak_field", "fast_uptake") else ("fixed", "bilayer"), AGES):
            yield name, Config(g, a, 20, **changes)


def deliver(item):
    name, cfg = item
    approach, theta = alignment(cfg)
    guide_row = guide.peak(cfg.group, FEED/cfg.t50, *cfg.material)
    if approach["status"] == "before_open":
        guide_row = dict.fromkeys(guide_row)
    b, c = state(cfg.group, cfg.off_age, *cfg.material)
    return dict(scenario=name, **asdict(cfg), **guide_row, off_b=b, off_c=c, **approach), theta


def simulate(task):
    name, cfg, initial, a, w, uni = task
    traces = name == "nominal" and cfg.k == 20 and a == .02 and w == 19 and cfg.off_age == 1
    cycles, history = follow(cfg, initial, a, w, uni, traces)
    key = dict(scenario=name, group=cfg.group, off_age=cfg.off_age, k=cfg.k,
               amplitude=a, omega=w, contact="unilateral" if uni else "bilateral",
               split="primary" if cfg.k == 20 and a < .04 else "holdout_design")
    return [dict(**key, **r) for r in cycles], [dict(**key, **r) for r in history]


def summary(rows):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in ("off_age","k","amplitude","omega","split","stage"))
        if r["contact"] == "unilateral" and r["group"] in ("bilayer", "fixed"):
            groups.setdefault(key, {}).setdefault(r["group"], []).append(r)
    for (age, k, a, w, split, stage), pair in groups.items():
        out = dict(off_age=age, k=k, amplitude=a, omega=w, split=split, stage=stage)
        for g in ("fixed", "bilayer"):
            obs = pair[g]
            out[g+"_detached"] = np.mean([r["detached"] for r in obs])
            out[g+"_peak_uN"] = max(r["peak_uN"] for r in obs)
            out[g+"_gap_um"] = max(r["gap_um"] for r in obs)
        for col in ("detached","peak_uN","gap_um"):
            out["delta_"+col] = out["bilayer_"+col]-out["fixed_"+col]
        yield out


def events(rows):
    """First loss and first return across both stages, relative to field-off."""
    for i in range(0, len(rows), 6):
        r = rows[i]
        if r["contact"] != "unilateral":
            continue
        block = rows[i:i+6]
        def first(key):
            return next((v[key] for v in block if v[key] is not None), None)
        loss, back = first("loss_tau"), first("return_tau")
        key = {k:r[k] for k in ("group", "off_age", "k", "amplitude", "omega", "split")}
        yield dict(**key, first_loss_tau=loss, first_return_tau=back,
                   status="continuous" if loss is None else ("censored" if back is None else "returned"),
                   end_tau=12*np.pi/r["omega"], gap_um=max(v["gap_um"] for v in block),
                   peak_uN=max(v["peak_uN"] for v in block))


def delivery_table(pool):
    items = list(scenarios())
    result = pool.map(deliver, items, chunksize=1)
    write("delivery.csv", [r for r, _ in result])
    write("failures.csv", [r for r, theta in result if theta is None])
    return list(zip(items, result))


def simulate_all(pool):
    tasks = []
    for (name, cfg), (r, theta) in delivery_table(pool):
        if theta is None:
            continue
        grid = product(AMPS, OMEGAS, (True, False)) if name=="nominal" else [(.02, 19, True)]
        tasks.extend((name, cfg, theta, a, w, uni) for a, w, uni in grid)
    main, sensitive, samples = [], [], []
    for i, (cycles, history) in enumerate(pool.imap(simulate, tasks, chunksize=2), 1):
        (main if cycles[0]["scenario"]=="nominal" else sensitive).extend(cycles)
        samples.extend(history)
        if i % 200 == 0:
            print(i, "of", len(tasks), flush=True)
    write("cycles.csv", main)
    write("sensitivity.csv", sensitive)
    write("traces.csv", samples)
    write("paired.csv", list(summary(main)))
    write("events.csv", list(events(main)))


if __name__ == "__main__":
    with Pool(WORKERS) as pool:
        simulate_all(pool)
