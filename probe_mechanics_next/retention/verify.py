"""Static limit, saturated-material counterfactual, space and time refinement."""
from itertools import product
from multiprocessing import Pool
from run import write, WORKERS, AMPS, K, OMEGAS
import numpy as np
from section import state, uptake, axial_strain
from mechanics import (Config, Rod, alignment, baseline, follow, static, measure,
                       Y, UN, CYCLES)

BUDGET = 25.  # illustrative engineering comparison in micronewtons


def static_sweep():
    rows = []
    b, c = state("fixed", np.inf)
    for k, a in product(K, AMPS):
        for scale in (1., .1, .01, .001):
            for n in (16, 32, 64, 128, 256):
                for sign in (-1, 1):
                    target = scale*(Y+sign*a)
                    th = static(n, b, scale*c, target, k)
                    f = k*max(0., np.sin(th).mean()-target)
                    ref, _ = baseline(scale*c/2, target, 1/(3*b), k)
                    rows.append(dict(k=k, amplitude=a, sign=sign, scale=scale, n=n,
                                     linear_uN=ref*UN, nonlinear_uN=f*UN,
                                     diff_uN=(f-ref)*UN, relative_diff=(f-ref)/ref))
    write("static.csv", rows)
    ages = np.r_[0., .3, .5, 1., 2., np.geomspace(.01, 30, 240), np.inf]
    rows = []
    for age in np.unique(ages):
        b, c = state("bilayer", age)
        rows.append(dict(age=age, uptake=uptake(age), b=b, c=c, axial=axial_strain(age),
                         free_y_L=2*np.sin(c/2)**2/c if c else 0.))
    write("hydration.csv", rows)


def saturated(job):
    """Start at the common wet equilibrium, no field-on history or precompression imposed."""
    k, a, w = job
    b, c = state("fixed", np.inf)
    init = static(32, b, c, Y, k)
    np.testing.assert_array_equal(init, static(32, *state("bilayer", np.inf), Y, k))
    T = 2*np.pi/w
    sol = Rod(32).integrate(init, lambda t: (b, c), CYCLES*T, k, a, w)
    rec = measure(sol, (CYCLES-1)*T, CYCLES*T, k, True, a, w)
    return dict(k=k, amplitude=a, omega=w, cycle=CYCLES, budget_uN=BUDGET,
                contact_within_budget=int(rec["min_uN"] > 0 and rec["peak_uN"] <= BUDGET),
                **rec)


def waiting(age):
    """Additional switch times, screened on the first three motion cycles only."""
    cfg = Config("bilayer", age, 20)
    row, theta = alignment(cfg)
    result = []
    for w in (19, 25):
        periods = follow(cfg, theta, .02, w)[0][:CYCLES]
        low = min(r["min_uN"] for r in periods)
        high = max(r["peak_uN"] for r in periods)
        result.append(dict(off_age=age, k=20, amplitude=.02, omega=w,
                           field_mT=row["field_mT"], contact_tau=row["contact_tau"],
                           min_uN=low, peak_uN=high, pass_both=int(low > 0 and high <= BUDGET),
                           detached=np.mean([r["detached"] for r in periods])))
    return result


def refine(job):
    group, age, k, a, w, n, tight = job
    cfg = Config(group, age, k, n=n, rtol=2e-9 if tight else 2e-7,
                 resolution=120 if tight else 40)
    row, theta = alignment(cfg)
    if row["status"] != "matched":
        raise RuntimeError(row)
    data, _ = follow(cfg, theta, a, w)
    first = next((r["loss_tau"] for r in data if r["loss_tau"] is not None), None)
    back = next((r["return_tau"] for r in data if r["return_tau"] is not None), None)
    metrics = np.array([[r[k] for r in data] for k in ("detached", "peak_uN", "gap_um")])
    return row["field_mT"], first, back, metrics


def convergence(pool):
    cases = [("straight", .5, 20, .02, 19), ("symmetric", 1, 60, .04, 100)]
    for group in ("fixed", "bilayer"):
        cases.extend((group, *x) for x in ((.5, 20, .01, 2), (1., 20, .02, 19),
                                          (2., 20, .04, 25), (2., 60, .04, 100),
                                          (.5, 60, .02, 13)))
    settings = [(16, False), (32, False), (64, False), (96, False), (32, True)]
    jobs = [(*case, n, tight) for case in cases for n, tight in settings]
    results = dict(zip(jobs, pool.map(refine, jobs, chunksize=1)))
    rows = []
    for case in cases:
        for i, j in ((0, 1), (1, 2), (2, 3), (1, 4)):
            x, y = [results[(*case, *settings[idx])] for idx in (i, j)]
            det, peak, gap = np.abs(x[3]-y[3]).max(axis=1)
            g, age, k, a, w = case
            def change(p, q):
                return abs(p-q) if p is not None and q is not None else None
            rows.append(dict(group=g, off_age=age, k=k, amplitude=a, omega=w,
                             check="time" if j==4 else "mesh", n=settings[i][0], n_ref=settings[j][0],
                             field_diff_mT=abs(x[0]-y[0]), detached_diff=det, peak_diff_uN=peak,
                             gap_diff_um=gap, first_loss_diff_tau=change(x[1], y[1]),
                             return_diff_tau=change(x[2], y[2]),
                             event_disagreement=int(any((x[m] is None)!=(y[m] is None) for m in (1, 2)))))
    write("convergence.csv", rows)


def main():
    static_sweep()
    with Pool(WORKERS) as pool:
        write("saturated.csv", pool.map(saturated, product(K, AMPS, OMEGAS)))
        extra = pool.map(waiting, [*np.arange(.5, 10.1, .5), 12., 16.])
        write("waiting.csv", [r for pair in extra for r in pair])
        convergence(pool)


if __name__ == "__main__":
    main()
