"""Local time and dry-modulus search while preserving the original wet endpoint."""
from multiprocessing import Pool
from itertools import product
from search import design, evaluate, BASE, WORKERS, compare, save


def main():
    # Keep wet properties exactly equal to the original fixed rod. At equal
    # age, shorter switch times imply a shorter t50 and more bending in transit.
    times = (2., 4., 6.)
    grid = [design("bilayer", *BASE, dry, t/age, t, n=24, rtol=5e-7)
            for dry,t,age in product((.70,.75,.80,.90,1.2),times,
                                     (5.5,6.,6.5,7.,7.5,8.,8.5,9.,10.))]
    with Pool(WORKERS) as pool:
        controls = pool.map(evaluate,[design("fixed", *BASE, 1.2, 1., t, n=24, rtol=5e-7)
                                      for t in times])
        rows = []
        for r in pool.imap(evaluate,grid):
            fixed = controls[times.index(round(r["switch"], 6))]
            rows.append(dict(**r, **compare(r,fixed,fixed)))
        save("timing.csv", rows)


if __name__=="__main__":
    main()
