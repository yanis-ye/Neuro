"""Screen strain offsets against one installed (unchanged) original fixed rod."""
from itertools import product
from multiprocessing import Pool
from confirm import run_case, MAIN, NOMINAL, CASES
from search import WORKERS, save

CORNERS = list(product((-.05,.05),(-.005,.005),(-.05,.05)))
DESIGNS = {f"e{e}_h{h}": (e/1e4,.70,.75,h/100,4.)
           for e,h in product((1088,1092,1094),(36,40,44))}


def inspect_point(row):
    force = min(row["fixed_motion"]-row["motion"],row["fixed_load"]-row["load"])
    return dict(reserve=min(row["floor"],force),
                vs_original=int(row["guide"]<row["fixed_guide"] and row["floor"]>0 and force>=0))


def scenario(task):
    return [dict(**r,**inspect_point(r)) for r in run_case(task)]


def main():
    with Pool(WORKERS) as pool:
        designs = dict(middle=CASES["middle"], **DESIGNS)
        jobs = [(name,params,32,20,MAIN,1,NOMINAL+CORNERS) for name,params in designs.items()]
        scores = pool.map(scenario,jobs,chunksize=1)
        save("offsets.csv",[row for block in scores for row in block])
        # First compare by worst remaining margin relative to the unchanged control.
        # Require the matched comparison as well at the nominal design point.
        best = max((series for series in scores if series[0]["passed"]),
                   key=lambda series:min(r["reserve"] for r in series))
        label = best[0]["label"]
        print("selected",label,flush=True)
        grid = list(product((-.05,0.,.05),(-.005,0.,.005),(-.05,0.,.05)))
        jobs = [(label,designs[label],32,20,MAIN,1,grid[i:i+3]) for i in range(0,len(grid),3)]
        save("tolerance.csv",[row for series in pool.map(scenario,jobs) for row in series])
        jobs = [(label,designs[label],64,20,MAIN,8,[point]) for point in NOMINAL+CORNERS]
        save("endurance.csv",[row for series in pool.map(scenario,jobs) for row in series])


if __name__=="__main__":
    main()
