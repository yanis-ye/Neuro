"""Direct nonlinear verification. Only the nominal command is tuned in drift tests."""
from dataclasses import replace
from itertools import product
from multiprocessing import Pool

from search import design, compare, save, metrics, WORKERS, BASE
import numpy as np
from mechanics import Rod, alignment, history, measure, Y, FEED, Q, UM, CYCLES
from section import FIELD, AREA, state
import guide


def start(cfg, command=None):
    if command is None:
        row, theta = alignment(cfg)
        if row["status"]!="matched":
            raise ValueError(f"unmatched design: {cfg}")
        command = row["field_mT"]
    else:
        t = FEED/cfg.t50
        initial = guide.angles(cfg.group, t, cfg.n, *cfg.material)
        sol = Rod(cfg.n).integrate(initial, history(cfg,t), cfg.off_age*cfg.t50-FEED,
                                   cfg.k, m=command*.001*AREA/FIELD, rtol=cfg.rtol)
        theta = sol.y[:, -1]
    result = dict(status="matched" if abs(np.sin(theta).mean()-Y-cfg.preload)*UM < .001
                  else "drift", field_mT=command, error_um=(np.sin(theta).mean()-Y-cfg.preload)*UM,
                  guide=guide.peak(cfg.group,FEED/cfg.t50,*cfg.material)["guide_uN"])
    return dict(theta=theta,field_mT=command), result


def blocks(cfg, theta, amp, omega, count=1):
    """Continue 3+3 cycles without resetting either the shape or the material clock."""
    P = 2*np.pi/omega
    duration = CYCLES*P
    prop = history(cfg)
    rod = Rod(cfg.n)
    out = []
    for i in range(count):
        ref = theta
        records = []
        for j,(A,q) in enumerate(((amp,0.),(0.,Q))):
            offset = (2*i+j)*duration
            sol = rod.integrate(theta, lambda t:prop(t+offset), duration,
                                cfg.k, A, omega, q, rtol=cfg.rtol, resolution=cfg.resolution)
            for m in range(3):
                records.append(measure(sol, m*P, (m+1)*P, cfg.k, True, A, omega))
            theta = sol.y[:,-1]
        age = cfg.off_age+(2*i+2)*duration/cfg.t50
        out.append(dict(block=i+1, elapsed_T=(2*i+2)*duration, **metrics(records),
                        shape_change_rad=np.max(abs(theta-ref)),
                        curvature_to_wet=abs(state(cfg.group, age, *cfg.material)[1]
                                             -state(cfg.group,np.inf,*cfg.material)[1])))
    return out


def run_case(task):
    label, params, n, k, modes, count, drifts = task
    e,w,d,h,t = params
    tight = n >= 64
    cfg = design("bilayer",e,w,d,h,t,k=k,n=n,rtol=2e-9 if tight else 2e-7,
                 resolution=120 if tight else 40)
    controls = [replace(cfg,group="fixed"),replace(cfg,group="fixed",eps=BASE[0],wet=BASE[1])]
    setups = [cfg, *controls]
    commands = {}
    rows = []
    for group in dict.fromkeys(setups):
        commands[group] = start(group)
    for dt,de,dh in drifts:
        actual = replace(cfg, eps=e*(1+de), t50=h*(1+dh), off_age=t*(1+dt)/(h*(1+dh)))
        # The installed fixed reference rods stay unchanged in the drift test.
        trials = {}
        for group in commands:
            bundle, stat = commands[group]
            cur = actual if group==cfg else replace(group,off_age=group.off_age*(1+dt))
            if cur != group:
                bundle, stat = start(cur,bundle["field_mT"])
            trials[group]=(cur,bundle["theta"],stat)
        for amp,omega in modes:
            series = {g:blocks(v,z,amp,omega,count) for g,(v,z,_) in trials.items()}
            for i in range(count):
                x,m,r = [dict(**trials[g][2], **series[g][i]) for g in setups]
                # Locked-field tests intentionally do not re-match the initial height.
                # Score actual contact and loads, while preserving the measured offset.
                grade = compare(*(dict(a,status="matched") for a in (x,m,r)))
                rows.append(dict(label=label, eps=actual.eps,wet=w,dry=d,half=actual.t50,
                                 switch=t*(1+dt),age=actual.off_age,n=n,k=k,amp=amp,omega=omega,
                                 dt=dt,de=de,dh=dh,**x, matched_guide=m["guide"],
                                 matched_motion=m["motion"],matched_load=m["load"],
                                 fixed_guide=r["guide"],fixed_motion=r["motion"],fixed_load=r["load"],
                                 fixed_floor=r["floor"], **grade))
    return rows


CASES = {
    # (differential strain, wet/E0, dry/E0, half time/T, switch/T)
    "old_2": (*BASE,1.20,1.,2.),
    "old_6": (*BASE,1.20,1.,6.),
    "early": (*BASE,.75,2/7.5,2.),
    "middle": (*BASE,.75,.50,4.),
    "late": (*BASE,.75,.75,6.),
    "soft": (.135,.50,1.20,.50,2.),
    "fastest_grid": (.135,.50,1.20,.25,1.),
    "low_guide": (.095,.90,.90,1.50,15.),
}
NOMINAL = [(0.,0.,0.)]
MAIN = [(.02,19)]


def compute(pool, name, jobs):
    rows = [r for result in pool.imap(run_case, jobs) for r in result]
    save(name,rows)


def main():
    with Pool(WORKERS) as pool:
        compute(pool,"verified.csv",[
            (name,params,n,20,MAIN,1,NOMINAL)
            for name,params in CASES.items() for n in (32,64,96)])
        drift = [(dt,0.,dh) for dt,dh in product((-.1,-.05,0.,.05,.1),repeat=2)]
        drift += [(0.,de,0.) for de in (-.02,-.01,-.005,-.0025,.0025,.005,.01,.02)]
        drift += list(product((-.05,.05),(-.005,.005),(-.05,.05)))
        compute(pool,"drift.csv",[(name,CASES[name],32,20,MAIN,1,drift)
                                  for name in ("early","middle","late","soft")])
        compute(pool,"repeat.csv",[(name,CASES[name],32,20,MAIN,12,NOMINAL)
                                   for name in ("early","middle","late","soft")])
        modes = list(product((.01,.02,.04),(2,*range(13,26),100)))
        modes += [(amp,19) for amp in (.018,.019,.0205,.021,.022,.023,.024)]
        compute(pool,"envelope.csv",[
            ("middle",CASES["middle"],32,k,modes[j:j+8],1,NOMINAL)
            for k in (20,60) for j in range(0,len(modes),8)])


if __name__=="__main__":
    main()
