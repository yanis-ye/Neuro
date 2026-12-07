"""Q5: bounded-curvature LPs for explicitly reset local guide frames.

Run as ``python -B -m inverse_design.multistage``. This is a conditional design
study, not continuous navigation through a vascular tree. Every stage clamps
the same distal material profile afresh in its own prescribed frame.
"""

import os
if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import csv
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, linprog
from scipy.special import ndtr

from branch_selection.contact_elastica import solve_elastica

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results"
HALF_WIDTH_MM = .20
RIDGE_MM = .035
GUARD_MM = .005


@dataclass(frozen=True)
class Route:
    lengths: np.ndarray
    signs: np.ndarray
    offsets: np.ndarray
    yaws_deg: np.ndarray
    ridges: np.ndarray


def route(lengths, signs, offsets=None, yaws_deg=None, ridges=None):
    lengths, signs = np.asarray(lengths, float), np.asarray(signs, float)
    if lengths.ndim != 1 or len(lengths) == 0 or signs.shape != lengths.shape:
        raise ValueError("Lengths and signs must be matching nonempty vectors.")
    if np.any(lengths <= 0) or not np.isin(signs, [-1, 1]).all():
        raise ValueError("Lengths must be positive and targets must be +1 or -1.")
    def vector(value, default):
        return np.broadcast_to(np.asarray(default if value is None else value, float), lengths.shape).copy()
    r = Route(lengths, signs, vector(offsets, 0.), vector(yaws_deg, 0.), vector(ridges, signs*RIDGE_MM))
    if not np.isfinite(np.r_[r.lengths,r.signs,r.offsets,r.yaws_deg,r.ridges]).all() or np.any(abs(r.yaws_deg) >= 80):
        raise ValueError("Use finite values and forward local guide poses.")
    return r


def material_grid(step=.2, extent=5.):
    return np.linspace(0., extent, round(extent/step)+1)


def moment_matrix(lengths, edges):
    """Integral r dr in each fixed distal material cell (axial approximation)."""
    lengths, edges = np.asarray(lengths, float), np.asarray(edges, float)
    if (edges.ndim != 1 or len(edges) < 2 or edges[0] != 0 or np.any(np.diff(edges) <= 0)
            or not np.isfinite(edges).all() or not np.isfinite(lengths).all()
            or np.any(lengths <= 0) or np.any(lengths > edges[-1])):
        raise ValueError("Increasing edges must start at zero and cover all positive lengths.")
    return np.diff(np.minimum(lengths[..., None], edges)**2, axis=-1)/2


def corners(scale_halfwidth=0., offset_halfwidth=0., yaw_halfwidth_deg=0.):
    if min(scale_halfwidth, offset_halfwidth, yaw_halfwidth_deg) < 0 or scale_halfwidth >= 1:
        raise ValueError("Require nonnegative halfwidths and strictly positive curvature scales.")
    axes = [[0.] if h == 0 else [-h,h] for h in (scale_halfwidth,offset_halfwidth,yaw_halfwidth_deg)]
    return np.asarray([(1+s,e,yaw) for s,e,yaw in product(*axes)])


def signed_margins(profile, r, edges, scenario=(1.,0.,0.)):
    scale, offset, yaw = scenario
    return r.signs*(r.offsets+offset+r.lengths*np.tan(np.deg2rad(r.yaws_deg+yaw))
                    +scale*(moment_matrix(r.lengths,edges)@profile)-r.ridges)


def optimize(r, edges, curvature_bound, scenarios=None, neighbor_gradient=None):
    """Maximize the worst signed margin with exact LP feasibility checks.

    Optional neighbor_gradient bounds adjacent CELL VALUE differences divided by
    center spacing. It is a discrete manufacturing proxy, not a resolved smooth
    transition or a material fabrication law. Unexposed cells are fixed straight.
    """
    edges = np.asarray(edges,float)
    full_w = moment_matrix(r.lengths,edges)
    used = np.any(full_w != 0,axis=0)
    w = full_w[:,used]  # Remove zero-weight material cells from the LP entirely.
    active_count = int(used.sum())
    if not np.isfinite(curvature_bound) or curvature_bound <= 0:
        raise ValueError("Curvature bound must be positive.")
    scenarios = corners() if scenarios is None else np.asarray(scenarios,float)
    if (scenarios.ndim != 2 or scenarios.shape[1] != 3 or not len(scenarios)
            or not np.isfinite(scenarios).all() or np.any(scenarios[:,0] <= 0)
            or np.any(abs(r.yaws_deg[:,None]+scenarios[:,2]) >= 80)):
        raise ValueError("Scenarios contain positive scale, finite offset and forward yaw.")
    a, b, row_info = [], [], []
    for ci, (scale,de,dyaw) in enumerate(scenarios):
        pose = r.offsets+de+r.lengths*np.tan(np.deg2rad(r.yaws_deg+dyaw))-r.ridges
        for i in range(len(r.lengths)):
            a.append(np.r_[-r.signs[i]*scale*w[i],1.])
            b.append(r.signs[i]*pose[i])
            row_info.append(("stage",i,ci))
    if neighbor_gradient is not None:
        if not np.isfinite(neighbor_gradient) or neighbor_gradient <= 0:
            raise ValueError("Neighbor gradient proxy must be positive.")
        centers = ((edges[:-1]+edges[1:])/2)[used]
        for j, distance in enumerate(np.diff(centers)):
            for sign in [-1.,1.]:
                row = np.zeros(active_count+1); row[j],row[j+1] = -sign,sign
                a.append(row); b.append(neighbor_gradient*distance)
                row_info.append(("neighbor",j,int(sign)))
    a,b = np.asarray(a),np.asarray(b)
    bounds = [(-curvature_bound,curvature_bound)]*active_count+[(None,None)]
    result = linprog(np.r_[np.zeros(active_count),-1.], A_ub=a,b_ub=b,bounds=bounds,method="highs-ds")
    if not result.success:
        raise RuntimeError(result.message)
    residual = a@result.x-b
    profile = np.zeros(len(edges)-1);profile[used]=result.x[:-1]
    if residual.max() > 1e-8 or np.max(abs(profile)) > curvature_bound+1e-9:
        raise RuntimeError("LP solution failed its independently reconstructed constraints.")
    return dict(profile=profile, margin=float(result.x[-1]), matrix=a,rhs=b,row_info=row_info,
                max_residual=float(residual.max()), used=used,
                interior_count=int(np.sum(used & (abs(profile)<curvature_bound-1e-8))),
                active_stage_rows=int(np.sum((abs(residual)<1e-8) & np.array([x[0]=="stage" for x in row_info]))),
                sign_changes=sign_changes(profile[used]), optimizer_message=result.message)


def sign_changes(profile):
    signs = np.sign(np.asarray(profile)[abs(np.asarray(profile))>1e-8])
    return int(np.count_nonzero(np.diff(signs)))


def exact_free_shape(arc, edges, profile, offset=0., yaw_deg=0., samples_per_cell=12):
    """Exact geometric integration on every constant-curvature material interval."""
    if arc <= 0:
        raise ValueError("Arc length must be positive.")
    breaks = np.r_[arc,edges[(edges>0)&(edges<arc)][::-1],0.]
    theta,x,y,s = np.deg2rad(yaw_deg),0.,float(offset),0.
    states = [(s,x,y,theta)]
    for left,right in zip(breaks[:-1],breaks[1:]):
        j = np.searchsorted(edges,(left+right)/2,side="right")-1
        curvature = profile[j] if j < len(profile) else 0.
        ds=(left-right)/samples_per_cell
        for _ in range(samples_per_cell):
            midpoint=theta+curvature*ds/2
            amplitude=ds*np.sinc(curvature*ds/(2*np.pi))
            x+=amplitude*np.cos(midpoint);y+=amplitude*np.sin(midpoint)
            theta+=curvature*ds;s+=ds
            states.append((s,x,y,theta))
    return np.asarray(states)


def free_at_station(length, edges, profile, offset=0., yaw_deg=0., samples_per_cell=12):
    def get(arc):
        return exact_free_shape(arc,edges,profile,offset,yaw_deg,samples_per_cell)
    low,high=length,length*1.1
    if abs(get(low)[-1,1]-length)<1e-10:
        state=get(low)
    else:
        while get(high)[-1,1] < length:
            high*=1.1
            if high > 1.8*length:
                raise RuntimeError("Free shape has no resolved forward splitter crossing.")
        arc=brentq(lambda value:get(value)[-1,1]-length,low,high,xtol=1e-11)
        state=get(arc)
    if np.any(np.cos(state[:,3])<=0):
        raise RuntimeError("Free shape is not forward monotone.")
    return state


def cell_averages(arc, edges, profile, segments):
    cumulative=np.r_[0.,np.cumsum(np.diff(edges)*profile)]
    r=np.linspace(arc,0.,segments+1)
    integrals=np.interp(r,edges,cumulative)
    return -np.diff(integrals)/(arc/segments)


def local_contact(length,edges,profile,offset=0.,yaw_deg=0.,segments=32):
    """A clamped local tube, not retention of earlier stage contact histories."""
    cache={}
    def walls(x):
        return np.full_like(x,-HALF_WIDTH_MM),np.full_like(x,HALF_WIDTH_MM),np.zeros_like(x),np.zeros_like(x)
    def solve(arc):
        if arc not in cache:
            k=cell_averages(arc,edges,profile,segments)
            state=solve_elastica(arc,k,6.25e-12,offset_mm=offset,yaw_deg=yaw_deg,
                                 segments=segments,walls=walls)
            if not state["converged"]:
                state=solve_elastica(arc,k,6.25e-12,offset_mm=offset,yaw_deg=yaw_deg,
                                     segments=segments,walls=walls,start=np.full(segments,np.deg2rad(yaw_deg)))
            if not state["converged"]:
                raise RuntimeError(state["message"])
            cache[arc]=state
        return cache[arc]
    low,high=length,length*1.12
    if abs(solve(low)["x_mm"][-1]-length)<1e-9:
        state=solve(low)
    else:
        while solve(high)["x_mm"][-1] < length:
            high*=1.12
            if high >1.8*length:
                raise RuntimeError("Local contact station not bracketed.")
        arc=brentq(lambda value:solve(value)["x_mm"][-1]-length,low,high,xtol=1e-9)
        state=solve(arc)
    if abs(state["x_mm"][-1]-length)>1e-7:
        raise RuntimeError("Local contact station residual exceeds tolerance.")
    return state


def noise_diagnostic(r, edges, profile, size=131072, seed=120707):
    """Shared Gaussian perturbations in the linearized model, not calibrated rates."""
    mean=signed_margins(profile,r,edges)
    moment=moment_matrix(r.lengths,edges)@profile
    # Unmeasured illustrative SDs: e 15 µm, yaw 1 degree, common scale 0.16.
    sensitivity=r.signs[:,None]*np.c_[np.full(len(mean),.015),r.lengths*np.deg2rad(1.)/np.cos(np.deg2rad(r.yaws_deg))**2,moment*.16]
    z=np.random.default_rng(seed).normal(size=(size,3))
    passed=(mean+z@sensitivity.T)>0
    sigma=np.linalg.norm(sensitivity,axis=1)
    marginal=ndtr(mean/sigma)
    joint=float(np.mean(np.all(passed,axis=1)))
    return dict(marginal_analytic=marginal.tolist(),marginal_mc=passed.mean(axis=0).tolist(),
                product_of_marginals=float(np.prod(marginal)),joint_mc=joint,
                joint_mc_standard_error=float(np.sqrt(joint*(1-joint)/size)),samples=size,
                covariance_mm2=(sensitivity@sensitivity.T).tolist())


def validate_local_stage(length,sign,ridge,edges,profile,linear_margin,offset=0.,yaw_deg=0.):
    row=dict(linear_margin_mm=float(linear_margin))
    free=free_at_station(length,edges,profile,offset,yaw_deg)
    free_dense=free_at_station(length,edges,profile,offset,yaw_deg,samples_per_cell=24)
    row.update(free_exact_margin_mm=float(sign*(free[-1,2]-ridge)),
               free_wall_penetration_mm=max(0.,float(abs(free[:,2]).max()-HALF_WIDTH_MM)),
               free_resampling_tip_error_mm=float(abs(free[-1,2]-free_dense[-1,2])),
               free_fed_arclength_mm=float(free[-1,0]))
    states={}
    for count in (32,64):
        try:
            state=local_contact(length,edges,profile,offset,yaw_deg,segments=count)
            states[count]=state
            row[f"contact_{count}_status"]="converged"
            row[f"contact_{count}_margin_mm"]=float(sign*(state["y_mm"][-1]-ridge))
            row[f"contact_{count}_active"]=state["wall_active"]
        except (RuntimeError,ValueError) as error:
            row[f"contact_{count}_status"]="failed";row[f"contact_{count}_error"]=str(error)
    if len(states)==2:
        row["contact_refinement_error_mm"]=float(abs(states[32]["y_mm"][-1]-states[64]["y_mm"][-1]))
        row["contact_guard_agreement"]=(row["contact_32_margin_mm"]>=GUARD_MM)==(row["contact_64_margin_mm"]>=GUARD_MM)
        row["mesh_resolved_at_1um"]=row["contact_refinement_error_mm"]<=.001
        row["linear_contact_guard_agreement"]=(row["linear_margin_mm"]>=GUARD_MM)==(row["contact_64_margin_mm"]>=GUARD_MM)
    return row,free,states


def guard_noise_scale(r, edges, bound, base=(.1,.005,.5), neighbor_gradient=None):
    """Largest common multiple s of the base box (scale, offset mm, yaw deg) that keeps the guard.

    Inverts the pass/fail robust check: for boxes s*base the optimized worst
    margin equals GUARD_MM at the returned s. Margin falls monotonically with s
    because larger boxes contain smaller ones. None if even nominal misses it.
    """
    def margin(s):
        return optimize(r,edges,bound,corners(*(s*np.asarray(base))),neighbor_gradient)["margin"]
    if margin(0.) < GUARD_MM:
        return None
    high=1.
    while margin(high) >= GUARD_MM:
        high*=2
        if high*base[0] >= 1:
            return dict(scale=None,note="guard kept up to the largest valid curvature-scale box")
    s=brentq(lambda value: margin(value)-GUARD_MM,0.,high,xtol=1e-10)
    return dict(scale=float(s),curvature_scale_halfwidth=float(s*base[0]),
                offset_halfwidth_um=float(1e3*s*base[1]),yaw_halfwidth_deg=float(s*base[2]))


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def curvature_limit():
    with (HERE.parent/"figureS6/fits.csv").open(encoding="utf-8") as handle:
        rows=[row for row in csv.DictReader(handle) if int(row["include"])]
    return 1/min(float(row["radius_mm"]) for row in rows)


def spacing_study(bound):
    rows,thresholds=[],[]
    for n in (3,4):
        for step in (.2,.1):
            edges=material_grid(step)
            for label,scenarios,gradient in [("nominal",corners(),None),
                    ("robust",corners(.1,.005,.5),None),("robust_neighbor",corners(.1,.005,.5),.6)]:
                def margin(delta):
                    r=route(1.2+delta*np.arange(n),(-1.)**np.arange(n))
                    return optimize(r,edges,bound,scenarios,gradient)["margin"]
                grid=np.linspace(0.,1.2,61);values=[margin(d) for d in grid]
                for delta,value in zip(grid,values):
                    rows.append(dict(stages=n,grid_step_mm=step,mode=label,
                                     exposure_increment_mm=delta,worst_margin_mm=value,
                                     meets_5um_guard=value>=GUARD_MM))
                hits=np.flatnonzero(np.asarray(values)>=GUARD_MM)
                index=int(hits[0]) if len(hits) else None
                crossing=None if index is None else 0. if index==0 else brentq(lambda d:margin(d)-GUARD_MM,grid[index-1],grid[index],xtol=1e-8)
                thresholds.append(dict(stages=n,grid_step_mm=step,mode=label,
                                       first_guard_crossing_mm=crossing,
                                       scan_step_mm=.02,guard_mm=GUARD_MM))
    return rows,thresholds


def run(output=OUTPUT):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    bound=curvature_limit();edges=material_grid();robust=corners(.1,.005,.5)
    definitions={"alternate_3":([1.2,1.8,2.5],[1,-1,1]),
                 "same_3":([1.2,1.8,2.5],[1,1,1]),
                 "alternate_4":([1.2,1.8,2.5,3.3],[1,-1,1,-1]),
                 "same_4":([1.2,1.8,2.5,3.3],[1,1,1,1])}
    profiles,matrices,margins,geometry,validation,corner_validation,switches=[],[],[],[],[],[],[]
    designs,summary,shapes={},{},{}
    for name,(lengths,signs) in definitions.items():
        r=route(lengths,signs);designs[name]={}
        for mode,scenarios,gradient in [("nominal",corners(),None),("robust",robust,None),("robust_neighbor",robust,.6)]:
            result=optimize(r,edges,bound,scenarios,gradient)
            designs[name][mode]=result
            for j,k in enumerate(result["profile"]):
                if result["used"][j]:
                    profiles.append(dict(route=name,mode=mode,cell=j,r0_mm=edges[j],r1_mm=edges[j+1],curvature_per_mm=k,
                                         interval_used_end_mm=min(edges[j+1],max(r.lengths))))
            nonzero=np.flatnonzero(result["used"] & (abs(result["profile"])>1e-8))
            for previous,current in zip(nonzero[:-1],nonzero[1:]):
                if result["profile"][previous]*result["profile"][current]<0:
                    switches.append(dict(route=name,mode=mode,from_cell=int(previous),to_cell=int(current),
                                         switch_interval_start_mm=edges[previous+1],switch_interval_end_mm=edges[current],
                                         from_sign=int(np.sign(result["profile"][previous])),to_sign=int(np.sign(result["profile"][current]))))
            for i,(a,b,info) in enumerate(zip(result["matrix"],result["rhs"],result["row_info"])):
                matrices.append(dict(route=name,mode=mode,row=i,row_kind=info[0],stage_or_cell=info[1],scenario_or_sign=info[2],
                                     rhs=b,rhs_unit="mm" if info[0]=="stage" else "1/mm",
                                     **{f"k{j}_coefficient":value for j,value in enumerate(a[:-1])},tau_coefficient=a[-1]))
            for i,value in enumerate(signed_margins(result["profile"],r,edges)):
                margins.append(dict(route=name,mode=mode,stage=i+1,nominal_margin_mm=value,worst_margin_mm=result["margin"]))
        selected=designs[name]["robust"]
        summary[name]={mode:dict(worst_margin_mm=value["margin"],sign_changes=value["sign_changes"],
                        interior_cells=value["interior_count"],active_stage_rows=value["active_stage_rows"],
                        active_material_cells=int(value["used"].sum()),
                        max_constraint_residual=value["max_residual"]) for mode,value in designs[name].items()}
        summary[name]["noise_diagnostic"]=noise_diagnostic(r,edges,selected["profile"])
        origin=np.zeros(2);heading=0.;shapes[name]=[]
        for i,(length,sign) in enumerate(zip(r.lengths,r.signs)):
            rotation=np.array([[np.cos(heading),-np.sin(heading)],[np.sin(heading),np.cos(heading)]])
            ridge=origin+rotation@np.array([length,r.ridges[i]])
            geometry.append(dict(route=name,stage=i+1,local_axial_length_mm=length,target_sign=int(sign),
                                 local_ridge_y_mm=r.ridges[i],local_offset_mm=r.offsets[i],local_yaw_deg=r.yaws_deg[i],
                                 tube_halfwidth_mm=HALF_WIDTH_MM,global_outlet_x_mm=origin[0],global_outlet_y_mm=origin[1],
                                 heading_deg=np.rad2deg(heading),global_ridge_x_mm=ridge[0],global_ridge_y_mm=ridge[1],
                                 clamp_reset=True))
            row,free,states=validate_local_stage(length,sign,r.ridges[i],edges,selected["profile"],
                                                 signed_margins(selected["profile"],r,edges)[i])
            row.update(route=name,stage=i+1)
            worst_index=int(np.argmin([signed_margins(selected["profile"],r,edges,c)[i] for c in robust]))
            scale,de,dyaw=robust[worst_index]
            critical,_,_=validate_local_stage(length,sign,r.ridges[i],edges,selected["profile"]*scale,
                        signed_margins(selected["profile"],r,edges,robust[worst_index])[i],offset=de,yaw_deg=dyaw)
            critical.update(route=name,stage=i+1,corner=worst_index,scale=scale,offset_mm=de,yaw_deg=dyaw)
            corner_validation.append(critical)
            state=states.get(64)
            local=np.c_[state["x_mm"],state["y_mm"]] if state else free[:,1:3]
            shapes[name].append((origin.copy(),ridge,local@rotation.T+origin))
            validation.append(row)
            heading+=sign*np.deg2rad(20.)
            origin=ridge+.30*np.array([np.cos(heading),np.sin(heading)])
    guard_limits={name:dict(robust=guard_noise_scale(route(*definitions[name]),edges,bound),
                            robust_neighbor=guard_noise_scale(route(*definitions[name]),edges,bound,neighbor_gradient=.6))
                  for name in definitions}
    spacing,thresholds=spacing_study(bound)
    counter=route([1.,1.5,2.],[1,-1,1],offsets=[0.,-.2,0.])
    counter_profile=np.full(len(edges)-1,.08)
    for filename,rows in [("profiles",profiles),("matrices",matrices),("margins",margins),("geometry",geometry),
                          ("validation",validation),("corner_validation",corner_validation),("switches",switches),
                          ("spacing",spacing),("thresholds",thresholds)]:
        write_csv(output/f"multistage_{filename}.csv",rows)
    result=dict(curvature_bound_per_mm=bound,curvature_bound_source="maximum included reciprocal S6 fitted radius",
                grid_step_mm=.2,guard_mm=GUARD_MM,robust_scale_halfwidth=.1,robust_offset_halfwidth_mm=.005,
                robust_yaw_halfwidth_deg=.5,local_tube_halfwidth_mm=HALF_WIDTH_MM,designs=summary,
                guard_noise_limits=guard_limits,
                guard_noise_limits_meaning="largest common multiple of the (10% curvature, 5 um offset, 0.5 deg yaw) "
                "box for which the optimized worst margin still reaches the 5 um guard",
                counterexample=dict(signs=[1,-1,1],lengths_mm=[1.,1.5,2.],offsets_mm=[0.,-.2,0.],
                                    constant_curvature_per_mm=.08,sign_changes=0,
                                    signed_margins_mm=signed_margins(counter_profile,counter,edges).tolist()),
                validation=dict(stage_cases=len(validation),converged_32=sum(x["contact_32_status"]=="converged" for x in validation),
                                converged_64=sum(x["contact_64_status"]=="converged" for x in validation),
                                resolved_1um=int(sum(x.get("mesh_resolved_at_1um",False) for x in validation)),
                                max_refinement_error_mm=max(x.get("contact_refinement_error_mm",0.) for x in validation),
                                max_free_resampling_error_mm=max(x["free_resampling_tip_error_mm"] for x in validation)),
                critical_corner_validation=dict(stage_cases=len(corner_validation),converged_64=sum(x["contact_64_status"]=="converged" for x in corner_validation),
                                resolved_1um=int(sum(x.get("mesh_resolved_at_1um",False) for x in corner_validation)),
                                guard_disagreements=sum(x.get("linear_contact_guard_agreement") is False for x in corner_validation),
                                max_refinement_error_mm=max(x.get("contact_refinement_error_mm",0.) for x in corner_validation)),
                limitations=["Each local guide resets the clamp; prior contact, orientation errors and feeding history are not propagated.",
                             "Synthetic lengths, ridges, headings, confinement and pose bounds are not measured vascular anatomy.",
                             "Only the curvature magnitude bound is derived from the published S6 reanalysis.",
                             "Minimum exposure increment is conditional on this fixed grid, reset geometry, 5 um guard and specified constraints; it is not anatomical bifurcation spacing.",
                             "Neighbor cell contrast is a discrete transition proxy, not a resolved fabricated interface.",
                             "Gaussian joint fractions test dependence assumptions; they are not measured device success rates."])
    (output/"multistage_metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    plot(output,edges,designs,validation,spacing,summary,shapes,bound)
    print(json.dumps(dict(curvature_bound_per_mm=bound,validation=result["validation"],
                          worst_margins={k:{mode:v["margin"] for mode,v in values.items()} for k,values in designs.items()},
                          thresholds=thresholds),indent=2))
    return result


def plot(output,edges,designs,validation,spacing,summary,shapes,bound):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors={"alternate_3":"#087f8c","alternate_4":"#ae3b47","same_3":"#789a32","same_4":"#bd812c"}
    fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    for name,modes in designs.items():
        axes[0,0].stairs(modes["robust"]["profile"],edges,label=name,color=colors[name])
    axes[0,0].axhline(bound,color="gray",lw=.6,ls=":");axes[0,0].axhline(-bound,color="gray",lw=.6,ls=":")
    axes[0,0].set(xlim=(0,3.6),xlabel="Material distance behind tip (mm)",ylabel="Intrinsic curvature (1/mm)",title="Bounded-pose robust LP profiles")
    axes[0,0].legend(fontsize=8)
    positions=np.arange(len(validation));labels=[r["route"].replace("alternate_","A").replace("same_","S")+f"-{r['stage']}" for r in validation]
    axes[0,1].plot(positions,[r["linear_margin_mm"]*1e3 for r in validation],"o",label="First moment",ms=4)
    axes[0,1].plot(positions,[r.get("contact_64_margin_mm",np.nan)*1e3 for r in validation],"x",label="64-cell local contact",ms=6)
    axes[0,1].axhline(5,color="gray",ls="--",lw=.8)
    axes[0,1].set(xticks=positions,xticklabels=labels,ylabel="Signed local margin (µm)",title="Local checks with a fresh clamp at every stage")
    axes[0,1].tick_params(axis="x",rotation=60,labelsize=7);axes[0,1].legend(fontsize=8)
    for n in (3,4):
        for mode,style in [("robust","-"),("robust_neighbor","--")]:
            selected=[r for r in spacing if r["stages"]==n and r["grid_step_mm"]==.2 and r["mode"]==mode]
            axes[1,0].plot([r["exposure_increment_mm"] for r in selected],[r["worst_margin_mm"]*1e3 for r in selected],style,
                           color=colors[f"alternate_{n}"],label=f"{n} stages, {mode}")
    axes[1,0].axhline(5,color="gray",lw=.8,ls=":")
    axes[1,0].set(xlabel="Increment in local exposed axial length (mm)",ylabel="Worst bounded-pose margin (µm)",title="Conditional 5 µm requirement; not anatomical spacing")
    axes[1,0].legend(fontsize=7)
    names=list(summary);x=np.arange(len(names))
    axes[1,1].bar(x-.18,[summary[n]["noise_diagnostic"]["joint_mc"] for n in names],width=.36,label="Joint shared-noise MC")
    axes[1,1].bar(x+.18,[summary[n]["noise_diagnostic"]["product_of_marginals"] for n in names],width=.36,label="Product of marginal Φ")
    axes[1,1].set(xticks=x,xticklabels=names,ylim=(0,1),ylabel="Scenario fraction",title="Correlated stage errors prevent naive multiplication")
    axes[1,1].tick_params(axis="x",rotation=15,labelsize=8);axes[1,1].legend(fontsize=8)
    fig.savefig(output/"multistage_design.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,6),constrained_layout=True)
    for ax,(name,stages) in zip(axes.flat,shapes.items()):
        for i,(origin,ridge,line) in enumerate(stages):
            ax.plot(line[:,0],line[:,1],color=colors[name]);ax.scatter(*origin,s=20,marker="s",color="black")
            ax.scatter(*ridge,s=25,marker="x",color="black");ax.annotate(str(i+1),origin,xytext=(2,6),textcoords="offset points",fontsize=8)
            if i: ax.plot([stages[i-1][1][0],origin[0]],[stages[i-1][1][1],origin[1]],"--",color="gray",lw=.8)
        ax.set(title=name,xlabel="Schematic global x (mm)",ylabel="y (mm)",aspect="equal")
    fig.suptitle("Prescribed local guide frames: squares are independent clamp resets\n"
                 "Dashes place successive guides; they are not a solved continuous rod",fontsize=11)
    fig.savefig(output/"multistage_geometry.png",dpi=180);plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",type=Path,default=OUTPUT)
    run(parser.parse_args().output)
