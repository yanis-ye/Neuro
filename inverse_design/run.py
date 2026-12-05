"""Recompute the two-stage inverse-design experiment and all result files."""

import csv
import json
import math
import os
from pathlib import Path

# The contact QPs and CMA covariances are small; one BLAS thread avoids overhead.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from .model import (
    CARINA_X, CARINA_Y, EDGES, GUIDE_END, SECOND_CARINA, SECOND_SPLITTER_OFFSET,
    contact_route, draw_scenarios, fast_margins, free_weights, reaches_target,
)
from .optimize import cma_es
from .handoff_audit import export as export_handoff_audit


HERE = Path(__file__).resolve().parent
TRAIN_N, TEST_N, CONTACT_N = 4096, 32768, 56
COARSE_MESH, FINE_MESH = 0.075, 0.040
TRAIN_SEED, TEST_SEED, CONTACT_SEED = 120501, 120502, 120503
DESIGN_MARKS = ("CMA-ES", "Optimized uniform", "Uniform T", "Uniform M")


def manufacturing(path):
    """Use only the included S6 fits, converted from radius to curvature."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = {width: np.array([float(r["radius_mm"]) for r in rows
                              if int(r["width_um"]) == width and r["include"] == "1"])
              for width in (25, 75)}
    summary, scaled = [], []
    for width, values in groups.items():
        curvature = 1/values
        mean = float(curvature.mean())
        sd = float(curvature.std(ddof=1))
        summary.append(dict(width_um=width, n=len(values), mean_curvature_per_mm=mean,
                            sd_curvature_per_mm=sd, curvature_cv=sd/mean,
                            min_radius_mm=float(values.min())))
        scaled.append(curvature/mean-1)
    deviations = np.concatenate(scaled)
    deviations = (deviations-deviations.mean())/deviations.std()
    cv = math.sqrt(np.mean([g["curvature_cv"]**2 for g in summary]))
    return summary, deviations, cv, max(1/g["min_radius_mm"] for g in summary)


def wilson(successes, size):
    z = 1.959963984540054
    p = successes/size
    center = (p+z*z/(2*size))/(1+z*z/size)
    radius = z*math.sqrt(p*(1-p)/size+z*z/(4*size*size))/(1+z*z/size)
    return (0. if successes == 0 else center-radius,
            1. if successes == size else center+radius)


def probability(values):
    n, k = len(values), int(np.count_nonzero(values))
    lo, hi = wilson(k, n)
    return dict(successes=k, n=n, rate=k/n, wilson95_low=lo, wilson95_high=hi)


def optimizer_scores(scenarios, cv):
    d = scenarios.distance+CARINA_X
    factors = scenarios.scale(cv)[:, None]
    first_weight = free_weights(d)*factors
    first_bias = (scenarios.offset+d*np.tan(scenarios.yaw)-CARINA_Y)[:, None]
    second_weight = free_weights(SECOND_CARINA-GUIDE_END)*factors
    second_bias = -0.10-SECOND_SPLITTER_OFFSET

    def evaluate(candidates):
        first = first_weight @ candidates.T+first_bias
        second = second_weight @ candidates.T+second_bias
        return np.mean(reaches_target(first, second), axis=0), np.mean(np.minimum(first, -second), axis=0)

    return evaluate


def designs(scenarios, cv, limit, groups):
    evaluate = optimizer_scores(scenarios, cv)
    starts = ([0., 0., 0., 0., 0.], [0.7, 0.7, 0.7, -0.7, -0.7],
              [0.5, -0.5, 0.5, -0.5, 0.5])
    records, logs = [], []
    for number, values in enumerate(starts, 1):
        profile, history = cma_es(evaluate, limit*np.array(values), limit, 120510+number)
        records.append((number, profile, history[-1][1:3]))
        logs.extend(dict(restart=number, generation=g, rate=r, mean_margin_mm=m, sigma=s)
                    for g, r, m, s in history)
    records.sort(key=lambda item: item[2], reverse=True)
    profiles = {(DESIGN_MARKS[0] if i == 0 else f"CMA restart rank {i+1}"): profile
                for i, (_, profile, _) in enumerate(records)}
    uniform = np.linspace(-limit, limit, 401)
    best_uni = None
    best_score = (-1., -math.inf)
    for values in np.array_split(uniform, 20):
        candidates = np.repeat(values[:, None], len(EDGES)-1, axis=1)
        rates, margins = evaluate(candidates)
        winner = np.lexsort((-margins, -rates))[0]
        score = (rates[winner], margins[winner])
        if score > best_score:
            best_uni, best_score = candidates[winner].copy(), score
    profiles[DESIGN_MARKS[1]] = best_uni
    for name, group in zip(DESIGN_MARKS[2:], groups):
        profiles[name] = np.full(len(EDGES)-1, group["mean_curvature_per_mm"])
    return profiles, logs, records[0][0]


def contact_checks(profiles, scenarios, cv):
    """Take an independent random panel and a separate near-ridge stress panel."""
    rows = []
    witness = None
    for design, profile in profiles.items():
        first, second = fast_margins(profile, scenarios, cv)
        eligible = np.flatnonzero(first[CONTACT_N:] > 0) + CONTACT_N
        stress_first = np.argsort(abs(first[CONTACT_N:]))[:4]+CONTACT_N
        stress_second = eligible[np.argsort(abs(second[eligible]))[:4]]
        stress = np.unique(np.r_[stress_first, stress_second])
        for i in np.r_[np.arange(CONTACT_N), stress]:
            contact = contact_route(profile, scenarios, cv, i, COARSE_MESH)
            # A fine mesh repeats every near-ridge stress case and four random runs.
            fine = contact_route(profile, scenarios, cv, i, FINE_MESH) if i < 4 or i in stress else None
            if design == DESIGN_MARKS[0] and i < CONTACT_N and contact["reaches_target"] and witness is None:
                witness = int(i)
            rows.append(dict(design=design, sample=int(i), panel="random" if i < CONTACT_N else "ridge stress",
                             setback_mm=scenarios.distance[i], yaw_deg=np.rad2deg(scenarios.yaw[i]),
                             offset_mm=scenarios.offset[i], roll_deg=np.rad2deg(scenarios.roll[i]),
                             curvature_scale=scenarios.scale(cv)[i], fast_first_mm=first[i],
                             fast_second_mm=second[i] if first[i] > 0 else math.nan,
                             fast_reaches_target=bool(reaches_target(first[i], second[i])),
                             **contact,
                             fine_first_mm=fine["first_margin_mm"] if fine else math.nan,
                             fine_second_mm=fine["second_margin_mm"] if fine else math.nan,
                             fine_reaches_target=fine["reaches_target"] if fine else ""))
    return rows, witness


def summarize_contact(rows, profiles):
    result = []
    for design in profiles:
        for panel in ("random", "ridge stress"):
            selected = [r for r in rows if r["design"] == design and r["panel"] == panel]
            repeated = [r for r in selected if r["fine_reaches_target"] != ""]
            joint = [r for r in selected if r["first_margin_mm"] > 0 and r["fast_first_mm"] > 0]
            result.append(dict(design=design, panel=panel,
                               **probability([r["reaches_target"] for r in selected]),
                               overall_agreement=sum(r["fast_reaches_target"] == r["reaches_target"] for r in selected),
                               first_agreement=int(sum((r["fast_first_mm"] > 0) == (r["first_margin_mm"] > 0) for r in selected)),
                               both_reached_second=len(joint),
                               second_agreement=int(sum((r["fast_second_mm"] < 0) == (r["second_margin_mm"] < 0) for r in joint)),
                               fine_n=len(repeated), mesh_agreement=sum(r["fine_reaches_target"] == r["reaches_target"]
                                                                        for r in repeated)))
    return result


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        readout = csv.DictWriter(stream, fieldnames=list(rows[0]))
        readout.writeheader()
        readout.writerows(rows)


def main():
    groups, z, cv, limit = manufacturing(HERE.parent/"figureS6"/"fits.csv")
    train = draw_scenarios(TRAIN_N, TRAIN_SEED, z)
    test = draw_scenarios(TEST_N, TEST_SEED, z)
    contact_draws = draw_scenarios(400, CONTACT_SEED, z)
    profiles, logs, winning_restart = designs(train, cv, limit, groups)
    print(f"Investigating contact for {len(profiles)} designs", flush=True)
    contact, witness = contact_checks(profiles, contact_draws, cv)
    report = summarize_contact(contact, profiles)

    outcomes, sweep, convergence = [], [], []
    cvars = sorted([0., .05, .10, .15, cv, .20, .25, .30, .35])
    for design, profile in profiles.items():
        first, second = fast_margins(profile, test, cv)
        route = reaches_target(first, second)
        outcomes.append(dict(design=design, method="fast", first_upper=int(np.count_nonzero(first > 0)),
                             **probability(route)))
        constrained = next(r for r in report if r["design"] == design and r["panel"] == "random")
        outcomes.append(dict(design=design, method="contact", first_upper=int(sum(r["first_margin_mm"] > 0
                             for r in contact if r["design"] == design and r["panel"] == "random")),
                             **{k: constrained[k] for k in probability(route)}))
        for count in (128, 512, 2048, 8192, TEST_N):
            convergence.append(dict(design=design, **probability(route[:count])))
        for noise in cvars:
            first, second = fast_margins(profile, test, noise)
            sweep.append(dict(design=design, curvature_cv=noise, **probability(reaches_target(first, second))))

    output = HERE/"results"
    output.mkdir(exist_ok=True)
    write_csv(output/"manufacturing.csv", groups)
    write_csv(output/"optimization.csv", logs)
    write_csv(output/"profiles.csv", [dict(design=design, distance_from_tip_start_mm=a,
              distance_from_tip_end_mm=b, nominal_curvature_per_mm=kappa)
              for design, k in profiles.items() for a, b, kappa in zip(EDGES[:-1], EDGES[1:], k)])
    write_csv(output/"probabilities.csv", outcomes)
    write_csv(output/"cv_sweep.csv", sweep)
    write_csv(output/"convergence.csv", convergence)
    write_csv(output/"contact_validation.csv", contact)
    write_csv(output/"contact_summary.csv", report)
    export_handoff_audit(output, contact, profiles)

    metrics = dict(curvature_nominal_limit_per_mm=limit, curvature_cv=cv, best_profile_per_mm=profiles[DESIGN_MARKS[0]].tolist(),
                   winning_restart=winning_restart, train_seed=TRAIN_SEED, test_seed=TEST_SEED,
                   contact_seed=CONTACT_SEED, metrics=[r for r in outcomes if r["design"] in DESIGN_MARKS],
                   contact_checks=[r for r in report if r["design"] == DESIGN_MARKS[0]],
                   repeated_mesh_mm=[COARSE_MESH, FINE_MESH], witness_contact_sample=witness)
    (output/"metrics.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")
    from .plotting import render
    render(output, profiles, outcomes, sweep, cv, contact_draws, witness, COARSE_MESH)
    print(f"Two-stage inverse design results: {output}")


if __name__ == "__main__":
    main()
