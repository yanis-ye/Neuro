"""Read the two-stage optimum as a one-switch curvature rule.

In the fast model the lateral tip position at each splitter is the pose term
plus the first moment of the intrinsic curvature over the free material length,
M(L) = integral of kappa(r) r dr from the tip (r = 0) to r = L. A route that
turns up at the first fork and down at the second therefore needs kappa(r) to
change sign once. This script scans a profile that is +K distal of a switch
point r_s and -K proximal of it, on the same test poses as `inverse_design.run`.

Stage two is also re-read in the frame of the inclined guide (slope 0.4): the
free arclength is 2.5 mm / cos(phi) instead of 2.5 mm, and the lateral offsets
are measured perpendicular to the guide. Both frames share the first stage.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np

from branch_selection.y_channel import DAUGHTER_SLOPE
from .model import (
    CARINA_X, CARINA_Y, DAUGHTER_WIDTH, GUIDE_END, SECOND_CARINA,
    SECOND_SPLITTER_OFFSET, draw_scenarios,
)

HERE = Path(__file__).resolve().parent
SECOND_FREE = SECOND_CARINA - GUIDE_END                 # 2.5 mm along x
GUIDE_COS = 1/math.sqrt(1 + DAUGHTER_SLOPE**2)          # cos(atan 0.4) = 0.928
FRAMES = {"small_slope": 1.0, "guide_frame": GUIDE_COS}
SWITCHES = np.round(np.arange(1.30, 2.2001, 0.005), 3)
BOUNDS = np.round(np.arange(0.04, 0.1601, 0.0025), 4)


def first_moment(length, switch, bound):
    """Integral of kappa(r) r dr over [0, length] for the one-switch profile."""
    length = np.asarray(length, dtype=float)
    distal = np.minimum(length, switch)
    return bound*(distal**2 - (length**2 - distal**2))/2


def switch_margins(switch, bound, scenarios, cv, frame="small_slope"):
    """First- and second-stage margins (mm); positive first and negative second reach the target."""
    c = FRAMES[frame]
    scale = scenarios.scale(cv)
    d = scenarios.distance + CARINA_X
    first = (scenarios.offset + d*np.tan(scenarios.yaw)
             + scale*first_moment(d, switch, bound) - CARINA_Y)
    # The rod leaves the guide on its inner wall; offsets are taken normal to the guide axis.
    second = (-c*DAUGHTER_WIDTH/2 + scale*first_moment(SECOND_FREE/c, switch, bound)
              - c*SECOND_SPLITTER_OFFSET)
    return first, second


def switch_upper_bound(bound, scale=1.0, frame="small_slope"):
    """Largest switch distance that still sends the second stage to the lower branch."""
    c = FRAMES[frame]
    gap = c*(SECOND_SPLITTER_OFFSET + DAUGHTER_WIDTH/2)  # rise allowed after the guide exit
    length = SECOND_FREE/c
    return math.sqrt((length**2 + 2*gap/(scale*bound))/2)


def minimum_second_length(first_length, bound, scale=1.0, frame="small_slope"):
    """Shortest second-stage free arclength that leaves room for the switch."""
    c = FRAMES[frame]
    gap = c*(SECOND_SPLITTER_OFFSET + DAUGHTER_WIDTH/2)
    return math.sqrt(max(0.0, 2*first_length**2 - 2*gap/(scale*bound)))


def rates(switch, bound, scenarios, cv, frame):
    first, second = switch_margins(switch, bound, scenarios, cv, frame)
    upper = first > 0
    target = upper & (second < 0)
    return dict(target_rate=float(target.mean()), first_stage_rate=float(upper.mean()),
                second_given_first=float(target.sum()/max(1, upper.sum())))


def scan(scenarios, cv, limit):
    rows = []
    for frame in FRAMES:
        for switch in SWITCHES:
            rows.append(dict(sweep="switch", frame=frame, switch_mm=float(switch), bound_per_mm=limit,
                             **rates(switch, limit, scenarios, cv, frame)))
        for bound in BOUNDS:
            best = max(((rates(s, bound, scenarios, cv, frame), s) for s in SWITCHES),
                       key=lambda item: (item[0]["target_rate"], -abs(item[1]-1.75)))
            rows.append(dict(sweep="bound", frame=frame, switch_mm=float(best[1]), bound_per_mm=float(bound),
                             **best[0]))
    return rows


def plateau(rows, frame, tolerance=0.01):
    """Switch interval whose target rate is within `tolerance` of the best rate."""
    data = [r for r in rows if r["sweep"] == "switch" and r["frame"] == frame]
    best = max(r["target_rate"] for r in data)
    inside = [r["switch_mm"] for r in data if r["target_rate"] >= best - tolerance]
    return best, min(inside), max(inside)


def summarize(rows, scenarios, cv, limit, groups, cma_rate):
    scale = scenarios.scale(cv)
    lo_s, hi_s = np.quantile(scale, [0.05, 0.95])
    first_max = float(scenarios.distance.max() + CARINA_X)
    summary = dict(curvature_bound_per_mm=limit, curvature_cv=cv, poses=len(scenarios),
                   first_stage_max_free_length_mm=first_max, cma_es_fast_rate=cma_rate,
                   curvature_scale_p05_p95=[float(lo_s), float(hi_s)])
    for frame in FRAMES:
        best, start, end = plateau(rows, frame)
        at = {round(r["switch_mm"], 3): r["target_rate"] for r in rows
              if r["sweep"] == "switch" and r["frame"] == frame}
        summary[frame] = dict(
            best_rate=best, plateau_within_1pp_mm=[start, end],
            rate_at_switch={f"{s:.2f}": at[s] for s in (1.4, 1.6, 1.7, 1.8, 1.85, 1.9, 2.0)},
            analytic_upper_bound_mm=switch_upper_bound(limit, 1.0, frame),
            analytic_upper_bound_scale_p95_p05_mm=[switch_upper_bound(limit, hi_s, frame),
                                                   switch_upper_bound(limit, lo_s, frame)],
            minimum_second_free_length_mm=minimum_second_length(first_max, limit, 1.0, frame),
            second_free_length_mm=SECOND_FREE/FRAMES[frame])
    named = {"S6 tightest": limit}
    named.update({f"mean {g['width_um']} um": g["mean_curvature_per_mm"] for g in groups})
    summary["best_rate_by_bound"] = {}
    for name, bound in named.items():
        best = max((rates(s, bound, scenarios, cv, "small_slope")["target_rate"], s) for s in SWITCHES)
        summary["best_rate_by_bound"][name] = dict(bound_per_mm=bound, rate=best[0], switch_mm=float(best[1]))
    return summary


def figure(path, rows, summary, groups, profile, cv, contact_draws, witness, spacing):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from .plotting import shape_panel

    model_color, guide_color, ink, quiet = "#007E68", "#B97429", "#273634", "#9AA5A6"
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": .7, "axes.labelcolor": ink,
                         "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "xtick.color": ink,
                         "ytick.color": ink, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(7.15, 2.75), layout="constrained")
        outer = fig.add_gridspec(1, 3, width_ratios=[1.20, 1.04, 1.03])
        a_grid = outer[0].subgridspec(2, 1, height_ratios=[1.1, .65], hspace=.08)
        a, curvature = fig.add_subplot(a_grid[0]), fig.add_subplot(a_grid[1])
        b, c = fig.add_subplot(outer[1]), fig.add_subplot(outer[2])

        shape_panel(a, curvature, profile, cv, contact_draws, witness, spacing)
        low = summary["first_stage_max_free_length_mm"]
        high = summary["small_slope"]["analytic_upper_bound_mm"]
        curvature.axvspan(low, high, color=model_color, alpha=.16, lw=0)
        curvature.text(high + .12, .105, "sign change\nwindow", fontsize=6.6, color=ink, va="center")

        for frame, color, style, label in (("small_slope", model_color, "-", "Study model (small slope)"),
                                           ("guide_frame", guide_color, (0, (4, 2)), "Measured along the guide")):
            data = [r for r in rows if r["sweep"] == "switch" and r["frame"] == frame]
            b.plot([r["switch_mm"] for r in data], [r["target_rate"] for r in data],
                   color=color, ls=style, lw=1.5, label=label)
        b.axvspan(low, high, color=model_color, alpha=.10, lw=0)
        b.axhline(summary["cma_es_fast_rate"], color=quiet, lw=.8, ls=(0, (1, 2)))
        b.text(1.31, summary["cma_es_fast_rate"] - .08,
               f"CMA-ES optimum ({100*summary['cma_es_fast_rate']:.1f}%)", fontsize=6.8, color=ink)
        b.legend(frameon=False, loc="lower left", fontsize=6.8, handlelength=2.2, bbox_to_anchor=(0, .14))
        b.set(xlim=(1.3, 2.2), ylim=(-.035, 1.05), xlabel="Sign change, distance from tip (mm)",
              ylabel="Target-route frequency")

        data = [r for r in rows if r["sweep"] == "bound" and r["frame"] == "small_slope"]
        c.plot([r["bound_per_mm"] for r in data], [r["target_rate"] for r in data],
               color=model_color, lw=1.5)
        marks = [(g["mean_curvature_per_mm"], f"{g['width_um']} µm\nmean") for g in groups]
        marks.append((summary["curvature_bound_per_mm"], "S6\ntightest"))
        for value, label in marks:
            c.axvline(value, color=quiet, lw=.8, ls=(0, (2, 2)))
            c.text(value - .0015, .08, label, fontsize=6.6, color=ink, ha="right")
        c.set(xlim=(.04, .16), ylim=(-.035, 1.05), xlabel=r"Curvature bound $K$ (mm$^{-1}$)",
              ylabel="Best target-route frequency")

        for axis, title in zip((a, b, c), ("A  Two-stage route", "B  Where the sign change sits",
                                         "C  What limits the rate")):
            axis.set_title(title, loc="left", fontweight="bold", fontsize=8.35)
        for axis in (b, c):
            axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            axis.set_yticks([0, .25, .5, .75, 1.])
            axis.grid(axis="y", color="#DFE6E4", linewidth=.6)
            axis.set_axisbelow(True)
        fig.savefig(path.with_suffix(".png"), dpi=330)
        fig.savefig(path.with_suffix(".pdf"))
        plt.close(fig)


def main():
    from .run import COARSE_MESH, CONTACT_SEED, TEST_N, TEST_SEED, manufacturing

    output = HERE/"results"
    groups, z, cv, limit = manufacturing(HERE.parent/"figureS6"/"fits.csv")
    test = draw_scenarios(TEST_N, TEST_SEED, z)
    metrics = json.loads((output/"metrics.json").read_text(encoding="utf-8"))
    cma = next(m for m in metrics["metrics"] if m["design"] == "CMA-ES" and m["method"] == "fast")
    rows = scan(test, cv, limit)
    summary = summarize(rows, test, cv, limit, groups, cma["rate"])
    with (output/"switch_rule.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output/"switch_rule.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    figure(output/"switch_rule", rows, summary, groups, np.asarray(metrics["best_profile_per_mm"]), cv,
           draw_scenarios(400, CONTACT_SEED, z), metrics["witness_contact_sample"], COARSE_MESH)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
