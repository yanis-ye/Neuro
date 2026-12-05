"""Publication figure for the two-stage design, with explicit model labels."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .model import (
    CARINA_X, CARINA_Y, EDGES, GUIDE_END, POST_CARINA, SECOND_CARINA,
    channel_limits, equilibrium, second_splitter,
)
from .run import DESIGN_MARKS


COLORS = ("#006C61", "#758098", "#B97429", "#75519A")


def shape_panel(axis, curvature, profile, cv, scenarios, witness, spacing):
    x = np.linspace(-1.65, SECOND_CARINA+0.5, 600)
    for branch, end, selector in (
        (0, 0, x <= CARINA_X), (-1, 0, (x > CARINA_X) & (x < 1.75)),
        (1, 0, (x > CARINA_X) & (x <= SECOND_CARINA)),
        (1, 1, x > SECOND_CARINA), (1, -1, x > SECOND_CARINA),
    ):
        z = x[selector]
        for wall in channel_limits(z, branch, end):
            axis.plot(z, wall, color="#A4ADAE", lw=0.8)
    axis.scatter([CARINA_X, SECOND_CARINA], [CARINA_Y, second_splitter()],
                 color="#334B52", s=13, zorder=6)
    axis.axvline(GUIDE_END, color="#A4ADAE", lw=0.65, ls=(0, (2, 2)))
    if witness is not None:
        closed = equilibrium(profile, scenarios.distance[witness], scenarios.yaw[witness],
                             scenarios.offset[witness], scenarios.scale(cv)[witness],
                             SECOND_CARINA+POST_CARINA, spacing, 1, -1)
        axis.plot(closed.x, closed.y, color=COLORS[0], lw=1.4, label="Selected route")
        axis.legend(frameon=False, loc="upper left", fontsize=6.9, handlelength=1.4)
    axis.set(xlim=(-1.7, 5.15), ylim=(-0.95, 2.55), ylabel="y (mm)", xlabel="x (mm)")
    axis.set_aspect("equal", adjustable="box")
    curvature.axhline(0, color="#B1BBBB", lw=0.65)
    curvature.stairs(profile, EDGES, color=COLORS[0], linewidth=1.75, baseline=None)
    curvature.set(xlim=(0, 6.6), ylim=(-.18, .18), yticks=[-.1, 0., .1],
                  xlabel="Material distance from tip (mm)", ylabel=r"$\kappa_0$ (mm$^{-1}$)")


def comparison(axis, results):
    for i, design in enumerate(DESIGN_MARKS):
        for method, marker, shift in (("fast", "o", -.11), ("contact", "D", .11)):
            result = next(r for r in results if r["design"] == design and r["method"] == method)
            rate = result["rate"]
            distance = [[rate-result["wilson95_low"]], [result["wilson95_high"]-rate]]
            axis.errorbar(i+shift, rate, yerr=distance, color=COLORS[i], marker=marker, ls="none",
                          mfc="white" if method == "fast" else COLORS[i], ms=4.8, capsize=2,
                          label={"fast": "Fast screen", "contact": "Contact solve"}[method] if i == 0 else None)
    legend = axis.legend(frameon=False, loc="center right", handlelength=1.1, fontsize=7)
    for item in legend.get_texts():
        item.set_color("#2F3939")
    axis.set(xticks=range(len(DESIGN_MARKS)), xticklabels=["Segmented", "Best\nuniform", "T", "M"],
             ylim=(-.035, 1.05), xlim=(-.40, 3.42), ylabel="Target-route frequency")


def sensitivity(axis, sweep, cv):
    for i, name in enumerate(DESIGN_MARKS[:2]):
        points = [r for r in sweep if r["design"] == name]
        x = np.array([p["curvature_cv"] for p in points])
        y = np.array([p["rate"] for p in points])
        axis.plot(x, y, color=COLORS[i], marker="o", ms=2.7, lw=1.35,
                  label=("Segmented", "Best uniform")[i])
        axis.fill_between(x, [p["wilson95_low"] for p in points], [p["wilson95_high"] for p in points],
                          color=COLORS[i], alpha=.18, lw=0)
    axis.axvline(cv, color="#ABB4B4", ls=(0, (2, 2)), lw=0.85)
    axis.text(cv+.012, .55, "S6-based CV", fontsize=7, color="#4E5A5D")
    axis.legend(frameon=False, loc="center right", bbox_to_anchor=(1, .40), fontsize=7, handlelength=1.4)
    axis.set(xlim=(-.01, .36), ylim=(-.035, 1.05), xlabel="Curvature CV", ylabel="Fast-screen frequency")
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def render(destination, profiles, outcomes, sweep, cv, scenarios, witness, spacing):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": .7, "axes.labelcolor": "#273634",
                         "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "xtick.color": "#273634",
                         "ytick.color": "#273634", "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(7.15, 2.75), layout="constrained")
        outer = fig.add_gridspec(1, 3, width_ratios=[1.20, 1.04, 1.03])
        a_grid = outer[0].subgridspec(2, 1, height_ratios=[1.1, .65], hspace=.08)
        a, curvature = fig.add_subplot(a_grid[0]), fig.add_subplot(a_grid[1])
        b, c = fig.add_subplot(outer[1]), fig.add_subplot(outer[2])
        shape_panel(a, curvature, profiles[DESIGN_MARKS[0]], cv, scenarios, witness, spacing)
        comparison(b, outcomes)
        sensitivity(c, sweep, cv)
        for axis, title in zip((a, b, c), ("A  Two-stage design", "B  Independent evaluation",
                                         "C  Manufacturing sensitivity")):
            axis.set_title(title, loc="left", fontweight="semibold", fontsize=8.35)
        for axis in (b, c):
            axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            axis.set_yticks([0, .25, .5, .75, 1.])
            axis.grid(axis="y", color="#DFE6E4", linewidth=.6)
            axis.set_axisbelow(True)
        fig.savefig(destination/"inverse_design.png", dpi=330)
        fig.savefig(destination/"inverse_design.pdf")
        plt.close(fig)
