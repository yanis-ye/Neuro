# Mechanics of precurved neural probes at vessel bifurcations

How accurately must a catheter control the exit pose before a probe's precurvature determines which branch it approaches? This repository re-digitizes 40 published free shapes, derives planar design rules, and checks them with nonlinear rod models. It also contains a tenfold release-test workflow with preflight checks and synthetic-video regression. Physical release measurements have not been supplied.

[中文项目说明（原版保留）](README.zh-CN.md) · [Latest execution and critical audit, 7 December 2026](research_plan/批判性复核与执行_2026-12-07.md) · [Source paper](https://doi.org/10.1126/science.adh3916)

## Current results

The main result is a conditional setback rule, `D* = sqrt(a(2R-a)) - d0`, for a centered, forward-going free arc. It requires `0<a<R` and an independent wall-clearance check. The baseline uses a **constructed planar geometry**, with splitter offset `a=50 µm` and reference distance `d0=0.162 mm`; neither number is presented as a verified anatomical measurement.

- Two representative mean radii give a maximum minimum margin of **17.3 µm** at `D=0.926 mm`. Using mean curvatures instead gives a different optimum, `D=0.913 mm`.
- Requiring separation of **all 40 digitized specimens** leaves a window `0.879<D<0.996 mm` whose best worst-specimen margin is **5.32 µm**. Inverted into pose limits, the window survives an outlet offset of up to **±5.3 µm** alone, an exit yaw of up to **±0.28°** alone, or, with yaw ±0.1° and projected roll ±10°, an offset of up to **±3.0 µm**.
- At a feasible equal-margin point, the best worst-case margin is exactly `m* = a(R_M - R_T)/(R_M + R_T - 2a)`, or `m*/a = (1-c)/(1+c-2c*eps)`. The small-slope yaw-alone tolerance `((1-c)/2)*sqrt(eps/(1+c))` agrees with the exact S6 values to about 0.1%. Both limits are independent of `d0` before clipping, and `d0` translates the setback window. [Dimensionless window and derivation](dimensionless_window/README.md)
- Gaussian pose tolerances are conditional requirements: each design keeps a 90% margin while the exit-yaw SD stays below **0.57°**. Two marginal 90% criteria do **not** imply 90% joint reliability; the distribution and correlations have not been calibrated experimentally.
- A two-way magnetic command must cancel the passive bias and beat scatter. Precurving to `R = Rmax(D) = ((D+d0)^2+a^2)/(2a)` removes the bias, and such a matched probe needs the least field at every setback. At `D=0.93 mm` and the passive yaw limit there (0.51°), it needs **11 mT** against 24–48 mT for M, T or a straight probe (E = 2 GPa, 1 mm magnetic tip layer).
- With its stiffening counted, a salt-swelling layer undoes a 7–19% curvature loss only in a narrow band (about 1–6 µm of a 1 MPa gel). Alternating three- and four-stage designs with local clamp resets keep a 5 µm guard up to 0.98 of a ±10% curvature, ±5 µm, ±0.5° error box. These are material and geometry scenarios, not validated devices or continuous vascular-navigation solutions.

Published branch-placement counts are not used to identify a setback or to validate a predicted success rate. The supplement allows up to three attempts for the in vivo implantations (SM p. 4), the phantom injection protocol is not described, and neither set records per-trial exit poses.

## Read the work

| Purpose | Entry point |
|---|---|
| Two-page English research preview | [Updated preview](research_plan/Neuro_Research_Preview_v2_2026-12-07.pdf) |
| One-page equations and applicability limits | [Design rules](research_plan/Neuro_Design_Rules_2026-12-07.pdf) |
| Setback, all-specimen bounds and pose tolerances | [setback_design](setback_design/README.md) |
| Delivery-loss sensitivity and mechanism screening | [design_screening](design_screening/README.md) |
| Published magnetic, bilayer and swelling theory benchmarks | [mechanics_benchmarks](mechanics_benchmarks/README.md) |
| Two-, three- and four-stage inverse design | [inverse_design](inverse_design/README.md) |
| First-moment derivation and contact limitations | [first_moment](first_moment/README.md) |
| Earlier models, synced from the project folder | [230-case rule vs contact solver](branch_selection_contact/README.md) · [flow loading](flow_loading/README.md) · [viscoelastic curvature loss](viscoelastic_recovery/README.md) · [roll, gravity and plate width](theory_roll_width/README.md) |
| Digitized source data | [S6 methods](figureS6/README.md) · [40 fits](figureS6/fits.csv) |
| Existing ±2.5° guide-slot workflow and local preflight | [Software guide](release_10x/软件使用.md) · [Bench manual](release_10x/台架操作手册.md) · [Guide-exit theory](theory/README.md) |

The original plans and older reports are retained for provenance. Use the dated critical audit for corrected claims and the current scope.

## Reproduce the current theory stage

From the repository root, in a Python 3.11–3.13 virtual environment:

```sh
python -m pip install -r research_plan/requirements.txt
python -B research_plan/run_theory_stage.py --test --with-pdf
```

This runs theory regressions and regenerates the four new studies, their CSV/JSON data, figures and the two PDFs. It reads the committed S6 fit table; it does not require unpublished measurements. Optional synthetic-video and preflight regression:

```sh
python -m pip install -r release_10x/requirements.txt
python -B research_plan/run_theory_stage.py --test --test-video --with-pdf
```

`--compare` regenerates the four studies in a temporary directory and compares every CSV cell and JSON number with the committed results within tolerance (`research_plan/compare_outputs.py`; relative 1e-4 of each column's scale, absolute 1e-7). SHA-256 equality is not expected across platforms or library builds. `--output-root PATH` keeps the regenerated copy (do not combine it with `--with-pdf`). For the copy you attach, `python -B research_plan/build_theory_preview.py --author "Name, University"` adds a byline; the committed PDFs carry none. PDF rendering uses ReportLab and Windows Arial/Georgia when available, with standard-font fallbacks. Original-image downloads and earlier studies retain their individual commands in [the Chinese README](README.zh-CN.md) and [research index](research_plan/README.md).

## What the checks establish

Tests include exact-circle boundaries, the first-forward domain, separate wall certification, covariance-aware tolerance accounting, adverse contact cases, two-direction magnetic commands, coating stiffness and transient-versus-equilibrium compensation. Published theory checks compare magnetic BVPs against independent quadrature and mesh refinement, laminate balance against Timoshenko, and a free-swelling equilibrium against Hong et al.

These checks establish numerical and conditional-model consistency. They do not validate salt-response kinetics, manufacturing feasibility, anatomical geometry, flow loading, dwell-time limits, three-dimensional roll response or experimental steering reliability. Flow, viscoelastic relaxation and gravity now have model modules, synced from the project folder, but they use literature or assumed parameters, not measurements, and the screens do not fold them in.
