# Mechanics of precurved neural probes at vessel bifurcations

How accurately must a catheter control the exit pose before a probe's precurvature determines which branch it approaches? This repository re-digitizes 40 published free shapes, derives planar design rules, and checks them with nonlinear rod models. It also contains a tenfold release-test workflow with preflight checks and synthetic-video regression. Physical release measurements have not been supplied.

[中文项目说明（原版保留）](README.zh-CN.md) · [Latest execution and critical audit, 7 December 2026](research_plan/批判性复核与执行_2026-12-07.md) · [Source paper](https://doi.org/10.1126/science.adh3916)

## Current results

The main result is a conditional setback rule, `D* = sqrt(a(2R-a)) - d0`, for a centered, forward-going free arc. It requires `0<a<R` and an independent wall-clearance check. The baseline uses a **constructed planar geometry**, with splitter offset `a=50 µm` and reference distance `d0=0.162 mm`; neither number is presented as a verified anatomical measurement.

- Two representative mean radii give a maximum minimum margin of **17.30 µm** at `D=0.92550 mm`. Using mean curvatures instead gives a different optimum, `D=0.91258 mm`.
- Requiring separation of **all 40 digitized specimens** reduces the best worst-specimen margin to **5.32 µm**. The zero-pose interval is `0.87883<D<0.99586 mm`. Allowing offset ±2 µm, yaw ±0.1° and projected roll ±10° narrows it to `0.92699<D<0.94931 mm`; offset ±5 µm closes that interval.
- Gaussian pose tolerances are conditional requirements. Two marginal 90% criteria do **not** imply 90% joint reliability; the distribution and correlations have not been calibrated experimentally.
- Magnetic screening accounts for both passive bias and the specified noise margin. In the previous 3 GPa material scenario, the minimum symmetric command on the scanned grid is **51.59 mT for T** and **26.80 mT for M**. Nonlinear nominal checks and model limits are reported, including one straight-probe command that falls slightly short.
- Swelling compensation includes coating stiffness. Three- and four-stage designs use explicitly prescribed local guide resets. These are material and geometry scenarios, not validated devices or continuous vascular-navigation solutions.

Published branch-placement counts include retries and do not supply paired first-attempt exit poses. They are not used to identify a setback or validate a predicted success rate.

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

`--output-root PATH` regenerates the four studies separately for comparison, without modifying the committed results (do not combine it with `--with-pdf`). PDF rendering uses ReportLab and Windows Arial/Georgia when available, with standard-font fallbacks. Original-image downloads and earlier studies retain their individual commands in [the Chinese README](README.zh-CN.md) and [research index](research_plan/README.md).

## What the checks establish

Tests include exact-circle boundaries, the first-forward domain, separate wall certification, covariance-aware tolerance accounting, adverse contact cases, two-direction magnetic commands, coating stiffness and transient-versus-equilibrium compensation. Published theory checks compare magnetic BVPs against independent quadrature and mesh refinement, laminate balance against Timoshenko, and a free-swelling equilibrium against Hong et al.

These checks establish numerical and conditional-model consistency. They do not validate salt-response kinetics, manufacturing feasibility, anatomical geometry, flow loading, dwell-time limits, three-dimensional roll response or experimental steering reliability. Missing relaxation/flow/gravity inputs remain explicit gaps; no absent contribution is assigned zero.
