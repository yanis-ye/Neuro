"""Reproduce published analytical mechanics benchmarks, not experimental data.

Run from the repository root: python -B -m mechanics_benchmarks.run
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad, solve_bvp
from scipy.optimize import brentq, minimize_scalar

from branch_selection.contact_elastica import solve_elastica
from swelling_shape.model import _fr_residual, laminate_response


HERE = Path(__file__).resolve().parent
WANG = "https://www.imechanica.org/sites/default/files/Hard-magnetic%20Elastica.pdf"
TIMOSHENKO = "https://doi.org/10.1364/JOSA.11.000233"
HONG = "https://suo.seas.harvard.edu/sites/g/files/omnuum4271/files/suo/files/200.pdf"


def magnetic_bvp(load, previous=None, tolerance=2e-8):
    """Perpendicular uniform field; xi=s/L, Lambda=MBA L^2/EI.

    Wang Eq.33: theta_xixi=-Lambda*cos(theta), theta(0)=0,
    theta_xi(1)=0. The solution branch is continued from the zero-field state.
    """
    if not np.isfinite(load) or load < 0:
        raise ValueError("The benchmark uses finite nonnegative Lambda")
    xi = np.linspace(0., 1., 81)
    if previous is None:
        amplitude = min(load/2, 1.4)
        guess = np.vstack((amplitude*(2*xi-xi**2), 2*amplitude*(1-xi)))
    else:
        guess = previous.sol(xi)
    solution = solve_bvp(lambda _, y: np.vstack((y[1], -load*np.cos(y[0]))),
                         lambda left, right: np.array([left[0], right[1]]),
                         xi, guess, tol=tolerance, max_nodes=4000)
    if not solution.success:
        raise RuntimeError(solution.message)
    dense = solution.sol(np.linspace(0., 1., 1001))
    if dense[0].min() < -1e-7 or dense[0].max() > math.pi/2+1e-7 or dense[1].min() < -1e-7:
        raise RuntimeError("The BVP left the forward monotone equilibrium branch")
    theta = float(solution.y[0, -1])
    y = quad(lambda s: math.sin(float(solution.sol(s)[0])), 0., 1., epsabs=2e-11)[0]
    x = quad(lambda s: math.cos(float(solution.sol(s)[0])), 0., 1., epsabs=2e-11)[0]
    return dict(theta_tip_rad=theta, y_over_L=y, x_over_L=x,
                max_bvp_residual=float(solution.rms_residuals.max()),
                mesh_nodes=len(solution.x)), solution


def magnetic_quadrature(load):
    """Independent first integral, Wang Eq.38 and Eq.45-46 at phi=pi/2.

    theta=theta_tip*(1-u^2) removes the integrable free-end singularity.
    """
    if not np.isfinite(load) or load < 0:
        raise ValueError("The benchmark uses finite nonnegative Lambda")
    if load == 0:
        return dict(theta_tip_rad=0., x_over_L=1., y_over_L=0.)

    def integrals(tip):
        def weight(u):
            if u == 0:
                return 2*math.sqrt(tip/math.cos(tip))
            theta = tip*(1-u*u)
            difference = 2*math.cos((tip+theta)/2)*math.sin(tip*u*u/2)
            return 2*tip*u/math.sqrt(difference)
        common = quad(weight, 0., 1., epsabs=2e-10, epsrel=2e-10)[0]
        sine = quad(lambda u: math.sin(tip*(1-u*u))*weight(u), 0., 1., epsabs=2e-10)[0]
        cosine = quad(lambda u: math.cos(tip*(1-u*u))*weight(u), 0., 1., epsabs=2e-10)[0]
        return common, sine, cosine

    tip = brentq(lambda theta: integrals(theta)[0]-math.sqrt(2*load),
                 1e-12, math.pi/2-1e-7, xtol=2e-13)
    common, sine, cosine = integrals(tip)
    return dict(theta_tip_rad=tip, x_over_L=cosine/common, y_over_L=sine/common)


def timoshenko_curvature(substrate_um, gel_um, substrate_mpa, gel_mpa, strain):
    """Free bonded bilayer curvature /mm from the Timoshenko closed form.

    Upper active layer: m=h_g/h_s, n=E_g/E_s; strain is its free mismatch.
    Formula is independent of the existing matrix force/moment solver.
    """
    if min(substrate_um, gel_um, substrate_mpa, gel_mpa) <= 0:
        raise ValueError("Thicknesses and moduli must be positive")
    m, n = gel_um/substrate_um, gel_mpa/substrate_mpa
    total = (substrate_um+gel_um)/1000
    return 6*strain*(1+m)**2/(total*(3*(1+m)**2+(1+m*n)*(m*m+1/(m*n))))


def gel_energy(j, nv=.001, chi=.2):
    """Hong Eq.21-22 reduced to isotropic J=lambda^3, normalized by kT/v.

    No polymer finite-chain translational entropy; pure solvent mu=0. The
    constant chi is added for equivalence to the repository energy convention.
    """
    j = np.asarray(j)
    return nv/2*(3*j**(2/3)-3-2*np.log(j))+(j-1)*np.log1p(-1/j)+chi*(1-1/j)


def gel_stationarity(j, nv=.001, chi=.2):
    """d energy/dJ; equals zero for stress-free chemical equilibrium."""
    return nv*(j**(-1/3)-1/j)+np.log1p(-1/j)+1/j+chi/j**2


def gel_benchmark():
    # Sec.5: Nv=.001, chi=.2. Sec.6 reports free stretch 3.215 (rounded).
    j = brentq(gel_stationarity, 1.00001, 1000., xtol=1e-11)
    direct = minimize_scalar(gel_energy, bounds=(1.00001, 1000.), method="bounded",
                             options=dict(xatol=1e-10))
    if not direct.success:
        raise RuntimeError("Independent free-energy minimization failed")
    h = j*1e-4
    second = (gel_energy(j+h)-2*gel_energy(j)+gel_energy(j-h))/h**2
    complex_derivative = float(np.imag(gel_energy(j+1e-20j))/1e-20)
    return dict(Nv=.001, chi=.2, J=float(j), stretch=float(j**(1/3)),
                published_rounded_stretch=3.215,
                energy_minimizer_J=float(direct.x),
                minimizer_relative_J_difference=float(abs(direct.x/j-1)),
                stationarity_residual=float(gel_stationarity(j)),
                complex_step_energy_derivative=complex_derivative,
                existing_model_residual_infinite_chain=float(_fr_residual(j, .2, .001, math.inf)),
                energy_second_derivative=float(second),
                reference="Hong et al. 2008, Eq.21-24 and Eq.32, printed p.1788 (PDF p.10)",
                scope="Published equilibrium benchmark; no validation of salt response or swelling kinetics")


def csv_write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output=HERE/"results"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    curves, checks, laminate, tolerance_checks = [], [], [], []
    for ratio in (10., 17.5, 20.5, 41.):
        previous = None
        for eta in np.linspace(0., .02, 51):
            load = 4*eta*ratio**2
            result, previous = magnetic_bvp(load, previous)
            curves.append(dict(length_thickness_ratio=ratio, eta_MB_over_G=float(eta),
                               Lambda=float(load), **result))
    for load in (5., 20., 134.48):
        loose, state = magnetic_bvp(load)
        tight, _ = magnetic_bvp(load, state, tolerance=2e-10)
        tolerance_checks.append(dict(Lambda=load, loose_tolerance=2e-8, tight_tolerance=2e-10,
                                     y_difference=tight["y_over_L"]-loose["y_over_L"],
                                     angle_difference_rad=tight["theta_tip_rad"]-loose["theta_tip_rad"]))
    for load in (.05, .2, 1., 2., 5.):
        bvp, _ = magnetic_bvp(load)
        independent = magnetic_quadrature(load)
        for mesh in (32, 64):
            # Unit L=1mm, EI=1e-6 Nmm^2; q=Lambda EI/L^2.
            rod = solve_elastica(1., 0., 1e-12, magnetic_N=load*1e-6, segments=mesh)
            if not rod["converged"]:
                raise RuntimeError("Discrete-rod benchmark did not converge: "+rod["message"])
            if np.max(abs(rod["theta_rad"])) >= np.deg2rad(84.9):
                raise RuntimeError("Discrete-rod benchmark reached its artificial angle bound")
            checks.append(dict(Lambda=load, segments=mesh,
                               bvp_tip_rad=bvp["theta_tip_rad"],
                               quadrature_tip_rad=independent["theta_tip_rad"],
                               rod_tip_rad=float(rod["theta_rad"][-1]),
                               bvp_y_over_L=bvp["y_over_L"],
                               quadrature_y_over_L=independent["y_over_L"],
                               rod_y_over_L=float(rod["y_mm"][-1]),
                               rod_y_error=float(rod["y_mm"][-1]-bvp["y_over_L"]),
                               rod_tip_error_rad=float(rod["theta_rad"][-1]-bvp["theta_tip_rad"]),
                               bvp_quadrature_y_difference=bvp["y_over_L"]-independent["y_over_L"]))
    for thickness_ratio in (.1, .3, 1., 3., 10.):
        for modulus_ratio in (1e-4, .01, 1., 100.):
            for strain in (-.02, .02):
                closed = timoshenko_curvature(10., 10*thickness_ratio, 100., 100*modulus_ratio, strain)
                _, matrix = laminate_response(10., 10*thickness_ratio, 100., 100*modulus_ratio, strain)
                laminate.append(dict(gel_substrate_thickness_ratio=thickness_ratio,
                                     gel_substrate_modulus_ratio=modulus_ratio, mismatch_strain=strain,
                                     closed_curvature_per_mm=closed,
                                     matrix_curvature_per_mm=float(matrix),
                                     relative_difference=float(abs(matrix/closed-1))))
    gel = gel_benchmark()
    coarse = [r for r in checks if r["segments"] == 32]
    fine = [r for r in checks if r["segments"] == 64]
    summary = dict(
        source_urls=dict(Wang=WANG, Timoshenko=TIMOSHENKO, Hong=HONG),
        scope="Published analytical theory reproduction and numerical code verification; no experimental-dot fit",
        wang=dict(curve_points=len(curves), independent_loads=[.05, .2, 1., 2., 5.],
                  max_bvp_quadrature_y_difference=max(abs(r["bvp_quadrature_y_difference"]) for r in checks),
                  max_32_y_error=max(abs(r["rod_y_error"]) for r in coarse),
                  max_64_y_error=max(abs(r["rod_y_error"]) for r in fine),
                  all_refinements_reduce_y_error=all(abs(f["rod_y_error"]) < abs(c["rod_y_error"])
                                                     for c, f in zip(coarse, fine)),
                  max_64_tip_error_deg=float(np.rad2deg(max(abs(r["rod_tip_error_rad"]) for r in fine))),
                  max_bvp_residual=max(r["max_bvp_residual"] for r in curves),
                  max_tolerance_refinement_y_difference=max(abs(r["y_difference"]) for r in tolerance_checks),
                  physical_field_note="Benchmark uses eta=MB/G directly; quoted 50mT-to-eta mappings in the paper text/caption differ from each other and from stated M/G"),
        timoshenko=dict(cases=len(laminate),
                       max_relative_difference=max(r["relative_difference"] for r in laminate)),
        free_swelling=gel)
    csv_write(output/"wang_fig7_theory.csv", curves)
    csv_write(output/"wang_independent_checks.csv", checks)
    csv_write(output/"wang_tolerance_refinement.csv", tolerance_checks)
    csv_write(output/"timoshenko_checks.csv", laminate)
    (output/"benchmark_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    figure(curves, gel, output)
    if (summary["wang"]["max_bvp_quadrature_y_difference"] > 1e-7
            or summary["wang"]["max_tolerance_refinement_y_difference"] > 1e-7
            or not summary["wang"]["all_refinements_reduce_y_error"]):
        raise RuntimeError("Magnetic benchmark numerical checks failed")
    if summary["timoshenko"]["max_relative_difference"] > 1e-10 or abs(gel["stretch"]-3.215) > .0005:
        raise RuntimeError("Laminate or free-swelling benchmark failed")
    print(json.dumps(summary, indent=2))
    return summary


def figure(curves, gel, output):
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.55), layout="constrained")
    for ratio in (10., 17.5, 20.5, 41.):
        rows = [r for r in curves if r["length_thickness_ratio"] == ratio]
        eta = [r["eta_MB_over_G"] for r in rows]
        axes[0].plot(eta, np.rad2deg([r["theta_tip_rad"] for r in rows]), label=f"L/C={ratio:g}")
        axes[1].plot(eta, [r["y_over_L"] for r in rows])
    axes[0].set(xlabel="Normalized field MB/G", ylabel="Tip angle (deg)",
                title="A  Wang Fig. 7: theory", ylim=(0, 95))
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set(xlabel="Normalized field MB/G", ylabel="Lateral displacement / L",
                title="B  Perpendicular-field cantilever", ylim=(0, 1))
    stretch = np.linspace(1.3, 5., 300)
    energy = gel_energy(stretch**3)
    axes[2].plot(stretch, energy, color="#287F72")
    axes[2].axvline(3.215, color="#B37A41", ls="--", label="Published: 3.215")
    axes[2].scatter([gel["stretch"]], [gel_energy(gel["J"])], color="#287F72", zorder=3)
    axes[2].set(xlabel="Isotropic stretch", ylabel="Normalized free energy",
                title="C  Hong free-swelling benchmark")
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(output/"literature_benchmarks.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"results")
    run(parser.parse_args().output)
