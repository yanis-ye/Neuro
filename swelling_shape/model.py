"""Salt-response, laminate and moving-release model for a generic swelling strip."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import brentq

from exit_geometry import lateral_position


def _fr_residual(j, chi, modulus, chain):
    return (np.log1p(-1 / j) + (1 - 1 / chain) / j + chi / j**2
            + modulus * (j**(-1 / 3) - 1 / j))


@dataclass(frozen=True)
class SaltResponse:
    """Reduced Flory-Rehner model with an effective salt-dependent solvent quality."""

    chi_water: float = 0.45
    chi_per_molar: float = 0.05
    water_volume_ratio: float = 20.0
    chain: float = 1000.0

    @property
    def network_modulus(self):
        j = self.water_volume_ratio
        return -_fr_residual(j, self.chi_water, 0, self.chain) / (j**(-1 / 3) - 1 / j)

    def stretch(self, concentration):
        """Isotropic free stretch from a locally stable minimum over scanned roots."""
        if concentration < 0:
            raise ValueError("Salt concentration must be nonnegative.")
        chi = self.chi_water + self.chi_per_molar * concentration
        modulus = self.network_modulus
        grid = np.geomspace(1.00000001, 1e6, 200)
        values = _fr_residual(grid, chi, modulus, self.chain)
        j = [brentq(lambda v: _fr_residual(v, chi, modulus, self.chain), a, b)
             for a, b, f_a, f_b in zip(grid[:-1], grid[1:], values[:-1], values[1:])
             if f_a <= 0 < f_b]
        if not j:
            raise ValueError("No stable swelling root in the screened interval.")

        def energy(v):
            return ((v - 1) * np.log1p(-1 / v) - np.log(v) / self.chain
                    + chi * (1 - 1 / v) + modulus / 2 * (3 * v**(2 / 3) - 3 - 2 * np.log(v)))

        return min(j, key=energy)**(1 / 3)

    def release_strain(self, inside, outside):
        return self.stretch(outside) / self.stretch(inside) - 1


def laminate_response(substrate_um, gel_um, substrate_mpa, gel_mpa, gel_strain):
    """Free mid-plane strain and curvature (/mm); bonded, plane sections, unit width."""
    if min(substrate_um, gel_um, substrate_mpa, gel_mpa) <= 0:
        raise ValueError("Laminate thicknesses and moduli must be positive.")
    lower = np.array([-substrate_um, 0.0]) / 1000
    upper = np.array([0.0, gel_um]) / 1000
    e = np.array([substrate_mpa, gel_mpa])
    moments = [(upper**n - lower**n) / n for n in (1, 2, 3)]
    ext, couple, bend = (e @ row for row in moments)
    load = gel_mpa * gel_strain * np.array([moments[0][1], moments[1][1]])
    return np.linalg.solve([[ext, couple], [couple, bend]], load)


_ODD = np.arange(1, 160, 2)
_MODES = (np.pi * _ODD / 2)**2
_WEIGHTS = 8 / (np.pi * _ODD)**2
_MOMENT_WEIGHTS = _WEIGHTS - 2 * (-1.0)**np.arange(len(_ODD)) / _MODES**1.5


def uptake(age_over_tau):
    """Mean uptake in a slab: fixed new bath on one face, sealed substrate face."""
    age = np.asarray(age_over_tau, dtype=float)
    if np.any(age < 0):
        raise ValueError("Age must be nonnegative.")
    # At short times the accessible face sees a half-space. The sealed-face
    # correction near the switch (age = 0.005) is exponentially small.
    take = 1 - np.exp(-age[..., None] * _MODES) @ _WEIGHTS
    return np.where(age < 0.005, 2 * np.sqrt(age / np.pi), take)


def neutral_axis_lever(substrate_um, gel_um, substrate_mpa, gel_mpa):
    """Distance of the neutral axis below the gel interface, in gel thicknesses."""
    substrate, gel = substrate_um * substrate_mpa, gel_um * gel_mpa
    return (substrate * substrate_um - gel * gel_um) / (2 * (substrate + gel) * gel_um)


def curvature_fraction(age_over_tau, lever=0.5):
    """Normalized moment of the uptake profile about the laminate's neutral axis."""
    age = np.asarray(age_over_tau, dtype=float)
    if np.any(age < 0) or lever < 0:
        raise ValueError("Require nonnegative age and a neutral axis at or below the gel interface.")
    # The zeroth and first depth moments use the same slab eigenvalues.
    weights = (_MOMENT_WEIGHTS + lever * _WEIGHTS) / (0.5 + lever)
    exact = 1 - np.exp(-age[..., None] * _MODES) @ weights
    early = ((1 + lever) * 2 * np.sqrt(age / np.pi) - age) / (0.5 + lever)
    return np.where(age < 0.005, early, exact)


def _integrated_curvature_fraction(age, lever):
    weights = (_MOMENT_WEIGHTS + lever * _WEIGHTS) / (0.5 + lever)
    exact = age + np.expm1(-age[..., None] * _MODES) @ (weights / _MODES)
    early = ((1 + lever) * 4 * age**1.5 / (3 * np.sqrt(np.pi))
             - age**2 / 2) / (0.5 + lever)
    return np.where(age < 0.005, early, exact)


def motion_at_length(length_over_station, swelling_number, station_over_radius, s_grid, lever=0.5):
    """Dimensionless tip coordinates and terminal angle after extruding length L."""
    # s_grid runs from the outlet to the tip. The tip exited first, so age
    # increases from zero at the outlet to L/v at the tip.
    age = length_over_station / swelling_number * s_grid
    theta = station_over_radius * swelling_number * _integrated_curvature_fraction(age, lever)
    x = length_over_station * np.trapezoid(np.cos(theta), s_grid)
    y = length_over_station * np.trapezoid(np.sin(theta), s_grid)
    return x, y, theta[-1]


def moving_crossing(station_mm, radius_mm, swelling_number, point_count=81, lever=0.5):
    """First forward tip crossing of the station or None if the tip turns before it."""
    if min(station_mm, radius_mm) <= 0 or swelling_number < 0 or point_count < 3 or lever < 0:
        raise ValueError("Require positive station/radius, nonnegative swelling number/lever and >=3 points.")
    if swelling_number == 0:
        if radius_mm <= station_mm:
            return None
        angle = math.asin(station_mm / radius_mm)
        return lateral_position(station_mm, 1 / radius_mm, 0), radius_mm * angle, angle

    ratio = station_mm / radius_mm
    grid = np.linspace(0, 1, point_count)

    def simplify(ell):
        return motion_at_length(ell, swelling_number, ratio, grid, lever)

    # Any forward crossing requires a deployed arclength of at least d.
    theta_at_one = simplify(1)[2]
    if theta_at_one >= math.pi / 2:
        return None
    limit = max(2.0, 2 / ratio)
    while simplify(limit)[2] < math.pi / 2:
        limit *= 2
    turn = brentq(lambda ell: simplify(ell)[2] - math.pi / 2, 1.0, limit)

    if simplify(turn)[0] <= 1:
        return None
    ell = brentq(lambda ell: simplify(ell)[0] - 1, 1.0, turn)
    _, y, theta = simplify(ell)
    return y * station_mm, ell * station_mm, theta


def radius_for_static_crossing(station_mm, rise_mm):
    """Exact zero-yaw circular radius through a point (station, positive rise)."""
    if not 0 < rise_mm < station_mm:
        raise ValueError("The dividing point must lie on the first forward arc.")
    return (station_mm**2 + rise_mm**2) / (2 * rise_mm)
