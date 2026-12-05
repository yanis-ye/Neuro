"""Planar, small-slope two-stage release with a unilateral contact cross-check."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import lsq_linear

from branch_selection.branch_rules import (
    CARINA_X_MM as CARINA_X, CARINA_Y_MM as CARINA_Y,
    DAUGHTER_WIDTH_MM as DAUGHTER_WIDTH, margin_from_tip_y,
)
from branch_selection.y_channel import DAUGHTER_SLOPE, channel_walls

GUIDE_END = 2.10
SECOND_CARINA = 4.60
SECOND_SPLITTER_OFFSET = -0.050
SECOND_HALF_WIDTH = 0.250
POST_CARINA = 0.25

# Intrinsic-curvature coordinates are material distance back from the distal tip.
EDGES = np.array([0.0, 0.55, 1.10, 1.60, 2.05, 6.60])


@dataclass(frozen=True)
class Scenarios:
    distance: np.ndarray
    yaw: np.ndarray
    offset: np.ndarray
    roll: np.ndarray
    curvature_z: np.ndarray

    def take(self, selection):
        return Scenarios(*(values[selection] for values in (
            self.distance, self.yaw, self.offset, self.roll, self.curvature_z)))

    def __len__(self):
        return len(self.distance)

    def scale(self, cv):
        return (1 + cv*self.curvature_z)*np.cos(self.roll)


def draw_scenarios(size, seed, curvature_z):
    """Scenario stressors. The pose distributions have not been calibrated."""
    rng = np.random.default_rng(seed)
    return Scenarios(
        distance=rng.uniform(0.95, 1.55, size),
        yaw=np.deg2rad(np.clip(rng.normal(0, 1.1, size), -3.0, 3.0)),
        offset=np.clip(rng.normal(0, 0.010, size), -0.025, 0.025),
        roll=np.deg2rad(np.clip(rng.normal(0, 18.0, size), -45.0, 45.0)),
        curvature_z=rng.choice(curvature_z, size),
    )


def free_weights(distance):
    """Integral of r dr per segment, where r is the distance behind the tip."""
    ends = np.minimum(np.asarray(distance)[..., None], EDGES)
    return np.diff(ends**2, axis=-1)/2


def fast_margins(profile, scenarios, cv):
    """Fast screening. Stage two inherits the guided inner wall and its slope."""
    scale = scenarios.scale(cv)
    first_d = scenarios.distance + CARINA_X
    first_y = (scenarios.offset + first_d*np.tan(scenarios.yaw)
               + scale*(free_weights(first_d) @ profile))
    second_d = SECOND_CARINA - GUIDE_END
    # Relative to the guide centerline, inner-wall exit starts at minus half width.
    second_y = -DAUGHTER_WIDTH/2 + scale*(free_weights(second_d) @ profile)
    return margin_from_tip_y(first_y), margin_from_tip_y(second_y, SECOND_SPLITTER_OFFSET)


def reaches_target(first, second):
    return (first > 0) & (second < 0)


def guide_centerline(x):
    return CARINA_Y + DAUGHTER_SLOPE*(x-CARINA_X) + DAUGHTER_WIDTH/2


def second_splitter():
    return guide_centerline(SECOND_CARINA) + SECOND_SPLITTER_OFFSET


def channel_limits(x, first_branch=0, second_branch=0):
    """Bounds for one reachable corridor. Branches are chosen at the ridges."""
    daughter = {0: None, 1: "upper", -1: "lower"}[first_branch]
    lower, upper, _, _ = channel_walls(x, 0, daughter)
    if first_branch != 1:
        return lower, upper

    # The second vestibule widens around the continuing upper daughter axis.
    second = x > GUIDE_END
    width = (DAUGHTER_WIDTH/2 + (SECOND_HALF_WIDTH-DAUGHTER_WIDTH/2)
             * np.clip((x[second]-GUIDE_END)/0.30, 0, 1))
    center = guide_centerline(x[second])
    lower[second], upper[second] = center-width, center+width
    if second_branch:
        after_second = x > SECOND_CARINA+1e-10
        ridge = (second_splitter() + (DAUGHTER_SLOPE + second_branch*0.25)
                 * (x[after_second]-SECOND_CARINA))
        lower[after_second] = ridge - (DAUGHTER_WIDTH if second_branch < 0 else 0)
        upper[after_second] = ridge + (DAUGHTER_WIDTH if second_branch > 0 else 0)
    return lower, upper


@dataclass(frozen=True)
class Equilibrium:
    x: np.ndarray
    y: np.ndarray
    contact: int
    projected_gradient: float


def equilibrium(profile, distance, yaw, offset, scale, tip_x, spacing,
                first_branch=0, second_branch=0):
    """Solve discrete Euler bending with clamped exit and hard wall inequalities.

    The branch corridor upstream stays in the optimization when the tip reaches
    the second junction. The solve does not take a prescribed guide-exit state.
    """
    count = max(6, math.ceil((tip_x+distance)/spacing))
    x = np.linspace(-distance, tip_x, count+1)
    h = x[1]-x[0]
    lower, upper = channel_limits(x, first_branch, second_branch)
    indices = np.searchsorted(EDGES[1:], tip_x-x[:-1], side="right")
    rest = scale*profile[indices]
    # A ghost node eliminates the prescribed centered outlet slope.
    initial_slope = math.tan(yaw)
    y = np.empty(count+1)
    y[:2] = offset, offset+h*initial_slope+h*h*rest[0]/2
    if not lower[0] <= y[0] <= upper[0]:
        raise ValueError("Clamped outlet falls outside the mother corridor")
    for i, curvature in enumerate(rest[1:], start=1):
        y[i+1] = 2*y[i] - y[i-1] + h*h*curvature
    if np.all(y >= lower) and np.all(y <= upper):
        return Equilibrium(x, y, 0, 0.)

    operator = np.zeros((count, count+1))
    rows = np.arange(1, count)
    operator[0, :2] = np.array([-2, 2])/h**2
    operator[rows, rows-1] = 1/h**2
    operator[rows, rows] = -2/h**2
    operator[rows, rows+1] = 1/h**2
    forcing = rest-operator[:, 0]*y[0]
    forcing[0] += 2*initial_slope/h
    # Trapezoidal energy at the clamped end.
    operator[0] /= math.sqrt(2)
    forcing[0] /= math.sqrt(2)
    solution = lsq_linear(operator[:, 1:], forcing, bounds=(lower[1:], upper[1:]),
                          method="bvls", tol=1e-13, max_iter=5*count)
    if not solution.success or solution.optimality > 1e-6:
        raise RuntimeError(f"Contact solve at x={tip_x:g} mm: {solution.message} "
                           f"(KKT residual {solution.optimality:g})")
    y[1:] = solution.x
    if np.any(y < lower-1e-9) or np.any(y > upper+1e-9):
        raise RuntimeError("Contact solve violates the centerline corridor")
    contact = int(np.count_nonzero((y[1:] < lower[1:]+1e-8) | (y[1:] > upper[1:]-1e-8)))
    return Equilibrium(x, y, contact, float(solution.optimality))


def contact_route(profile, scenarios, cv, index, spacing):
    """Incremental branch locking plus force-free equilibrium at both junctions."""
    parameters = (profile, scenarios.distance[index], scenarios.yaw[index],
                  scenarios.offset[index], scenarios.scale(cv)[index])
    first = equilibrium(*parameters, CARINA_X, spacing)
    first_margin = first.y[-1]-CARINA_Y
    first_branch = 1 if first_margin > 0 else -1
    first_post = equilibrium(*parameters, CARINA_X+POST_CARINA, spacing, first_branch)
    result = dict(first_margin_mm=first_margin, first_contact=first.contact,
                  first_post_contact=first_post.contact, second_margin_mm=math.nan,
                  second_contact=0, second_post_contact=0, head_offset_mm=math.nan,
                  head_yaw_deg=math.nan, reaches_target=False, kkt=first_post.projected_gradient)
    if first_branch < 0:
        return result
    second = equilibrium(*parameters, SECOND_CARINA, spacing, first_branch)
    second_margin = second.y[-1]-second_splitter()
    second_branch = 1 if second_margin >= 0 else -1
    second_post = equilibrium(*parameters, SECOND_CARINA+POST_CARINA, spacing,
                              first_branch, second_branch)
    head_y = np.interp(GUIDE_END, second.x, second.y)
    head_slope = np.interp(GUIDE_END, second.x, np.gradient(second.y, second.x, edge_order=2))
    result.update(second_margin_mm=second_margin, second_contact=second.contact,
                  second_post_contact=second_post.contact, reaches_target=second_branch < 0,
                  head_offset_mm=head_y-guide_centerline(GUIDE_END),
                  head_yaw_deg=math.degrees(math.atan(head_slope)-math.atan(DAUGHTER_SLOPE)),
                  kkt=max(result["kkt"], second.projected_gradient, second_post.projected_gradient))
    return result
