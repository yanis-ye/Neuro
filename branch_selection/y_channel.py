"""Synthetic two-dimensional fork; all dimensions are in millimetres."""

import numpy as np

from .branch_rules import CARINA_X_MM, CARINA_Y_MM, DAUGHTER_WIDTH_MM, PARENT_WIDTH_MM


DAUGHTER_SLOPE = 0.4


def channel_walls(x_mm, D_mm, daughter=None):
    """Transverse wall limits and local slopes, relative to the outlet at x=0.

    A short linear transition joins the parent to two open daughters. For a free
    first-stage selection calculation, daughter=None excludes the interior wedge.
    Passing 'upper' or 'lower' applies the corresponding post-carina wall pair.
    """
    if daughter not in (None, "upper", "lower") or D_mm < 0:
        raise ValueError("Use a nonnegative setback and an upper or lower daughter.")
    x = np.asarray(x_mm, dtype=float)
    since_fork = x - D_mm
    transition = np.clip(since_fork / CARINA_X_MM, 0, 1)
    slope = np.where((since_fork > 0) & (since_fork < CARINA_X_MM),
                     CARINA_Y_MM / CARINA_X_MM, 0.)
    center = CARINA_Y_MM * transition
    low, high = center - PARENT_WIDTH_MM / 2, center + PARENT_WIDTH_MM / 2
    if daughter is None:
        return low, high, slope, slope
    after = since_fork >= CARINA_X_MM
    sign = 1 if daughter == "upper" else -1
    inner = CARINA_Y_MM + sign * DAUGHTER_SLOPE * (since_fork - CARINA_X_MM)
    branch_low = inner if sign > 0 else inner - DAUGHTER_WIDTH_MM
    branch_high = inner + DAUGHTER_WIDTH_MM if sign > 0 else inner
    return (np.where(after, branch_low, low), np.where(after, branch_high, high),
            np.where(after, sign * DAUGHTER_SLOPE, slope),
            np.where(after, sign * DAUGHTER_SLOPE, slope))
