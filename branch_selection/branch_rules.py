"""Fast first-stage fork criterion for the explicitly stylized planar channel."""

import numpy as np


CARINA_X_MM = 0.162   # downstream from the nominal start of the fork
CARINA_Y_MM = 0.050   # relative to the center of the parent channel
PARENT_WIDTH_MM = 0.400
DAUGHTER_WIDTH_MM = 0.200


def margin_from_tip_y(y_mm, splitter_y_mm=CARINA_Y_MM):
    """Signed clearance to the splitter: positive is the upper daughter."""
    margin = np.asarray(y_mm, dtype=float) - np.asarray(splitter_y_mm, dtype=float)
    return margin.item() if margin.ndim == 0 else margin


def branch_margin(D_mm, kappa_per_mm, yaw_deg=0.0, offset_mm=0.0,
                  splitter_y_mm=CARINA_Y_MM):
    """Unloaded circular-arc clearance, broadcast over the scalar or array inputs.

    D is the upstream setback from the start of the fork. The coordinate form
    assumes a first forward crossing of x=D+CARINA_X_MM; invalid cases return NaN.
    This fast prediction ignores walls along the approach to that section.
    """
    d = np.asarray(D_mm, dtype=float) + CARINA_X_MM
    yaw = np.deg2rad(yaw_deg)
    sin_exit = np.sin(yaw)
    sin_tip = sin_exit + np.asarray(kappa_per_mm, dtype=float) * d
    valid = (d >= CARINA_X_MM) & (abs(yaw) < np.pi / 2) & (abs(sin_tip) < 1)
    root = np.sqrt(np.where(valid, 1 - sin_tip**2, np.nan))
    y = np.asarray(offset_mm, dtype=float) + d * (sin_exit + sin_tip) / (np.cos(yaw) + root)
    return margin_from_tip_y(y, splitter_y_mm)
