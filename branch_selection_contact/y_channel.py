"""Planar geometry of the Y-shaped phantom channel and the catheter tip.

Zhang et al., Science 381, 306 (2023), supplementary pp. 2-3: parent (ICA)
channel 400 um wide, MCA and ACA channels 200 um wide, height about 350 um.
Fig. 2D (left) draws the three channels as straight strips whose centerlines
meet at one point, with the MCA and ACA axes 72.0 and 27.0 degrees from the
parent axis (180 - 108 and 180 - 153, the Fig. 2B means). The catheter is a
PE-8 tube, 200 um ID and 355 um OD (supplement p. 2), so it nearly fills the
parent channel.

Units are micrometres and radians unless a name ends in _deg.
Frame: origin at the common point of the three centerlines. +x points
downstream along the parent axis and +y toward the MCA side.
"""

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class YChannel:
    parent_width: float = 400.0
    mca_width: float = 200.0
    aca_width: float = 200.0
    mca_deviation_deg: float = 72.0
    aca_deviation_deg: float = 27.0
    lumen_diameter: float = 200.0
    # Distance by which the catheter tip sits upstream of the MCA outer
    # corner P_L, where the parent wall on the MCA side ends.
    setback: float = 0.0
    branch_length: float = 4000.0
    upstream_length: float = 6000.0
    # Gate: a tip this far beyond the carina inside one branch has entered it.
    gate: float = 150.0
    # True: model the catheter lumen upstream of the exit (lips are corners).
    # False: the clamp stands in for the catheter, and the parent channel is
    # closed by a back wall a short distance behind the exit plane.
    catheter_lumen: bool = True
    back_wall_gap: float = 40.0

    # --- branch axes -----------------------------------------------------
    @cached_property
    def u_mca(self):
        b = math.radians(self.mca_deviation_deg)
        return np.array([math.cos(b), math.sin(b)])

    @cached_property
    def n_mca(self):
        """Unit normal of the MCA strip pointing toward the ACA side."""
        b = math.radians(self.mca_deviation_deg)
        return np.array([math.sin(b), -math.cos(b)])

    @cached_property
    def u_aca(self):
        b = math.radians(self.aca_deviation_deg)
        return np.array([math.cos(b), -math.sin(b)])

    @cached_property
    def n_aca(self):
        """Unit normal of the ACA strip pointing toward the MCA side."""
        b = math.radians(self.aca_deviation_deg)
        return np.array([math.sin(b), math.cos(b)])

    # --- corners -----------------------------------------------------------
    @cached_property
    def carina(self):
        """Apex of the flow divider: the two inner walls intersect here."""
        a = np.array([self.n_mca, self.n_aca])
        return np.linalg.solve(a, [self.mca_width / 2, self.aca_width / 2])

    @cached_property
    def corner_mca(self):
        """P_L: the parent wall at y=+W/2 meets the MCA outer wall."""
        bm = math.radians(self.mca_deviation_deg)
        h = self.parent_width / 2
        x = (-self.mca_width / 2 + h * math.cos(bm)) / math.sin(bm)
        return np.array([x, h])

    @cached_property
    def corner_aca(self):
        """P_R: the parent wall at y=-W/2 meets the ACA outer wall."""
        ba = math.radians(self.aca_deviation_deg)
        h = self.parent_width / 2
        x = (-self.aca_width / 2 + h * math.cos(ba)) / math.sin(ba)
        return np.array([x, -h])

    @cached_property
    def x_exit(self):
        if self.setback < 0:
            raise ValueError("The catheter tip cannot pass the first outer corner.")
        return min(self.corner_mca[0], self.corner_aca[0]) - self.setback

    @property
    def lumen_half(self):
        return self.lumen_diameter / 2

    def carina_distance(self):
        """Axial distance from the exit plane to the carina station."""
        return float(self.carina[0] - self.x_exit)

    # --- polygon -------------------------------------------------------------
    @cached_property
    def vertices(self):
        """Counter-clockwise boundary of the region open to the probe."""
        x0, r, h = self.x_exit, self.lumen_half, self.parent_width / 2
        far = self.branch_length
        if self.catheter_lumen:
            head = [(x0 - self.upstream_length, -r), (x0, -r), (x0, -h)]
            tail = [(x0, h), (x0, r), (x0 - self.upstream_length, r)]
        else:
            head = [(x0 - self.back_wall_gap, -h)]
            tail = [(x0 - self.back_wall_gap, h)]
        pts = head + [
            tuple(self.corner_aca),
            tuple(far * self.u_aca - self.aca_width / 2 * self.n_aca),
            tuple(far * self.u_aca + self.aca_width / 2 * self.n_aca),
            tuple(self.carina),
            tuple(far * self.u_mca + self.mca_width / 2 * self.n_mca),
            tuple(far * self.u_mca - self.mca_width / 2 * self.n_mca),
            tuple(self.corner_mca),
        ] + tail
        out = []
        for p in pts:
            if not out or math.dist(p, out[-1]) > 1e-9:
                out.append(p)
        if math.dist(out[0], out[-1]) < 1e-9:
            out.pop()
        v = np.array(out, dtype=float)
        x, y = v[:, 0], v[:, 1]
        if 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) <= 0:
            raise ValueError("Channel polygon is not counter-clockwise.")
        return v

    @cached_property
    def edges(self):
        v = self.vertices
        return v, np.roll(v, -1, axis=0)

    @cached_property
    def reflex_vertices(self):
        """Wall corners that protrude into the open region (lips, P_L, P_R, carina)."""
        v = self.vertices
        prev, nxt = np.roll(v, 1, axis=0), np.roll(v, -1, axis=0)
        a, b = v - prev, nxt - v
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        return v[cross < -1e-12]

    # --- queries ---------------------------------------------------------------
    def signed_distance(self, p, return_gradient=False):
        """Distance to the nearest wall, positive inside. p has shape (..., 2)."""
        p = np.asarray(p, dtype=float)
        a, b = self.edges
        d = b - a                                     # (m, 2)
        rel = p[..., None, :] - a                     # (..., m, 2)
        t = np.clip(np.einsum("...mk,mk->...m", rel, d) / np.einsum("mk,mk->m", d, d), 0, 1)
        q = a + t[..., None] * d                      # closest points
        diff = p[..., None, :] - q
        dist2 = np.einsum("...mk,...mk->...m", diff, diff)
        k = np.argmin(dist2, axis=-1)
        dist = np.sqrt(np.take_along_axis(dist2, k[..., None], -1)[..., 0])
        # Crossing-number test for inside/outside.
        ay, by = a[:, 1], b[:, 1]
        py = p[..., 1:2]
        px = p[..., 0:1]
        straddle = (ay > py) != (by > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = a[:, 0] + (py - ay) * (b[:, 0] - a[:, 0]) / (by - ay)
        inside = (np.count_nonzero(straddle & (px < xc), axis=-1) % 2) == 1
        sd = np.where(inside, dist, -dist)
        if not return_gradient:
            return sd
        dk = np.take_along_axis(diff, k[..., None, None].repeat(2, -1), -2)[..., 0, :]
        with np.errstate(invalid="ignore", divide="ignore"):
            g = dk / dist[..., None]
        g = np.where(inside[..., None], g, -g)
        g = np.nan_to_num(g)
        return sd, g

    def branch_of(self, p):
        """'MCA', 'ACA' or '' for a point (tip) relative to the two gates."""
        p = np.asarray(p, dtype=float)
        c = self.carina
        if (p - c) @ self.u_mca >= self.gate and abs(p @ self.n_mca) <= self.mca_width / 2:
            return "MCA"
        if (p - c) @ self.u_aca >= self.gate and abs(p @ self.n_aca) <= self.aca_width / 2:
            return "ACA"
        return ""


def free_arc(s, x0, y0, alpha, kappa):
    """Points of a circular arc of signed curvature kappa leaving (x0, y0) at alpha."""
    s = np.asarray(s, dtype=float)
    if abs(kappa) < 1e-14:
        return np.stack([x0 + s * math.cos(alpha), y0 + s * math.sin(alpha)], -1)
    # Rationalised forms keep full precision when kappa*s is small.
    two = 2.0 * np.sin(0.5 * kappa * s) / kappa
    mid = alpha + 0.5 * kappa * s
    return np.stack([x0 + two * np.cos(mid), y0 + two * np.sin(mid)], -1)

