"""Quasi-static planar contact elastica fed into the Y channel.

The probe is an inextensible Euler elastica with uniform natural curvature
kappa (signed, +y toward the MCA side). Segment angles are the unknowns, so
length is conserved exactly. Walls are rigid and act through a stiff one-sided
penalty on the nodes and on segments passing protruding corners. Without
friction and without other loads the equilibrium shape does not depend on the
bending stiffness, so EI = 1 throughout.

Feeding: each step pushes one segment of length ds out of the clamp and then
re-equilibrates from the previous shape. Optional Coulomb friction is solved per
step by return mapping: the nodes in contact first try to stick (stiff
tangential springs); if any of them would need |F_t| > mu F_n, the step slides
with the incremental dissipation  mu * F_n * |slip|  (smoothed with eps), and
F_n is iterated to self-consistency. With rigid walls and no body loads, forces
scale with EI, so shapes and outcomes do not depend on EI even with friction.

Two clamp models are available. 'exit' clamps the rod at the catheter exit with
prescribed offset e and angle alpha. 'lumen' clamps it far upstream inside the
catheter lumen, so the exit offset and angle emerge from contact with the lumen
walls (planar section through the curvature plane).
"""

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from y_channel import YChannel, free_arc


@dataclass
class FeedResult:
    outcome: str                # 'MCA', 'ACA' or 'jam'
    length: float               # fed length when the outcome was decided
    first_contact_length: float
    shapes: list = field(default_factory=list)   # (length, nodes) snapshots
    exit_angle: float = float("nan")             # tangent at x_exit (lumen clamp)
    exit_offset: float = float("nan")
    max_violation: float = 0.0
    steps: int = 0


class ContactElastica:
    def __init__(self, channel: YChannel, kappa, *, e=0.0, alpha=0.0, clamp="exit",
                 ds=5.0, envelope=5.0, mu=0.0, stiffness=None, eps_slip=0.02,
                 lumen_clamp_y=None):
        if clamp == "exit" and channel.catheter_lumen:
            channel = dataclasses.replace(channel, catheter_lumen=False)
        self.g = channel
        self.kappa = float(kappa)
        self.ds = float(ds)
        self.h = float(envelope)
        self.mu = float(mu)
        self.eps = float(eps_slip)
        self.clamp = clamp
        if clamp == "exit":
            if abs(e) > channel.lumen_half - self.h + 1e-9:
                raise ValueError("Exit offset lies outside the lumen envelope.")
            self.base = np.array([channel.x_exit, float(e)])
            self.alpha = float(alpha)
        elif clamp == "lumen":
            y = (-math.copysign(channel.lumen_half - self.h, kappa) if lumen_clamp_y is None
                 else lumen_clamp_y) if kappa else 0.0
            self.base = np.array([channel.x_exit - channel.upstream_length + 50.0, y])
            self.alpha = 0.0
        else:
            raise ValueError(clamp)
        # Penalty stiffness relative to the bending scale EI/ds^3.
        self.k = (stiffness if stiffness is not None else 10.0 / self.ds**3)
        self.corners = channel.reflex_vertices

    # ------------------------------------------------------------------ kinematics
    def nodes(self, theta):
        steps = self.ds * np.stack([np.cos(theta), np.sin(theta)], -1)
        return self.base + np.vstack([np.zeros((1, 2)), np.cumsum(steps, 0)])

    # ------------------------------------------------------------------ energy
    def energy(self, theta, friction=None):
        ds, kap, k, h = self.ds, self.kappa, self.k, self.h
        n = theta.size
        # Bending: half hinge at the clamp plus interior hinges.
        d0 = theta[0] - self.alpha - 0.5 * kap * ds
        dk = np.diff(theta) - kap * ds
        e_b = (d0 * d0 + 0.5 * np.dot(dk, dk)) / ds
        g = np.zeros(n)
        g[0] += 2 * d0 / ds
        g[1:] += dk / ds
        g[:-1] -= dk / ds

        r = self.nodes(theta)
        f = np.zeros_like(r)          # dE/dr for nodes
        e_c = 0.0
        sd, grad = self.g.signed_distance(r[1:], return_gradient=True)
        pen = np.maximum(h - sd, 0.0)
        if pen.any():
            e_c += 0.5 * k * np.dot(pen, pen)
            f[1:] += (-k * pen)[:, None] * grad
        # Segments passing protruding corners.
        if len(self.corners):
            a, b = r[:-1], r[1:]
            d = b - a
            dd = np.einsum("ij,ij->i", d, d)
            for c in self.corners:
                t = np.clip(np.einsum("ij,ij->i", c - a, d) / dd, 0.0, 1.0)
                q = a + t[:, None] * d
                v = q - c
                dist = np.sqrt(np.einsum("ij,ij->i", v, v))
                bad = (dist < h) & (t > 0.0) & (t < 1.0)
                if bad.any():
                    pv = h - dist[bad]
                    e_c += 0.5 * k * np.dot(pv, pv)
                    u = v[bad] / np.maximum(dist[bad], 1e-12)[:, None]
                    fq = (-k * pv)[:, None] * u          # dE/dq
                    tb = t[bad][:, None]
                    idx = np.nonzero(bad)[0]
                    np.add.at(f, idx, (1 - tb) * fq)
                    np.add.at(f, idx + 1, tb * fq)
        e_f = 0.0
        if friction is not None:
            mode, idx, ref, normal, coef = friction
            if idx.size:
                du = r[idx] - ref
                du_t = du - np.einsum("ij,ij->i", du, normal)[:, None] * normal
                if mode == "stick":
                    # Stiff tangential spring holding each node at its start.
                    e_f = 0.5 * coef * np.sum(du_t * du_t)
                    gt = coef * du_t
                else:
                    # Smoothed Coulomb dissipation, coef = mu * normal force.
                    mag = np.sqrt(np.einsum("ij,ij->i", du_t, du_t) + self.eps**2)
                    e_f = np.sum(coef * (mag - self.eps))
                    gt = (coef / mag)[:, None] * du_t
                np.add.at(f, idx, gt)
        # Chain rule: r_k depends on theta_j for j < k.
        tail = np.cumsum(f[::-1], 0)[::-1]       # tail[j] = sum_{m>=j} f[m]
        tang = ds * np.stack([-np.sin(theta), np.cos(theta)], -1)
        g += np.einsum("ij,ij->i", tang, tail[1:])
        return e_b + e_c + e_f, g

    def contact_state(self, theta):
        """Indices, normal forces and normals of nodes touching a wall."""
        r = self.nodes(theta)
        sd, grad = self.g.signed_distance(r[1:], return_gradient=True)
        pen = np.maximum(self.h - sd, 0.0)
        idx = np.nonzero(pen > 0)[0] + 1
        return idx, r[idx].copy(), grad[idx - 1].copy(), self.k * pen[idx - 1]

    def relax(self, theta, friction=None, maxiter=4000):
        res = minimize(self.energy, theta, args=(friction,), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=maxiter, maxcor=30, ftol=1e-15, gtol=1e-11))
        return res.x

    def relax_with_friction(self, theta, old_nodes, max_iter=40, tol=2e-3):
        """One feed step with Coulomb friction (return mapping).

        Material identity: old node k is new node k + 1. The nodes touching
        a wall at the start of the step first try to stick (stiff tangential
        springs). If every stuck node keeps |F_t| <= mu F_n, the step is a
        stick step. Otherwise the step slides with the dissipation
        mu * F_n * |slip|, iterating F_n to self-consistency from the stick
        value downward.
        """
        start = theta.copy()
        n_old = old_nodes.shape[0]
        sd0, grad0 = self.g.signed_distance(old_nodes[1:], return_gradient=True)
        prev = np.nonzero(sd0 < self.h + 1e-6)[0] + 1          # old numbering
        lam = None
        if prev.size:
            idx = prev + 1
            ref = old_nodes[prev]
            nrm = grad0[prev - 1]
            ks = 50.0 * self.k
            th = self.relax(start, ("stick", idx, ref, nrm, ks))
            r = self.nodes(th)
            sd, grad = self.g.signed_distance(r[idx], return_gradient=True)
            fn = self.k * np.maximum(self.h - sd, 0.0)
            du = r[idx] - ref
            du_t = du - np.einsum("ij,ij->i", du, nrm)[:, None] * nrm
            ft = ks * np.linalg.norm(du_t, axis=1)
            if np.all(fn > 0) and np.all(ft <= self.mu * fn * (1 + 1e-6)):
                self.last_step = "stick"
                return th
            lam = np.zeros(theta.size + 1)
            lam[idx] = fn
        fr = None
        th = start
        for it in range(max_iter):
            if lam is not None:
                idx = np.nonzero(lam > 0)[0]
                idx = idx[(idx >= 1) & (idx - 1 < n_old)]
                if idx.size:
                    r_now = self.nodes(th)
                    _, nrm = self.g.signed_distance(r_now[idx], return_gradient=True)
                    fr = ("slip", idx, old_nodes[idx - 1], nrm, self.mu * lam[idx])
            th = self.relax(start, fr)
            ci, _, _, fn = self.contact_state(th)
            new = np.zeros(theta.size + 1)
            new[ci] = fn
            if lam is not None:
                change = np.max(np.abs(new - lam)) / max(np.max(new), np.max(lam), 1e-30)
                if change < tol:
                    break
                new = 0.5 * (new + lam)
            lam = new
        self.last_step = "slip"
        return th

    # ------------------------------------------------------------------ feeding
    def initial_shape(self, length):
        n = max(int(round(length / self.ds)), 1)
        if self.clamp == "lumen":
            return np.zeros(n)
        s = self.ds * (np.arange(n) + 0.5)
        return self.alpha + self.kappa * s

    def feed(self, max_length=None, start_length=None, snapshot_every=None,
             max_after_contact=None, stall_feed=400.0, stall_tip=30.0, push=1):
        """Push the rod in until its tip passes a branch gate or it jams.

        Jam: after first contact, a further `stall_feed` of fed length moves
        the tip by less than `stall_tip` (the probe buckles behind a stuck
        tip), or more than `max_after_contact` (default: carina distance
        + 1.5 mm) is fed without reaching a gate.

        push: segments fed per step. Values above 1 coarsen the quasi-static
        path (faster); they are only used for the coarse grid check and are
        not allowed with friction, whose material bookkeeping needs push = 1.
        """
        g = self.g
        if max_after_contact is None:
            # Room to slide along a parent wall all the way to a gate.
            max_after_contact = g.carina_distance() + 1500.0
        if start_length is None:
            start_length = self.free_flight_length() - 2 * self.ds
            if self.clamp == "lumen":
                start_length = g.upstream_length - 100.0
        start_length = max(start_length, 2 * self.ds)
        theta = self.initial_shape(start_length)
        theta = self.relax(theta)
        first = math.nan
        out = FeedResult("jam", math.nan, math.nan)
        if max_length is None:
            max_length = start_length + 4000.0
        step = 0
        tips = []
        if push > 1 and self.mu > 0:
            raise ValueError("push > 1 breaks the material identity used by friction")
        lag = max(int(round(stall_feed / (self.ds * push))), 1)
        while True:
            length = theta.size * self.ds
            r = self.nodes(theta)
            tip = r[-1]
            tips.append(tip.copy())
            if snapshot_every and step % snapshot_every == 0:
                out.shapes.append((length, r.copy()))
            sd_all = g.signed_distance(r[1:])
            out.max_violation = max(out.max_violation, float(np.max(self.h - sd_all)))
            touching = np.any(sd_all < self.h + 1e-6)
            if math.isnan(first) and touching and self.clamp == "exit":
                first = length
            branch = g.branch_of(tip)
            if branch:
                out.outcome, out.length = branch, length
                break
            stalled = (not math.isnan(first) and length - first > stall_feed
                       and len(tips) > lag
                       and np.linalg.norm(tip - tips[-1 - lag]) < stall_tip)
            if stalled or length >= max_length or (not math.isnan(first)
                                                   and length - first > max_after_contact):
                out.outcome, out.length = "jam", length
                break
            old_nodes = r
            # Rigid push predictor: `push` new segments leave the clamp.
            head = self.alpha + self.kappa * self.ds * (np.arange(push) + 0.5)
            theta = np.concatenate([head, theta])
            if self.mu > 0:
                theta = self.relax_with_friction(theta, old_nodes)
            else:
                theta = self.relax(theta)
            step += 1
        out.first_contact_length = first
        out.steps = step
        if snapshot_every:
            out.shapes.append((theta.size * self.ds, self.nodes(theta)))
        if self.clamp == "lumen":
            r = self.nodes(theta)
            k = np.searchsorted(r[:, 0], g.x_exit)
            k = min(max(k, 1), len(theta) - 1)
            out.exit_angle = float(theta[k - 1])
            w = (g.x_exit - r[k - 1, 0]) / (r[k, 0] - r[k - 1, 0])
            out.exit_offset = float(r[k - 1, 1] + w * (r[k, 1] - r[k - 1, 1]))
        return out

    def free_flight_length(self, s_max=8000.0, step=1.0):
        """Arc length at which the unloaded arc first comes within the envelope."""
        s = np.arange(step, s_max, step)
        p = free_arc(s, self.base[0], self.base[1], self.alpha, self.kappa)
        sd = self.g.signed_distance(p)
        hit = np.nonzero(sd <= self.h)[0]
        return float(s[hit[0]]) if hit.size else float(s_max)
