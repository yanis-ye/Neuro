"""Models for a clamped magnetic fiber that carries a lead (Research Plan B).

Dimensionless units throughout: arc length and positions in units of the free
length L, bending stiffness in units of B0 = E_f*I_f of the bare fiber, forces in
B0/L^2, distributed couples in B0/L^2, end couples in B0/L.

Three models:
  * linear closed forms of  b*theta'' - T*theta = -m,  theta(0)=0, theta'(1)=0
  * planar nonlinear elastica (scipy solve_bvp), hard-magnetic couple
  * batched 3D Kirchhoff rod by shooting (anisotropic section, dead tip load,
    hard-magnetic couple d3 x beta), used as the "truth" model
plus the composite-section calculation for fibers with embedded leads.
"""
import numpy as np
from scipy.integrate import solve_bvp

SMALL = 1e-4

# ---------------------------------------------------------------- linear model

def _split(v):
    v = np.atleast_1d(np.asarray(v, float))
    return v, np.abs(v) < SMALL, v >= SMALL, v <= -SMALL


def G(v):
    """y_tip * b / m  as a function of v = T/b (tension positive)."""
    v, z, p, n = _split(v)
    out = np.empty_like(v)
    out[z] = 1 / 3 - 2 * v[z] / 15 + 17 * v[z] ** 2 / 315
    lam = np.sqrt(v[p]); out[p] = (1 - np.tanh(lam) / lam) / v[p]
    mu = np.sqrt(-v[n]); out[n] = (1 - np.tan(mu) / mu) / v[n]
    return out


def H(v):
    """theta_tip * b / m."""
    v, z, p, n = _split(v)
    out = np.empty_like(v)
    out[z] = 1 / 2 - 5 * v[z] / 24 + 61 * v[z] ** 2 / 720
    lam = np.sqrt(v[p]); out[p] = (1 - 1 / np.cosh(lam)) / v[p]
    mu = np.sqrt(-v[n]); out[n] = (1 - 1 / np.cos(mu)) / v[n]
    return out


def K0(v):
    """Base curvature theta'(0) * b / m."""
    v, z, p, n = _split(v)
    out = np.empty_like(v)
    out[z] = 1 - v[z] / 3 + 2 * v[z] ** 2 / 15
    lam = np.sqrt(v[p]); out[p] = np.tanh(lam) / lam
    mu = np.sqrt(-v[n]); out[n] = np.tan(mu) / mu
    return out


def Y(s, v):
    """Lateral shape y(s) * b / m for scalar v, array s."""
    s = np.asarray(s, float)
    if abs(v) < SMALL:
        return (s**2 / 2 - s**3 / 6) + v * (s**4 / 24 - s**5 / 120 - s**2 / 6)
    if v > 0:
        lam = np.sqrt(v)
        return (s - (np.sinh(lam) - np.sinh(lam * (1 - s))) / (lam * np.cosh(lam))) / v
    mu = np.sqrt(-v)
    return (s - (np.sin(mu) - np.sin(mu * (1 - s))) / (mu * np.cos(mu))) / v


def THETA(s, v):
    """Slope theta(s) * b / m for scalar v, array s."""
    s = np.asarray(s, float)
    if abs(v) < SMALL:
        return (s - s**2 / 2) + v * (s**3 / 6 - s**4 / 24 - s / 3)
    if v > 0:
        lam = np.sqrt(v)
        return (1 - np.cosh(lam * (1 - s)) / np.cosh(lam)) / v
    mu = np.sqrt(-v)
    return (1 - np.cos(mu * (1 - s)) / np.cos(mu)) / v


V_BUCKLE = -np.pi**2 / 4  # first instability of the clamped-free column, T/b


# ------------------------------------------------------- planar nonlinear BVP

def planar(m, b=1.0, T=0.0, P=0.0, Ctip=0.0, phi=np.pi / 2, length=1.0,
           n=201, guess=None, tol=1e-9):
    """b th'' + P cos th - T sin th + m sin(phi - th) = 0 on [0, length].

    th(0)=0, x(0)=y(0)=0, b th'(length)=Ctip. Axis along x, lateral along y.
    m is the magnetic couple coefficient per length (hard magnetization along
    the tangent, field at angle phi from the initial axis). P is a dead lateral
    tip force, T a dead axial tip force (tension positive).
    Returns dict with s, theta, x, y and the solve_bvp status.
    """
    s = np.linspace(0, length, n)

    def f(s, y):
        th, k = y[0], y[1]
        dk = (T * np.sin(th) - P * np.cos(th) - m * np.sin(phi - th)) / b
        return np.vstack([k, dk, np.cos(th), np.sin(th)])

    def bc(ya, yb):
        return np.array([ya[0], ya[2], ya[3], yb[1] - Ctip / b])

    if guess is None:
        # linear solution on [0, length]: theta = (m l^2/b) THETA(s/l, v l^2)
        v = T / b
        mm = m * np.sin(phi)
        sig = s / length
        th0 = (mm * length**2 / b) * THETA(sig, v * length**2)
        y0 = (mm * length**3 / b) * Y(sig, v * length**2)
        th0 = th0 + (Ctip / b) * s + (P / b) * (length * s - s**2 / 2)
        y0 = y0 + (Ctip / b) * s**2 / 2 + (P / b) * (length * s**2 / 2 - s**3 / 6)
        k0 = np.gradient(th0, s)
        guess = np.vstack([th0, k0, s, y0])
    sol = solve_bvp(f, bc, s, guess, tol=tol, max_nodes=20000)
    yy = sol.sol(s)
    return dict(s=s, theta=yy[0], kappa=yy[1], x=yy[2], y=yy[3],
                ok=sol.status == 0, sol=sol)


# ----------------------------------------------------- 3D rod, batched shooter

def _hat(u):
    n = u.shape[0]
    H_ = np.zeros((n, 3, 3))
    H_[:, 0, 1], H_[:, 0, 2] = -u[:, 2], u[:, 1]
    H_[:, 1, 0], H_[:, 1, 2] = u[:, 2], -u[:, 0]
    H_[:, 2, 0], H_[:, 2, 1] = -u[:, 1], u[:, 0]
    return H_


def _rhs(r, R, mv, beta, F, Kinv):
    d3 = R[:, :, 2]
    ub = np.einsum('nij,nj->ni', Kinv, np.einsum('nji,nj->ni', R, mv))
    dR = np.einsum('nij,njk->nik', R, _hat(ub))
    dm = -np.cross(d3, F) - np.cross(d3, beta)
    return d3, dR, dm


def _integrate(m0, beta, F, Kinv, length, nsteps, rec_idx):
    n = m0.shape[0]
    h = length / nsteps
    r = np.zeros((n, 3)); R = np.tile(np.eye(3), (n, 1, 1)); mv = m0.copy()
    recs = {}
    if 0 in rec_idx:
        recs[0] = r.copy()
    for i in range(nsteps):
        k1 = _rhs(r, R, mv, beta, F, Kinv)
        k2 = _rhs(r + h / 2 * k1[0], R + h / 2 * k1[1], mv + h / 2 * k1[2], beta, F, Kinv)
        k3 = _rhs(r + h / 2 * k2[0], R + h / 2 * k2[1], mv + h / 2 * k2[2], beta, F, Kinv)
        k4 = _rhs(r + h * k3[0], R + h * k3[1], mv + h * k3[2], beta, F, Kinv)
        r = r + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        R = R + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        mv = mv + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        if (i + 1) in rec_idx:
            recs[i + 1] = r.copy()
    return r, R, mv, recs


def stiffness3d(b2, twist=None):
    """Material-frame 3x3 stiffness from the 2x2 displacement-plane matrix b2.

    b2 is the E-weighted second-moment tensor J/B0 in (x, y). Bending about
    d1 needs J_yy, about d2 needs J_xx: K_bend = [[Jyy, -Jxy], [-Jxy, Jxx]].
    Twist stiffness defaults to (2/3) of the mean bending stiffness
    (incompressible isotropic rod: GJ = EI/(1+nu) with nu = 1/2).
    """
    b2 = np.asarray(b2, float)
    if b2.ndim == 2:
        b2 = b2[None]
    n = b2.shape[0]
    K = np.zeros((n, 3, 3))
    K[:, 0, 0] = b2[:, 1, 1]; K[:, 1, 1] = b2[:, 0, 0]
    K[:, 0, 1] = K[:, 1, 0] = -b2[:, 0, 1]
    tw = (2 / 3) * 0.5 * (b2[:, 0, 0] + b2[:, 1, 1]) if twist is None else twist
    K[:, 2, 2] = tw
    return K


def rod3d(beta, F, K, length=1.0, Ctip=None, nsteps=128, markers=(),
          m0=None, tol=1e-11, maxit=40):
    """Clamped (base along +z) Kirchhoff rod; batched over cases.

    beta : (n,3) magnetic couple vector per length, couple = d3 x beta
           (beta = A_mag * M * B * L^2 / B0, field direction).
    F    : (n,3) dead tip force (axial tension = +z component).
    K    : (n,3,3) material-frame stiffness (see stiffness3d).
    Ctip : (n,3) applied end couple (default 0).
    markers : arc-length fractions (of `length`) at which to record positions.
    Returns dict(tip, d3tip, m0, markers{frac: (n,3)}, ok, resid).
    """
    beta = np.atleast_2d(np.asarray(beta, float))
    n = beta.shape[0]
    F = np.broadcast_to(np.asarray(F, float), (n, 3)).copy()
    K = np.broadcast_to(np.asarray(K, float), (n, 3, 3)).copy()
    Kinv = np.linalg.inv(K)
    Ct = np.zeros((n, 3)) if Ctip is None else np.broadcast_to(np.asarray(Ctip, float), (n, 3)).copy()
    rec_idx = {int(round(f * nsteps)): f for f in markers}
    for i in rec_idx:
        assert abs(i / nsteps - rec_idx[i]) < 1e-12, "marker must sit on a step"

    if m0 is None:
        # linear guess: base moment = ez x beta * g(v) + end couple + lateral force lever
        e_z = np.array([0, 0, 1.0])
        bmean = 0.5 * (K[:, 0, 0] + K[:, 1, 1])
        v = F[:, 2] / bmean
        g = K0(v * length**2)
        m0 = np.cross(e_z, beta) * length * g[:, None] + Ct
        m0 = m0 + np.cross(np.array([0, 0, length]), F) * np.array([1, 1, 0])
    m0 = np.array(m0, float)

    eps = 1e-7
    active = np.ones(n, bool)
    resid = np.full(n, np.inf)
    for it in range(maxit):
        idx = np.where(active)[0]
        if idx.size == 0:
            break
        na = idx.size
        M0 = np.concatenate([m0[idx]] + [m0[idx] + eps * np.eye(3)[j] for j in range(3)])
        rep = lambda a: np.concatenate([a[idx]] * 4)
        _, _, mv, _ = _integrate(M0, rep(beta), rep(F), rep(Kinv), length, nsteps, {})
        g0 = mv[:na] - Ct[idx]
        Jac = np.stack([(mv[(j + 1) * na:(j + 2) * na] - mv[:na]) / eps for j in range(3)], axis=2)
        res = np.linalg.norm(g0, axis=1)
        resid[idx] = res
        done = res < tol
        active[idx[done]] = False
        todo = ~done
        if not todo.any():
            break
        step = np.linalg.solve(Jac[todo], -g0[todo][..., None])[..., 0]
        # damp very large steps
        sn = np.linalg.norm(step, axis=1)
        scale = np.minimum(1.0, 0.5 / np.maximum(sn, 1e-30))
        m0[idx[todo]] += step * scale[:, None]
    r, R, mv, recs = _integrate(m0, beta, F, Kinv, length, nsteps, rec_idx)
    resid = np.linalg.norm(mv - Ct, axis=1)
    out = dict(tip=r, d3tip=R[:, :, 2], m0=m0, ok=resid < 1e-8, resid=resid,
               markers={rec_idx[i]: recs[i] for i in rec_idx})
    # base curvature (body frame at s=0, R=I)
    out['u0'] = np.einsum('nij,nj->ni', Kinv, m0)
    return out


# ------------------------------------------------------------ composite section

def section(Ef, leads=(), Rf=0.5, displaced=True):
    """Fiber of radius Rf (mm), modulus Ef, with embedded circular leads.

    leads: iterable of dicts {a: radius mm, E: modulus, r: offset mm, psi: azimuth rad}
    Returns dict with
      b      : 2x2 E-weighted second moment about the E-centroid / (Ef*If)
               (displacement-plane stiffness; tip compliance is b^-1 / 3)
      c      : E-centroid (mm)
      amag   : magnetic area fraction A_mag / A_f
      lead_d : list of lead-centre positions relative to the centroid (mm)
      lead_a : list of lead radii (mm)
      EA_rel : axial stiffness / (Ef*Af)
      rf2    : Rf^2 (mm^2), for the axial strain of a dead load
    """
    Af, If = np.pi * Rf**2, np.pi * Rf**4 / 4
    EA, Sx = Ef * Af, np.zeros(2)
    P = []
    for ld in leads:
        Al = np.pi * ld['a']**2
        p = ld['r'] * np.array([np.cos(ld['psi']), np.sin(ld['psi'])])
        EA += (ld['E'] - Ef) * Al
        Sx += (ld['E'] - Ef) * Al * p
        P.append(p)
    c = Sx / EA
    J = Ef * (If * np.eye(2) + Af * np.outer(c, c))
    for ld, p in zip(leads, P):
        Al, Il = np.pi * ld['a']**2, np.pi * ld['a']**4 / 4
        d = p - c
        J += (ld['E'] - Ef) * (Il * np.eye(2) + Al * np.outer(d, d))
    amag = 1 - sum(np.pi * ld['a']**2 for ld in leads) / Af if displaced else 1.0
    return dict(b=J / (Ef * If), c=c, amag=amag,
                lead_d=[p - c for p in P], lead_a=[ld['a'] for ld in leads],
                EA_rel=EA / (Ef * Af), rf2=Rf**2)


def principal(b2):
    """Principal stiffnesses (descending) and the angle of the stiff axis (rad)."""
    w, V = np.linalg.eigh(b2)
    i = np.argmax(w)
    ang = np.arctan2(V[1, i], V[0, i])
    ang = (ang + np.pi / 2) % np.pi - np.pi / 2
    return w[::-1], ang


def lead_strain(sec, u0, T, Lmm):
    """Peak axial strain in any lead at the clamp.

    u0 : body-frame base curvature (u1, u2[, u3]) in 1/L units (R(0)=I so the
         body frame equals the lab frame there). Strain at section point rho
         (relative to centroid) is u1*rho_y - u2*rho_x (divided by L).
    T  : dimensionless axial dead load; axial strain = T*B0/(L^2*EA)
         = T*(Rf^2/4)/(L^2*EA_rel).
    """
    u0 = np.atleast_2d(u0)
    ax = T * (sec['rf2'] / 4) / (Lmm**2 * sec['EA_rel'])
    best = np.zeros(u0.shape[0])
    for d, a in zip(sec['lead_d'], sec['lead_a']):
        eps_c = (u0[:, 0] * d[1] - u0[:, 1] * d[0]) / Lmm
        kap = np.hypot(u0[:, 0], u0[:, 1]) / Lmm
        e = np.maximum(np.abs(eps_c + ax + a * kap), np.abs(eps_c + ax - a * kap))
        best = np.maximum(best, e)
    return best
