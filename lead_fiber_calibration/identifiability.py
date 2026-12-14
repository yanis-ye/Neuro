"""Which readouts can tell stiffening from axial load? (Plan B, step 1)

Planar case as in the plan: base clamped, lead in the principal bending plane,
no lateral distributed load. The nonlinear rod (hard-magnetic couple, dead axial
load) is the truth; readouts depend only on u = m/b and v = T/b, so without an
independent couple calibration only (u, v) are identifiable. With the couple
calibrated, (b, T) follow.

Readout sets (each number is one image; sigma_p per coordinate, sigma_th per angle):
  R1   tip lateral position
  R1x  + tip axial position (same image)
  R1a  + tip at a 1.5x field (same direction)
  R2   + tip tangent angle
  R3s  + one body marker at s = 0.25, 0.50 or 0.75
  R4   + tip at a second free length 0.75 L, same field
  R4f  + tip at 0.75 L with the field raised by 1/0.75^3 (field ratio known)
  R5   + marker 0.5 L + tip at 0.75 L, raised field
Outputs: CRLB of v and T, min singular value of the noise-normalized sensitivity,
and the separation d' between a 12% stiffer fiber and an unstiffened fiber under
the tension that gives the same small-field tip compliance.
"""
import itertools
import numpy as np
from scipy.optimize import brentq
from rod import G, rod3d, stiffness3d
from common import LUM, dump

KAPPA = 0.75
AMP2 = 1.5
H_FD = 1e-4
K_ISO = stiffness3d(np.eye(2))

READOUTS = ['tipY', 'tipX', 'tipY_amp', 'tipAng', 'mk25', 'mk50', 'mk75', 'tipY_k', 'tipY_kf']
SETS = {
    'R1': ['tipY'],
    'R1x': ['tipY', 'tipX'],
    'R1a': ['tipY', 'tipY_amp'],
    'R2': ['tipY', 'tipAng'],
    'R3_025': ['tipY', 'mk25'],
    'R3_050': ['tipY', 'mk50'],
    'R3_075': ['tipY', 'mk75'],
    'R4': ['tipY', 'tipY_k'],
    'R4f': ['tipY', 'tipY_kf'],
    'R5': ['tipY', 'mk50', 'tipY_kf'],
}


def readouts(u, v):
    """All readouts (positions in units of L, angle in rad) for arrays u, v."""
    u = np.atleast_1d(u); v = np.atleast_1d(v); n = u.size
    z = np.zeros(n)
    beta = lambda f: np.c_[f * u, z, z]
    F = np.c_[z, z, v]
    K = np.broadcast_to(K_ISO, (n, 3, 3))
    full = rod3d(beta(1.0), F, K, markers=(0.25, 0.5, 0.75))
    amp = rod3d(beta(AMP2), F, K)
    sk = rod3d(beta(1.0), F, K, length=KAPPA)
    skf = rod3d(beta(1 / KAPPA**3), F, K, length=KAPPA)
    assert all(o['ok'].all() for o in (full, amp, sk, skf))
    d3 = full['d3tip']
    return dict(tipY=full['tip'][:, 0], tipX=full['tip'][:, 2], tipY_amp=amp['tip'][:, 0],
                tipAng=np.arctan2(d3[:, 0], d3[:, 2]),
                mk25=full['markers'][0.25][:, 0], mk50=full['markers'][0.5][:, 0],
                mk75=full['markers'][0.75][:, 0],
                tipY_k=sk['tip'][:, 0], tipY_kf=skf['tip'][:, 0])


def u_for(v, ytip=0.2):
    return brentq(lambda u: readouts(u, v)['tipY'][0] - ytip, 0.05, 3.0, xtol=1e-12)


def sigmas(names, sp_um, sth_deg):
    return np.array([np.deg2rad(sth_deg) if n == 'tipAng' else sp_um / LUM for n in names])


def main():
    V0 = [-0.4, -0.2, 0.0, 0.2, 0.4]
    SP = [1.0, 2.0, 5.0, 10.0, 20.0]
    STH = [0.25, 0.5, 1.0]
    # sensitivities at each base point (batched finite differences)
    base = {}
    for v0 in V0:
        u0 = u_for(v0)
        uu = np.array([u0, u0 * np.exp(H_FD), u0 * np.exp(-H_FD), u0, u0])
        vv = np.array([v0, v0, v0, v0 + H_FD, v0 - H_FD])
        r = readouts(uu, vv)
        Jm = {k: np.array([(r[k][1] - r[k][2]) / (2 * H_FD), (r[k][3] - r[k][4]) / (2 * H_FD)])
              for k in READOUTS}
        base[v0] = dict(u0=u0, J=Jm, r0={k: r[k][0] for k in READOUTS})

    rows = []
    for v0, (sname, names), sp, sth in itertools.product(V0, SETS.items(), SP, STH):
        if 'tipAng' not in names and sth != 0.5:
            continue
        b = base[v0]
        J = np.array([b['J'][k] for k in names])            # d readout / d(ln u, v)
        S = sigmas(names, sp, sth)
        Jn = J / S[:, None]
        sv = np.linalg.svd(Jn, compute_uv=False)
        smin = sv[-1] if len(sv) >= 2 else 0.0
        F = Jn.T @ Jn
        # m known: parameters (ln b, T) with b = 1 at the base point -> T = v
        # d/d ln b = -d/d ln u - v d/dv ;  d/dT = d/dv
        A = np.array([[-1.0, 0.0], [-v0, 1.0]])               # columns: ln b, T
        Jbt = Jn @ A
        Fbt = Jbt.T @ Jbt
        cond = np.linalg.cond(F) if smin > 0 else np.inf
        if smin > 1e-12 and cond < 1e14:
            C = np.linalg.inv(F); Cbt = np.linalg.inv(Fbt)
            sv_v, sv_lu = np.sqrt(C[1, 1]), np.sqrt(C[0, 0])
            s_T, s_lb = np.sqrt(Cbt[1, 1]), np.sqrt(Cbt[0, 0])
        else:
            sv_v = sv_lu = s_T = s_lb = np.inf
        rows.append(dict(set=sname, readouts='+'.join(names), v0=v0, sigma_p_um=sp,
                         sigma_theta_deg=sth if 'tipAng' in names else None,
                         sigma_min=float(smin), sigma_v=float(sv_v), sigma_lnu=float(sv_lu),
                         sigma_T_m_known=float(s_T), sigma_lnb_m_known=float(s_lb),
                         half95_v=float(1.96 * sv_v)))

    # d' between H1 (b = 1.12, T = 0) and H2 (b = 1, T = T2), same small-field compliance,
    # same calibrated field chosen so H1's tip is at 1.3 mm.
    b1 = 1.12
    T2 = brentq(lambda T: G(T)[0] - G(0.0)[0] / b1, 0.0, 2.0, xtol=1e-14)
    m1 = u_for(0.0) * b1
    r1 = readouts(m1 / b1, 0.0)
    r2 = readouts(m1 / 1.0, T2)
    dif = {k: float(r2[k][0] - r1[k][0]) for k in READOUTS}
    dprime = []
    for (sname, names), sp, sth in itertools.product(SETS.items(), SP, STH):
        if 'tipAng' not in names and sth != 0.5:
            continue
        S = sigmas(names, sp, sth)
        d = np.array([dif[k] for k in names]) / S
        dprime.append(dict(set=sname, sigma_p_um=sp, sigma_theta_deg=sth if 'tipAng' in names else None,
                           dprime=float(np.linalg.norm(d))))
    # position noise at which d' = 2 (position-only sets; d' scales as 1/sigma_p)
    need = {}
    for sname, names in SETS.items():
        if 'tipAng' in names:
            continue
        d10 = [r['dprime'] for r in dprime if r['set'] == sname and r['sigma_p_um'] == 10.0][0]
        need[sname] = float(10.0 * d10 / 2.0)
    ang_need = float(abs(np.rad2deg(dif['tipAng'])) / 2.0)

    # Monte Carlo check of the CRLB for two sets at v0 = 0, sigma_p = 10 um
    rng = np.random.default_rng(7)
    mc = []
    for sname, sp_mc in (('R3_050', 2.0), ('R4f', 10.0), ('R5', 10.0)):
        names = SETS[sname]
        v0 = 0.0; u0 = base[v0]['u0']
        y0 = np.array([base[v0]['r0'][k] for k in names])
        S = sigmas(names, sp_mc, 0.5)
        ntr = 300
        Y = y0[None] + rng.normal(size=(ntr, len(names))) * S
        p = np.tile([np.log(u0), v0], (ntr, 1))
        for it in range(6):
            uu = np.concatenate([np.exp(p[:, 0]), np.exp(p[:, 0] + H_FD), np.exp(p[:, 0]), ])
            vv = np.concatenate([p[:, 1], p[:, 1], p[:, 1] + H_FD])
            r = readouts(uu, vv)
            R = np.stack([r[k] for k in names], 1)
            f0, fu, fv = R[:ntr], R[ntr:2 * ntr], R[2 * ntr:]
            J = np.stack([(fu - f0) / H_FD, (fv - f0) / H_FD], 2) / S[None, :, None]
            res = (Y - f0) / S[None]
            step = np.array([np.linalg.lstsq(J[i], res[i], rcond=None)[0] for i in range(ntr)])
            p = p + step
            p[:, 1] = np.clip(p[:, 1], -2.0, 3.0)
        crlb = [r_ for r_ in rows if r_['set'] == sname and r_['v0'] == 0.0 and r_['sigma_p_um'] == sp_mc
                and (r_['sigma_theta_deg'] in (None, 0.5))][0]['sigma_v']
        mc.append(dict(set=sname, sigma_p_um=sp_mc, trials=ntr, sd_v_fit=float(np.std(p[:, 1])),
                       mean_v_fit=float(np.mean(p[:, 1])), crlb_sigma_v=crlb))

    res = dict(kappa=KAPPA, amp2=AMP2, operating_tip_over_L=0.2,
               base_points={str(v0): dict(u0=base[v0]['u0']) for v0 in V0},
               rows=rows,
               contrast=dict(H1=dict(b=b1, T=0.0), H2=dict(b=1.0, T=float(T2)), readout_diff_um_or_deg={
                   k: (np.rad2deg(dif[k]) if k == 'tipAng' else dif[k] * LUM) for k in READOUTS}),
               dprime=dprime, sigma_p_needed_for_dprime2_um=need,
               sigma_theta_needed_for_dprime2_deg=ang_need, monte_carlo=mc)
    dump('identifiability.json', res)
    # csv of the main table
    import csv, os
    from common import RESULTS
    with open(os.path.join(RESULTS, 'identifiability.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return res


if __name__ == '__main__':
    res = main()
    print('contrast diffs:', res['contrast'])
    print('sigma_p needed for d\'=2:', res['sigma_p_needed_for_dprime2_um'])
    print('sigma_theta needed for d\'=2 (deg):', res['sigma_theta_needed_for_dprime2_deg'])
    print('MC:', res['monte_carlo'])
    for r in res['rows']:
        if r['v0'] in (0.0, 0.4, -0.4) and r['sigma_p_um'] in (2.0, 10.0) and r['sigma_theta_deg'] in (None, 0.5):
            print(f"{r['set']:7s} v0={r['v0']:+.1f} sp={r['sigma_p_um']:4.0f}  smin={r['sigma_min']:9.3f}  "
                  f"2sig_v={2*r['sigma_v']:8.3f}  2sig_T(m known)={2*r['sigma_T_m_known']:8.3f}")
