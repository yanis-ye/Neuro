"""Plan B step 03: held-out tests of frozen calibration schemes.

Truth model: 3D rod with the eccentric lead (0.35 mm, 100 um, see common.py).
One-factor-at-a-time runs first, then a held-out set in which lead azimuth, lead
modulus, fiber modulus, axial load and a lateral tip force change together, and
half the specimens carry the axial load along the lead instead of the centroid
(the plan has not measured the lead's pull). A second set adds a load jump
after calibration.

Schemes (all frozen after calibration unless stated):
  S0   bare command
  S1   section-matrix correction from the nominal section, true lead azimuth,
       assumes T = 0 (the plan's current correction)
  S1r  S1 scaled by the minimax gain over T in [-0.4, 0.4] (robust model-based)
  S2   compliance measured under the calibration load: +-x and +-y fields at
       the operating strength, 4 tip images, offset from their mean
  S2s  as S2 with fields at 1/4 strength (small-field calibration)
  S2r  as S2 plus one refinement image: apply the command at the calibration
       load, image the tip, correct once with the measured compliance
  S3   (jump set) S2r scaled by the oracle minimax gain over the jump range,
       i.e. the best any frozen command could do knowing b and T exactly
  S4   (jump set) S2r, then online re-estimation: one (or two) tip images at the
       new load, command corrected with the calibration compliance
Noise: 10 um per tip coordinate per image.
"""
import csv
import os
import numpy as np
from rod import G, lead_strain
from common import (LMM, LUM, TARGET, EF_NOM, EL_NOM, PSI_NOM, RE_NOM, layout, respond,
                    m_bare, commands_model, RESULTS, dump)
from sections_commands import minimax_command

N = 400
SIG = 10.0 / LUM
PMAX = 0.03          # lateral dead tip force, B0/L^2 (tip offset up to ~0.01 L = 65 um)
CAP = 1.25           # assumed field cap, x bare command
JUMP = 0.2


def specimens(rng, n, jump):
    psi = rng.uniform(0, 2 * np.pi, n)
    El = EL_NOM * np.exp(rng.uniform(np.log(0.5), np.log(2.0), n))
    Ef = EF_NOM * np.exp(rng.uniform(np.log(0.9), np.log(1.1), n))
    if jump:
        Tc = rng.uniform(-0.3, 0.3, n); dT = rng.uniform(-JUMP, JUMP, n)
    else:
        Tc = rng.uniform(-0.4, 0.4, n); dT = np.zeros(n)
    Pm = rng.uniform(0, PMAX, n); Pa = rng.uniform(0, 2 * np.pi, n)
    P = np.c_[Pm * np.cos(Pa), Pm * np.sin(Pa)]
    pull = rng.random(n) < 0.5
    return build(psi, El, Ef, Tc, Tc + dT, P, pull)


def build(psi, El, Ef, Tc, Tu, P, pull):
    n = len(psi)
    secs = [layout('eccentric', Ef=Ef[i], El=El[i], psi=psi[i]) for i in range(n)]
    nom = [layout('eccentric', psi=psi[i]) for i in range(n)]
    return dict(n=n, psi=psi, El=El, Ef=Ef, Tc=np.asarray(Tc, float), Tu=np.asarray(Tu, float),
                P=np.asarray(P, float), pull=np.asarray(pull, bool),
                b=np.array([s['b'] for s in secs]), amag=np.array([s['amag'] for s in secs]),
                d=np.array([s['lead_d'][0] for s in secs]), secs=secs,
                b_nom=np.array([s['b'] for s in nom]), amag_nom=np.array([s['amag'] for s in nom]))


def resp(S, cmds, T, idx=None):
    idx = np.arange(S['n']) if idx is None else idx
    T = np.broadcast_to(T, (len(idx),))
    d3 = np.c_[S['d'][idx] / LMM, np.zeros(len(idx))]
    Ct = np.cross(d3, np.c_[np.zeros(len(idx)), np.zeros(len(idx)), T]) * S['pull'][idx, None]
    return respond(cmds, S['b'][idx], S['amag'][idx], T, P=S['P'][idx], Ctip=Ct)


def err_um(o):
    return np.linalg.norm(o['tip'][:, :2] - TARGET, axis=1) * LUM


def calibrate(S, rng, scale=1.0, noise=True):
    """Measured compliance under the calibration load (S2 / S2s)."""
    n = S['n']
    c1 = np.einsum('nij,j->ni', S['b_nom'], [m_bare(), 0.0]) / S['amag_nom'][:, None]
    B = scale * np.linalg.norm(c1, axis=1)
    cal = np.concatenate([np.c_[B, 0 * B], np.c_[-B, 0 * B], np.c_[0 * B, B], np.c_[0 * B, -B]])
    Sx = {k: (np.concatenate([v] * 4) if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v)
          for k, v in S.items()}
    Sx['n'] = 4 * n
    o = resp(Sx, cal, np.concatenate([S['Tc']] * 4))
    tips = o['tip'][:, :2].reshape(4, n, 2)
    if noise:
        tips = tips + rng.normal(size=tips.shape) * SIG
    C = np.stack([(tips[0] - tips[1]) / 2, (tips[2] - tips[3]) / 2], 2) / B[:, None, None]
    off = tips.mean(0)
    cmd = np.linalg.solve(C, (TARGET - off)[..., None])[..., 0]
    # one refinement image at the calibration load
    o2 = resp(S, cmd, S['Tc'])
    y = o2['tip'][:, :2] + (rng.normal(size=(n, 2)) * SIG if noise else 0.0)
    cmd_r = cmd + np.linalg.solve(C, (TARGET - y)[..., None])[..., 0]
    return cmd, C, o['ok'].reshape(4, n).all(0) & o2['ok'], cmd_r


def schemes(S, rng, k_nom, jump):
    n = S['n']
    out, ok = {}, np.ones(n, bool)
    c0 = np.tile([m_bare(), 0.0], (n, 1))
    c1 = np.einsum('nij,j->ni', S['b_nom'], [m_bare(), 0.0]) / S['amag_nom'][:, None]
    cmds = {'S0': c0, 'S1': c1, 'S1r': k_nom * c1}
    c2, C2, ok2, c2r = calibrate(S, rng, 1.0)
    c2s, _, ok2s, _ = calibrate(S, rng, 0.25)
    cmds['S2s'] = c2s; cmds['S2'] = c2; cmds['S2r'] = c2r
    ok &= ok2 & ok2s
    if jump:
        bm = np.trace(S['b'], axis1=1, axis2=2) / 2
        A = lambda T: G(T / bm) / G(S['Tc'] / bm)
        k = 2 / (A(S['Tc'] - JUMP) + A(S['Tc'] + JUMP))
        cmds['S3'] = k[:, None] * c2r
    for name, c in cmds.items():
        o = resp(S, c, S['Tu'])
        ok &= o['ok']
        out[name] = dict(err=err_um(o), field=np.linalg.norm(c, axis=1) / m_bare(), o=o)
    if jump:
        c = c2r.copy()
        for step in (1, 2):
            o = resp(S, c, S['Tu'])
            y = o['tip'][:, :2] + rng.normal(size=(n, 2)) * SIG
            c = c + np.linalg.solve(C2, (TARGET - y)[..., None])[..., 0]
            o2 = resp(S, c, S['Tu'])
            ok &= o2['ok']
            out[f'S4_{step}'] = dict(err=err_um(o2), field=np.linalg.norm(c, axis=1) / m_bare(), o=o2)
    # peak lead strain at the clamp under each command
    for name, r in out.items():
        r['strain_pct'] = np.array([lead_strain(S['secs'][i], r['o']['u0'][i:i + 1], S['Tu'][i], LMM)[0]
                                    for i in range(n)]) * 100
    return out, ok


def summary(out):
    rows = {}
    for name, r in out.items():
        e = r['err']
        rows[name] = dict(max_um=float(e.max()), p95_um=float(np.percentile(e, 95)), median_um=float(np.median(e)),
                          field_max=float(r['field'].max()), frac_over_cap=float(np.mean(r['field'] > CAP)),
                          strain_max_pct=float(r['strain_pct'].max()))
    return rows


def ofat(k_nom):
    """One factor at a time, from the nominal specimen; noise-free calibration."""
    rng = np.random.default_rng(0)
    base = dict(psi=PSI_NOM, El=EL_NOM, Ef=EF_NOM, T=0.0, P=(0.0, 0.0), pull=False)
    cases = []
    for a in (0, 22.5, 45, 67.5, 90, 135):
        cases.append(('lead azimuth (deg)', a, dict(base, psi=np.deg2rad(a))))
    for f in (0.5, 2.0):
        cases.append(('lead modulus (x)', f, dict(base, El=EL_NOM * f)))
    for f in (0.8, 1.25):
        cases.append(('fiber modulus (x)', f, dict(base, Ef=EF_NOM * f)))
    for T in (-0.4, -0.2, 0.2, 0.4):
        cases.append(('axial load T', T, dict(base, T=T)))
    for a in (0, 90, 180, 270):
        cases.append(('lateral tip force 0.03, dir (deg)', a,
                      dict(base, P=(PMAX * np.cos(np.deg2rad(a)), PMAX * np.sin(np.deg2rad(a))))))
    for T in (-0.4, 0.4):
        cases.append(('load along the lead, T', T, dict(base, T=T, pull=True)))
    n = len(cases)
    S = build(np.array([c[2]['psi'] for c in cases]), np.array([c[2]['El'] for c in cases]),
              np.array([c[2]['Ef'] for c in cases]), np.array([c[2]['T'] for c in cases]),
              np.array([c[2]['T'] for c in cases]), np.array([c[2]['P'] for c in cases]),
              np.array([c[2]['pull'] for c in cases]))
    c0 = np.tile([m_bare(), 0.0], (n, 1))
    c1 = np.einsum('nij,j->ni', S['b_nom'], [m_bare(), 0.0]) / S['amag_nom'][:, None]
    c2, _, _, c2r = calibrate(S, rng, 1.0, noise=False)
    c2s, _, _, _ = calibrate(S, rng, 0.25, noise=False)
    res = {k: err_um(resp(S, c, S['Tu'])) for k, c in
           (('S0', c0), ('S1', c1), ('S1r', k_nom * c1), ('S2s', c2s), ('S2', c2), ('S2r', c2r))}
    return [dict(factor=c[0], value=c[1], **{k: float(res[k][i]) for k in res}) for i, c in enumerate(cases)]


def main():
    sec = layout('eccentric')
    c3, _ = minimax_command(sec, -0.4, 0.4, n=17, full2d=False)
    k_nom = float(np.linalg.norm(c3) / np.linalg.norm(commands_model(sec)['K2']))
    of = ofat(k_nom)
    rng = np.random.default_rng(2026)
    res = {}
    for group, jump in (('no_jump', False), ('jump', True)):
        S = specimens(rng, N, jump)
        out, ok = schemes(S, rng, k_nom, jump)
        res[group] = dict(summary=summary(out), solved=int(ok.sum()), n=N)
        # breakdown by where the axial load acts
        res[group]['by_load_line'] = {
            lab: {name: float(np.max(r['err'][msk])) for name, r in out.items()}
            for lab, msk in (('centroid', ~S['pull']), ('along_lead', S['pull']))}
        with open(os.path.join(RESULTS, f'heldout_{group}.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            names = list(out)
            w.writerow(['psi_deg', 'El_kPa', 'Ef_kPa', 'T_cal', 'T_use', 'Px', 'Py', 'load_along_lead']
                       + [f'{k}_err_um' for k in names])
            for i in range(N):
                w.writerow([f'{np.rad2deg(S["psi"][i]):.2f}', f'{S["El"][i]:.1f}', f'{S["Ef"][i]:.2f}',
                            f'{S["Tc"][i]:.4f}', f'{S["Tu"][i]:.4f}', f'{S["P"][i, 0]:.5f}', f'{S["P"][i, 1]:.5f}',
                            int(S['pull'][i])] + [f'{out[k]["err"][i]:.3f}' for k in names])
    dump('heldout.json', dict(n=N, noise_um=10.0, lateral_force_max=PMAX, jump=JUMP, field_cap=CAP,
                              k_nominal_minimax=k_nom, ofat=of, groups=res))
    return of, res


if __name__ == '__main__':
    of, res = main()
    for r in of:
        print(r)
    for g, r in res.items():
        print(g, 'solved', r['solved'], '/', r['n'])
        for k, v in r['summary'].items():
            print(f'   {k:6s}', {kk: round(vv, 3) for kk, vv in v.items()})
        print('   by load line', r['by_load_line'])
