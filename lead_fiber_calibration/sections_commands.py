"""Plan B steps 01 and 02: structural controls and frozen commands.

01  Central single lead, eccentric single lead and an equal-area symmetric pair:
    section stiffness, principal axes, centroid shift, magnetic area, lead strain,
    and how well two orthogonal +-field pairs locate the principal axes.
02  Frozen commands K0 bare, K1 magnetic-area, K2 section-matrix (assumes T = 0),
    K3 minimax over the allowed load range, K4 compliance measured under the load,
    error against axial load, and the error / lead-strain trade-off.
"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from rod import principal, lead_strain, G
from common import (LMM, LUM, TARGET, EF_NOM, RE_NOM, PSI_NOM, T_PLAN, layout, respond,
                    m_bare, commands_model, lateral_error_um, dump)

FIELD_CAP = 1.25  # x bare command; assumed, the plan gives no value
T_RANGE = (-0.4, 0.4)


def solve_command(b2, amag, T, P=None, guess=None, tol=1e-12):
    """Exact field command that puts the tip on TARGET (batched Newton)."""
    T = np.atleast_1d(np.asarray(T, float)); n = T.size
    b2 = np.broadcast_to(b2, (n, 2, 2)); amag = np.broadcast_to(amag, (n,))
    x = np.tile([m_bare(), 0.0], (n, 1)) if guess is None else np.array(np.broadcast_to(guess, (n, 2)), float)
    h = 1e-7
    for _ in range(30):
        X = np.concatenate([x, x + [h, 0], x + [0, h]])
        o = respond(X, np.concatenate([b2] * 3), np.concatenate([amag] * 3), np.concatenate([T] * 3),
                    P=None if P is None else np.concatenate([np.broadcast_to(P, (n, 2))] * 3))
        tip = o['tip'][:, :2]
        r = tip[:n] - TARGET
        if np.abs(r).max() < tol:
            break
        J = np.stack([(tip[n:2 * n] - tip[:n]) / h, (tip[2 * n:] - tip[:n]) / h], 2)
        x = x - np.linalg.solve(J, r[..., None])[..., 0]
    return x


def worst_error(cmd, sec, Ts):
    o = respond(np.tile(cmd, (len(Ts), 1)), sec['b'], sec['amag'], np.asarray(Ts))
    return lateral_error_um(o)


def minimax_command(sec, lo, hi, n=17, start=None, full2d=True):
    Ts = np.linspace(lo, hi, n)
    c2 = commands_model(sec)['K2'] if start is None else start
    # 1) best scalar gain on the K2 direction
    f1 = lambda k: worst_error(k * c2, sec, Ts).max()
    k = minimize_scalar(f1, bounds=(0.7, 1.3), method='bounded', options=dict(xatol=1e-7)).x
    cmd = k * c2
    if full2d:
        f2 = lambda x: worst_error(x, sec, Ts).max()
        r = minimize(f2, cmd, method='Nelder-Mead', options=dict(xatol=1e-8, fatol=1e-6, maxiter=400))
        if r.fun < f1(k):
            cmd = r.x
    return cmd, worst_error(cmd, sec, Ts).max()


def peak_strain_pct(sec, cmds, Ts):
    """Peak lead strain (%) at the clamp for per-load commands (n,2) at loads Ts."""
    Ts = np.atleast_1d(Ts)
    o = respond(np.atleast_2d(cmds), sec['b'], sec['amag'], Ts)
    if not sec['lead_d']:
        return 0.0
    return float(np.max([lead_strain(sec, o['u0'][i:i + 1], Ts[i], LMM)[0] for i in range(len(Ts))]) * 100)


def part01():
    res = {}
    names = ['bare', 'central', 'eccentric', 'double']
    Ts = np.array([-0.4, 0.0, 0.4])
    for nm in names:
        sec = layout(nm)
        w, ang = principal(sec['b'])
        cmds = solve_command(sec['b'], sec['amag'], Ts)
        fields = np.linalg.norm(cmds, axis=1) / m_bare()
        strain = 0.0
        if sec['lead_d']:
            o = respond(cmds, sec['b'], sec['amag'], Ts)
            strain = float(max(lead_strain(sec, o['u0'][i:i + 1], Ts[i], LMM)[0] for i in range(3)) * 100)
        # zero-field tip offset if the axial load acts along the lead (eccentric pull)
        pull = {}
        if sec['lead_d']:
            for T in (-0.4, 0.4):
                Ct = sum(np.cross(np.r_[d / LMM, 0], [0, 0, T / len(sec['lead_d'])]) for d in sec['lead_d'])
                o = respond([[0.0, 0.0]], sec['b'], sec['amag'], T, Ctip=Ct[None])
                pull[f'{T:+.1f}'] = float(np.linalg.norm(o['tip'][0, :2]) * LUM)
        res[nm] = dict(b=sec['b'], b_principal=w, stiff_axis_deg=float(np.rad2deg(ang)),
                       anisotropy=float((w[0] - w[1]) / w.mean()), centroid_um=float(np.linalg.norm(sec['c']) * 1000),
                       amag=sec['amag'], exact_field_over_bare={f'{T:+.1f}': float(f) for T, f in zip(Ts, fields)},
                       direction_change_deg={f'{T:+.1f}': float(np.rad2deg(np.arctan2(c[1], c[0]))) for T, c in zip(Ts, cmds)},
                       peak_lead_strain_pct=strain, zero_field_offset_if_lead_pulls_um=pull)

    # principal-axis identification from +-x and +-y fields, tip x and y kept
    rng = np.random.default_rng(11)
    ident = []
    for nm, r_e in [('central', 0.0), ('eccentric', 0.1), ('eccentric', 0.2), ('eccentric', 0.3),
                    ('eccentric', RE_NOM), ('eccentric', 0.45), ('double', RE_NOM)]:
        sec = layout(nm, r=r_e) if nm != 'central' else layout('central')
        w, ang = principal(sec['b'])
        aniso = (w[0] - w[1]) / w.mean()
        for amp_name, amp in (('small', 0.25), ('operating', 1.0)):
            B = amp * m_bare()
            cmds = np.array([[B, 0], [-B, 0], [0, B], [0, -B]])
            o = respond(cmds, sec['b'], sec['amag'], 0.0)
            tips = o['tip'][:, :2] * LUM
            oop = float(abs(tips[0, 1]))  # out-of-plane (y) displacement under the x field
            for sp in (2.0, 5.0, 10.0):
                ntr = 4000
                noisy = tips[None] + rng.normal(size=(ntr, 4, 2)) * sp
                C = np.stack([(noisy[:, 0] - noisy[:, 1]) / 2, (noisy[:, 2] - noisy[:, 3]) / 2], 2)  # columns
                Cs = 0.5 * (C + np.transpose(C, (0, 2, 1)))
                # stiff axis = eigenvector of the smallest compliance
                wv, V = np.linalg.eigh(Cs)
                est = np.arctan2(V[:, 1, 0], V[:, 0, 0])
                d = (est - ang + np.pi / 2) % np.pi - np.pi / 2
                ident.append(dict(layout=nm, r_e_mm=r_e, anisotropy=float(aniso), field=amp_name,
                                  tip_um=float(np.linalg.norm(tips[0])), out_of_plane_um=oop, sigma_p_um=sp,
                                  rms_axis_error_deg=float(np.rad2deg(np.sqrt(np.mean(d**2)))),
                                  p95_axis_error_deg=float(np.rad2deg(np.percentile(np.abs(d), 95)))))
    return res, ident


def part02():
    sec = layout('eccentric')
    cm = commands_model(sec)
    Tgrid = np.round(np.linspace(-0.5, 0.5, 41), 6)
    K3, k3w = minimax_command(sec, *T_RANGE)
    K3g, k3gw = minimax_command(sec, *T_RANGE, full2d=False)
    curves = {}
    for k, c in list(cm.items()) + [('K3', K3)]:
        curves[k] = worst_error(c, sec, Tgrid)
    # K4: compliance measured under the actual load. Noise-free it is exact; with
    # 10 um per reading and four readings at the operating field it scatters by:
    exact = solve_command(sec['b'], sec['amag'], Tgrid)
    rng = np.random.default_rng(3)
    k4_noise = []
    for i in (0, 20, 40):
        T = Tgrid[i]; B = np.linalg.norm(exact[i])
        cal = np.array([[B, 0], [-B, 0], [0, B], [0, -B]])
        tips = respond(cal, sec['b'], sec['amag'], T)['tip'][:, :2]
        ntr = 400
        noisy = tips[None] + rng.normal(size=(ntr, 4, 2)) * (10.0 / LUM)
        C = np.stack([(noisy[:, 0] - noisy[:, 1]) / 2, (noisy[:, 2] - noisy[:, 3]) / 2], 2) / B
        off = noisy.mean(1)
        cmd = np.linalg.solve(C, (TARGET - off)[..., None])[..., 0]
        e = lateral_error_um(respond(cmd, sec['b'], sec['amag'], T))
        k4_noise.append(dict(T=float(T), median_um=float(np.median(e)), p95_um=float(np.percentile(e, 95)),
                             max_um=float(e.max())))
    # worst case inside [-w, w] for minimax commands (what identifying T buys)
    width = []
    for w in (0.05, 0.1, 0.142, 0.2, 0.235, 0.3, 0.4):
        c, we = minimax_command(sec, -w, w, n=11, full2d=False)
        width.append(dict(half_width=w, worst_um=float(we), gain_over_K2=float(np.linalg.norm(c) / np.linalg.norm(cm['K2']))))
    # error / lead-strain trade-off at the same field cap
    trade = []
    Tw = np.linspace(*T_RANGE, 9)
    for nm, rs in (('central', [0.0]), ('eccentric', [0.1, 0.2, 0.3, 0.35, 0.4, 0.45]),
                   ('double', [0.1, 0.2, 0.3, 0.35, 0.4, 0.45])):
        for r_e in rs:
            s_ = layout(nm, r=r_e) if nm != 'central' else layout('central')
            c2 = commands_model(s_)['K2']
            c3, w3 = minimax_command(s_, *T_RANGE, n=9, full2d=False)
            ex = solve_command(s_['b'], s_['amag'], Tw)
            trade.append(dict(layout=nm, r_e_mm=r_e,
                              K2_worst_um=float(worst_error(c2, s_, Tw).max()), K3_worst_um=float(w3),
                              K2_T0_um=float(worst_error(c2, s_, [0.0])[0]),
                              peak_lead_strain_pct=peak_strain_pct(s_, ex, Tw),
                              K3_field_over_bare=float(np.linalg.norm(c3) / m_bare()),
                              K4_max_field_over_bare=float(np.linalg.norm(ex, axis=1).max() / m_bare())))
    return dict(T=Tgrid, curves=curves, K3=K3, K3_worst_um=k3w, K3_gain_only_worst_um=k3gw,
                K3_field_over_bare=float(np.linalg.norm(K3) / m_bare()),
                K3_dir_deg=float(np.rad2deg(np.arctan2(K3[1], K3[0]))),
                K2_dir_deg=float(np.rad2deg(np.arctan2(cm['K2'][1], cm['K2'][0]))),
                commands={k: v for k, v in cm.items()}, exact_field_over_bare=np.linalg.norm(exact, axis=1) / m_bare(),
                K4_noise=k4_noise, minimax_vs_width=width, tradeoff=trade, field_cap=FIELD_CAP)


if __name__ == '__main__':
    r1, ident = part01()
    for k, v in r1.items():
        print(k, {kk: (np.round(vv, 4) if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items() if kk != 'b'})
    for r in ident:
        if r['sigma_p_um'] == 10.0:
            print('  ident', r)
    r2 = part02()
    for k, c in r2['curves'].items():
        i0 = np.argmin(abs(r2['T'])); im = np.argmin(abs(r2['T'] + 0.4)); ip = np.argmin(abs(r2['T'] - 0.4))
        print(f"{k}: T=-0.4 {c[im]:7.2f}  T=0 {c[i0]:7.2f}  T=+0.4 {c[ip]:7.2f}  worst[-.4,.4] {c[im:ip+1].max():7.2f}")
    print('K3 worst', r2['K3_worst_um'], 'gain-only', r2['K3_gain_only_worst_um'], 'field', r2['K3_field_over_bare'],
          'dir', r2['K3_dir_deg'], 'K2 dir', r2['K2_dir_deg'])
    print('K4 noise', r2['K4_noise'])
    print('width', r2['minimax_vs_width'])
    for t in r2['tradeoff']:
        print('  trade', t)
    print('exact field over bare at T=-0.5,0,0.5:', r2['exact_field_over_bare'][[0, 20, 40]])
    dump('sections.json', dict(layouts=r1, principal_axis_identification=ident))
    dump('commands.json', r2)
    import csv, os
    from common import RESULTS
    with open(os.path.join(RESULTS, 'commands_error_vs_T.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['T'] + [f'{k}_error_um' for k in r2['curves']])
        for i, T in enumerate(r2['T']):
            w.writerow([f'{T:.3f}'] + [f'{r2["curves"][k][i]:.3f}' for k in r2['curves']])
