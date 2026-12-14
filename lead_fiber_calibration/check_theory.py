"""Theory check for Research Plan B.

1. Closed forms (tension, compression, zero load) against numerical solutions.
2. Series near T = 0, the buckling limit, and the weak quantities the plan names
   (ratio y_tip/(L theta_tip), marker shape ratio).
3. Does a second field amplitude separate stiffening from tension once the
   nonlinear (large-deflection, hard-magnetic) model is used?
4. Regression against the four numbers of the plan's 96-segment model.
"""
import numpy as np
from scipy.optimize import brentq
from rod import G, H, K0, Y, THETA, V_BUCKLE, planar, rod3d, stiffness3d, section
from common import (LUM, TARGET, T_PLAN, EF_NOM, RE_NOM, PSI_NOM, EL_NOM, A_LEAD,
                    layout, respond, m_bare, commands_model, lateral_error_um, dump)

out = {}

# ---------------------------------------------------------------- 1. closed forms
rows = []
for v in (0.4, 0.2, 0.0, -0.2, -0.4, -1.0, -2.0, -2.4):
    b = 1.12; T = v * b; m = 1e-5
    s = planar(m, b=b, T=T, n=401, tol=1e-11)
    sm = np.array([0.25, 0.5, 0.75])
    rows.append(dict(
        v=v,
        tip_rel_err=float(s['y'][-1] / (m / b * G(v)[0]) - 1),
        angle_rel_err=float(s['theta'][-1] / (m / b * H(v)[0]) - 1),
        base_curv_rel_err=float(s['kappa'][0] / (m / b * K0(v)[0]) - 1),
        marker_rel_err=float(np.max(np.abs(np.interp(sm, s['s'], s['y']) / (m / b * Y(sm, v)) - 1))),
        G=float(G(v)[0]), G_over_G0=float(G(v)[0] * 3)))
out['closed_form_vs_bvp'] = rows

lim = {}
for v in (1e-3, 1e-5, -1e-5, -1e-3):
    lim[str(v)] = dict(G_times_3=float(G(v)[0] * 3), H_times_2=float(H(v)[0] * 2))
# continuity across the series switch (|v| = 1e-4)
lim['series_switch_jump_G'] = float(abs(G(1.0001e-4)[0] - G(0.9999e-4)[0]))
lim['series_switch_jump_G_neg'] = float(abs(G(-1.0001e-4)[0] - G(-0.9999e-4)[0]))
out['zero_load_limits'] = lim
out['buckling'] = dict(v_cr=float(V_BUCKLE),
                       G_ratio_at=[dict(v=float(v), G_over_G0=float(G(v)[0] * 3))
                                   for v in (-0.4, -1.0, -2.0, -2.4, -2.46)])

# ---------------------------------------------------------------- 2. weak quantities
dv = 1e-3
ratio = lambda v: G(v)[0] / H(v)[0]           # y_tip / (L theta_tip)
r_marker = lambda s, v: Y(s, v) / G(v)[0]     # y(s) / y_tip
out['weak_quantities'] = dict(
    ratio_at_0=float(ratio(0.0)),
    dratio_dv_at_0=float((ratio(dv) - ratio(-dv)) / (2 * dv)),
    dratio_dv_series=1 / 90,
    marker=[dict(s=s, r0=float(r_marker(s, 0.0)),
                 dr_dv=float((r_marker(s, dv) - r_marker(s, -dv)) / (2 * dv)))
            for s in (0.25, 0.5, 0.75)],
    dlnG_dv_at_0=float((np.log(G(dv)[0]) - np.log(G(-dv)[0])) / (2 * dv)),
    second_length_ratio_slope=[dict(kappa=k, slope=float(k**3 * (2 / 5) * (1 - k**2)))
                               for k in (0.5, 0.6, 0.7, 0.75, np.sqrt(3 / 5), 0.85, 0.9)])

# ---------------------------------------------------------------- 3. two amplitudes
# H1: stiffer (b = 1.12, T = 0). H2: bare stiffness under tension T2, chosen so the
# small-field compliance is the same. Then compare responses at larger fields.
b1 = 1.12
T2 = brentq(lambda T: G(T)[0] - G(0.0)[0] / b1, 0.0, 2.0, xtol=1e-14)
amp = []
for ytarget in (0.05, 0.1, 0.2, 0.3):
    # field that gives ytarget on H1 (planar hard-magnetic, field normal to axis)
    m = brentq(lambda m: planar(m, b=b1, T=0.0)['y'][-1] - ytarget, 1e-4, 3.0, xtol=1e-13)
    y1 = planar(m, b=b1, T=0.0)
    y2 = planar(m, b=1.0, T=T2)
    amp.append(dict(y_tip_over_L=ytarget, m=float(m),
                    tip_lateral_diff_um=float((y2['y'][-1] - y1['y'][-1]) * LUM),
                    tip_axial_diff_um=float((y2['x'][-1] - y1['x'][-1]) * LUM),
                    tip_angle_diff_deg=float(np.rad2deg(y2['theta'][-1] - y1['theta'][-1])),
                    mid_marker_diff_um=float((np.interp(0.5, y2['s'], y2['y']) - np.interp(0.5, y1['s'], y1['y'])) * LUM)))
out['two_amplitudes'] = dict(H1=dict(b=b1, T=0.0), H2=dict(b=1.0, T=float(T2)), rows=amp,
                             note='same small-field compliance; differences at larger fields come only from nonlinearity')

# ---------------------------------------------------------------- 4. regression
sec = layout('eccentric')
cmds = commands_model(sec)
reg = []
for (k, T), plan_val in T_PLAN.items():
    e = lateral_error_um(respond(cmds[k], sec['b'], sec['amag'], T))[0]
    reg.append(dict(command=k, T=T, plan_um=plan_val, model_um=float(e), diff_um=float(e - plan_val)))
for T in (0.0, -0.4):
    e = lateral_error_um(respond(cmds['K1'], sec['b'], sec['amag'], T))[0]
    reg.append(dict(command='K1', T=T, plan_um=None, model_um=float(e), diff_um=None))
# sensitivity: lead offset (with E_f refit to the first number), twist, load point
sens = []
for re in (0.25, 0.30, 0.35, 0.40, 0.45):
    def k0err(Ef):
        s_ = layout('eccentric', Ef=Ef, r=re)
        s_['b'] = s_['b'] * EF_NOM / Ef  # normalize by this fiber's own B0
        c_ = commands_model(s_)
        return lateral_error_um(respond(c_['K0'], s_['b'], s_['amag'], 0.0))[0] - T_PLAN[('K0', 0.0)]
    Ef = brentq(k0err, 20, 700, xtol=1e-8)
    s_ = layout('eccentric', Ef=Ef, r=re); s_['b'] = s_['b'] * EF_NOM / Ef
    c_ = commands_model(s_)
    vals = {f'{k}@{T:+.1f}': float(lateral_error_um(respond(c_[k], s_['b'], s_['amag'], T))[0])
            for (k, T) in T_PLAN}
    sens.append(dict(r_e_mm=re, Ef_fit_kPa=float(Ef), **vals))
tw = []
for twist in (0.5, 1.0):
    vals = {}
    for (k, T) in T_PLAN:
        n = 1
        beta = np.c_[sec['amag'] * cmds[k][None], [[0.0]]]
        o = rod3d(beta, [[0, 0, T]], stiffness3d(sec['b'], twist=np.array([twist])))
        vals[f'{k}@{T:+.1f}'] = float(lateral_error_um(o)[0])
    tw.append(dict(twist_stiffness=twist, **vals))
cL = np.r_[sec['c'] / 6.5, 0.0]
geo = {}
for (k, T) in T_PLAN:
    o = respond(cmds[k], sec['b'], sec['amag'], T, Ctip=np.cross(-cL, [0, 0, T])[None])
    geo[f'{k}@{T:+.1f}'] = float(lateral_error_um(o)[0])
out['regression'] = dict(
    assumed=dict(Ef_kPa=EF_NOM, r_e_mm=RE_NOM, lead_azimuth_deg=45.0, lead_E_kPa=EL_NOM,
                 lead_d_um=2000 * A_LEAD, magnetization='axial, hard-magnetic (couple = A_mag M d3 x B)',
                 lead_displaces_magnetic_material=True, axial_load='dead force at the E-centroid',
                 twist_stiffness='2/3 of mean bending stiffness', bare_command_m=m_bare()),
    section=dict(b=sec['b'], amag=sec['amag'], centroid_mm=sec['c']),
    rows=reg, offset_sensitivity=sens, twist_sensitivity=tw, load_at_geometric_centre=geo)

dump('theory_check.json', out)

# ---------------------------------------------------------------- print summary
print('closed forms vs BVP (max |rel err|):',
      max(max(abs(r['tip_rel_err']), abs(r['angle_rel_err']), abs(r['base_curv_rel_err']), r['marker_rel_err']) for r in rows))
print('G/G0 at v=-0.4, +0.4:', 3 * G(-0.4)[0], 3 * G(0.4)[0])
print('weak:', out['weak_quantities']['dratio_dv_at_0'], [m['dr_dv'] for m in out['weak_quantities']['marker']])
print('two amplitudes (T2=%.4f):' % T2)
for r in amp:
    print('   ', r)
print('regression:')
for r in reg:
    print('   ', r)
for r in sens:
    print('   ', r)
print('   twist', tw)
print('   load at geometric centre', geo)
