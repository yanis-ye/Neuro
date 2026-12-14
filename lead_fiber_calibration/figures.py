"""Two figures for Plan B (reads results/*.json)."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import RESULTS

S1, S2, S3, S4 = '#257de0', '#f47230', '#00b894', '#f2a600'   # validated slots 1-4
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlecolor': INK, 'axes.titlesize': 10.5,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.grid': True, 'grid.color': GRID,
    'grid.linewidth': 0.6, 'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'legend.fontsize': 8.5, 'lines.linewidth': 1.6, 'savefig.dpi': 200})


def load(n):
    with open(os.path.join(RESULTS, n), encoding='utf-8') as f:
        return json.load(f)


def label_end(ax, x, y, text, color, dx=4, dy=0, ha='left'):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords='offset points', color=INK, fontsize=8.5,
                va='center', ha=ha)


def fig1():
    idf = load('identifiability.json')
    rows = [r for r in idf['rows'] if r['v0'] == 0.0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 4.5), gridspec_kw=dict(width_ratios=[1.1, 1]))
    series = [('R2', 'tip + tip angle (0.5°)', S1), ('R3_050', 'tip + marker at 0.5 L', S2),
              ('R4', 'tip + second free length 0.75 L', S3), ('R4f', 'same, field raised ×2.37', S4)]
    for key, lab, col in series:
        rr = sorted([r for r in rows if r['set'] == key and r['sigma_theta_deg'] in (None, 0.5)],
                    key=lambda r: r['sigma_p_um'])
        x = [r['sigma_p_um'] for r in rr]; y = [r['half95_v'] for r in rr]
        a.plot(x, y, color=col, marker='o', ms=4.5, label=lab)
        label_end(a, x[-1], y[-1], lab, col, dy={'R2': -7, 'R3_050': 7}.get(key, 0))
    a.axhline(0.4, color=INK2, lw=1.0, ls=(0, (4, 3)))
    a.text(3.4, 0.43, 'load range in the plan, |T/b| ≤ 0.4', color=INK2, fontsize=8.5, va='bottom')
    a.set_xscale('log'); a.set_yscale('log')
    a.set_xlim(0.8, 160); a.set_ylim(0.01, 10)
    a.set_xticks([1, 2, 5, 10, 20]); a.set_xticklabels(['1', '2', '5', '10', '20'])
    a.set_xlabel('imaging noise per tip/marker coordinate, one image (µm)')
    a.set_ylabel('95% half-width of T/b  (lower is better)')
    a.set_title('a  How tightly each readout pins T/b (tip at 1.3 mm)')
    a.legend(loc='lower right', ncol=1, handlelength=1.6)
    # b: noise needed for d' = 2 between a 12% stiffer fiber and a tensioned one
    need = idf['sigma_p_needed_for_dprime2_um']
    order = [('R1', 'tip only (nonlinear difference)'), ('R3_025', 'tip + marker 0.25 L'),
             ('R3_050', 'tip + marker 0.50 L'), ('R3_075', 'tip + marker 0.75 L'),
             ('R1a', 'tip at two field strengths'), ('R4', 'tip + second free length'),
             ('R4f', 'second free length, raised field')]
    ys = np.arange(len(order))[::-1]
    vals = [need[k] for k, _ in order]
    b.hlines(ys, 0.3, vals, color=GRID, lw=1.0)
    b.plot(vals, ys, 'o', color=S1, ms=7)
    for yv, v in zip(ys, vals):
        b.annotate(f'{v:.1f} µm', (v, yv), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8.5, color=INK)
    b.set_yticks(ys); b.set_yticklabels([l for _, l in order])
    b.set_xscale('log'); b.set_xlim(0.3, 120)
    b.set_xticks([0.5, 1, 2, 5, 10, 20, 50]); b.set_xticklabels(['0.5', '1', '2', '5', '10', '20', '50'])
    b.axvline(10, color=INK2, lw=1.0, ls=(0, (4, 3)))
    b.text(10.8, len(order) - 0.75, '10 µm', color=INK2, fontsize=8.5)
    ang = idf['sigma_theta_needed_for_dprime2_deg']
    b.text(0.34, -1.0, f'tip + tip angle: needs angle noise ≤ {ang:.2f}° per image (not on this axis)',
           color=INK2, fontsize=8.5, va='center')
    b.set_ylim(-1.5, len(order) - 0.4)
    b.set_xlabel('largest imaging noise that still separates them (d′ = 2, µm)')
    b.set_title('b  Telling 12% stiffening from tension T = 0.30')
    b.grid(axis='y', visible=False)
    fig.tight_layout()
    p = os.path.join(RESULTS, 'fig1_identifiability.png')
    fig.savefig(p); plt.close(fig)
    return p


def fig2():
    cm = load('commands.json'); ho = load('heldout.json')
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.0, 4.7), gridspec_kw=dict(width_ratios=[1.05, 1.15, 0.95]))
    T = np.array(cm['T'])
    names = [('K0', 'bare command', S1), ('K1', 'magnetic-area correction', S2),
             ('K2', 'section-matrix correction (T = 0)', S3), ('K3', 'minimax over |T| ≤ 0.4', S4)]
    for k, lab, col in names:
        y = np.array(cm['curves'][k])
        a.plot(T, y, color=col, label=lab)
    # direct labels at the right end
    for (k, lab, col), dy in zip(names, (6, -2, -8, 2)):
        y = np.array(cm['curves'][k])
        a.annotate(k, (T[-1], y[-1]), xytext=(4, dy), textcoords='offset points', fontsize=8.5, color=INK, va='center')
    k4 = max(r['p95_um'] for r in cm['K4_noise'])
    a.axhspan(0, k4, color='#cce3fd', lw=0)
    a.text(0.17, k4 + 4, 'measured under the load (p95)', fontsize=8.5, color=INK2)
    plan = [(-0.4, 150.96), (0.0, 101.67), (0.0, 1.53), (-0.4, 205.47)]
    a.plot([p[0] for p in plan], [p[1] for p in plan], 'o', mfc='none', mec=INK, mew=1.2, ms=9,
           label="plan's 96-segment model")
    a.set_xlim(-0.5, 0.56); a.set_ylim(0, 420)
    a.set_xlabel('axial load T = FL²/B₀  (tension > 0)'); a.set_ylabel('lateral tip error (µm), target 1.3 mm')
    a.set_title('a  Frozen commands, eccentric lead (0.35 mm, 45°)')
    a.legend(loc='upper right', fontsize=8, handlelength=1.6)
    # b: held-out
    g = ho['groups']
    rows = [('no_jump', 'S0', 'bare command'), ('no_jump', 'S1', 'section correction (T = 0)'),
            ('no_jump', 'S1r', 'section correction, minimax'), ('no_jump', 'S2s', 'measured, small fields'),
            ('no_jump', 'S2', 'measured, ± fields (4 images)'), ('no_jump', 'S2r', 'measured + 1 refine image'),
            ('jump', 'S2r', 'measured + refine, frozen'), ('jump', 'S3', 'oracle minimax, frozen'),
            ('jump', 'S4_1', 'online: 1 new image'), ('jump', 'S4_2', 'online: 2 new images')]
    ys = []
    y = 0
    for i, (grp, k, lab) in enumerate(rows):
        if i == 6:
            y -= 1.0
        ys.append(y); y -= 1
    for (grp, k, lab), yv in zip(rows, ys):
        s = g[grp]['summary'][k]
        b.hlines(yv, s['p95_um'], s['max_um'], color=GRID, lw=2.0)
        b.plot(s['p95_um'], yv, 'o', color=S1, ms=7)
        b.plot(s['max_um'], yv, 'o', mfc='white', mec=S1, mew=1.5, ms=7)
        b.annotate(f"{s['max_um']:.0f}", (s['max_um'], yv), xytext=(7, 0), textcoords='offset points',
                   va='center', fontsize=8.5, color=INK)
    b.set_yticks(ys); b.set_yticklabels([r[2] for r in rows])
    b.text(0, ys[0] + 0.85, f"same load as calibration ({ho['n']} held-out fibers)", fontsize=8.5, color=INK2)
    b.text(0, ys[6] + 0.85, f"load jumps by up to ±{ho['jump']} after calibration", fontsize=8.5, color=INK2)
    b.set_ylim(ys[-1] - 0.7, ys[0] + 1.6)
    b.set_xlim(0, 640)
    b.plot([], [], 'o', color=S1, ms=7, label='95th percentile')
    b.plot([], [], 'o', mfc='white', mec=S1, mew=1.5, ms=7, label='maximum (labelled)')
    b.legend(loc='lower right', fontsize=8)
    b.set_xlabel('lateral tip error (µm)')
    b.set_title('b  Held-out tests (azimuth, moduli, load, side force varied)')
    b.grid(axis='y', visible=False)
    # c: trade-off
    tr = cm['tradeoff']
    for lay, lab, col, kw in (('double', 'symmetric pair', S2, dict(mfc='white', mew=1.4, ms=7, zorder=2, lw=2.4)),
                              ('eccentric', 'single lead, off-centre', S1, dict(ms=4, zorder=3, lw=1.4))):
        rr = [t for t in tr if t['layout'] == lay]
        x = [t['peak_lead_strain_pct'] for t in rr]; yv = [t['K3_worst_um'] for t in rr]
        c.plot(x, yv, color=col, marker='o', label=lab, **kw)
    cen = [t for t in tr if t['layout'] == 'central'][0]
    c.plot(cen['peak_lead_strain_pct'], cen['K3_worst_um'], 'o', color=S3, ms=8, label='single lead, central')
    ec = [t for t in tr if t['layout'] == 'eccentric']
    for t in ec:
        if t['r_e_mm'] in (0.1, 0.35, 0.45):
            c.annotate(f"{t['r_e_mm']:.2f} mm", (t['peak_lead_strain_pct'], t['K3_worst_um']), xytext=(0, -14),
                       textcoords='offset points', ha='center', fontsize=8, color=INK2)
    c.annotate('central', (cen['peak_lead_strain_pct'], cen['K3_worst_um']), xytext=(0, 10),
               textcoords='offset points', ha='center', fontsize=8.5, color=INK)
    c.set_xlim(0, 3.8); c.set_ylim(0, 230)
    c.set_xlabel('peak lead strain at the clamp (%)')
    c.set_ylabel('worst error over |T| ≤ 0.4, best frozen command (µm)')
    c.set_title('c  Lead routing: load error vs. strain')
    c.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    p = os.path.join(RESULTS, 'fig2_commands_heldout.png')
    fig.savefig(p); plt.close(fig)
    return p


if __name__ == '__main__':
    print(fig1())
    import sys
    if os.path.exists(os.path.join(RESULTS, 'heldout.json')) and os.path.exists(os.path.join(RESULTS, 'commands.json')):
        print(fig2())
