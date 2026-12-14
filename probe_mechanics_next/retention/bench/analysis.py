"""Freeze calibration/model outputs before opening actual mechanical phantom traces."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

GROUPS = ('straight', 'fixed', 'symmetric', 'bilayer')
FACTORS = ('off_age', 'k', 'amplitude', 'omega')
INPUTS = ('material.csv', 'bounds.json', 'predictions.csv')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def numbers(row, *fields):
    require(all(row.get(k) is not None for k in fields), f'missing value in {fields}')
    values = tuple(float(row[k]) for k in fields)
    require(all(map(math.isfinite, values)), f'nonfinite {fields}')
    return values


def write(path, records):
    with path.open('w', encoding='utf-8', newline='') as f:
        if records:
            w = csv.DictWriter(f, fieldnames=records[0])
            w.writeheader()
            w.writerows(records)


def digest(root):
    files = [root/name for name in INPUTS] + [Path(__file__)]
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def parameters(root):
    cfg = json.loads((root/'bounds.json').read_text(encoding='utf-8-sig'))
    keys = ('force_uN', 'gap_um', 'repeat_fraction', 'match_kappa_per_mm',
            'match_B_N_mm2', 'arrival_um', 'timing_s', 'time_unit_s')
    require(all(v > 0 for v in numbers(cfg, *keys)) and cfg['repeat_fraction'] < 1
            and cfg['source'].strip(), 'supply calibration bounds and source')
    stations, samples, half = defaultdict(dict), {}, {}
    for r in rows(root/'material.csv'):
        s, curvature, b = numbers(r, 's_over_L', 'wet_kappa_per_mm', 'wet_B_N_mm2')
        g, uid = r['group'], r['specimen'].strip()
        require(uid and r['source'].strip() and g in GROUPS and 0 <= s <= 1 and b > 0,
                'invalid material record')
        require(samples.setdefault(uid, g) == g and s not in stations[uid], 'duplicate calibration')
        stations[uid][s] = curvature, b
        if g in ('symmetric', 'bilayer'):
            t, = numbers(r, 't50_s')
            require(t > 0 and half.setdefault(uid, t) == t, 'one t50 per specimen')
    profiles = {g: [stations[i] for i in samples if samples[i] == g] for g in GROUPS}
    require(all(len(p) >= 3 for p in profiles.values()), 'three calibration specimens per group')
    grid = set(profiles['fixed'][0])
    require(grid and all(set(p) == grid for p in stations.values()), 'inconsistent stations')
    for s in grid:
        for j, tol in enumerate(('match_kappa_per_mm', 'match_B_N_mm2')):
            fixed, bilayer = [statistics.mean(p[s][j] for p in profiles[g])
                              for g in ('fixed', 'bilayer')]
            require(abs(fixed - bilayer) <= cfg[tol], f'unmatched {tol} at s={s}')
    cfg['ref_s'] = statistics.median(half[i] for i in half if samples[i] == 'bilayer')
    return cfg, set(samples)


def condition(r):
    off, k, amp, omega = numbers(r, *FACTORS)
    require(off in (.5, 1, 2) and k in (20, 60) and amp in (.01, .02, .04) and omega > 0,
            'unknown condition')
    return off, k, amp, omega


def split(key):
    return 'holdout' if key[1] == 60 or key[2] == .04 else 'pilot'


def forecasts(root):
    data = defaultdict(dict)
    for r in rows(root/'predictions.csv'):
        if r['contact'] != 'unilateral':
            continue
        key, g = condition(r), r['group']
        stage, c = r['stage'], int(r['cycle'])
        det, peak, gap = numbers(r, 'detached', 'peak_uN', 'gap_um')
        require(stage in ('motion', 'load') and 1 <= c <= 3 and g in GROUPS and 0 <= det <= 1
                and min(peak, gap) >= 0 and g not in data[key, stage, c], 'invalid prediction')
        data[key, stage, c][g] = det, peak, gap
    require(any(k[1] == 60 for k, _, _ in data) and any(k[2] == .04 for k, _, _ in data)
            and any(split(k) == 'pilot' for k, _, _ in data), 'missing pilot or holdout')
    require(len(data) == 6*len({k for k, _, _ in data})
            and all(len(g) == len(GROUPS) for g in data.values()), 'missing group or cycle')
    return data


def freeze(root):
    cfg, _ = parameters(root)
    forecasts(root)
    record = dict(sha256=digest(root), t50_reference_s=cfg['ref_s'])
    with (root/'frozen.json').open('x', encoding='utf-8') as f:
        json.dump(record, f, indent=2)


def state(gap, force, cfg):
    g, f = cfg['gap_um'], cfg['force_uN']
    if gap < -g or force < -f or (gap > g and force > f):
        return 'conflict'
    if gap > g:
        return 'off'
    return 'on' if force > f else '?'


def summarize(trace, start, period, cfg, prediction):
    # Clip intervals to the cycle. No interpolation of the observed peak or slip.
    end = start + period
    frames = [p for p in trace if start-1e-10 <= p[0] <= end+1e-10]
    require(len(frames) >= 2 and trace[0][0] <= start+1e-10
            and trace[-1][0] >= end-1e-10, 'missing boundary coverage')
    on = off = 0.
    for left, right in zip(trace, trace[1:]):
        dt = (min(right[0], end)-max(left[0], start))/period
        if dt <= 0:
            continue
        require(right[0]-left[0] <= .05*period + 1e-10, 'missing frames')
        if left[-1] == right[-1]:
            off += dt if left[-1] == 'off' else 0
            on += dt if left[-1] == 'on' else 0
    slip = first = restored = None
    lo = hi = None
    for time, gap, force, x, flag in frames:
        if flag == 'off' and first is None:
            first = time
        if flag == 'on':
            if first is not None and restored is None:
                restored = time
            if lo is not None:
                lo, hi = min(x, lo), max(x, hi)
                slip = max(slip or 0., hi-lo)
            else:
                lo = hi = x
        else:
            lo = hi = None
    peak, gap = max(p[2] for p in frames), max(p[1] for p in frames)
    conflict = any(p[-1] == 'conflict' for p in frames)
    off = min(1., off)
    upper = min(1., max(off, 1.-on))
    det, pred_peak, pred_gap = prediction
    err = cfg['repeat_fraction']
    if conflict or upper-off > err:
        check = 'indeterminate'
    elif (off-err <= det <= upper+err and abs(pred_peak-peak) <= cfg['force_uN']
          and abs(pred_gap-gap) <= cfg['gap_um']):
        check = 'within_bounds'
    else:
        check = 'outside_bounds'
    return dict(off_lo=off, off_hi=upper, peak_uN=peak, gap_um=gap, first_off_s=first,
                next_on_s=restored, slip_um=slip, conflict=conflict, pred_off=det,
                pred_peak_uN=pred_peak, pred_gap_um=pred_gap, prediction_check=check)


def verdict(delta_lo, delta_hi, peak_delta, cfg):
    force_margin = 2*cfg['force_uN']
    if delta_hi <= cfg['repeat_fraction'] or peak_delta > force_margin:
        return 'not_supported'
    if delta_lo > cfg['repeat_fraction'] and peak_delta <= -force_margin:
        return 'supported'
    return 'indeterminate'


def score(root, phase):
    locked = json.loads((root/'frozen.json').read_text(encoding='utf-8'))
    require(locked['sha256'] == digest(root), 'changed frozen inputs or script')
    cfg, used = parameters(root)
    if phase == 'holdout':
        used.update(r['specimen'].strip() for r in rows(root/'pilot/runs.csv'))
    planned = {k: v for k, v in forecasts(root).items() if split(k[0]) == phase}
    folder = root/phase
    runs, blocks, valid = {}, defaultdict(set), {}
    for r in rows(folder/'runs.csv'):
        key, run, uid = condition(r), r['run'].strip(), r['specimen'].strip()
        require((key, 'motion', 1) in planned, 'condition outside frozen split')
        g, block = r['group'], r['block'].strip()
        require(uid and uid not in used, 'use independent specimens')
        used.add(uid)
        require(run and run not in runs and g in GROUPS and block and r['source'].strip()
                and g not in blocks[key, block], 'duplicate or invalid run')
        blocks[key, block].add(g)
        runs[run] = r
        status = r['status']
        require(status in ('ok', 'invalid', 'early', 'unreached'), 'unknown status')
        if status != 'ok':
            continue
        guide, error, arrival, off = numbers(r, 'guide_peak_uN', 'arrival_error_um', 'arrival_s', 'off_s')
        require(0 <= arrival <= off and guide >= 0 and abs(error) <= cfg['arrival_um']
                and abs(off-key[0]*cfg['ref_s']) <= cfg['timing_s'], 'flag failed delivery')
        valid[run] = key, g, block
    traces = defaultdict(list)
    for r in rows(folder/'frames.csv'):
        run = r['run'].strip()
        require(run in valid, 'frames for unknown or failed run')
        t, gap, f, x, m = numbers(r, 'time_s', 'gap_um', 'force_uN', 'tip_t_um', 'marker_t_um')
        require(not traces[run] or traces[run][-1][0] < t, 'unordered frames')
        traces[run].append((t, gap, f, x-m, state(gap, f, cfg)))
    output, comparisons, details = [], [], []
    elapsed = defaultdict(int)
    for (key, stage, c), pred in sorted(planned.items(), key=lambda p: (p[0][0], p[0][1]=='load', p[0][2])):
        label = dict(zip(FACTORS, key), stage=stage, cycle=c)
        period = math.tau*cfg['time_unit_s']/key[3]
        start = elapsed[key]*period
        elapsed[key] += 1
        matched = defaultdict(dict)
        for run, (candidate, group, block) in valid.items():
            if candidate != key:
                continue
            measures = summarize(traces[run], start, period, cfg, pred[group])
            output.append(dict(label, run=run, specimen=runs[run]['specimen'], group=group,
                               block=block, guide_peak_uN=runs[run]['guide_peak_uN'], **measures))
            matched[block][group] = output[-1]
        pairs = []
        for b, row in matched.items():
            if 'fixed' in row and 'bilayer' in row:
                f, d = row['fixed'], row['bilayer']
                low, high = f['off_lo']-d['off_hi'], f['off_hi']-d['off_lo']
                peak = d['peak_uN']-f['peak_uN']
                ambiguous = any(v['prediction_check'] == 'indeterminate' for v in (f, d))
                result = 'indeterminate' if ambiguous else verdict(low, high, peak, cfg)
                pairs.append((low, high, peak, result))
                guide = float(f['guide_peak_uN']) - float(d['guide_peak_uN'])
                details.append(dict(label, block=b, fixed=f['specimen'], bilayer=d['specimen'],
                                    guide_reduction_uN=guide, off_reduction_lo=low,
                                    off_reduction_hi=high, peak_increase_uN=peak, decision=result))
        total = sum(k == key for k, b in blocks)
        if total < 3 or sum(len(record) == 4 for record in matched.values()) != total:
            decision = 'incomplete'
        elif any(p[3] == 'not_supported' for p in pairs):
            decision = 'not_supported'
        elif all(p[3] == 'supported' for p in pairs):
            decision = 'supported'
        else:
            decision = 'indeterminate'
        comparisons.append(dict(label, n_blocks=total, n_pairs=len(pairs),
                                min_off_reduction=min((p[0] for p in pairs), default=None),
                                max_peak_increase_uN=max((p[2] for p in pairs), default=None),
                                decision=decision))
    write(folder/'cycles.csv', output)
    write(folder/'pairs.csv', details)
    write(folder/'comparison.csv', comparisons)
    return output, comparisons


def electrical(root):
    """Matched gain and phase changes after independently confirming contact repeatability."""
    data = defaultdict(dict)
    for r in rows(root/'electrical.csv'):
        pair, mode = r['pair'].strip(), r['state']
        require(pair and r['contact_check'].strip() and r['source'].strip()
                and mode in ('moving', 'fixed') and mode not in data[pair], 'missing check or pair')
        f, src, out, phi, z, x = numbers(r, 'frequency_Hz', 'input_mV', 'output_mV',
                                        'phase_deg', 'impedance_ohm', 'relative_um')
        require(min(f, src, out, z) > 0 and x >= 0, 'invalid signal')
        data[pair][mode] = (f, src, out/src, phi, z, x)
    results = []
    require(data, 'no electrical records')
    for pair, row in data.items():
        require(len(row) == 2, 'missing control')
        fixed, moving = row['fixed'], row['moving']
        require(fixed[:2] == moving[:2], 'source mismatch')
        results.append(dict(pair=pair, gain_change=moving[2]-fixed[2],
                            phase_change_deg=(moving[3]-fixed[3]+180)%360-180,
                            impedance_change_ohm=moving[4]-fixed[4],
                            displacement_change_um=moving[5]-fixed[5]))
    write(root/'signal_changes.csv', results)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['freeze', 'pilot', 'holdout', 'electrical'])
    parser.add_argument('session', type=Path)
    args = parser.parse_args()
    if args.action == 'freeze':
        freeze(args.session)
    elif args.action == 'electrical':
        electrical(args.session)
    else:
        score(args.session, args.action)
