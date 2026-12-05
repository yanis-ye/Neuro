"""End-to-end checks with compressed, synthetic videos. No laboratory data.

Run in release_10x: .venv/Scripts/python.exe -m unittest -v test_pipeline
"""

import csv
import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from analyze_batch import OPPOSED_DEG


HERE = Path(__file__).resolve().parent
FPS = 24
# Corners correspond to x=-2..14 mm and y=+3..-3 mm. The camera is
# rotated relative to the apparatus and has measurable perspective.
CORNERS = [[68, 133], [707, 60], [698, 318], [117, 373]]
CALIBRATION = dict(corners_px=CORNERS, x_left_mm=-2, y_top_mm=3,
                   width_mm=16, height_mm=6, px_per_mm=40,
                   roi_mm=[-1.6, -2.5, 12.5, 2.5])
# Fixture tolerances only. Recalibrate on repeated manual picks for bench data.
BOUNDS = dict(y_bound_mm=0.026, g_bound_mm=0.04, yaw_bound_deg=0.42,
              offset_bound_mm=0.02)
RUN_FIELDS = ('run_id', 'pair_id', 'strip_id', 'nominal_yaw_deg', 'reload',
              'video', 'calibration', 'review', 'hold_from_frame',
              'invalid_from_frame', 'notes')


def curve_y(x, radius, yaw_deg, offset, distal_shift=0.0):
    """Circle in world coordinates. A distal-only perturbation tests holdout."""
    a = np.deg2rad(yaw_deg)
    x = np.asarray(x)
    if math.isinf(radius):
        y = offset + x * np.tan(a)
    else:
        # Center C=(-R sin(a),e+R cos(a)), positive curvature toward +y.
        cx, cy = -radius * np.sin(a), offset + radius * np.cos(a)
        y = cy - np.sqrt(radius**2 - (x - cx)**2)
    y = np.where(x < 0, offset + x * np.tan(a), y)
    # Smooth localized departure from the arc starts beyond the pose window.
    t = np.clip((x - 4) / 6, 0, 1)
    return y + distal_shift * t**2 * (3 - 2*t)


def write_video(path, radius, yaw, offset, *, shift=0, mode='ordinary', seed=9):
    """Rasterize a filled 0.30 mm strip; encode an actual MJPEG stream."""
    rng = np.random.default_rng(seed)
    world = np.float32([[-2, 3], [14, 3], [14, -3], [-2, -3]])
    homography = cv2.getPerspectiveTransform(world, np.float32(CORNERS))
    height, width = 416, 768
    shape = (height, width)
    yy, xx = np.indices(shape)
    background = (210 + 17*xx/width + 5*yy/height
                  + 2*np.sin(xx/63)).astype(np.uint8)
    tips = list(np.linspace(1.0, 9.8, 17)) + [10.17]*13
    if mode == 'short':
        tips = tips[:18]
    if mode == 'early':
        tips = list(np.linspace(1, 9.6, 17)) + [9.6]*13
    if mode == 'slow_feed':
        # At 0.012 mm/frame a moving tip can satisfy a 0.12 mm range rule.
        # The independent feed-stop marker only occurs at frame 27.
        tips = tips[:17] + list(np.linspace(10.02, 10.13, 10)) + [10.15]*13
    if mode == 'no_approach':
        tips = [10.17]*32
    codec = cv2.VideoWriter_fourcc(*'MJPG')
    writer = cv2.VideoWriter(str(path), codec, FPS, (width, height))
    if not writer.isOpened():
        raise RuntimeError('Cannot open MJPG fixture encoder.')

    def strip(frame, x, centers, halfwidth):
        top = np.column_stack((x, centers + halfwidth))
        bottom = np.column_stack((x[::-1], centers[::-1] - halfwidth))
        poly = np.asarray(np.vstack((top, bottom)), np.float32)
        pixels = cv2.perspectiveTransform(poly[None], homography)[0]
        # Fixed-point subpixel contours and antialiasing retain small yaw changes.
        points = np.round(pixels*16).astype(np.int32)
        cv2.fillPoly(frame, [points], 35, cv2.LINE_AA, shift=4)

    try:
        for ind, tip in enumerate(tips):
            frame = background.copy()
            if not (mode == 'dropout' and ind in (9, 10)):
                x = np.linspace(-1.5, tip, 350)
                y = curve_y(x, radius, yaw, offset, shift)
                if mode == 'unsettled_bend' and ind >= 17:
                    # Equal ends, alternating middle. There is no stable G.
                    y += (-1)**ind * 0.21 * np.sin(np.pi*np.clip(x/10,0,1))**2
                strip(frame, x, y, 0.15)
                if mode == 'ambiguous':
                    # Two attached arms result in two physically plausible tips.
                    divergent = y - np.minimum(1.6, np.maximum(0, x-3.5)*0.5)
                    strip(frame, x, divergent, 0.15)
            noisy = np.clip(frame.astype(np.int16)
                            + rng.normal(0, 3, shape).astype(np.int16), 0, 255)
            bgr = cv2.cvtColor(noisy.astype(np.uint8), cv2.COLOR_GRAY2BGR)
            writer.write(bgr)
    finally:
        writer.release()
    return len(tips)


def run_cli(script, *args):
    command = [sys.executable, str(HERE / script), *map(str, args)]
    return subprocess.run(command, cwd=HERE, capture_output=True, text=True,
                          encoding='utf-8', errors='replace', timeout=65)


def read_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_rows(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def write_inputs(folder):
    # Emulate picks in a calibration photograph. The fifth and sixth coordinates
    # stay out of the four-corner fit and experimentally check its predictions.
    rect = np.float32([[-2,3],[14,3],[14,-3],[-2,-3]])
    image_map = cv2.getPerspectiveTransform(rect, np.float32(CORNERS))
    checks = cv2.perspectiveTransform(np.float32([[[0,0],[10,0]]]), image_map)[0]
    points = list(CORNERS) + checks.tolist()
    image = np.full((416,768), 235, dtype=np.uint8)
    for point in points:
        cv2.drawMarker(image, tuple(np.rint(point).astype(int)), 35,
                       cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
    photo = folder / 'synthetic_calibration.png'
    ok, buf = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError('Cannot encode synthetic calibration photograph.')
    buf.tofile(str(photo))
    picks = folder / 'landmarks.csv'
    write_rows(picks, ['u','v'], [dict(u=x,v=y) for x,y in points])
    cal = folder / 'calibration.json'
    proc = run_cli('calibrate_camera.py', photo, '--points', picks, '--out', cal,
                   '--left', -2, '--top', 3, '--width', 16, '--height', 6,
                   '--px-per-mm', 40)
    if proc.returncode:
        raise RuntimeError(proc.stdout + proc.stderr)
    bounds = folder / 'bounds.json'
    bounds.write_text(json.dumps(BOUNDS, indent=2), encoding='utf-8')
    spec = folder / 'specimens.csv'
    write_rows(spec, ['strip_id', 'group', 'radius_mm', 'radius_bound_mm'],
               [dict(strip_id=group+'1', group=group, radius_mm=radius,
                     radius_bound_mm=0.2) for group, radius in [('T',85), ('M',185)]])
    return cal, bounds, spec


def opposed_shifts():
    """Distal-only shifts of the opposed T release at the planned magnitude: one makes
    the data contradict the predicted reversal (opposed gap +0.274 mm), one leaves the
    gap within 0.001 mm of zero. At +-1.5 deg they are 0.48 and 0.205 mm."""
    gap = float(curve_y(10, 85, -OPPOSED_DEG, 0.23) - curve_y(10, 185, OPPOSED_DEG, 0.23))
    return {'Tshift': round(0.274 - gap, 3), 'Ttie': round(-0.001 - gap, 3)}


def primary_conditions(tight_opposed='Tminus'):
    return [('T',85,0,'Tzero'), ('M',185,0,'Mzero'),
            ('T',85,-OPPOSED_DEG,tight_opposed), ('M',185,OPPOSED_DEG,'Mplus')]


def manifest_row(run, group, yaw):
    return dict(run_id=run, pair_id='P1', strip_id=group+'1', nominal_yaw_deg=yaw,
                reload=1, video=run+'.avi', calibration='calibration.json',
                review='ok', hold_from_frame=17, invalid_from_frame='', notes='synthetic video')


def make_demo_portable(folder):
    """Record fixture-relative paths and content hashes for this distributable demo."""
    from analyze_batch import content_hashes

    calibration = folder/'calibration.json'
    record = json.loads(calibration.read_text(encoding='utf-8'))
    record['source'] = 'synthetic_calibration.png'
    calibration.write_text(json.dumps(record, indent=2), encoding='utf-8')
    for row in read_rows(folder/'runs.csv'):
        dest = folder/'analysis'/'tracks'/row['run_id']
        path = dest/'trial.json'
        trial = json.loads(path.read_text(encoding='utf-8'))
        trial.update(video=row['video'], calibration=row['calibration'])
        path.write_text(json.dumps(trial, indent=2, allow_nan=False), encoding='utf-8')
        provenance = dict(state='done', hold_from_frame=trial['hold_from_frame'],
                          sha256=content_hashes(folder/row['video'], calibration))
        (dest/'tracking_input.json').write_text(json.dumps(provenance, indent=2),
                                               encoding='utf-8')


def demo(folder):
    """Keep four labeled example videos and outputs; rerun in a new empty folder."""
    folder = folder.resolve()
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit(f'Please choose an empty output directory: {folder}')
    folder.mkdir(parents=True, exist_ok=True)
    cal, bounds, spec = write_inputs(folder)
    rows = []
    out = folder/'analysis'
    for group, radius, yaw, run in primary_conditions():
        path = folder / (run+'.avi')
        write_video(path, radius, yaw, offset=0.23)
        proc = run_cli('track_release.py', '--video', path, '--calibration', cal,
                       '--out', out/'tracks'/run, '--hold-from-frame', 17)
        if proc.returncode:
            raise SystemExit(proc.stdout+proc.stderr)
        rows.append(manifest_row(run, group, yaw))
    manifest = folder/'runs.csv'
    write_rows(manifest, RUN_FIELDS, rows)
    make_demo_portable(folder)
    planned = run_cli('analyze_batch.py', 'plan', '--runs', manifest,
                      '--specimens', spec, '--out', out)
    if planned.returncode:
        raise SystemExit(planned.stdout+planned.stderr)
    proc = run_cli('analyze_batch.py', 'report', '--runs', manifest,
                   '--specimens', spec, '--bounds', bounds, '--out', out)
    if proc.returncode:
        raise SystemExit(proc.stdout+proc.stderr)
    pair = read_rows(out/'pairs.csv')[0]
    if (pair['endpoint_verdict'], pair['bend_verdict']) != ('reversal', 'retained'):
        raise SystemExit(f'Synthetic demonstration disagrees with known truth: {pair}')
    print(f'Synthetic fixture only. endpoint=reversal, bend=retained. Output: {folder}')


class ReleaseVideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory(prefix='release-e2e-')
        cls.addClassCleanup(cls.scratch.cleanup)
        cls.root = Path(cls.scratch.name)
        cls.out = cls.root / 'analysis'
        cls.cal, cls.bounds, cls.spec = write_inputs(cls.root)
        cls.cache = {}

    def track(self, name, radius, yaw, offset=0.23, shift=0, mode='ordinary'):
        if name not in self.cache:
            video = self.root / (name+'.avi')
            write_video(video, radius, yaw, offset, shift=shift, mode=mode)
            out = self.out / 'tracks' / name
            proc = run_cli('track_release.py', '--video', video, '--calibration',
                           self.cal, '--out', out, '--hold-from-frame',
                           27 if mode == 'slow_feed' else 17)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.cache[name] = json.loads((out / 'trial.json').read_text(
                encoding='utf-8-sig'))
        return self.cache[name]

    def check_coordinates(self, result, radius, yaw, offset, shift=0):
        self.assertEqual(result['status'], 'ok', result)
        for x in (0, 5, 10):
            expected = curve_y(x, radius, yaw, offset, shift)
            self.assertAlmostEqual(result[f'y{x}_mm'], expected, delta=0.026)
        self.assertAlmostEqual(result['g_mm'], result['y10_mm'] - 2*result['y5_mm']
                               + result['y0_mm'], places=6)
        self.assertAlmostEqual(result['e_mm'], offset, delta=0.028)
        self.assertAlmostEqual(result['yaw_deg'], yaw, delta=0.42)
        self.assertAlmostEqual(result['tip_x_mm'], 10.17, delta=0.095)
        self.assertGreaterEqual(result['frame'], 17)
        self.assertLess(result['frame'], 30)

    def test_projective_calibration_nonzero_pose_and_short_tracking_loss(self):
        result = self.track('drop', 85, -2.6, 0.39, mode='dropout')
        self.check_coordinates(result, 85, -2.6, 0.39)
        raw = read_rows(self.out/'tracks'/'drop'/'frames.csv')
        self.assertEqual(len(raw), 30)
        self.assertEqual([int(r['frame']) for r in raw], list(range(30)))
        self.assertTrue(all(not raw[i]['y10_mm'] for i in range(17)))
        self.assertTrue(all(raw[i]['status'] != 'ok' for i in [9,10]))
        self.assertTrue(raw[17]['y10_mm'])
        self.assertAlmostEqual(float(raw[17]['time_s']), 17/FPS, places=5)
        profile = read_rows(self.out/'tracks'/'drop'/'centerline.csv')
        self.assertGreater(len(profile), 100)
        for x in (0,5,10):
            p = min(profile, key=lambda row: abs(float(row['x_mm'])-x))
            self.assertAlmostEqual(float(p['x_mm']), x, delta=0.03)
            self.assertAlmostEqual(float(p['y_mm']), result[f'y{x}_mm'], delta=0.025)

    def test_degenerate_calibration_fails(self):
        self.track('Tzero', 85, 0.0)
        bad = self.root/'bad-calibration.json'
        bad.write_text(json.dumps(dict(CALIBRATION,corners_px=[CORNERS[0]]*4)),
                       encoding='utf-8')
        proc = run_cli('track_release.py', '--video', self.root/'Tzero.avi',
                       '--calibration', bad, '--out', self.root/'bad-geometry')
        self.assertNotEqual(proc.returncode, 0)

    def test_calibration_cannot_be_reused_with_another_frame_size(self):
        self.track('Tzero', 85, 0.0)
        record = json.loads(self.cal.read_text(encoding='utf-8-sig'))
        # The original crop still fits inside the real clip. Point bounds alone
        # do not catch this silent shift in field of view.
        record['frame_size_px'] = [1024, 576]
        bad = self.root/'other-camera-size.json'
        bad.write_text(json.dumps(record), encoding='utf-8')
        proc = run_cli('track_release.py', '--video', self.root/'Tzero.avi',
                       '--calibration', bad, '--out', self.root/'size-mismatch')
        self.assertNotEqual(proc.returncode, 0)

    def test_held_out_calibration_landmark_detects_error(self):
        original = read_rows(self.root/'landmarks.csv')
        points = [r.copy() for r in original]
        points[-1]['u'] = float(points[-1]['u']) + 12.0
        changed = self.root/'wrong-check.csv'
        dest = self.root/'wrong-check.json'
        write_rows(changed, ('u','v'), points)
        proc = run_cli('calibrate_camera.py', self.root/'synthetic_calibration.png',
                       '--points', changed, '--out', dest,
                       '--left', -2, '--top', 3, '--width', 16, '--height', 6)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn('check', proc.stderr.lower())
        self.assertFalse(dest.exists())

    def test_static_straight_photo_and_curved_video_controls(self):
        # These clips start at the target and have no release history.
        for name, radius, yaw in [('line', math.inf, 2.1), ('arc', 85, -1.5)]:
            with self.subTest(name=name):
                video = self.root / (name+'-control.avi')
                write_video(video, radius, yaw, 0.18, mode='no_approach')
                source = video
                options = ['--radius', radius, '--time', 0.50]
                if name == 'line':
                    cap = cv2.VideoCapture(str(video))
                    try:
                        ok, frame = cap.read()
                        self.assertTrue(ok)
                    finally:
                        cap.release()
                    source = self.root/'straight-control.png'
                    cv2.imencode('.png', frame)[1].tofile(str(source))
                    options = []  # A straight reference is the default.
                out = self.root/('measured-'+name)
                proc = run_cli('control_frame.py', source, '--calibration', self.cal,
                               '--out', out, '--yaw', yaw, '--offset', 0.18, *options)
                self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
                row = read_rows(out/'control.csv')[0]
                for x in (0,5,10):
                    key = f'y{x}_mm'
                    self.assertAlmostEqual(float(row['reference_'+key]),
                                           curve_y(x,radius,yaw,0.18), places=8)
                    self.assertAlmostEqual(float(row['error_'+key]),
                                           float(row[key])-float(row['reference_'+key]), places=8)
                    self.assertLess(abs(float(row['error_'+key])), 0.026)
                self.assertLess(abs(float(row['error_g_mm'])), 0.04)
                self.assertLess(abs(float(row['error_yaw_deg'])), 0.42)
                self.assertLess(abs(float(row['error_e_mm'])), 0.02)
                self.assertTrue((out/'overlay.png').is_file())
                self.assertFalse((out/'trial.json').exists())

    def test_yaw_is_independent_of_distal_shape(self):
        shift = opposed_shifts()['Tshift']
        baseline = self.track('Tminus', 85, -OPPOSED_DEG)
        altered = self.track('Tshift', 85, -OPPOSED_DEG, shift=shift)
        self.check_coordinates(baseline, 85, -OPPOSED_DEG, 0.23)
        self.check_coordinates(altered, 85, -OPPOSED_DEG, 0.23, shift)
        self.assertAlmostEqual(altered['yaw_deg'], baseline['yaw_deg'], delta=0.20)
        self.assertAlmostEqual(altered['y10_mm'] - baseline['y10_mm'], shift,
                               delta=0.035)

    def test_subpixel_yaw_preserves_holdout_and_requires_matching_calibration(self):
        yaw = -OPPOSED_DEG
        binary = self.track('Tminus', 85, yaw)
        self.assertEqual(binary['settings']['yaw_method'], 'binary')
        manifest = self.root/'subpixel-runs.csv'
        write_rows(manifest, RUN_FIELDS, [manifest_row('Tminus', 'T', yaw)])
        out = self.root/'subpixel-analysis'
        inputs = ['--runs', manifest, '--out', out]
        proc = run_cli('analyze_batch.py', 'track', *inputs, '--subpixel-yaw')
        self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
        trial = json.loads((out/'tracks'/'Tminus'/'trial.json').read_text(encoding='utf-8'))
        self.assertEqual(trial['settings']['yaw_method'], 'subpixel')
        self.assertEqual(trial['status'], 'ok', trial)
        self.assertAlmostEqual(trial['yaw_deg'], yaw, delta=0.25)
        self.assertNotEqual(trial['yaw_deg'], binary['yaw_deg'])
        for key in ('frame', 'y0_mm', 'y5_mm', 'y10_mm', 'g_mm', 'e_mm'):
            self.assertEqual(trial[key], binary[key], key)

        control = self.root/'subpixel-control'
        proc = run_cli('control_frame.py', self.root/'Tminus.avi', '--calibration', self.cal,
                       '--out', control, '--yaw', yaw, '--offset', 0.23, '--radius', 85,
                       '--time', trial['time_s'], '--subpixel-yaw')
        self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
        measured, = read_rows(control/'control.csv')
        self.assertEqual(measured['yaw_method'], 'subpixel')
        self.assertLess(abs(float(measured['error_yaw_deg'])), 0.25)

        report = ['report', *inputs, '--specimens', self.spec]
        proc = run_cli('analyze_batch.py', *report, '--bounds', self.bounds, '--subpixel-yaw')
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn('yaw_method=subpixel', proc.stderr)
        self.assertFalse((out/'measurements.csv').exists())

        bounds = self.root/'subpixel-bounds.json'
        bounds.write_text(json.dumps(dict(BOUNDS, yaw_method='subpixel')), encoding='utf-8')
        proc = run_cli('analyze_batch.py', *report, '--bounds', bounds, '--subpixel-yaw')
        self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
        measured, = read_rows(out/'measurements.csv')
        self.assertEqual(measured['status'], 'ok', measured)
        self.assertEqual(float(measured['yaw_deg']), trial['yaw_deg'])

        proc = run_cli('analyze_batch.py', *report, '--bounds', self.bounds)
        self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
        mismatched, = read_rows(out/'measurements.csv')
        self.assertEqual(mismatched['status'], 'yaw_method_mismatch_rerun_tracking', mismatched)

    def test_ambiguous_incomplete_and_short_releases_are_rejected(self):
        for mode in ('ambiguous', 'short', 'early', 'no_approach', 'unsettled_bend'):
            with self.subTest(mode=mode):
                trial = self.track(mode, 85, -1.5, mode=mode)
                self.assertEqual(trial['status'], 'rejected', trial)
                self.assertTrue(trial.get('reason'), trial)

    def test_independently_annotated_feed_stop_excludes_quiet_motion(self):
        trial = self.track('slow', 185, 1.5, mode='slow_feed')
        self.assertEqual(trial['status'], 'ok', trial)
        self.assertGreaterEqual(trial['window_start_frame'], 27)
        self.assertGreaterEqual(trial['window_end_frame'], 33)

    def primary_rows(self, tight_opposed='Tminus'):
        rows = []
        for group, radius, yaw, run in primary_conditions(tight_opposed):
            shift = opposed_shifts().get(run, 0.0)
            trial = self.track(run, radius, yaw, shift=shift)
            self.assertEqual(trial['status'], 'ok', trial)
            rows.append(manifest_row(run, group, yaw))
        return rows

    def report(self, rows):
        manifest = self.root / 'runs.csv'
        write_rows(manifest, RUN_FIELDS, rows)
        proc = run_cli('analyze_batch.py', 'report', '--runs', manifest,
                       '--specimens', self.spec, '--bounds', self.bounds,
                       '--out', self.out)
        self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
        pairs = read_rows(self.out/'pairs.csv')
        primary = [r for r in pairs if r['pair_id']=='P1' and r['reload']=='1']
        self.assertEqual(len(primary), 1, pairs)
        for other in pairs:
            if other['reload'] != '1':
                self.assertEqual(other['endpoint_verdict'], 'incomplete')
        return primary[0]

    def test_pair_reversal_and_preserved_bending(self):
        pair = self.report(self.primary_rows())
        self.assertEqual(pair['endpoint_verdict'], 'reversal', pair)
        self.assertEqual(pair['bend_verdict'], 'retained', pair)

    def test_preflight_resolves_reversal_only_with_tight_setup_bounds(self):
        manifest = self.root/'preflight-runs.csv'
        rows = [dict(manifest_row('planned-'+run, group, yaw),
                     review='pending', hold_from_frame='', notes='')
                for group, _, yaw, run in primary_conditions()]
        write_rows(manifest, RUN_FIELDS, rows)
        bounds = self.root/'preflight-bounds.json'
        bounds.write_text(json.dumps({k: BOUNDS[k] for k in ('y_bound_mm', 'g_bound_mm')}),
                          encoding='utf-8')
        out = self.root/'preflight'
        args = ['preflight', '--runs', manifest, '--specimens', self.spec,
                '--bounds', bounds, '--out', out, '--setup-offset-bound-mm', 0.02]
        for yaw_bound, verdict in [(0.15, 'reversal'), (1.6, 'unresolved')]:
            with self.subTest(yaw_bound=yaw_bound):
                proc = run_cli('analyze_batch.py', *args, '--setup-yaw-bound-deg', yaw_bound)
                self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
                pair, = read_rows(out/'preflight_pairs.csv')
                self.assertEqual((pair['pair_id'], pair['reload']), ('P1', '1'))
                self.assertEqual(pair['pose_source'], 'nominal')
                self.assertEqual(pair['endpoint_verdict'], verdict, pair)
                self.assertEqual(pair['bend_verdict'], 'retained', pair)
                self.assertAlmostEqual(float(pair['aligned_delta_mm']), 0.320, places=3)
                self.assertAlmostEqual(float(pair['opposed_delta_mm']), -0.556, places=3)
                self.assertGreater(float(pair['opposed_g_low_mm']), 0)
                if verdict == 'reversal':
                    self.assertGreater(float(pair['aligned_low_mm']), 0)
                    self.assertLess(float(pair['opposed_high_mm']), 0)
                else:
                    self.assertLess(float(pair['opposed_low_mm']), 0)
                    self.assertGreater(float(pair['opposed_high_mm']), 0)
        self.assertFalse((out/'tracks').exists())

    def test_preflight_uses_frozen_contact_poses_for_the_full_design(self):
        manifest = HERE/'runs.csv'
        specimens = self.root/'contact-specimens.csv'
        strips = read_rows(HERE/'specimens.csv')
        for strip in strips:
            strip.update(radius_mm={'T': 85, 'M': 185}[strip['group']], radius_bound_mm=0.2)
        write_rows(specimens, list(strips[0]), strips)
        contact = self.root/'contact-poses'
        inputs = ['--runs', manifest, '--specimens', specimens]
        proc = run_cli('../theory/predict_exit_plan.py', *inputs, '--clearance', 0.06,
                       '--clearance-bound', 0.01, '--guide-length', 18, '--out', contact)
        self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
        self.assertEqual(len(read_rows(contact/'contact_plan_runs.csv')), 36)
        out = self.root/'contact-preflight'
        args = ['preflight', *inputs, '--bounds', self.bounds, '--out', out,
                '--setup-yaw-bound-deg', 0.15, '--setup-offset-bound-mm', 0.02,
                '--contact-plan', contact]
        proc = run_cli('analyze_batch.py', *args)
        self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
        report = out/'preflight_pairs.csv'
        results = read_rows(report)
        self.assertEqual({(r['pair_id'], r['reload']) for r in results},
                         {(f'P{pair}', str(reload)) for pair in range(1, 4) for reload in (1, 2)})
        frozen = {(r['pair_id'], r['reload']): r for r in read_rows(contact/'contact_plan_pairs.csv')}
        self.assertEqual(len(results), len(frozen))
        for result in results:
            reference = frozen[result['pair_id'], result['reload']]
            self.assertEqual(result['pose_source'], 'contact_plan')
            self.assertEqual((result['endpoint_verdict'], result['bend_verdict']),
                             ('reversal', 'retained'), result)
            for condition in ('aligned', 'opposed'):
                self.assertAlmostEqual(float(result[f'{condition}_delta_mm']),
                                       float(reference[f'{condition}_pred_dy_mm']), places=8)
                self.assertLess(float(result[f'{condition}_low_mm']),
                                float(reference[f'{condition}_pred_dy_low_mm']))
                self.assertGreater(float(result[f'{condition}_high_mm']),
                                   float(reference[f'{condition}_pred_dy_high_mm']))
        self.assertFalse((out/'tracks').exists())

        original = report.read_bytes()
        strips[0]['radius_mm'] = 86
        write_rows(specimens, list(strips[0]), strips)
        proc = run_cli('analyze_batch.py', *args)
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(report.read_bytes(), original)

    def test_published_tracks_work_after_checkout_and_reject_changed_video(self):
        shipped = HERE/'demo_synthetic'
        with tempfile.TemporaryDirectory(prefix='relocated-demo-') as scratch:
            moved = Path(scratch)/'example'
            shutil.copytree(shipped, moved, copy_function=shutil.copyfile)
            args = ['--runs', moved/'runs.csv', '--specimens', moved/'specimens.csv',
                    '--bounds', moved/'bounds.json', '--out', moved/'analysis']
            calibration = moved/'calibration.json'
            text = calibration.read_text(encoding='utf-8-sig')
            calibration.write_bytes(text.replace('\n', '\r\n').encode('utf-8'))
            original = read_rows(shipped/'analysis'/'pairs.csv')
            proc = run_cli('analyze_batch.py', 'report', *args)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(read_rows(moved/'analysis'/'pairs.csv'), original)
            video = moved/'Tzero.avi'
            content = bytearray(video.read_bytes())
            content[-1] ^= 1  # same file name and length
            video.write_bytes(content)
            proc = run_cli('analyze_batch.py', 'report', *args)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            obs = read_rows(moved/'analysis'/'measurements.csv')
            self.assertEqual(next(r for r in obs if r['run_id']=='Tzero')['status'],
                             'stale_or_failed_tracking')

    def test_data_can_contradict_the_predicted_reversal(self):
        pair = self.report(self.primary_rows('Tshift'))
        self.assertEqual(pair['endpoint_verdict'], 'contrary', pair)

    def test_near_zero_opposed_gap_is_unresolved(self):
        pair = self.report(self.primary_rows('Ttie'))
        self.assertEqual(pair['endpoint_verdict'], 'unresolved', pair)

    def test_review_and_contact_timing(self):
        rows = self.primary_rows()
        trial = self.cache[rows[0]['run_id']]
        end = int(trial.get('window_end_frame', trial['frame']))
        for review, bad_frame, verdict in [('pending','','incomplete'),
                                           ('ok',end,'incomplete'),
                                           ('ok',end+1,'reversal')]:
            with self.subTest(review=review, bad_frame=bad_frame):
                pair = self.report([dict(rows[0], review=review,
                                         invalid_from_frame=bad_frame)] + rows[1:])
                self.assertEqual(pair['endpoint_verdict'], verdict, pair)


if __name__ == '__main__':
    if '--demo' in sys.argv:
        parser = argparse.ArgumentParser(description='Generate synthetic demonstration clips.')
        parser.add_argument('--demo', type=Path, required=True, help='empty output folder')
        demo(parser.parse_args().demo)
    else:
        unittest.main()
