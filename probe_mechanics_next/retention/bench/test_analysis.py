"""Synthetic, disposable fixtures. No measured records."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

try:
    from . import analysis as a
except ImportError:
    import analysis as a


def save(path, columns, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(columns.split(','))
        writer.writerows(rows)


class BenchTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = dict(force_uN=0.1, gap_um=1, repeat_fraction=0.06,
                        match_kappa_per_mm=0.01, match_B_N_mm2=0.0001,
                        arrival_um=10, timing_s=0.01, time_unit_s=1,
                        source='synthetic calibration and repeat limits')
        (self.root/'bounds.json').write_text(json.dumps(self.cfg))
        groups = ('straight', 'fixed', 'symmetric', 'bilayer')
        self.material = [[f'cal{i}{g}', g, s, 0.1 if g in ('fixed', 'bilayer') else 0,
                          0.005, 1 if g in ('symmetric', 'bilayer') else '', 'test']
                         for g in groups for i in range(3) for s in (0.25, 0.75)]
        self.write_material()
        save(self.root/'predictions.csv',
             'group,off_age,k,amplitude,omega,contact,stage,cycle,detached,peak_uN,gap_um',
             [[g, 1, k, amp, 20, 'unilateral', phase, c, 0.5, 1, 3]
              for g in groups for phase in ('motion', 'load') for c in (1, 2, 3)
              for k, amp in ((20, .01), (20, .04), (60, .01))])
        self.runs = []
        traces = []
        for g in groups:
            for block in range(3):
                run = f'{g}{block}'
                self.runs.append([run, run, g, block, 1, 20, .01, 20, 2, 0, .8, 1, 'ok', 'fixture'])
                for j in range(241):
                    off = g == 'fixed' and 10 <= j % 40 <= 30
                    traces.append([run, j * math.pi / 400, 3 if off else 0,
                                   0 if off else (2 if g == 'fixed' else 1), j, 2*j])
        (self.root/'pilot').mkdir()
        self.write_runs()
        save(self.root/'pilot/frames.csv',
             'run,time_s,gap_um,force_uN,tip_t_um,marker_t_um', traces)

    def write_material(self):
        save(self.root/'material.csv',
             'specimen,group,s_over_L,wet_kappa_per_mm,wet_B_N_mm2,t50_s,source', self.material)

    def write_runs(self, phase='pilot'):
        save(self.root/phase/'runs.csv',
             'run,specimen,group,block,off_age,k,amplitude,omega,guide_peak_uN,arrival_error_um,arrival_s,off_s,status,source',
             self.runs)

    def test_blind_split_and_freeze(self):
        a.freeze(self.root)
        (self.root/'holdout').mkdir()
        self.write_runs('holdout')
        (self.root/'holdout/frames.csv').write_bytes((self.root/'pilot/frames.csv').read_bytes())
        with self.assertRaisesRegex(ValueError, 'split'):
            a.score(self.root, 'holdout')
        with (self.root/'predictions.csv').open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(ValueError, 'frozen'):
            a.score(self.root, 'pilot')

    def test_independent_samples(self):
        a.freeze(self.root)
        self.runs[0][1] = 'cal0straight'
        self.write_runs()
        with self.assertRaisesRegex(ValueError, 'independent'):
            a.score(self.root, 'pilot')
        self.runs[0][1] = self.runs[1][1]
        self.write_runs()
        with self.assertRaisesRegex(ValueError, 'independent'):
            a.score(self.root, 'pilot')

    def test_reject_unmatched_controls(self):
        self.material[-1][3] = 0.9
        self.write_material()
        with self.assertRaisesRegex(ValueError, 'match'):
            a.freeze(self.root)

    def test_require_complete_cycle_plan(self):
        path = self.root/'predictions.csv'
        path.write_text(''.join(line for line in path.read_text().splitlines(True)
                                if ',load,3,' not in line))
        with self.assertRaisesRegex(ValueError, 'missing'):
            a.freeze(self.root)

    def test_comparison(self):
        a.freeze(self.root)
        cycles, comparisons = a.score(self.root, 'pilot')
        self.assertEqual(len(cycles), 72)
        fixed = next(c for c in cycles if c['group'] == 'fixed')
        self.assertAlmostEqual(fixed['off_lo'], 0.5)
        self.assertAlmostEqual(fixed['off_hi'], 0.55)
        self.assertAlmostEqual(fixed['slip_um'], 9)
        self.assertEqual(len(comparisons), 6)
        self.assertEqual(comparisons[0]['n_pairs'], 3)
        self.assertEqual(comparisons[0]['decision'], 'supported')

    def test_irregular_sampling_and_slip(self):
        samples = [(i/37, 0, 1, i, 'on') for i in range(40)]
        row = a.summarize(samples, .01, 1, self.cfg, (0, 1, 0))
        self.assertAlmostEqual(row['off_hi'], 0)
        self.assertAlmostEqual(row['slip_um'], 36)
        samples.pop(16)
        with self.assertRaisesRegex(ValueError, 'missing'):
            a.summarize(samples, .01, 1, self.cfg, (0, 1, 0))

    def test_electrical_requires_paired_same_source(self):
        header = ('pair,state,frequency_Hz,input_mV,output_mV,phase_deg,'
                  'impedance_ohm,relative_um,contact_check,source')
        data = [['1', 'fixed', 10, 2, 1, 179, 100, 1, 'checked', 'fixture'],
                ['1', 'moving', 10, 2, 1.5, -179, 120, 10, 'checked', 'fixture']]
        save(self.root/'electrical.csv', header, data)
        result, = a.electrical(self.root)
        self.assertAlmostEqual(result['gain_change'], .25)
        self.assertAlmostEqual(result['phase_change_deg'], 2.)
        data[1][3] = 3
        save(self.root/'electrical.csv', header, data)
        with self.assertRaisesRegex(ValueError, 'source'):
            a.electrical(self.root)

    def test_holdout_disjoint(self):
        a.freeze(self.root)
        (self.root/'holdout').mkdir()
        for r in self.runs:
            r[6] = .04
        self.write_runs('holdout')
        (self.root/'holdout/frames.csv').write_bytes((self.root/'pilot/frames.csv').read_bytes())
        with self.assertRaisesRegex(ValueError, 'independent'):
            a.score(self.root, 'holdout')
        for r in self.runs:
            r[1] = 'new' + r[1]
        self.write_runs('holdout')
        cycles, comparisons = a.score(self.root, 'holdout')
        self.assertEqual(len(cycles), 72)
        self.assertEqual(len(comparisons), 12)
        self.assertEqual(sum(r['decision'] == 'incomplete' for r in comparisons), 6)

    def test_ambiguity_and_peak(self):
        params = self.cfg
        self.assertEqual(a.state(0, 0, params), '?')
        self.assertEqual(a.state(4, 1, params), 'conflict')
        self.assertEqual(a.state(0, 1, params), 'on')
        self.assertEqual(a.state(4, 0, params), 'off')
        self.assertEqual(a.verdict(0.1, 0.2, 0.3, params), 'not_supported')
        self.assertEqual(a.verdict(0.1, 0.2, 0, params), 'indeterminate')
        self.assertEqual(a.verdict(0, 0.01, -1, params), 'not_supported')

    def test_unknown_contact_prevents_support(self):
        a.freeze(self.root)
        path = self.root/'pilot/frames.csv'
        with path.open(newline='') as f:
            data = list(csv.reader(f))
        for r in data[1:]:
            if r[0] == 'bilayer0' and float(r[1]) < .08:
                r[3] = '0'
        save(path, ','.join(data[0]), data[1:])
        _, comparisons = a.score(self.root, 'pilot')
        self.assertEqual(comparisons[0]['decision'], 'indeterminate')

    def test_failure_not_dropped(self):
        a.freeze(self.root)
        self.runs[-1][9] = 15
        self.runs[-1][-2] = 'unreached'
        self.write_runs()
        with self.assertRaisesRegex(ValueError, 'frames'):
            a.score(self.root, 'pilot')
        f = self.root/'pilot/frames.csv'
        f.write_text(''.join(line for line in f.read_text().splitlines(True)
                             if not line.startswith('bilayer2,')))
        _, comparisons = a.score(self.root, 'pilot')
        self.assertEqual(comparisons[0]['n_pairs'], 2)
        self.assertEqual(comparisons[0]['decision'], 'incomplete')


if __name__ == '__main__':
    unittest.main()
