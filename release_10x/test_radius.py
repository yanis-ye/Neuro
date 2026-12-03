"""Regression for the independent free-shape photograph and distal windows."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from measure_radius import analyze


class FreeRadiusTest(unittest.TestCase):
    def test_calibrated_fiji_vertices_and_distal_window(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            world = np.float32([[-3,4],[18,4],[18,-2],[-3,-2]])
            corners = np.float32([[16,50],[820,12],[836,282],[45,319]])
            camera = cv2.getPerspectiveTransform(world,corners)
            config = dict(corners_px=corners.tolist(),x_left_mm=-3,y_top_mm=4,width_mm=21,height_mm=6)
            cal = work/'camera.json'
            cal.write_text(json.dumps(config))
            # Generate an exact 185-mm radius, rotated 3 degrees in the plane.
            s = np.linspace(0,16,33)
            angle = np.deg2rad(3)+s/185
            coords = 185*np.column_stack((np.sin(angle)-np.sin(angle[0]),
                                         np.cos(angle[0])-np.cos(angle)))
            pixels = cv2.perspectiveTransform(coords[None],camera)[0]
            picks, output = work/'fiji.txt', work/'radius.csv'
            np.savetxt(picks,pixels,delimiter='\t',fmt='%.8f')
            subprocess.run([sys.executable, str(Path(__file__).with_name('measure_radius.py')),
                            str(picks),'--calibration',str(cal),'--out',str(output)],check=True,
                           capture_output=True)
            with output.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([float(r['requested_mm']) for r in rows],[10,8,14])
            for r in rows:
                self.assertEqual(r['status'],'fit')
                self.assertAlmostEqual(float(r['radius_mm']),185,places=4)
                self.assertGreater(float(r['signed_kappa_per_mm']),0)
            self.assertAlmostEqual(float(rows[0]['fitted_sagitta_mm']),0.06756,places=4)
            # Modifying only the proximal region must leave the primary distal
            # circle intact while exposing window dependence on the longer trace.
            coords[:,1] += 0.01*np.maximum(0,5-s)**2
            changed = analyze(coords,'strip',10,[14])
            self.assertAlmostEqual(changed[0]['radius_mm'],185,places=4)
            self.assertGreater(abs(changed[1]['radius_change_vs_primary_mm']),10)


if __name__ == '__main__':
    unittest.main()
