import unittest

import numpy as np
import cf13
import d13_gate as gate


class GateTests(unittest.TestCase):
    def test_geometry(self):
        self.assertIsNone(gate.select([0], 0, 240, (0, 241)))
        self.assertEqual(gate.select([0, 60, 61], 61, 60), (1, 0))
        self.assertEqual(gate.select([0, 60, 61], 120, 60), (2, 14))
        self.assertEqual(gate.select([0, 60], 149, 240), (0, 9))
        self.assertEqual(gate.select([0, 60], 150, 240), (1, 5))
        self.assertEqual(gate.select([0, 61], 150, 240), (0, 9))
        for w in (60, 240):
            for p in range(w):
                self.assertEqual(cf13.column(p, w), min(14, int(15*p/(w-1))))

    def test_two_donors(self):
        images = np.zeros((6, 240, 240), np.float32)
        starts = np.arange(6)*120
        self.assertEqual(cf13.donors(images, starts, 0, 7, 240, []), [2, 4])
        self.assertEqual(cf13.donors(images, starts, 0, 7, 240, [(360, 600)]), [])

    def test_arms(self):
        base = np.arange(8, dtype=float)
        curves = dict(PERM=base, C_SHORT=base+1, C_LONG=base+2)
        targets = dict(short=[0, 2], long=[2], bands=[[2, 4]])
        out = gate.arms(curves, targets, [False, True], [False], [2, 1], [3])
        np.testing.assert_equal(out['D_CF']-base, [0, 0, 1, 0, 0, 0, 0, 0])
        np.testing.assert_equal(out['D_ALL']-base, [1, 0, 3, 2, 0, 0, 0, 0])
        np.testing.assert_equal(out['D_SHAM']-base, [1, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual((out['D_RANDOM']-base).sum(), 1)
        np.testing.assert_equal(out['D_S']-base, [0, 0, 3, 2, 0, 0, 0, 0])
        np.testing.assert_equal(out['D_L']-base, [1, 0, 1, 0, 0, 0, 0, 0])

    def test_discrimination(self):
        self.assertTrue(gate.separates(dict(single=1, double=1, seam=0, regular=0)))
        self.assertFalse(gate.separates(dict(single=1, double=1, seam=0, regular=1)))
        self.assertFalse(gate.separates(dict(single=0, double=0, seam=0, regular=0)))

    def test_synthetic(self):
        cases = list(gate.signals())
        self.assertEqual(len(cases), 18)
        for name, width, z, p, band in cases:
            self.assertTrue(np.all((0 <= z) & (z <= 1)))
            self.assertTrue(band[0] <= p < band[1])
            self.assertIn(width, (60, 240))
            if name == 'double':
                self.assertGreater(min(abs(z[p]-z[p+1]), abs(z[p+2]-z[p+1])), .25)
