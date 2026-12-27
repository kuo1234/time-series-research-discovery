"""Synthetic checks: python3 -B test_metrics11.py."""
import unittest

import numpy as np

from metrics11 import evaluate


class MetricsTests(unittest.TestCase):
    def test_fragmentation_and_straddling(self):
        # Two fragments hit the first event; one box spans the next two.
        # Its peak is normal. The final box and final event miss each other.
        y = np.array([1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1])
        mask = np.array([1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0], bool)
        row = evaluate(y, {'M2': mask}, {'M2': np.array([0, 2, 5, 9])})['M2']
        self.assertEqual(row, dict(
            boxes=4, hit_boxes=3, empty=1, points=6, normal=2, tp_points=4,
            truth_points=7, tp11=2, fp11=2, fn11=2, edges=4, missed=1,
            peak_hits=2, peak_normal=2, peak_single=0, peak_short=1, peak_long=0,
            single=1, short=3, long=0, truth_single=2, truth_short=4, truth_long=0,
            gain_single=0, lost_single=0, gain_short=0, lost_short=0,
            gain_long=0, lost_long=0, lost_long_points=0, max_lost_long=0,
            lost_files_long=0, lost_long_covered=0))
        self.assertTrue(all(type(value) is int for value in row.values()))

    def test_gross_changes_and_partial_reference_coverage(self):
        y = np.zeros(320, float)
        y[0] = y[2] = y[4:64] = y[65:126] = 1
        y[127:190] = y[191:253] = y[254:] = 1
        old, new = np.zeros((2, len(y)), bool)
        old[0] = old[64:67] = old[125:130] = old[191:200] = True
        new[[2, 63, 252, 254, 319]] = True
        rows = evaluate(y, dict(new=new, base=old),
                        dict(base=np.array([0, 64, 126, 191]), new=np.flatnonzero(new)),
                        ref='base')
        row = rows['new']
        self.assertEqual((row['truth_single'], row['truth_short'], row['truth_long']), (2, 3, 4))
        self.assertEqual((row['gain_single'], row['lost_single']), (1, 1))
        self.assertEqual((row['gain_short'], row['lost_short']), (2, 1))
        self.assertEqual((row['gain_long'], row['lost_long']), (1, 2))
        self.assertEqual((row['lost_long_points'], row['max_lost_long']), (124, 63))
        self.assertEqual((row['lost_files_long'], row['lost_long_covered']), (1, 6))
        self.assertEqual((row['peak_single'], row['peak_short'], row['peak_long']), (1, 2, 2))
        self.assertEqual(rows['base']['lost_long_covered'], 0)

    def test_empty_series_no_boxes_and_no_events(self):
        none = np.empty(0, int)
        blank = np.empty(0, bool)
        self.assertFalse(any(evaluate(blank, dict(M2=blank), dict(M2=none))['M2'].values()))
        off, on = np.zeros(3, bool), np.ones(3, bool)
        row = evaluate(on, dict(M2=off), dict(M2=none))['M2']
        self.assertEqual((row['boxes'], row['missed'], row['fn11']), (0, 1, 1))
        row = evaluate(off, dict(M2=on), dict(M2=np.array([2])))['M2']
        self.assertEqual((row['empty'], row['fp11'], row['peak_normal'], row['normal']), (1, 1, 1, 3))

    def test_invalid_inputs(self):
        y = np.array([1, 0, 1, 0])
        mask = np.array([1, 1, 0, 1], bool)
        peaks = np.array([1, 3])
        for bad in (y[None], y + 1, -y, y.astype(str), np.full(4, np.nan)):
            with self.assertRaises(ValueError):
                evaluate(bad, dict(M2=mask), dict(M2=peaks))
        for bad in (mask[None], mask[:-1], mask.astype(int)):
            with self.assertRaises(ValueError):
                evaluate(y, dict(M2=bad), dict(M2=peaks))
        for bad in (peaks[None], peaks.astype(float), peaks.astype(bool), peaks[:1],
                    peaks[::-1], [0, 0], [0, 1], [2, 3], [-1, 3], [0, 4]):
            with self.assertRaises(ValueError):
                evaluate(y, dict(M2=mask), dict(M2=np.asarray(bad)))
        for masks, centers in ((dict(A=mask), dict(A=peaks)), (dict(M2=mask), {}),
                               (dict(M2=mask), dict(M2=peaks, A=peaks))):
            with self.assertRaises(ValueError):
                evaluate(y, masks, centers)


if __name__ == '__main__':
    unittest.main()
