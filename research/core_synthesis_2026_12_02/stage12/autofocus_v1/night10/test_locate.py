"""Synthetic checks only. Run with python3 -B test_locate.py."""
import json
import unittest

import numpy as np

from locate import propose, score


def blank(n=480):
    return {key: np.zeros(n) for key in ('d', 'w2', 'c', 'c2', 'local', 'fine', 'deep', 'ink')}


def plans(w=(), l=(), s=(), l7=(), s7=()):
    return dict(W2=list(w), L6=list(l), S6=list(s), L7=list(l7), S7=list(s7))


class LocateTest(unittest.TestCase):
    def test_w2_priority_geometry_and_partial_cell(self):
        for n, points in [(0, []), (4, []), (5, [2]), (10, [2, 7])]:
            self.assertEqual(propose(blank(n), []), plans(points))
        x = blank(65)
        x['w2'][[1, 58, 61, 63, 27, 33, 34, 38, 39, 62]] = [
            99, 98, 97, 96, 95, 94, 10, 9, 8, 8]
        boxes = np.array([[29, 32], [30, 31]])
        self.assertEqual(propose(x, boxes), plans([34, 39]))
        x['w2'][62] = 11
        self.assertEqual(propose(x, boxes), plans([62, 34]))
        self.assertEqual(propose(x, [[0, 65]]), plans())

    def test_long_first_signed_ink_and_spacing(self):
        x = blank()
        x['deep'][60:121] = 1
        for k in ('fine', 'd', 'local'):
            x[k][[90, 94, 95, 155]] = [12, 11, 3, 3]
        p = propose(x, [])
        self.assertEqual(p, plans([2, 7], [90], [95], [90], [95]))
        json.dumps(p)
        x['local'][:] = 0
        x['ink'][:] = -10
        x['ink'][155] = -1
        self.assertEqual(propose(x, []), plans([2, 7], [90], [], [90]))
        x['ink'][155] = 1
        self.assertEqual(propose(x, [])['S6'], [155])

    def test_no_expert_stitching_and_full_support(self):
        x = blank()
        x['c'][60:121] = 1
        x['c2'][60:90] = x['deep'][90:121] = 1
        self.assertEqual(propose(x, []), plans([2, 7]))
        x['c2'][90:121] = 1
        # Only one 61-point opening; touching either end closes it.
        for a, b, want in [(60, 121, [90]), (61, 121, []), (60, 120, [])]:
            p = propose(x, [[0, a], [b, 480]])
            self.assertEqual(p['L6'], want)
            self.assertEqual(p['L7'], want)

    def test_low_tail_normalization_and_short_only(self):
        x = blank(600)
        x['deep'][:240] = np.linspace(-1, 1, 240)
        x['deep'][240:] = 10
        p = propose(x, [])
        self.assertFalse(p['L6'])
        self.assertTrue(p['L7'])
        x['deep'][:] = 0
        for k in ('d', 'fine', 'ink'):
            x[k][20:24] = 1
            x[k][46] = 2
        self.assertEqual(propose(x, [[48, 49]]), plans([2, 7], [], [21], [], [21]))

    def test_matched_prefix_gross_changes_and_exact_centers(self):
        y = np.zeros(300, int)
        y[10] = y[20] = y[31] = y[41] = y[80] = 1
        y[100:161] = 1
        p = plans([20, 80], [130], [41], [], [30])
        rows = score(y, [[9, 11]], [10], p)
        self.assertEqual(set(rows), {'W2', 'L6', 'L7'})
        for r in rows.values():
            self.assertTrue(all(type(v) is int for v in r.values()))
            self.assertEqual((r['D_single'], r['D_lost_short'], r['D_lost_long']), (1, 0, 0))
        a, b = rows['L6'], rows['L7']
        self.assertEqual((a['gain_short'], a['lost_short'], a['lost_single']), (1, 2, 2))
        self.assertEqual((a['gain_long'], a['long_L_only'], a['long_S_only']), (1, 1, 0))
        self.assertEqual((b['sent'], b['ref_sent'], b['lost_single']), (1, 1, 1))
        self.assertEqual((b['normal'], b['normal5'], b['empty'], b['short']), (1, 4, 0, 0))
        self.assertEqual(rows['W2']['single'], 2)
        json.dumps(rows)

    def test_distinct_ids_extension_and_D_exclusion(self):
        y = np.zeros(360, int)
        y[:61] = y[100:160] = y[180:300] = 1
        p = plans([30, 110], [210], [260], [], [220])
        r = score(y, [[0, 1]], [120], p)
        self.assertEqual((r['W2']['extension'], r['W2']['D_repeat'], r['W2']['short']), (1, 1, 0))
        self.assertEqual((r['L6']['long'], r['L6']['repeat'], r['L6']['long_both']), (1, 1, 1))
        self.assertEqual((r['L7']['long_S_only'], r['L7']['long_L_only']), (1, 0))
        self.assertEqual(r['L6']['D_short'], 1)
        self.assertEqual(r['L6']['D_long'], 0)

    def test_clean_and_rejections(self):
        x = blank()
        rows = score(np.zeros(480), [], [], propose(x, []))
        self.assertEqual((rows['W2']['empty'], rows['W2']['normal5']), (2, 10))
        self.assertEqual((rows['L6']['sent'], rows['L6']['ref_sent']), (0, 0))
        for bad in (np.zeros(479), np.zeros(480, np.float32), np.full(480, np.nan)):
            with self.assertRaises(ValueError):
                propose(dict(x, w2=bad), [])
        with self.assertRaises(ValueError):
            propose(x, [[10, 10]])
        for p in (plans([58]), plans([10, 14]), plans([10], [90]), plans([], [], [100])):
            with self.assertRaises(ValueError):
                score(np.zeros(480), [[60, 61]], [], p)


if __name__ == '__main__':
    unittest.main()
