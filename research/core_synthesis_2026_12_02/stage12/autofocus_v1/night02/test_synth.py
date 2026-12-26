"""Run with python -I test_synth.py in a NumPy environment."""
import json
from pathlib import Path
import sys
import unittest
from collections import Counter, defaultdict

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth import make
from score_synth import evaluate


class SynthTest(unittest.TestCase):
    def setUp(self):
        self.x, self.m = make()
        self.n = len(self.m)
        self.target = np.array([r['center'] - r['seedpos'] + 2 for r in self.m])

    def test_design(self):
        x2, m2 = make()
        np.testing.assert_array_equal(self.x, x2)
        self.assertEqual(self.m, m2)
        self.assertEqual(self.x.shape, (120, 60))
        self.assertEqual(self.x.dtype, np.float32)
        self.assertTrue(((self.x >= 0) & (self.x <= 1)).all())
        groups = defaultdict(dict)
        for r, x in zip(self.m, self.x):
            self.assertEqual(set(r), {'group', 'kind', 'width', 'center', 'seedpos'})
            groups[r['group']][r['kind'], r['width']] = (r, x)
        self.assertEqual(len(groups), 20)
        cells, hint_cells, polarities = Counter(), Counter(), Counter()
        for group, rows in groups.items():
            self.assertEqual(len(rows), 6)
            r, base = rows['none', 0]
            c, s = r['center'], r['seedpos']
            self.assertEqual({(m['center'], m['seedpos']) for m, _ in rows.values()}, {(c, s)})
            cells[c % 4, s - c] += 1
            hint_cells[s, s - c] += 1
            sign = np.sign(rows['inject', 1][1][c] - base[c])
            polarities[group.split('-')[0], int(sign)] += 1
            for w in (1, 3, 5, 15):
                y = rows['inject', w][1]
                expected = .28 * sign * (np.abs(np.arange(60) - c) <= w // 2)
                np.testing.assert_allclose(y - base, expected, atol=1e-7)
            z = rows['stroke', 0][1]
            self.assertGreater(abs(z[c] - z[c-1]), .27)
            np.testing.assert_array_equal(np.flatnonzero(z != base), np.arange(c-4, c+4))
        self.assertEqual(cells, {(p, d): 1 for p in range(4) for d in range(-2, 3)})
        self.assertEqual(hint_cells, {(s, d): 1 for s in (24, 29, 30, 35) for d in range(-2, 3)})
        self.assertEqual(polarities, {(f, s): 5 for f in ('wave', 'drift') for s in (-1, 1)})

    def test_paired(self):
        p = np.zeros((self.n, 5))
        for i, m in enumerate(self.m):
            # Group-specific level and a single known peak per event.
            p[i] = int(m['group'].split('-')[1]) * 100
            p[i, self.target[i]] += 6 if m['kind'] == 'stroke' else m['width']
        result = evaluate(self.m, {'oracle': p, 'flat': np.zeros_like(p)})
        json.dumps(result, allow_nan=False)
        self.assertEqual(result['center_blind_exact'], .2)
        out = result['methods']['oracle']
        self.assertEqual(out['stroke']['max_vs_none']['wins'], 20)
        self.assertEqual(out['stroke']['anchor_rate'], 1.)
        self.assertEqual(out['none']['anchor_rate'], .2)
        for w, row in out['widths'].items():
            self.assertEqual(row['exact'], 1.)
            self.assertEqual(row['exact_vs_blind']['wins'], 16)
            self.assertEqual(row['max_vs_none']['median_delta'], int(w))
            self.assertEqual(row['max_vs_stroke']['losses'], 20 if int(w) < 6 else 0)
            if w != '1':
                self.assertEqual(row['max_vs_spike']['mean_delta'], int(w)-1)
            flat = result['methods']['flat']['widths'][w]
            self.assertEqual(flat['exact'], .2)
            self.assertEqual(flat['max_vs_none']['ties'], 20)
        order = np.arange(self.n)[::-1]
        shuffled = evaluate([self.m[i] for i in order], {'oracle': p[order]})
        self.assertEqual(shuffled['methods']['oracle'], out)

    def test_ties(self):
        # Each target except the last has a lower-priority competitor.
        p = np.full((self.n, 5), -3.)
        for i, t in enumerate(self.target):
            p[i, t] = p[i, [4, 3, 0, 0, 4][t]] = -1.
        out = evaluate(self.m, {'tie': p})['methods']['tie']
        self.assertEqual(out['widths']['1']['exact'], 1.)

    def test_invalid(self):
        for a in (np.zeros((self.n, 4)), np.full((self.n, 5), np.nan),
                  np.full((self.n, 5), np.inf)):
            with self.assertRaises(ValueError):
                evaluate(self.m, {'bad': a})
        with self.assertRaises(ValueError):
            evaluate(self.m[1:], {'bad': np.zeros((self.n - 1, 5))})
        self.m[0]['seedpos'] += 1
        with self.assertRaises(ValueError):
            evaluate(self.m, {'bad': np.zeros((self.n, 5))})


if __name__ == '__main__':
    unittest.main()
