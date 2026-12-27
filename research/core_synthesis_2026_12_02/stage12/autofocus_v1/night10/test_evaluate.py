"""Synthetic tests only. Run python3 -B test_evaluate.py from night10."""
import runpy
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import evaluate


def curves(x, **overrides):
    return {f'R{i}': overrides.get(f'R{i}', x) for i in range(8)}


class EvaluationTests(unittest.TestCase):
    def test_empty_and_single_class(self):
        for n in (0, 1, 300):
            for label in (0, 1):
                out = evaluate(np.full(n, label), curves(np.ones(n)))
                self.assertEqual(list(out), ['alpha', 'pts', 'fp'])
                for policy, rows in out.items():
                    self.assertEqual(set(rows), set(curves(None)))
                    for row in rows.values():
                        self.assertTrue(all(type(v) is int for v in row.values()))
                        if policy == 'fp' and label and n:
                            self.assertEqual(row['points'], n)
                            self.assertEqual(row['gain_long_R0'], int(n > 60))
                            self.assertEqual(row['gain_single_R0'], int(n == 1))
                            self.assertEqual(row['gain_short_R1'], 0)
                        else:
                            self.assertFalse(any(row.values()))

    def test_tied_prefix_and_references(self):
        y = np.zeros(20, int)
        y[[0, 2, 3, 5]] = 1
        base, other = np.zeros((2, len(y)))
        base[[1, 5]] = 1
        other[[5, 1, 0, 4]] = [4, 3, 2, 1]
        out = evaluate(y, curves(base, R1=np.ones(len(y)), R2=other))
        pts, fp = out['pts']['R1'], out['fp']['R1']
        self.assertEqual((pts['points'], pts['normal'], pts['single']), (2, 1, 1))
        self.assertEqual((pts['gain_single_R0'], pts['lost_single_R0']), (1, 1))
        self.assertEqual((fp['points'], fp['normal'], fp['short']), (4, 1, 2))
        self.assertEqual((fp['peak_short'], fp['peak_single']), (1, 1))
        self.assertEqual(out['alpha']['R1']['active'], 0)
        self.assertEqual(out['pts']['R2']['lost_single_R1'], 1)
        self.assertEqual(out['fp']['R2']['lost_single_R1'], 0)
        self.assertEqual(out['fp']['R2']['lost_short_R1'], 1)
        self.assertEqual(out['fp']['R2']['gain_single_R1'], 1)
        self.assertEqual(out['fp']['R2']['gain_single_R0'], 1)

    def test_long_identity_and_fragments(self):
        y = np.zeros(190, bool)
        y[1:62] = y[63:124] = y[125:186] = True
        base, other = np.zeros((2, len(y)))
        base[[3, 66, 120]] = other[[125, 127, 140]] = 1
        for rows in evaluate(y, curves(base, R1=other)).values():
            r = rows['R1']
            self.assertEqual((r['gain_long_R0'], r['lost_long_R0']), (1, 2))
            self.assertEqual((r['lost_any_long_R0'], r['lost_any_long_R1']), (1, 0))
            self.assertEqual((r['fragmented_long'], r['extra_long']), (1, 2))
            self.assertEqual((r['long'], r['peak_long']), (1, 1))
            self.assertEqual(rows['R7']['gain_long_R1'], 2)
            self.assertEqual(rows['R7']['lost_long_R1'], 1)
            self.assertEqual(rows['R7']['lost_any_long_R1'], 1)

    def test_alarm_starting_before_long_event(self):
        y = np.zeros(150, int)
        y[1:61] = y[62:123] = 1
        x = np.zeros(len(y))
        x[[60, 61, 62, 90, 149]] = [2, 4, 3, 2, 3]
        row = evaluate(y, curves(x))['alpha']['R0']
        self.assertEqual((row['short'], row['long'], row['single']), (1, 1, 0))
        self.assertEqual((row['normal'], row['alarms'], row['empty']), (2, 3, 1))
        self.assertEqual((row['peak_short'], row['peak_long'], row['peak_normal']), (0, 1, 2))
        self.assertEqual((row['fragmented_long'], row['extra_long']), (1, 1))

    def test_night09(self):
        # matched.py performs file I/O on import. Reproduce its two budgets
        # independently here, using NIGHT09's actual alarm code as oracle.
        old = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'night09/alarms.py'))
        rng = np.random.default_rng(1009)
        for n in (19, 199, 200, 731, 12000):
            y = rng.random(n) < .12
            y[n // 2:n // 2 + 61] = True
            scores = {k: rng.integers(0, 8, n).astype(float) for k in curves(None)}
            scores['R7'] = np.zeros(n)
            out = evaluate(y, scores)
            base = old['_mask'](scores['R0'])
            events = old['_runs'](y)
            sizes = events[1] - events[0]
            for arm, x in scores.items():
                row = out['alpha'][arm]
                for key, count in old['evaluate'](y, scores['R0'], x).items():
                    name = key.removeprefix('covered_')
                    if key.startswith(('gain_', 'lost_')):
                        name += '_R0'
                    self.assertEqual(row[name], count)

                def ew(z):
                    return pd.Series(z).ewm(span=max(1, n // 100), adjust=True).mean().to_numpy()

                bi = (ew(x) + ew(x[::-1])[::-1]) / 2
                order = np.argsort(-bi, kind='stable')
                pts = np.zeros(n, bool)
                pts[order[:base.sum()]] = True
                fp = np.zeros(n, bool)
                fp[order] = (~y[order]).cumsum() <= base[~y].sum()
                for policy, mask in [('pts', pts), ('fp', fp)]:
                    row = out[policy][arm]
                    self.assertEqual(row['points'], mask.sum())
                    self.assertEqual(row['normal'], mask[~y].sum())
                    runs = old['_runs'](mask)
                    self.assertEqual(row['alarms'], len(runs[0]))
                    self.assertEqual(row['empty'], (~old['_hits'](y, runs)).sum())
                    hits = old['_hits'](mask, events)
                    for name, group in [('single', sizes == 1), ('short', sizes <= 60),
                                        ('long', sizes > 60)]:
                        self.assertEqual(row[name], (group & hits).sum())

    def test_invalid(self):
        y = np.zeros(3)
        for invalid in (y + 2, y[:, None], y + np.nan):
            with self.assertRaises(ValueError):
                evaluate(invalid, curves(y))
        for invalid in (y[:-1], y[:, None], y + np.inf, y.astype(np.complex128)):
            with self.assertRaises(ValueError):
                evaluate(y, curves(y, R7=invalid))
        with self.assertRaises(ValueError):
            evaluate(y, {'R0': y, 'R1': y})


if __name__ == '__main__':
    unittest.main()
