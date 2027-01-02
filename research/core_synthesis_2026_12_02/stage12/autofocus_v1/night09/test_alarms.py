import runpy
import unittest
from itertools import groupby
from pathlib import Path

import numpy as np
import alarms


def oracle(y, baseline, candidate, legacy):
    def mask(x):
        h = legacy['hcurve'](x, 'Bi')
        return h > legacy['thresh'](h, '0.1')

    def runs(bits):
        return [{i for i, _ in g} for on, g in groupby(enumerate(bits), lambda p: p[1]) if on]

    old, new = mask(baseline), mask(candidate)
    before_points, after_points = (set(np.flatnonzero(m)) for m in (old, new))
    truth = set(np.flatnonzero(y))
    predicted = runs(new)
    out = dict(alarms=len(predicted), empty=sum(a.isdisjoint(truth) for a in predicted),
               normal=len(after_points - truth))
    events = runs(y)
    for name, lo, hi in [('short', 1, 60), ('single', 1, 1), ('long', 61, len(y))]:
        group = [e for e in events if lo <= len(e) <= hi]
        before, after = [{i for i, e in enumerate(group) if not e.isdisjoint(points)}
                         for points in (before_points, after_points)]
        out['covered_' + name] = len(after)
        out['lost_' + name] = len(before - after)
        out['gain_' + name] = len(after - before)
    return out


class AlarmTests(unittest.TestCase):
    def test_event_identity_and_boundaries(self):
        y = np.zeros(160, int)
        y[[0, 4]] = y[8:68] = y[80:141] = y[158:] = 1
        old, new = np.zeros((2, len(y)))
        old[[0, 10, 100]] = 1
        new[[3, 4, 5, 9, 11, 70, 71, 159]] = 1
        out = alarms.evaluate(y, old, new)
        self.assertEqual(out, dict(alarms=5, empty=1, normal=4,
            covered_short=3, covered_single=1, covered_long=0,
            lost_short=1, lost_single=1, lost_long=1,
            gain_short=2, gain_single=1, gain_long=0))
        self.assertTrue(all(type(v) is int for v in out.values()))
        self.assertEqual(alarms.evaluate(y, new, old)['gain_long'], 1)

    def test_empty_and_constant(self):
        for n in (0, 1, 300):
            x = np.full(n, 7.)
            self.assertFalse(any(alarms.evaluate(np.ones(n), x, x).values()))
        x = np.zeros(20)
        x[[0, 1, -1]] = 1
        out = alarms.evaluate(np.zeros(20), x, x)
        self.assertEqual((out['alarms'], out['empty'], out['normal']), (2, 2, 3))

    def test_invalid(self):
        for i in range(3):
            for bad in (np.nan, np.inf, -np.inf):
                args = np.zeros((3, 4))
                args[i, 2] = bad
                with self.assertRaises(AssertionError):
                    alarms.evaluate(*args)
        x = np.zeros(4)
        for y in (x + 2, x[:-1], x[:, None]):
            with self.assertRaises(AssertionError):
                alarms.evaluate(y, x, x)

    def test_differential(self):
        legacy = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'vit_parallel4/code/legacy.py'))
        rng = np.random.default_rng(907)
        for n in (19, 199, 200, 731, 25000):
            y = rng.random(n) < .12
            y[n // 2:n // 2 + 61] = True
            old, new = rng.normal(size=(2, n)).astype(np.float32)
            self.assertEqual(alarms.evaluate(y, old, new), oracle(y, old, new, legacy))


if __name__ == '__main__':
    unittest.main()
