"""Run with python test_events.py."""
import unittest
import numpy as np
from events import score


def oracle(y, boxes, reference, current):
    # Tiny inputs only: use sets of literal positions, not an ID map.
    runs = []
    for i, value in enumerate(y):
        if value:
            if not i or not y[i - 1]:
                runs.append(set())
            runs[-1].add(i)
    covered = {i for a, b in boxes for i in range(a, b)}
    outside = {j for j, run in enumerate(runs) if run.isdisjoint(covered)}
    old, now = [{j for j, run in enumerate(runs) if run.intersection(points)}
                for points in (reference, current)]
    windows = [list(y[max(0, i - 2):i + 3]) for i in current]
    out = dict(sent=len(current), normal=sum(not y[i] for i in current),
               normal5=sum(w.count(0) for w in windows), empty=sum(not any(w) for w in windows),
               extension=len(now - outside),
               repeat=sum(max(0, len(run.intersection(current)) - 1) for run in runs))
    for change, group in [('', now), ('lost_', old - now), ('gain_', now - old)]:
        for prefix, ids in [('', group & outside), ('all_', group)]:
            sizes = [len(runs[j]) for j in ids]
            out[prefix + change + 'single'] = sizes.count(1)
            out[prefix + change + 'short'] = sum(s <= 60 for s in sizes)
            out[prefix + change + 'long'] = sum(s > 60 for s in sizes)
    return out


class EventTests(unittest.TestCase):
    def check(self, y, boxes, ref, cur):
        result = score(np.asarray(y), boxes, ref, cur)
        self.assertEqual(result, oracle(y, boxes, ref, cur))
        self.assertTrue(all(type(v) is int for v in result.values()))

    def test_boundaries(self):
        self.check([], [], [], [])
        self.check([0, 0, 0], [], [], [0, 2])
        self.check([1], [[0, 1]], [0], [])
        self.check([1, 0, 1, 0, 1], [], [0, 4], [2, 4])
        y = [1]*60 + [0] + [1]*61 + [0] + [1]*61
        self.check(y, [[60, 61]], [0, 61], [59, 123, 183])
        self.check(y, [[122, 124], [59, 61], [59, 62]], [0, 61], [0, 1, 183])

    def test_random(self):
        rng = np.random.default_rng(9)
        for _ in range(300):
            n = int(rng.integers(1, 30))
            def sample():
                return rng.choice(n, size=rng.integers(n + 1), replace=False).tolist()
            boxes = [sorted(rng.choice(n + 1, 2, replace=False)) for _ in range(rng.integers(5))]
            self.check(rng.integers(2, size=n), boxes, sample(), sample())

    def test_invalid(self):
        for y in ([[0]], [2], [-1], [.5], [np.nan], ['0']):
            with self.assertRaises(ValueError):
                score(y, [], [], [])
        for boxes in ([0, 1], [[0, 1, 2]], [[0., 1.]], [[-1, 1]], [[1, 1]], [[2, 1]], [[0, 3]]):
            with self.assertRaises(ValueError):
                score([0, 1], boxes, [], [])
        for bad in ([0, 0], [1.0], [True], [-1], [2], [[0]], np.array([2**64-1], dtype='u8')):
            for ref, cur in [(bad, []), ([], bad)]:
                with self.assertRaises(ValueError):
                    score([0, 1], [], ref, cur)


if __name__ == '__main__':
    unittest.main()
