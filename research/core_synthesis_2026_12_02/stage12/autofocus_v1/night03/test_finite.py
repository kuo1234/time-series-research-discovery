"""Small-domain enumeration oracle for finite.compare."""

from collections import Counter
from itertools import product
import json
import unittest

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from finite import compare


HITS = ('hit_s', 'hit_i', 'hit_l')
FIELDS = HITS + ('lost_s', 'lost_l', 'normal', 'normal_up')


def row(s, i, l, lost_s=0, lost_l=0, normal=2, normal_up=0):
    return dict(zip(FIELDS, (s, i, l, lost_s, lost_l, normal, normal_up)))


def brute(support, observed):
    n = safe = as_good = 0
    sums = Counter()
    hist = Counter()
    for choice in product(*support):
        n += 1
        totals = {k: sum(r[k] for r in choice) for k in FIELDS}
        sums.update(totals)
        hist[str(totals['hit_s'])] += 1
        if any(r['lost_s'] or r['lost_l'] or r['normal_up'] for r in choice):
            continue
        safe += 1
        if all(totals[k] >= sum(r[k] for r in observed) for k in HITS):
            as_good += 1
    return dict(n=n, safe=safe, as_good=as_good,
                mean={k: sums[k] / n for k in FIELDS}, histogram=dict(hist))


class TestFinite(unittest.TestCase):
    def test_all_observations(self):
        support = [
            [row(1, 1, 2), row(2, 0, 1), row(3, 2, 3, lost_l=1)],
            [row(2, 1, 1), row(1, 0, 2), row(3, 2, 3, lost_s=1),
             row(3, 2, 3, normal=3, normal_up=1)],
            [row(0, 0, 1, normal=0), row(1, 1, 0, normal=1)],
        ]
        for observed in product(*support):
            self.assertEqual(compare(support, list(observed)), brute(support, observed))

    def test_duplicates_and_extras(self):
        a = row(1, 0, 1)
        support = [[dict(a, tag=1), dict(a, tag=2), row(0, 0, 1)], [a]]
        result = compare(support, [dict(a, tag=99), a])
        self.assertEqual(result, brute(support, [a, a]))
        self.assertEqual(result['as_good'], 2)
        self.assertEqual(result['histogram'], {'1': 1, '2': 2})
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_no_safe_choice(self):
        a = row(1, 1, 1, normal=3, normal_up=1)
        b = row(1, 1, 1, normal=0)
        self.assertEqual(compare([[a], [b]], [a, b]), brute([[a], [b]], [a, b]))

    def test_invalid_support(self):
        a = row(1, 1, 1)
        b = dict(a, normal=1)
        for support, obs in [([[a]], []), ([[]], [a]), ([[a], [b]], [b, a]),
                             ([[a, {}]], [a]), ([[a]], [dict(a, hit_i=1.0)])]:
            with self.assertRaises(ValueError):
                compare(support, obs)

    def test_ten_files(self):
        a = row(1, 1, 1)
        result = compare([[a] * 5 + [row(0, 0, 0)] for _ in range(10)], [a] * 10)
        self.assertEqual(result['n'], 6 ** 10)
        self.assertEqual(result['safe'], 6 ** 10)
        self.assertEqual(result['as_good'], 5 ** 10)
        self.assertEqual(sum(result['histogram'].values()), 6 ** 10)


if __name__ == '__main__':
    unittest.main()
