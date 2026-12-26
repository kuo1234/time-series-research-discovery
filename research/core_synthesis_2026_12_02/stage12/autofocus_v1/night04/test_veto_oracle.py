"""Synthetic, standard-library checks. Run with python3 -I test_veto_oracle.py."""

from itertools import product
import json
from pathlib import Path
from runpy import run_path
import unittest

audit = run_path(str(Path(__file__).with_name('veto_oracle.py')))['audit']


def score(sent=0, short=0, long=0, normal=0, normal5=0, single=0, empty=0):
    return dict(sent=sent, short=short, long=long, normal=normal,
                normal5=normal5, single=single, empty=empty)


ZERO = score()
SHORT = score(1, short=1, single=1, normal5=4)
LONG = score(1, long=1)
MISS = score(1, normal=1, normal5=5, empty=1)


def brute(options, active):
    """Enumerate only tiny panels; monotonicity makes equal hit totals sufficient."""
    def total(rows, key):
        return sum(r[key] for r in rows)

    full = [max(rows, key=lambda r: r['sent']) for rows in options]
    quota = [r['sent'] for r in active]
    assignments = list(product(*options))
    keep = [a for a in assignments if all(total(a, k) == total(full, k)
                                          for k in ('short', 'long'))]
    capped = [a for a in assignments if total(a, 'sent') <= sum(quota)]
    safe = [a for a in capped if total(a, 'long') == total(full, 'long')]
    fixed = [a for a in assignments if [r['sent'] for r in a] == quota]
    return {
        'min_normal_keep_all': min(total(a, 'normal') for a in keep),
        'min_sent_keep_all': min(total(a, 'sent') for a in keep),
        'min_normal5_keep_all': min(total(a, 'normal5') for a in keep),
        'sent_cap': sum(quota),
        'max_short_total': max(total(a, 'short') for a in capped),
        'max_short_total_keep_long': max((total(a, 'short') for a in safe), default=None),
        'keep_long_feasible': bool(safe),
        'max_short_per_file': max(total(a, 'short') for a in fixed),
    }


class VetoOracleTests(unittest.TestCase):
    def test_exhaustive_small_panels(self):
        # Each synthetic window hits a distinct singleton, a distinct long, or nothing.
        cases = []
        for n in range(3):
            for windows in product((SHORT, LONG, MISS), repeat=n):
                rows = []
                for mask in product((0, 1), repeat=n):
                    selected = [w for w, take in zip(windows, mask) if take]
                    rows.append({k: sum(w[k] for w in selected) for k in ZERO})
                cases.extend((rows, actual) for actual in rows)
        for (a, x), (b, y) in product(cases, repeat=2):
            self.assertEqual(audit([a, b], [x, y]), brute([a, b], [x, y]))

    def test_reallocation_and_long_constraint(self):
        options = [[ZERO, MISS], [SHORT, score(2, short=1, long=1, single=1, normal5=4),
                                 ZERO, LONG]]
        out = audit(options, [MISS, ZERO])
        self.assertEqual(out['max_short_total'], 1)
        self.assertEqual(out['max_short_per_file'], 0)
        self.assertTrue(out['keep_long_feasible'])
        self.assertEqual(out['max_short_total_keep_long'], 0)
        out = audit(options, [ZERO, ZERO])
        self.assertFalse(out['keep_long_feasible'])
        self.assertIsNone(out['max_short_total_keep_long'])
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

    def test_repeated_event_and_ignored_metadata(self):
        # Same short run straddles a cell boundary. Only one window is needed.
        a, b = score(1, short=1, normal5=4), score(1, short=1, normal5=1)
        options = [[score(2, short=1, normal5=5), a, ZERO, b], [ZERO, MISS]]
        out = audit(options, [dict(a, extra=object()), MISS])
        self.assertEqual(out['min_normal5_keep_all'], 1)
        self.assertEqual(out['min_sent_keep_all'], 1)
        self.assertEqual(out['min_normal_keep_all'], 0)
        self.assertEqual(out['max_short_total'], 1)

    def test_empty_and_full_size(self):
        self.assertEqual(audit([], []), brute([], []))
        full = score(2, short=2, single=2, normal5=8)
        out = audit([[ZERO, SHORT, SHORT, full]] * 16, [full] * 16)
        self.assertEqual(out['max_short_total_keep_long'], 32)
        self.assertEqual(out['max_short_per_file'], 32)
        self.assertEqual(out['min_sent_keep_all'], 32)

    def test_invalid(self):
        for options, active in [([[ZERO]], []), ([[ZERO]] * 17, [ZERO] * 17),
                                ([[]], [ZERO]), ([[SHORT]], [SHORT]),
                                ([[ZERO, score(3)]], [ZERO]), ([[ZERO, SHORT]], [LONG]),
                                ([[ZERO, SHORT, LONG, score(2)]], [ZERO]),
                                ([[score(normal=1)]], [ZERO])]:
            self.assertRaises(ValueError, audit, options, active)
        for bad in ({}, None, score(empty=-1), score(single=True), score(long=0.0)):
            self.assertRaises(ValueError, audit, [[ZERO, bad]], [ZERO])
            self.assertRaises(ValueError, audit, [[ZERO]], [bad])


if __name__ == '__main__':
    unittest.main()
