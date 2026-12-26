"""Synthetic checks only. Run with python -I test_matched.py."""

import json
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matched


def row(**changes):
    return dict({'sent': 1, 'short': 0, 'single': 0, 'long': 0,
                 'normal': 0, 'empty': 0, 'normal5': 0}, **changes)


class MatchedTests(unittest.TestCase):
    def test_joint_totals_allow_compensation_and_ties(self):
        hit = row(short=1, single=1)
        miss = row(normal=1, empty=1, normal5=4)
        fixed = row(sent=2, long=1, normal5=1)
        result = matched.summarize([([hit, miss], hit), ([hit, miss], miss),
                                    ([fixed], fixed)])
        self.assertEqual(result['n'], 4)
        self.assertEqual(result['as_good'], 3)  # both mixed draws and two hits
        self.assertEqual(result['informative_files'], 2)
        self.assertEqual(result['mean'], row(sent=4, short=1, single=1, long=1,
                                             normal=1, empty=1, normal5=5))
        self.assertEqual([r['count'] for r in result['distribution']], [1, 2, 1])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_each_core_field_can_decide_the_joint_event(self):
        for field in ('short', 'single', 'long', 'normal', 'normal5'):
            with self.subTest(field=field):
                options = [row(), row(**{field: 1})]
                best = options[0 if field in ('normal', 'normal5') else 1]
                result = matched.summarize([(options, best)])
                self.assertEqual(result['as_good'], 1)
                self.assertEqual(result['informative_files'], 1)
                self.assertEqual(result['mean'][field], 0.5)

    def test_duplicates_empty_and_metadata(self):
        a, b = row(), row(empty=1)
        result = matched.summarize([([a, a], a), ([a, b], a),
                                    ([a, row(extra=object())], a)])
        self.assertEqual(result['n'], 8)
        self.assertEqual(result['as_good'], 8)
        self.assertEqual(result['informative_files'], 0)
        self.assertEqual(result['mean'], row(sent=3, empty=0.5))
        self.assertEqual(result['distribution'], [row(sent=3, empty=i, count=4)
                                                   for i in (0, 1)])

    def test_ten_files(self):
        a, b = row(), row(long=1)
        result = matched.summarize([([a, b], b)] * 10)
        self.assertEqual(result['n'], 1024)
        self.assertEqual(result['as_good'], 1)
        self.assertEqual(result['distribution'][5]['count'], 252)

    def test_empty_product(self):
        result = matched.summarize([])
        self.assertEqual(result['n'], 1)
        self.assertEqual(result['as_good'], 1)
        self.assertEqual(result['mean'], row(sent=0))

    def test_invalid_inputs(self):
        a = row()
        for pairs in ([([], a)], [([a] * 3, a)], [([a, row(sent=2)], a)],
                      [([a], row(short=1))], [([a], a)] * 11,
                      [([a, row(short=-1)], a)], [([a, row(long=True)], a)],
                      [([a, {}], a)]):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                matched.summarize(pairs)


if __name__ == '__main__':
    unittest.main()
