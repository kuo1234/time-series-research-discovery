"""Small regression tests for the paper's source deletion analysis."""
import csv
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_source_deletions as audit


class DeletionChecks(unittest.TestCase):
    def setUp(self):
        self.panels = audit.check_panels(audit.read('u279_counts.csv'))
        self.sources = audit.read('u279_sources.csv')
        self.pairs = audit.read('u279_paired.csv')

    def checked(self):
        return audit.check_sources(self.panels, self.sources, self.pairs)

    def test_scope_and_zero_support(self):
        result = {(r[0], r[1], r[3]): r[6:] for r in audit.deletions(self.checked())}
        self.assertEqual(len(result), 100)
        missing = {key for key, row in result.items() if row[-1] == 'NO_DENOMINATOR'}
        self.assertEqual(missing, {('REST150', 'loc_one', 'UCR'), ('REST150', 'loc_pair', 'IOPS')})
        for key in missing:
            self.assertEqual(result[key][:5], (0, 0, 0, 'NA', 'NA'))
        # U279 removes IOPS from BOTH parts, keeping a genuine zero difference.
        self.assertEqual(result['U279', 'loc_pair', 'IOPS'][:5], (34, 34, 12910, 0, '0.000000000'))
        self.assertEqual(result['U279', 'loc_one', 'Stock'][:4], (14, 24, 2851, 10))
        self.assertEqual(result['REST150', 'loc_one', ''][-1], 'ONE_SOURCE')

    def test_independent_subtraction(self):
        # Cross-check all omitted rows against panel minus held-out counts.
        rows = list(csv.DictReader(io.StringIO(audit.render().decode())))
        for r in rows:
            if r['scope'] == 'full':
                continue
            total = self.panels[r['panel']]
            src, = [s for s in self.sources if (s['panel'], s['endpoint'], s['source']) ==
                    (r['panel'], r['endpoint'], r['removed_source'])]
            k = r['endpoint'][4:]
            a = total[audit.A+'_'+k] - int(float(src['left_sum']))
            c = total[audit.C+'_'+k] - int(float(src['right_sum']))
            d = total[audit.DEN[k]] - int(float(src['denominator']))
            self.assertEqual(tuple(int(r[f]) for f in ('A_hits', 'C_hits', 'denominator')), (a, c, d))
            if d:
                self.assertEqual(int(r['net_C_minus_A']), c - a)
                self.assertAlmostEqual(float(r['delta_pp']), 100 * (c / d - a / d), places=8)

    def test_missing_zero_support_row(self):
        self.sources.remove(next(r for r in self.sources if r['denominator'] == '0.0'))
        with self.assertRaises(ValueError):
            self.checked()

    def test_duplicate(self):
        self.sources.append(self.sources[0])
        with self.assertRaises(ValueError):
            self.checked()

    def test_source_swap_keeps_panel_totals(self):
        left, right = [r for r in self.sources if r['panel'] == 'Old129' and
                       r['endpoint'] == 'loc_pair' and r['source'] in ('TAO', 'Stock')]
        left['source'], right['source'] = right['source'], left['source']
        with self.assertRaisesRegex(ValueError, 'source addition'):
            self.checked()

    def test_spurious_zero_rate(self):
        next(r for r in self.sources if r['denominator'] == '0.0')['delta'] = '0'
        with self.assertRaisesRegex(ValueError, 'undefined rate'):
            self.checked()

    def test_wrong_direction(self):
        self.sources[0]['left'] = audit.C
        with self.assertRaises(ValueError):
            self.checked()


if __name__ == '__main__':
    unittest.main()
