"""Synthetic only. Run python3 -B test_alarms11.py in night11."""
import unittest

import numpy as np
from scipy.special import ndtri

from alarms11 import propose
from night10.evaluate import _bi, _runs


def case(n=1000):
    x = {k: np.zeros(n) for k in 'd w2 c c2 deep fine local ink'.split()}
    x['d'][100:200] = 10
    x['d'][400:412] = 8
    x['d'][680:700] = 9
    for k in ('fine', 'local', 'ink'):
        x[k][500:501] = 1
    x['w2'][800:801] = 2
    x['deep'][850:911] = 1
    curves = {k: x['d'].copy() for k in 'M2 R1 R6 R7 U2 N1 N2 N3'.split()}
    curves['R1'] = x['w2'].copy()
    return x, curves


def baseline(curves):
    b = _bi(curves['M2'])
    return b > b.mean() + ndtri(.9) * b.std()


class Exchanges(unittest.TestCase):
    def test_one_donor_and_destinations(self):
        x, curves = case()
        base = baseline(curves)
        out = propose(x, curves)
        self.assertEqual(set(out), {'Xdrop', 'Xshort', 'Xpoints', 'Xstrict', 'Xlong', 'Xw2'})
        self.assertEqual(_runs(base)[0].tolist(), [100, 402, 680])
        kept = base.copy()
        kept[402:410] = False
        np.testing.assert_array_equal(out['Xdrop'], kept)
        for arm, peak in [('Xshort', 500), ('Xpoints', 500), ('Xstrict', 500),
                          ('Xlong', 880), ('Xw2', 800)]:
            mask = out[arm]
            self.assertEqual(mask.dtype, np.bool_)
            self.assertTrue(mask[peak])
            np.testing.assert_array_equal(mask & base, kept)
            self.assertEqual(len(_runs(mask)[0]), 3)
            self.assertEqual(mask.sum(), kept.sum() + (5 if arm == 'Xshort' else 8))

    def test_veto_even_partial_support_and_no_expert_stitching(self):
        for keys in [('deep',), ('c', 'c2'), ('fine', 'local', 'ink')]:
            x, curves = case()
            for k in keys:
                x[k][409:470] = 1
            for mask in propose(x, curves).values():
                np.testing.assert_array_equal(mask, baseline(curves))
        x, curves = case()
        x['c'][380:441] = x['c2'][380:410] = x['deep'][410:441] = 1
        self.assertTrue(propose(x, curves)['Xpoints'][500])

    def test_signed_ink_rejection_and_no_merging(self):
        x, curves = case()
        x['ink'][500] = -1
        for k in ('fine', 'local', 'ink'):
            x[k][200] = 1
        x['deep'][:] = 0
        out = propose(x, curves)
        for arm in ('Xpoints', 'Xstrict', 'Xshort', 'Xlong', 'Xw2'):
            np.testing.assert_array_equal(out[arm], baseline(curves))
        self.assertLess(out['Xdrop'].sum(), baseline(curves).sum())

    def test_two_eligible_runs_and_ties(self):
        x, curves = case()
        x['d'][400:412] = curves['M2'][400:412] = 7
        x['d'][680:700] = curves['M2'][680:700] = 8
        for k in ('fine', 'local', 'ink'):
            x[k][600] = 1
        out = propose(x, curves)
        self.assertTrue(out['Xpoints'][500])
        self.assertFalse(out['Xpoints'][600])
        self.assertTrue(out['Xpoints'][690])
        self.assertFalse(out['Xpoints'][405])
        self.assertEqual(out['Xshort'].sum(), baseline(curves).sum())

    def test_short_fits_but_equal_width_would_merge(self):
        x, curves = case()
        for k in ('fine', 'local', 'ink'):
            x[k][500] = 0
            x[k][203] = 1
        out = propose(x, curves)
        self.assertTrue(out['Xshort'][201:206].all())
        self.assertFalse(out['Xshort'][200])
        for arm in ('Xpoints', 'Xstrict', 'Xw2'):
            np.testing.assert_array_equal(out[arm], baseline(curves))

    def test_strict_abstention_and_width_only_protection(self):
        x, curves = case()
        x['d'][400:412] = curves['M2'][400:412] = 6
        x['d'][680:700] = curves['M2'][680:700] = 7
        out = propose(x, curves)
        self.assertTrue(out['Xpoints'][500])
        np.testing.assert_array_equal(out['Xstrict'], baseline(curves))
        x['d'].fill(0)
        x['d'][100:400] = 10
        curves['M2'] = x['d'].copy()
        b = _bi(curves['M2'])
        self.assertLess((b.max() - b.mean()) / b.std(), 2)
        for mask in propose(x, curves).values():
            np.testing.assert_array_equal(mask, baseline(curves))

    def test_budget_and_replay(self):
        rng = np.random.default_rng(11)
        for n in (1, 5, 60, 61, 199, 500, 10000):
            x, curves = case(n)
            for a in (*x.values(), *curves.values()):
                a[:] = rng.normal(size=n)
                a.flags.writeable = False
            base = baseline(curves)
            out = propose(x, curves)
            replay = propose(x, curves)
            for arm, mask in out.items():
                np.testing.assert_array_equal(mask, replay[arm])
                self.assertLessEqual(len(_runs(base & ~mask)[0]), 1)
                self.assertLessEqual(len(_runs(mask & ~base)[0]), 1)
                if arm != 'Xdrop':
                    self.assertEqual(len(_runs(mask)[0]), len(_runs(base)[0]))
                if arm not in ('Xshort', 'Xdrop'):
                    self.assertEqual(mask.sum(), base.sum())
                self.assertLessEqual(mask.sum(), base.sum())

    def test_no_budget_and_invalid_input(self):
        x, curves = case()
        curves['M2'].fill(0)
        self.assertFalse(any(m.any() for m in propose(x, curves).values()))
        with self.assertRaises(ValueError):
            propose(dict(x, truth=x['d']), curves)
        with self.assertRaises(ValueError):
            propose(x, dict(curves, R1=np.zeros(1)))
        x['ink'][8] = np.nan
        with self.assertRaises(ValueError):
            propose(x, curves)


if __name__ == '__main__':
    unittest.main()
