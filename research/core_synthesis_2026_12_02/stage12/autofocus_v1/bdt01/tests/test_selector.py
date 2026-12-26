"""Artificial, label-free BDT01 selection tests. Run with python -B test_selector.py."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

if __package__:
    from . import selector as sel
else:
    import selector as sel


QUERY = [40, 30, 15, 15]
BACK = [40, 18, 21, 21]
OTHER = [40, 24, 27, 9]
TIE = [40, 20, 25, 15]
VETO = [45, 17, 19, 19]


def fixture(*backgrounds):
    starts = np.arange(18, dtype=np.int64) * 60
    starts[-1] -= 1  # Tail overlaps the preceding W60 by one time unit.
    dual = np.ones((len(starts), 60), dtype=np.float64)
    data = dict(s60=starts, dual=dual)
    for name in sel.LAYERS.values():
        data[name] = np.broadcast_to(np.arange(1, 9), (len(starts), 15, 8)).copy()
    rows = []
    for k, ref in enumerate(backgrounds or (BACK,)):
        box, col = divmod(k, 3)
        col += box * 4
        if k % 3 == 0:
            t = 16 * box + 15
            rows.append([box, 0, t, t, 0, col + 3, t, t + 1])
        t = 4 * col
        rows.append([box, k % 3 + 1, t + 1, t, 0, col, t, t + 4])
        dual[0, t:t+4] = QUERY
        dual[1:, t:t+4] = ref
    data['slots'] = np.array(rows, dtype=np.int64)
    return data


def predict(data, ordinal=0):
    ans = sel.select(data, ordinal)
    ans.pop('cost')
    return ans


class TestSelector(unittest.TestCase):
    def test_empty_and_contract(self):
        data = {key: a[:0] for key, a in fixture().items()}
        ans = sel.select(data, np.int64(9))
        fixed = ('ZB ZD P B2 T2 P-B P-T P1 L4 L12 CONV NEG POS NEG_INK NO_VETO '
                 'STRICT LOOSE SHAPE').split()
        random = {f'{name}:{k}' for name in ('R-MOVE', 'R-POS', 'R-ALT') for k in range(100)}
        self.assertEqual(set(ans['points']), set(fixed) | random)
        self.assertEqual(set(ans['cost']), set(ans['points']))
        self.assertEqual(set(ans['random']), random)
        self.assertTrue(all(not xs for xs in ans['points'].values()))
        self.assertEqual(ans['info'], [])
        self.assertTrue(all(row['status'] == 'NO_CONTRAST' for row in ans['random'].values()))
        self.assertTrue(all(t['wall'] >= 0 and t['cpu'] >= 0 for t in ans['cost'].values()))
        json.dumps(ans, allow_nan=False)

    def test_reordering_workers_and_input_boundary(self):
        data = fixture(BACK, OTHER, QUERY, VETO)
        before = {k: a.copy() for k, a in data.items()}
        expected = predict(data, 2)
        for key in data:
            np.testing.assert_array_equal(data[key], before[key])
        shuffled = dict(data, slots=data['slots'][::-1])
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(predict, [shuffled, data], [2, 2]))
        self.assertEqual(results, [expected, expected])
        self.assertEqual(predict(shuffled, 3)['info'], expected['info'])
        for key in ('labels', 'capacity_answers', 'score_path', 'file_id'):
            with self.assertRaises(ValueError):
                sel.select({**data, key: object()}, 0)
        del data['neg']
        with self.assertRaises(ValueError):
            sel.select(data, 0)

    def test_primary_single_and_physical_order(self):
        for k in range(1, 5):
            data = fixture(BACK, OTHER, QUERY)
            data['slots'] = data['slots'][:k]
            if k > 1:
                data['slots'][1] = [0, 1, 3, 3, 0, 0, 3, 4]
            ans = predict(data)
            self.assertEqual(ans['info'][0]['reason'], 'PRIMARY')
            if k > 1:
                self.assertEqual(ans['info'][1]['reason'], 'SINGLE')
            for xs in ans['points'].values():
                self.assertEqual(len(xs), k)
                self.assertEqual(xs[0], 15)
                self.assertEqual(xs[1:] + xs[:1], sorted(set(xs)))

    def test_geometry_and_replay_rejections(self):
        for cell, value in [((0, 7), 17), ((1, 7), 5), ((1, 2), 3), ((1, 3), 2),
                            ((1, 1), 2), ((1, 1), 0), ((1, 4), -1), ((1, 5), 15)]:
            data = fixture()
            data['slots'][cell] = value
            with self.subTest(cell=cell, value=value), self.assertRaises(ValueError):
                sel.select(data, 0)
        data = fixture(BACK, OTHER)
        data['slots'][2, 2:] = data['slots'][1, 2:]
        with self.assertRaises(ValueError):
            sel.select(data, 0)
        data = fixture()
        data['dual'][0, :4] = [10, 5, 10, 0]
        self.assertEqual(predict(data)['points']['ZD'][1], 0)
        data['dual'][0, :4] = 1
        data['slots'][1, 3] = 1
        self.assertEqual(predict(data)['points']['ZD'][1], 1)

    def test_tail_and_rightmost_phase(self):
        data = fixture()
        end = int(data['s60'][-1]) + 60
        data['slots'][1] = [0, 1, end-2, end-1, 17, 14, end-4, end]
        data['dual'][-1, -4:] = QUERY[::-1]
        data['dual'][1:9, -4:] = BACK[::-1]
        self.assertEqual(predict(data)['points']['P'][1], end-2)
        data['ref4'][17, 14, 0] = 16
        self.assertEqual(predict(data)['info'][1]['invalid'], ['ref4:OVERLAP'])

    def test_references_and_independent_layers(self):
        for value, reason in [(0, 'SELF'), (2, 'DUPLICATE'), (-1, 'MISSING')]:
            data = fixture()
            data['ref4'][0, 0, 0] = value
            ans = predict(data)
            self.assertEqual(ans['info'][1]['invalid'], ['ref4:' + reason])
            self.assertEqual(ans['info'][1]['reason'], 'INVALID_EVIDENCE')
            self.assertIsNone(ans['info'][1]['top'])
            for arm in ('P', 'L4', 'SHAPE', 'NO_VETO'):
                self.assertEqual(ans['points'][arm][1], 0)
            for arm in ('L12', 'CONV', 'NEG'):
                self.assertEqual(ans['points'][arm][1], 1)
        for value in (-2, 18):
            data = fixture()
            data['neg'][0, 0, 0] = value
            with self.assertRaises(ValueError):
                sel.select(data, 0)
        data = fixture()
        data['ref12'][0, 0] += 8
        data['dual'][9:17, :4] = OTHER
        ans = predict(data)
        self.assertEqual(ans['info'][1]['overlap'], 0)
        self.assertEqual(ans['points']['L4'][1], 1)
        self.assertEqual(ans['points']['L12'][1], 2)
        self.assertEqual(ans['points']['NEG'][1], 1)

    def test_bad_loads_and_shape(self):
        for i, value, reason in [(0, 0, 'QUERY_ZERO'), (1, -5, 'REF_ZERO'),
                                 (0, np.nan, 'QUERY_NONFINITE'), (4, -np.inf, 'REF_NONFINITE')]:
            data = fixture()
            data['dual'][i, :4] = value
            if not i:
                data['slots'][1, 3] = 1
            ans = predict(data)
            row = ans['info'][1]
            self.assertFalse(row['valid'])
            self.assertIn('ref4:' + reason, row['invalid'])
            json.dumps(ans, allow_nan=False)
        for i, code in [(0, 'QUERY_REST_ZERO'), (1, 'REF_REST_ZERO')]:
            data = fixture()
            data['dual'][i, :4] = [100, 0, 0, 0]
            ans = predict(data)
            self.assertTrue(ans['info'][1]['valid'])
            self.assertIn('ref4:' + code, ans['info'][1]['shape_invalid'])
            self.assertEqual(ans['points']['SHAPE'][1], 0)

    def test_halves_mad_full_normalization_and_shape(self):
        data = fixture()
        data['slots'][1, 7] = 2  # only B and D; denominator must still use all four
        data['dual'][2:9:2, :4] = [40, 42, 9, 9]
        row = predict(data)['info'][1]
        self.assertEqual(row['overlap'], 8)
        self.assertIsNone(row['top_t'])
        np.testing.assert_allclose(row['z'][1], [4.8, -4.8, 4.8, -4.8])
        self.assertEqual(row['e'][1], 0.)
        self.assertEqual(row['reason'], 'WEAK')
        refs = np.tile(np.array(BACK), (8, 1))
        z, error = sel._halves(QUERY, refs, [1], shape=True)
        self.assertIsNone(error)
        np.testing.assert_allclose(z, (.30 - .18 * 70 / 82) / .025)
        for i, load in enumerate((10, 20, 30, 40)):
            refs[2*i] = [40, load, 50-load, 10]
        z, _ = sel._halves(QUERY, refs, [1])
        self.assertAlmostEqual(z[0, 0], .05 / (1.4826 * .1))

    def test_choices_veto_and_posthoc_masks(self):
        ans = predict(fixture(BACK, OTHER, VETO, TIE, QUERY))
        pts, rows = ans['points'], ans['info']
        self.assertEqual([r['reason'] for r in rows],
                         ['PRIMARY', 'BACK_B', 'OTHER', 'D_SUPPORTED', 'PRIMARY', 'AMBIGUOUS', 'WEAK'])
        self.assertEqual(pts['P'], [15, 1, 6, 8, 31, 16, 20])
        self.assertEqual(pts['P-B'][1:3], [0, 6])
        self.assertEqual(pts['P-T'][1:3], [1, 4])
        self.assertEqual(pts['POS'][1:3], [1, 4])
        self.assertEqual(pts['NEG_INK'][1:3], [0, 6])
        self.assertEqual(pts['B2'][5], 17)
        self.assertEqual(pts['T2'][5], 18)
        self.assertEqual(pts['P-B'][5], pts['P-T'][5])
        self.assertEqual(pts['NO_VETO'][3], 9)
        self.assertEqual(pts['LOOSE'][3], 9)
        self.assertEqual(rows[3]['top'], 9)
        self.assertEqual(sorted(rows[3]['ranking']), list(range(8, 12)))
        self.assertEqual(rows[2]['offset'], 1)
        self.assertEqual(rows[2]['top_t'], 6)
        self.assertAlmostEqual(rows[2]['margin'], 2.4)
        self.assertEqual(predict(fixture(BACK, BACK, BACK))['points']['P1'], [15, 1, 4, 8])

    def test_thresholds_and_rank_ties(self):
        s = sel.Slot(0, 1, 1, 0, 0, 0, 0, 4)
        e = [0., 2.5, 1.5, 1.]
        def pick(v):
            return sel._choose(s, e, v, sel._rank(s, e), s.alt)
        self.assertEqual(pick(1.5)[:2], (0, 'D_SUPPORTED'))
        self.assertEqual(pick(np.nextafter(1.5, 0))[:2], (1, 'BACK_B'))
        e[2] = np.nextafter(1.5, 2.)
        self.assertEqual(pick(0)[1], 'AMBIGUOUS')
        e[2] = 2.5
        self.assertEqual(pick(0)[2:], (1, 2, 0.))
        self.assertEqual(sel._rank(s, [1.]*4), [1, 0, 2, 3])
        e[:] = [3., 2.5, 1., 0.]
        self.assertEqual(pick(3.)[2:], (1, 0, -.5))

    def test_equal_bd_and_random_replay(self):
        data = fixture(BACK, OTHER, VETO, OTHER, QUERY)
        data['slots'][5, 2] = 16
        data['slots'][5, 7] = 19
        ans = predict(data, 11)
        pts, stats = ans['points'], ans['random']
        self.assertEqual(pts['P'][5], 18)
        self.assertEqual(pts['B2'][5], 16)
        self.assertEqual(pts['T2'][5], 18)
        self.assertEqual(ans['info'][5]['action'], 'OTHER')
        for k in range(100):
            move, pos, alt = (f'{name}:{k}' for name in sel.RANDOM_ARMS)
            self.assertEqual((stats[move]['back_b'], stats[move]['other']), (1, 2))
            self.assertEqual(stats[move]['unpermutable'], 1)
            self.assertEqual(stats[pos]['multi_t'], 2)
            self.assertEqual(pts[pos][1], 1)
            for arm in (pos, alt):
                self.assertEqual([i for i, (x, d) in enumerate(zip(pts[arm], pts['ZD'])) if x != d],
                                 [1, 2, 5])
                self.assertEqual(stats[arm]['changed'], sum(x != y for x, y in zip(pts[arm], pts['P'])))
            # B=D stratum comes first, though its box is stored second.
            rng = np.random.Generator(np.random.PCG64([4218402, 2, k, 11]))
            self.assertEqual(pts[pos][5], rng.choice([17, 18]))
            self.assertEqual(pts[pos][2], rng.choice([6, 7]))
            rng = np.random.Generator(np.random.PCG64([4218402, 3, k, 11]))
            for i in [5, 1, 2]:
                b, d, lo, hi = data['slots'][i, [2, 3, 6, 7]]
                self.assertEqual(pts[alt][i], rng.choice([x for x in range(lo, hi) if x != d]))
        self.assertTrue(any(pts[f'R-MOVE:{k}'][3] != 8 for k in range(100)))
        self.assertTrue(any(pts[f'R-MOVE:{k}'][6] == ans['info'][6]['top_t'] for k in range(100)))
        zero = predict(fixture(QUERY))
        self.assertTrue(all(r['same'] and r['status'] == 'NO_CONTRAST' for r in zero['random'].values()))


if __name__ == '__main__':
    unittest.main()
