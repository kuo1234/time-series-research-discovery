"""Synthetic only: python3 -B test_pool11.py."""
import json
import unittest

import numpy as np

from pool11 import locate, propose
from reviews11 import score


def blank(n=1200):
    return {k: np.zeros(n) for k in ('d', 'w2', 'c', 'c2', 'local', 'fine', 'deep', 'ink')}


def run(x, boxes=()):
    old = locate.propose(x, boxes)
    saved = json.dumps(old)
    result = propose(x, boxes, old)
    assert saved == json.dumps(old)
    return old, json.loads(json.dumps(result, allow_nan=False))


def peaks():
    x = blank()
    x['deep'][60:121] = 12
    x['deep'][300:606] = 10
    for k in ('d', 'fine', 'local'):
        x[k][740] = 1
    return x


class PoolTest(unittest.TestCase):
    def test_two_rankings_and_preserved_short(self):
        x = peaks()
        for a in x.values():
            a.flags.writeable = False
        old, r = run(x)
        self.assertEqual((old['L6'], old['S6']), ([90], [740]))
        self.assertEqual(r['arms']['L6'], [90, 740])
        self.assertEqual(r['arms']['W2'], old['W2'])
        self.assertEqual(r['arms']['peak'], [90, 740])
        p, q = r['pool']
        self.assertEqual((p['center'], p['B']), (90, 12))
        self.assertAlmostEqual(q['B'], 10)
        self.assertGreater(q['W'], p['W'])
        self.assertAlmostEqual(q['area'], .3*q['B'] + .4*q['E'] + .8*np.log2(q['W']/61))
        self.assertGreater(q['area'], p['area'])
        for arm in ('area', 'equal', 'gate'):
            self.assertEqual(r['arms'][arm], [q['center'], 740])
        self.assertEqual(run(x)[1], r)

    def test_valley_and_fixed_short_separation(self):
        x = blank()
        x['deep'][60:121] = 1
        x['fine'][60:121] = x['local'][60:121] = 1
        x['fine'][89:92] = x['local'][89:92] = 0
        old, r = run(x)
        self.assertEqual(old['L6'], [90])
        self.assertNotEqual(r['arms']['area'], [90])
        x = peaks()
        q = run(x)[1]['pool'][1]['center']
        for k in ('d', 'fine', 'local'):
            x[k][q] = 2
        old, r = run(x)
        self.assertEqual(old['S6'], [q])
        for p in r['pool']:
            self.assertGreaterEqual(abs(p['center'] - q), 5)

    def test_full_support_cells_distinct_regions_and_cap(self):
        x = blank(2400)
        for i in range(60, 1540, 240):
            x['c'][i:i+125] = x['c2'][i:i+125] = 1
        _, r = run(x)
        pts = sorted(p['center'] for p in r['pool'])
        self.assertEqual(len(pts), 5)
        self.assertTrue(all(2 <= c % 60 <= 57 for c in pts))
        self.assertEqual(len({(c - 30)//240 for c in pts}), 5)
        for a, b, want in [(60, 121, [90]), (61, 121, []), (60, 120, []),
                           (90, 151, [])]:  # center 120 straddles cells
            _, r = run(x, [[0, a], [b, 2400]])
            self.assertEqual(r['arms']['area'], want)
        x = blank()
        x['c'][60:121] = x['c2'][60:90] = x['deep'][90:121] = 1
        self.assertFalse(run(x)[1]['pool'])

    def test_weak_evidence_abstention_and_no_budget_inflation(self):
        x = blank()
        x['deep'][60:121] = 3
        x['deep'][900] = 12
        for k in ('fine', 'local', 'ink'):
            x[k][810] = 1
        old, r = run(x)
        self.assertEqual(old['L6'], [])
        self.assertEqual(r['arms']['area'], [90, 810])
        for arm in ('gate', 'equal', 'L6'):
            self.assertEqual(r['arms'][arm], [810])
        self.assertEqual(r['arms']['W2'], old['W2'][:1])


class ScoreTest(unittest.TestCase):
    def test_distinct_gross_changes_costs_and_control_parity(self):
        x = peaks()
        x['w2'][[740, 850]] = [2, 1]
        boxes = [[1000, 1002]]
        old, r = run(x, boxes)
        y = np.zeros(1200, int)
        y[60:121] = y[300:606] = 1  # different long IDs, one for each ranking
        y[741] = y[850] = 1         # window-only single, D hit
        y[980:1001] = 1             # box touches only the final point
        rows = score(y, boxes, [850], old, r)
        json.dumps(rows, allow_nan=False)
        self.assertEqual(set(rows), set(r['arms']) | {'funnel'})
        for name, row in rows.items():
            self.assertTrue(all(type(v) is int for v in row.values()))
            self.assertEqual((row['files'], row['remaining_long'], row['remaining_short'],
                              row['remaining_single']), (1, 2, 1, 1))
            if name == 'funnel':
                continue
            self.assertEqual((row['D_lost_short'], row['D_lost_long'], row['D_single']), (0, 0, 1))
            self.assertEqual(row['sent'], row['ref_sent'])
        a = rows['area']
        self.assertEqual((a['long'], a['gain_long'], a['lost_long']), (1, 1, 1))
        self.assertEqual((a['short'], a['hit5_single'], a['normal'], a['empty'], a['normal5']),
                         (0, 1, 1, 0, 4))
        self.assertEqual((a['hit5'], a['center_hit']), (2, 1))
        self.assertEqual((a['pool_long'], a['first_long'], a['merged_long']), (2, 1, 1))
        self.assertEqual((rows['W2']['D_repeat'], rows['W2']['lost_long']), (1, 1))
        baseline = locate.score(y, boxes, [850], old)['L6']
        for k, v in baseline.items():
            if k.startswith(('gain_', 'lost_')):
                k = 'w2_' + k
            self.assertEqual(rows['L6'][k], v, k)

    def test_funnel_stages_and_inactive_files(self):
        old, r = run(peaks())
        for index, stage in [(None, 'no_remaining'), (59, 'geometry'), (440, 'pool'),
                             (343, 'first'), (90, 'rank')]:
            y = np.zeros(1200)
            if index is not None:
                y[index] = 1
            f = score(y, [], [], old, r)['funnel']
            self.assertEqual(f['stage_' + stage], 1)
            self.assertEqual(sum(v for k, v in f.items() if k.startswith('stage_')), 1)
            self.assertEqual(f['both_zero_active'], int(index != 90))
            self.assertEqual(f['first_single'], int(index == 343))
        for n in (0, 4, 5, 60, 61, 120):
            old, r = run(blank(n))
            f = score(np.ones(n), [], [], old, r)['funnel']
            self.assertEqual((f['both_zero'], f['both_zero_active']), (1, 0))
            self.assertEqual(f['geom_total'], int(n >= 5))
            self.assertEqual(f['geom61_total'], int(n >= 61))

    def test_duplication_and_extension(self):
        old, r = run(peaks())
        y = np.zeros(1200)
        y[300:820] = 1
        a = score(y, [], [], old, r)['area']
        self.assertEqual((a['long'], a['hit5_long'], a['long_both'], a['repeat']), (1, 1, 1, 1))
        boxes = [[819, 820]]
        old, r = run(peaks(), boxes)
        a = score(y, boxes, [], old, r)['area']
        self.assertEqual((a['remaining_long'], a['extension'], a['merged_long']), (0, 1, 1))

    def test_gate_rejection_and_sealed_empty_slot_arms(self):
        x = blank()
        x['deep'][60:121] = 3
        x['deep'][900] = 12
        old, r = run(x)
        y = np.zeros(1200)
        y[60:121] = 1
        r['arms'].update(fill=[90], neighbor=[])
        rows = score(y, [], [], old, r)
        f = rows['funnel']
        self.assertEqual((f['first_long'], f['rejected_long'], f['gate_long']), (1, 1, 0))
        self.assertEqual((f['gate_reject'], f['first_rejected'], f['first_sent']), (1, 1, 0))
        self.assertEqual((rows['fill']['gain_long'], rows['neighbor']['sent']), (1, 0))
        self.assertEqual((rows['fill']['ref_sent'], rows['fill']['ref_empty']), (1, 1))
        r['arms']['neighbor'] = [95]
        with self.assertRaises(ValueError):
            score(y, [], [], old, r)

    def test_bad_inputs_and_tampering(self):
        x = peaks()
        old, r = run(x)
        with self.assertRaises(ValueError):
            propose(dict(x, w2=np.full(1200, np.nan)), [], old)
        with self.assertRaises(ValueError):
            score(np.full(1200, 2), [], [], old, r)
        with self.assertRaises(ValueError):
            score(np.zeros(1200), [[60, 61]], [], old, r)
        r['arms']['area'] = [738, 740]
        with self.assertRaises(ValueError):
            score(np.zeros(1200), [], [], old, r)


if __name__ == '__main__':
    unittest.main()
