"""Synthetic only. Run from night13 with python3 -B -m unittest -v test_marks13."""
import csv
import io
import json
import pickle
import unittest
from unittest.mock import patch as substitute

import numpy as np

import marks13 as m
from marks13_core import (compare, expansion, file_rows, funnel, patch, replay,
                          select, trace)
from test_night13 import fake
from branches13 import predict
from judge13 import reviews, source_ci


class TestMarks(unittest.TestCase):
    def test_legacy_reader_allowlist(self):
        payload = pickle.dumps([np.int64(2), np.bool_(False)])
        self.assertEqual(m.OldViews(io.BytesIO(payload)).load(), [2, False])
        with self.assertRaises(pickle.UnpicklingError):
            m.OldViews(io.BytesIO(pickle.dumps(str))).load()

    def test_projection_slot_order_and_tampering(self):
        d = np.zeros(70)
        d[11] = 1
        # First in selection order is second in time. Width is floor(8/2).
        rows = [(0, [[0, 11, 11] + [0]*9 + [9, 13],
                     [1, 7, 6] + [0]*9 + [5, 9]])]
        args = (d, [[5, 13]], [11, 6], [(5, 13, 11, 2)], rows)
        self.assertEqual(replay(*args), [(9, 13), (5, 9)])
        rows[0][1][0][-1] -= 1
        with self.assertRaises(ValueError):
            replay(*args)

    def test_all_sealed_methods_match_prototype(self):
        x = fake()
        curves, meta = predict(x)
        plans, signals = select(x, meta)
        y = np.zeros(3200, int)
        y[[0, 211, 213, 532, 537, 3199]] = 1
        y[430:460] = y[720:800] = 1
        y[1005:1012] = 1
        mask = np.zeros_like(y, bool)
        mask[450:750] = True
        old = reviews(y, mask, meta['review'], [532])
        rows = file_rows(y, x, curves, meta, plans, signals, [532], [(530, 535)],
                         io.StringIO(), 'unused')
        for kind, entries in old.items():
            if kind in m.WINDOWS:
                entries = entries['marks']
            for name, legacy in entries.items():
                row = rows['budget'][5, kind, name]
                self.assertEqual((row['sent'], row['normal']), (legacy['k'], legacy['normal']))
                for key in ('single', 'short2', 'long'):
                    self.assertEqual(row['gain_'+key], legacy[key])
                v = rows['marks'][5, kind, name]
                self.assertEqual(v['exact_single'], sum(v['single_'+state] for state in
                                 ('outside', 'inside_missed', 'd0_hit')))

    def test_edges_duplicate_and_cross_box(self):
        events = np.zeros(95, int)
        events[4:80] = 1
        prefix = np.r_[0, events.cumsum()]
        x = expansion([0, 1, 1, 94], 5, prefix)
        self.assertEqual((x['union'], x['normal'], x['empty'], x['overlap']), (7, 7, 4, 7))
        self.assertNotEqual(patch(59, 95), patch(60, 95))
        self.assertEqual(patch(60, 95), patch(61, 95))
        sizes = np.array([0, 76, 1, 1, 4])
        row = compare({1, 2}, {1, 3, 4}, sizes)
        self.assertEqual((row['single_gain'], row['single_lost'], row['short_net']), (1, 1, 1))
        self.assertEqual(row['long_kept'], 1)

    def test_competition_before_quota_and_stable_tie(self):
        s = np.array([3., 3., 1., 1., 2., 1.])
        eligible = np.ones(6, bool)
        kept, sent = trace(s, eligible, 1)
        self.assertEqual(kept, {0, 2, 4})
        self.assertEqual(sent, [0])

    def test_blind_prefix_and_reject(self):
        x = fake()
        x['ink'].fill(0)
        _, meta = predict(x)
        plans, _ = select(x, meta)
        for kind, row in meta['review']['windows'].items():
            for k in (1, 3, 5):
                p = plans[k, kind]
                self.assertEqual(len(p['pool']), 5*k)
                self.assertTrue(all(any(a <= j < a+61 for a in row['starts'][:k])
                                    for j in p['pool']))
                for arm in ('reject', 'budget_clip', 'budget_s', 'budget_ink'):
                    self.assertEqual(p[arm], [])
            self.assertEqual(plans[5, kind], row['marks'])
        meta['review']['windows']['context']['marks']['pool'].reverse()
        with self.assertRaises(ValueError):
            select(x, meta)

    def test_absolute_gap_across_noncontiguous_windows(self):
        x = fake()
        # A score plateau sends the last dot at offset 60 and the first dot
        # of the next distant window. Concatenating the two would drop a dot.
        for name in ('ink', 'fine', 'local'):
            x[name].fill(0)
        _, meta = predict(x)
        starts = sorted(meta['review']['windows']['m2']['starts'])
        a, b = next((a, b) for a, b in zip(starts, starts[1:]) if a+61 < b)
        x['ink'][[a+60, b]] = 20
        _, meta = predict(x)
        plans, _ = select(x, meta)
        self.assertEqual(plans[5, 'm2']['pool'][:2], [a+60, b])

    def test_end_to_end_synthetic(self):
        x = fake()
        curves, meta = predict(x)
        plans, signals = select(x, meta)
        p = meta['review']['windows']['group']['starts'][0]
        y = np.zeros(3200, int)
        y[p+2:p+14:2] = 1
        y[445:511] = 1
        y[[532, 535]] = 1
        stream = io.StringIO()
        rows = file_rows(y, x, curves, meta, plans, signals, [532], [(530, 535)], stream, 'private')
        b = rows['budget'][5, 'group', 'ink3']
        self.assertEqual((b['visible'], b['count5'], b['spaced5'], b['pooled_cap']), (6, 5, 3, 6))
        self.assertEqual(rows['budget'][5, 'joint', 'all_s']['repeat_d0'], 1)
        self.assertEqual(rows['base']['long'], 1)
        self.assertEqual(rows['base']['covered_long'], 1)
        rec = [json.loads(v) for v in stream.getvalue().splitlines()]
        self.assertEqual(len(rec), 8)
        self.assertEqual({r['state'] for r in rec}, {'outside', 'inside_missed', 'd0_hit'})
        out = funnel(rec)
        self.assertEqual(sum(v['events'] for (a, s, g), v in out.items()
                             if g == 'all' and a == 'C_JOINT'), 8)
        self.assertTrue(all(v['events'] == sum(n for k, n in v.items() if k.startswith('first_Bi_'))
                            for v in out.values()))
        self.assertNotIn('private', str(out))
        for key, v in rows['budget'].items():
            self.assertLessEqual(v['sent'], v['cap'])
            self.assertLessEqual(v['normal5'], v['union5'])
            self.assertLessEqual(v['normal61'], v['union61'])
            self.assertEqual(rows['marks'][key]['d0_single_lost'], 0)
            r = rows['marks'][key]
            self.assertLessEqual(r['exact_single'], r['near1'])
            self.assertLessEqual(r['near1'], r['near2'])
            self.assertLessEqual(r['exact_single'], r['same_patch'])
            self.assertEqual(r['near2'], r['expanded5_single'])
            self.assertLessEqual(r['near2'], r['expanded61_single'])

    def test_export_is_aggregate_only_and_flags_missing_replay(self):
        x = fake()
        curves, meta = predict(x)
        plans, signals = select(x, meta)
        y = np.zeros(3200, int)
        y[[532, 535]] = 1
        report = m.Report()
        for source in ('PRIVATE_SRC1', 'PRIVATE_SRC2'):
            data = file_rows(y, x, curves, meta, plans, signals, [532], [], io.StringIO(), 'PRIVATE_ID')
            data['base']['replay_missing'] = 1
            report.consume(dict(clean=False, source=source, outside=True, pilot=False), data)
        class Buffer(io.StringIO):
            def close(self):
                pass
        files = {}
        def capture(path, *a, **kw):
            self.assertNotIn(path.name, files)
            files[path.name] = Buffer()
            return files[path.name]
        with substitute.object(m.Path, 'open', capture):
            self.assertFalse(report.export(m.Path('marks')))
        for name in ('clean', 'marks', 'budget', 'singleton_funnel', 'paired', 'baseline',
                     'source_ci', 'preflight', 'leave_out'):
            text = files[name+'.csv'].getvalue()
            self.assertNotIn('PRIVATE', text)
            reader = csv.DictReader(io.StringIO(text))
            self.assertTrue(set('panel arm reference policy n status'.split()) <= set(reader.fieldnames))
            row = next(reader)
            if name == 'baseline':
                self.assertEqual(row['d0_union'], 'NA')
            if name == 'budget':
                self.assertEqual(row['extra_d05'], 'NA')
        self.assertIn('暫不判定', files['decision.md'].getvalue())

    def test_clean_no_legal_window(self):
        x = fake()
        x['boxes'] = np.array([[0, 3200]])
        curves, meta = predict(x)
        plans, sig = select(x, meta)
        rows = file_rows(np.zeros(3200, int), x, curves, meta, plans, sig,
                         [], [], io.StringIO(), 'unused')
        self.assertEqual(rows['budget'][5, 'group', 'pool']['unsent'], 1)
        self.assertEqual(rows['budget'][5, 'direct', 'free']['sent'], 0)
        self.assertEqual(rows['budget'][5, 'joint', 'all_s']['normal'], 25)

    def test_cluster_resampling(self):
        src = ['s1', 's2', 's2', 's3']
        a = np.array([3., 1., 0., 0.])
        b = np.array([0., 2., 0., 1.])
        c = m.cluster(src, a, b)
        ref = source_ci(src, a-b)
        np.testing.assert_allclose([c['low'], c['high']], ref['ci'])
        self.assertEqual(c['delta'], ref['delta'])
        self.assertEqual(c['drop_best_file'], -2/3)
        self.assertAlmostEqual(c['equal_source'], ref['equal_source'])
        self.assertEqual(m.cluster(src, a, b, np.ones(4)*2)['delta'], (a-b).sum()/8)


if __name__ == '__main__':
    unittest.main()
