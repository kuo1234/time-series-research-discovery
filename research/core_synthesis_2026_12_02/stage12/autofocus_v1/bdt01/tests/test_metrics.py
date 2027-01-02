"""Synthetic-only post-opening tests; no access to project data or network."""
import csv
import io
import json
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import metrics as m


def fixture(events=(), slots=(), *, witness=None, subset=True):
    """Slots here are (B,D,P,lo,hi), intentionally not in temporal order."""
    rows, info, points = [], [], {a: [] for a in m.ALL}
    for i, (b, d, p, lo, hi) in enumerate(slots):
        static = hi == lo + 1
        rows.append([i, int(not static), b, d, 0, 0, lo, hi])
        reason = ('PRIMARY' if static else 'WEAK' if p == d else 'BACK_B' if p == b else 'OTHER')
        third = sorted(set(range(lo, hi)) - {b, d})
        top_t = p if p in third else next(iter(third), None)
        info.append(dict(reason=reason, valid=not static, top=p if p != d else lo, top_t=top_t))
        for a in m.ALL:
            points[a].append(b if a == 'ZB' else p if a.startswith('R-') or a == 'P' or
                             a == 'P-B' and p != b or a == 'P-T' and p == b else d)
    return dict(events=list(events), slots=rows, info=info, points=points, witness=witness,
                subset=subset, source='SYNTHETIC_PRIVATE_SOURCE')


def stat(r):
    return m._row(m._score(r), m.P)


def targets(swap=False):
    # Four B-only targets. Thirteen legal novel options; Z and P may disagree
    # on one identity even though both add exactly sixteen events.
    ev = [[i * 10, i * 10 + size] for i, size in enumerate([1, 2, 3, 5] + [1] * 13)]
    slots, z = [], []
    for i, (x, _) in enumerate(ev):
        d = x - 1 if i else 0
        if i == 0:
            x, d = 2, 1
            ev[i] = [2, 3]
        b = x if i < 4 else d
        p = d if i == 16 - int(swap) else x
        slots.append((b, d, p, d, x + 1))
        z.append(x if i < 16 else d)
    return fixture(ev, slots, witness=z[::-1])


class Replay(unittest.TestCase):
    def test_slot_order_endpoints_dense_and_duplicates(self):
        r = fixture([[500, 561], [0, 1], [3, 63], [302, 303]],
                    [(560, 560, 560, 560, 561), (0, 0, 0, 0, 1), (63, 63, 62, 62, 64),
                     (500, 500, 500, 500, 501), (302, 302, 303, 302, 304)])
        s = stat(r)
        self.assertEqual((s['short_total'], s['long_total'], s['long_hit'], s['duplicate']), (3, 1, 1, 1))
        self.assertEqual((s['1_total'], s['6-60_total'], s['>60_total']), (2, 1, 1))
        self.assertEqual((s['short_hit'], s['lost_D_short'], s['new_vs_D']), (2, 1, 1))
        self.assertEqual((s['dense_total'], s['dense_after'], s['dense_recovered_one']), (2, 1, 1))
        self.assertEqual(stat(fixture([[0, 1], [241, 242]]))['dense_total'], 0)
        self.assertEqual(stat(fixture([[0, 1], [2, 64], [65, 66]]))['dense_total'], 0)

    def test_old_long_swap_and_dense_lost_side(self):
        s = stat(fixture([[0, 61], [62, 123], [124, 125], [127, 128]],
                         [(60, 60, 62, 60, 63), (124, 124, 124, 124, 125), (127, 127, 128, 127, 129)]))
        self.assertEqual((s['lost_D_long'], s['new_D_long'], s['long_hit']), (1, 1, 1))
        self.assertEqual((s['old_different'], s['old_normal'], s['>60_moved']), (1, 1, 1))
        self.assertEqual((s['dense_lost_one'], s['lost_other_only']), (1, 2))
        self.assertEqual(m._grade(s, s, False, 'U350')['keep_D'], 'NO')

    def test_long_only_identity_swap(self):
        s = stat(fixture([[0, 61], [62, 123]], [(60, 60, 62, 60, 63)]))
        self.assertEqual((s['lost_D_short'], s['lost_D_long'], s['new_D_long']), (0, 1, 1))
        self.assertEqual(m._grade(s, s, False, 'U350')['keep_D'], 'NO')

    def test_multiple_opportunities_and_transfer(self):
        r = fixture([[2, 5], [10, 14], [30, 34]],
                    [(2, 1, 2, 1, 3), (5, 5, 4, 4, 6), (10, 10, 9, 9, 11),
                     (14, 14, 13, 13, 15), (30, 30, 31, 30, 32)])
        s = stat(r)
        self.assertEqual((s['recovered_B_both'], s['recovered_B'], s['novel']), (1, 1, 0))
        self.assertEqual((s['old_replaced'], s['old_same'], s['lost_D_short']), (1, 1, 0))
        self.assertEqual(s['new_back_only'] + s['new_other_only'] + s['new_both'], 1)

    def test_no_event_no_slots_and_no_short(self):
        self.assertEqual(stat(fixture())['slots'], 0)
        self.assertEqual(stat(fixture([], [(0, 0, 0, 0, 1)]))['normal'], 1)
        self.assertEqual(stat(fixture([[5, 70]]))['short_total'], 0)
        tables = defaultdict(list)
        m._sources('U350', [('a', 0, np.zeros(len(m.ARMS), int))], tables)
        self.assertEqual(tables['uncertainty'][0]['zero_denominator'], 10000)
        self.assertEqual(tables['uncertainty'][0]['q025_pp'], 'NA')

    def test_twenty_minus_four_not_protected(self):
        starts = list(range(1, 241, 10))
        r = fixture([[x, x+1] for x in starts], [(x, x, x-1, x-1, x+1) if i < 4 else
                    (x-1, x-1, x, x-1, x+1) for i, x in enumerate(starts)])
        s = stat(r)
        self.assertEqual((s['new_vs_D'], s['lost_D_short']), (20, 4))
        self.assertEqual(m._grade(s, s, False, 'U350')['keep_D'], 'NO')
        t = stat(targets())
        self.assertEqual((t['new_vs_D'], t['lost_D_short']), (16, 0))
        self.assertEqual(m._grade(t, t, True, 'U350')['keep_D'], 'YES')

    def test_identity_not_count(self):
        for swap in (False, True):
            t = m._score(targets(swap))
            p = m._row(t, m.P)
            self.assertEqual(p['reference12_found'], 12 - swap)
            self.assertEqual((p['novel'], p['recovered_B'], p['witness_moves']), (12, 4, 16))
            p['short_hit'] += 449  # pad the already retained common hits
            result = m._grade(p, m._row(t, m.D), True, 'U350')
            self.assertEqual((result['capacity'], result['minimum_moves']), ('YES', 'YES'))
            self.assertEqual(result['same_12'], 'NO' if swap else 'YES')
            self.assertEqual(m._grade(p, p, False, 'U350')['same_12'], 'UNKNOWN')

    def test_controls_and_negative_checks(self):
        r = fixture([[3, 4]], [(2, 2, 3, 2, 5), (6, 6, 6, 6, 9)])
        r['points']['R-MOVE:0'] = [2, 7]
        r['points']['R-POS:1'] = [4, 6]
        s = m._score(r)
        move, pos = (m._row(s, m.ALL.index(a)) for a in ('R-MOVE:0', 'R-POS:1'))
        self.assertEqual((move['changed_vs_P'], move['unpermutable']), (2, 0))
        self.assertEqual((pos['changed_vs_P'], pos['changed_slots_vs_P']), (1, 0))
        for arm, points in [('R-MOVE:2', [3, 7]), ('R-POS:9', [2, 7]), ('R-ALT:4', [3, 6, 7]),
                            ('P-T', [3, 6]), ('ZB', [4, 6]), ('LOOSE', [5, 6]), ('P1', [3.5, 6])]:
            with self.subTest(arm=arm), patch.dict(r['points'], {arm: points}), self.assertRaises(ValueError):
                m._score(r)
        with self.assertRaises(ValueError):
            stat(fixture([[1, 3], [3, 4]]))
        with self.assertRaises(ValueError):
            stat(fixture([[1, 3]], [(1, 1, 1, 1, 3)], witness=[2]))
        with self.assertRaises(ValueError):
            stat(fixture([], [(2, 2, 2, 2, 4), (3, 3, 3, 3, 5)]))

    def test_paired_sources(self):
        def scores(net):
            a = np.zeros(len(m.ARMS), int)
            a[m.P], a[m.D] = max(net, 0), max(-net, 0)
            return a
        tables = defaultdict(list)
        m._sources('U279', [('a', 1, scores(1)), ('b', 8, scores(-1)), ('a', 1, scores(1))], tables)
        s = tables['source_summary'][0]
        self.assertEqual((s['sources_up'], s['files_up'], s['loo_min'], s['loo_max']), (1, 2, -1, 2))
        u = tables['uncertainty'][0]
        self.assertEqual((u['delta_pp'], u['q025_pp'], u['q975_pp']), (10, -12.5, 100))

    def test_export_without_disk(self):
        # Small synthetic panels with private streams captured in memory.
        a, b = targets(True), fixture(witness=[], subset=False)
        b['source'] += '_TWO'
        expected = {'U350': (2, 2, 17, 0, 17, 17, 4, 0, 0, 0, 0, 4, 17, 0),
                    'U279': (1, 1, 17, 0, 17, 17, 4, 0, 0, 0, 0, 4, 17, 0)}
        streams = {}
        def capture(path, *args, **kwargs):
            streams[path.name] = io.StringIO()
            return nullcontext(streams[path.name])
        with patch.object(m, 'EXPECTED', expected), patch.object(Path, 'open', capture):
            counts = m.run([a, b], Path('public'), Path('private'))
            self.assertEqual((len(counts), counts['actual'], counts['random_controls']), (11, 36, 600))
            replay = json.loads(streams.pop('event_replay.jsonl').getvalue().splitlines()[0])
            self.assertEqual(len(replay['target_eids']), 12)
            for name, stream in streams.items():
                self.assertNotIn(a['source'], stream.getvalue())
                rows = list(csv.DictReader(stream.getvalue().splitlines()))
                keys = {tuple(row.get(k) for k in ('panel', 'arm', 'baseline', 'length_bin', 'rep')) for row in rows}
                self.assertEqual(len(keys), len(rows), name)
            b['witness'] = None
            m.run([a, b], Path('public'))
            rows = list(csv.DictReader(streams['targets.csv'].getvalue().splitlines()))
            self.assertTrue(all(r['reference12_found'] == 'NA' and r['same_12'] == 'UNKNOWN' for r in rows))
            self.assertNotIn('event_replay.jsonl', streams)
            with self.assertRaises(ValueError):
                m.run([a], Path('public'))
            with self.assertRaises(ValueError):
                m.run([a, b], Path('public'), Path('public/private'))


if __name__ == '__main__':
    unittest.main()
