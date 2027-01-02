"""Artificial fixtures only; no dataset or filesystem writes, even in run()."""
import csv
import io
import json
import unittest
from contextlib import nullcontext
from itertools import combinations, product
from pathlib import Path
from unittest.mock import patch

import bounds


def case(events, rows, witness=None):
    # lo, hi, B, D, top T, top challenger, P, reason. Storage need not be temporal.
    slots, info = [], []
    points = dict(ZB=[], ZD=[], P=[])
    for i, (lo, hi, b, d, t, top, p, reason) in enumerate(rows):
        slots.append([i, int(hi > lo + 1), b, d, 0, 0, lo, hi])
        info.append(dict(valid=top is not None, reason=reason, top_t=t, top=top))
        points['ZB'].append(b)
        points['ZD'].append(d)
        points['P'].append(p)
    return dict(events=events, subset=True, source='DO_NOT_EXPORT', slots=slots,
                points=points, info=info, witness=witness)


def subsets(universe):
    for k in range(len(universe) + 1):
        for subset in combinations(universe, k):
            yield set(subset)


class BoundsTest(unittest.TestCase):
    def compare(self, domains, owner, d, short, must):
        # Independent oracle over actual integer positions, including fillers.
        choices = [{owner[p] for p in ps} - {None} for ps in product(*domains)]
        rank = max(len(must & hits) for hits in choices)
        best = max((len(short & hits) for hits in choices if hits >= must), default=None)
        z = bounds._solve(domains, owner, d, short, must)
        self.assertEqual(z['required']['cut'], rank)
        self.assertEqual(z['deficit'], len(must) - rank)
        self.assertEqual(z['conflict'] + len(z['isolated']), z['deficit'])
        self.assertEqual(z['upper'], best)
        self.assertEqual(len(z['points']), len(domains))
        self.assertTrue(all(p in domain for p, domain in zip(z['points'], domains)))
        hits = {owner[p] for p in z['points']} - {None}
        self.assertEqual(sorted(hits), z['hits'])
        self.assertEqual(len(hits & must), rank)
        if best is not None:
            self.assertEqual(z['optimum']['cut'], best + len(must - short))
            self.assertEqual(len(hits & short), best)
        else:
            self.assertIsNone(z['optimum'])

    def test_exhaustive_domains_and_required_sets(self):
        # All nonempty domain restrictions including holes, plus repeated edges,
        # isolated events, alternating paths and shared, mandatory long events.
        for labels in ((0, None, 1, 1, None, 2), (0, 0, 0, 0, 0, 0),
                       (None,) * 6, (0, None, 1, None, 2, None)):
            for a, b in product(subsets(range(3)), subsets(range(3, 6))):
                if a and b:
                    for must in subsets(range(3)):
                        self.compare([a, b], dict(enumerate(labels)), [1, 4], {0, 2}, must)
        self.compare([], {}, [], set(), set())
        self.compare([{0, 1, 2}, {3, 4, 5}, {6, 7, 8}, {9}],
                     dict(enumerate([0, None, 1, 1, None, 2, 2, None, 3, 3])),
                     [1, 4, 7, 9], {0, 2, 3}, {0, 1, 3})

    def test_conflict_not_isolation(self):
        r = case([[0, 1], [2, 3]], [(0, 3, 0, 2, 1, 0, 0, 'BACK_B')])
        proof, diag = bounds._file(r, False)
        for stage in ('O0', 'O4', 'BD_ONLY'):
            z = proof['solutions'][stage]['BD']
            self.assertEqual(z['conflict'], 1)
            self.assertEqual(z['isolated'], [])
            self.assertEqual(z['required']['source_events'], [0, 1])
            self.assertEqual(z['required']['source_slots'], [0])
            self.assertIsNone(z['upper'])
        self.assertEqual(proof['solutions']['D_NORMAL_ONLY']['BD']['isolated'], [0])
        self.assertEqual(diag['P', 'D_short']['lost_back'], 1)
        self.assertEqual(diag['P', 'B_only']['hit_back'], 1)

    def test_equal_total_not_reference_identity(self):
        r = case([[0, 1], [2, 3]], [(0, 4, 1, 1, 2, 2, 2, 'OTHER')], [0])
        proof, diag = bounds._file(r, True)
        self.assertEqual(diag['O2', 'reference12']['lost_here'], 1)
        self.assertEqual(diag['O3', 'reference12']['lost_here'], 0)
        for stage in ('O2', 'O4', 'P'):
            self.assertEqual(proof['solutions'][stage]['BD']['upper'], 1)
            self.assertIsNone(proof['solutions'][stage]['BD12']['upper'])
        self.assertEqual(proof['solutions']['O0']['BD12']['upper'], 1)

    def test_last_opportunity_and_challenger_losses(self):
        r = case([[1, 4], [7, 8], [10, 11]], [
            (0, 2, 1, 0, None, None, 0, 'INVALID_EVIDENCE'),
            (3, 5, 3, 4, None, 3, 4, 'AMBIGUOUS'),
            (6, 9, 7, 6, 8, 8, 6, 'WEAK'),
            (10, 12, 10, 11, None, None, 11, 'INVALID_EVIDENCE')])
        _, diag = bounds._file(r, False)
        self.assertEqual([diag[s, 'B_only']['lost_here'] for s in bounds.CHAIN],
                         [0, 1, 0, 1, 1, 0])
        self.assertEqual(diag['O4', 'B_only']['AMBIGUOUS'], 1)
        self.assertEqual(diag['O4', 'B_only']['WEAK'], 0)

    def test_o4_can_restore_long_and_short_actual_losses(self):
        r = case([[0, 60], [63, 124], [126, 127]], [
            (59, 61, 59, 59, 60, 60, 60, 'OTHER'),
            (62, 64, 63, 63, 62, 62, 62, 'OTHER'),
            (123, 125, 123, 123, 124, 124, 124, 'OTHER'),
            (125, 127, 125, 125, 126, 126, 126, 'OTHER')], [126, 123, 59, 63])
        proof, diag = bounds._file(r, True)
        self.assertEqual(proof['solutions']['O4']['BD12']['upper'], 2)
        self.assertEqual(proof['solutions']['P']['D']['deficit'], 2)
        self.assertEqual(proof['solutions']['P']['D']['hits'], [2])
        self.assertEqual(diag['P', 'D_long']['lost_other'], 1)
        self.assertEqual(diag['P', 'D_short']['lost_other'], 1)
        self.assertEqual(diag['P', 'D_long']['single_slot_lost'], 0)
        self.assertEqual(proof['solutions']['D_NORMAL_ONLY']['D']['moves'], 1)

    def test_duplicate_opportunities_and_non_temporal_primary(self):
        r = case([[1, 4], [6, 7]], [(6, 7, 6, 6, None, None, 6, 'PRIMARY'),
                 (0, 2, 1, 0, None, 1, 1, 'BACK_B'), (3, 5, 4, 4, 3, 3, 3, 'OTHER')],
                 [6, 4, 1])
        proof, diag = bounds._file(r, True)
        self.assertEqual(proof['solutions']['P']['BD']['points'], [6, 1, 3])
        self.assertEqual(diag['P', 'B_only']['hit_both'], 1)
        self.assertEqual(diag['P', 'B_only']['available'], 1)
        self.assertEqual(proof['solutions']['D_NORMAL_ONLY']['BD12']['moves'], 1)

    def test_reject_bad_cut_and_flow(self):
        for matching, left, right in [({}, set(), set()), ({0: 0}, {0}, set()),
                                       ({0: 0, 1: 0}, set(), set()), ({0: 1}, set(), set())]:
            with self.assertRaises(ValueError):
                bounds._verify_cut([{0}, {0}], {0}, matching, left, right)

    def test_reject_bad_geometry_challenger_and_witness(self):
        row = (0, 3, 1, 1, 0, 0, 0, 'OTHER')
        fixed = (3, 4, 3, 3, None, None, 3, 'PRIMARY')
        for z in ([0], [0, 0], [3, 4], [1, 3], [2, 3], [0.0, 3]):
            with self.assertRaises(ValueError):
                bounds._file(case([[0, 1]], [row, fixed], z), True)
        for bad in [case([], [row, row]), case([[0, 1], [1, 2]], [row]),
                    case([], [(0, 3, 1, 1, 2, 0, 0, 'OTHER')]),
                    case([], [(0, 3, 1, 1, None, None, 0, 'INVALID_EVIDENCE')]),
                    case([], [(0, 3, 1, 1, 0, 0, 3, 'OTHER')])]:
            with self.assertRaises(ValueError):
                bounds._file(bad, False)
        with self.assertRaises(ValueError):
            bounds._file(case([[1, 3]], [row], [2]), True)  # old hit shifted within event

    def test_anonymous_panels_unknown_and_swapped_target(self):
        # Four B-only plus twelve novel, but one different identity. Runs use
        # in-memory streams only; the complement consists entirely of empty files.
        records = [case([[0, 1]], [(0, 2, 0, 1, None, 0, 0, 'BACK_B')], [0]) for _ in range(4)]
        records += [case([[0, 1]], [(0, 2, 1, 1, 0, 0, 0, 'OTHER')], [0]) for _ in range(11)]
        records.append(case([[0, 1], [2, 3]], [(0, 4, 1, 1, 2, 2, 2, 'OTHER')], [0]))
        records.extend(case([], [], []) for _ in range(334))
        for record in records[279:]:
            record['subset'] = False
        out, private = Path('public'), Path('private')
        with self.assertRaises(ValueError):
            bounds.run(records[:-1], out, private)
        with self.assertRaises(ValueError):
            bounds.run(records, out, out)
        for known in (True, False):
            if not known:
                records[-1]['witness'] = None
            streams = {}

            def capture(path, mode, **kwargs):
                self.assertNotIn(path, streams)
                streams[path] = io.StringIO()
                return nullcontext(streams[path])

            with patch.object(Path, 'open', capture):
                bounds.run(records, out, private)
            self.assertEqual(len(streams), 3)
            proofs = streams[private / 'bounds.jsonl'].getvalue().splitlines()
            self.assertEqual(len(proofs), 350)
            self.assertIn('required', json.loads(proofs[0])['solutions']['O0']['BD'])
            for name, key, size in [('ceilings', 'protection', 48), ('diagnostics', 'target', 64)]:
                data = streams[out / (name + '.csv')].getvalue()
                self.assertNotIn('DO_NOT_EXPORT', data)
                rows = list(csv.DictReader(io.StringIO(data)))
                table = {(r['panel'], r['stage'], r[key]): r for r in rows}
                self.assertEqual(len(rows), size)
                self.assertEqual(len(table), size)
                for panel in ('U350', 'U279'):
                    if key == 'protection':
                        self.assertEqual(table[panel, 'P', 'BD']['upper'], '16')
                        target = table[panel, 'P', 'BD12']
                        self.assertEqual(target['feasible'], 'NO' if known else 'UNKNOWN')
                        self.assertEqual(target['upper'], 'NA')
                        self.assertEqual(target['deficit'], '1' if known else 'NA')
                        self.assertEqual(table[panel, 'O2', 'BD12']['first_infeasible_files'],
                                         '1' if known else 'NA')
                    else:
                        self.assertEqual(table[panel, 'P', 'B_only']['available'], '4')
                        target = table[panel, 'P', 'reference12']
                        self.assertEqual(target['available'], '11' if known else 'NA')
                        self.assertEqual(target['reason'], 'OK' if known else 'TARGET_ID_UNKNOWN')


if __name__ == '__main__':
    unittest.main()
