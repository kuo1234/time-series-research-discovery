"""Compare the oracle with literal interval checks and subset enumeration."""

import unittest
from itertools import combinations, product

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from oracle import bounds


def event_lists(n, start=0):
    yield []
    for lo in range(start, n):
        for hi in range(lo + 1, n + 1):
            for rest in event_lists(n, hi):
                yield [(lo, hi)] + rest


def feasible_drops(n, old, p0):
    windows = []
    for lo in range(n - 60):
        hits = {p for p in old if lo <= p < lo + 61}
        if hits:
            windows.append(hits)
    free = set(old) - set(p0)
    for size in range(len(free) + 1):
        for points in combinations(free, size):
            drop = frozenset(points)
            if not any(hits <= drop for hits in windows):
                yield drop


class OracleTest(unittest.TestCase):
    def check_case(self, n, old, p0, take, events, feasible):
        short = [set(range(lo, hi)) for lo, hi in events if hi - lo <= 60]
        hit = [event for event in short if event.intersection(old)]
        capacity = 0
        losses = {}
        for drop in feasible:
            kept = set(old) - drop
            if all(not event.isdisjoint(kept) for event in hit):
                capacity = max(capacity, len(drop))
            if len(drop) == len(take):
                losses[drop] = sum(event.isdisjoint(kept.union(take)) for event in hit)
        if not losses:
            return  # The oracle contract only covers feasible fixed takes.
        result = bounds(n, old, p0, take, events)
        case = (n, old, p0, take, events)
        self.assertEqual(result['capacity'], capacity, case)
        self.assertEqual(result['min_loss'], min(losses.values()), case)
        self.assertIsInstance(result['drop'], list)
        self.assertEqual(len(result['drop']), len(take), case)
        self.assertEqual(losses.get(frozenset(result['drop'])), result['min_loss'], case)

    def test_exhaustive_five_positions(self):
        n = 5
        event_sets = list(event_lists(n))
        for states in product(range(4), repeat=n):
            old = [p for p, s in enumerate(states) if s in (1, 2)]
            p0 = [p for p, s in enumerate(states) if s == 2]
            take = [p for p, s in enumerate(states) if s == 3]
            if len(take) > min(4, len(old) - len(p0)):
                continue
            feasible = list(feasible_drops(n, old, p0))
            for events in event_sets:
                self.check_case(n, old, p0, take, events, feasible)

    def test_coverage_boundaries_and_locks(self):
        # Include both sentinels, initially empty intervals and 60/61 events.
        for n in (60, 61, 62, 121, 122, 185, 240):
            sites = sorted({0, 1, 59, 60, 61, n - 2, n - 1} & set(range(n)))
            events = [(0, 60)]
            if n >= 121:
                events.append((60, 121))
            if n > 121:
                events.append((121, n))
            for states in product(range(3), repeat=len(sites)):
                old = [p for p, s in zip(sites, states) if s]
                p0 = [p for p, s in zip(sites, states) if s == 2]
                feasible = list(feasible_drops(n, old, p0))
                for m in range(min(4, len(old) - len(p0)) + 1):
                    self.check_case(n, old[::-1], p0, [2, 3, 4, 5][:m],
                                    events[::-1], feasible)

    def test_take_saves_short_but_never_replaces_anchor(self):
        # 60 is the only old hit of [0,61); removing it is illegal even
        # though 59 would cover both the window and the short event.
        self.assertEqual(bounds(122, [60, 61, 62], [62], [59], [(59, 61), (61, 62)]),
                         dict(capacity=0, min_loss=1, drop=[61]))
        self.assertEqual(bounds(122, [60, 61, 63], [63], [62], [(61, 63)]),
                         dict(capacity=0, min_loss=0, drop=[61]))

    def test_unbounded_capacity(self):
        self.assertEqual(bounds(240, list(range(240)), [], [], []),
                         dict(capacity=237, min_loss=0, drop=[]))


if __name__ == '__main__':
    unittest.main()
