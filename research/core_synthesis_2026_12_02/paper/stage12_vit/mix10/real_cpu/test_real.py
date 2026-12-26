"""Independent small cases and consistency checks. No private input required."""
import csv
from itertools import combinations, product
from pathlib import Path
import random
from types import SimpleNamespace
import unittest

import numpy as np

from ceiling import optimize
from evaluate import loss_bound
from predict import control
from score import Events


def powerset(x, limit=None):
    for k in range(1+(len(x) if limit is None else min(len(x), limit))):
        yield from map(set, combinations(sorted(x), k))


def runs(y):
    changes = np.flatnonzero(np.diff([0, *y, 0]))
    return list(zip(changes[::2], changes[1::2]))


class Checks(unittest.TestCase):
    def test_bound_against_all_masks(self):
        # Require at least one normal point between adjacent events.
        checked = 0
        for n in range(1, 8):
            events = [[(j-i, set(range(i, j))) for i, j in runs(y)]
                      for y in product((0, 1), repeat=n)]
            for d in powerset(range(n)):
                for x in map(set, combinations(range(n), len(d))):
                    checked += 1
                    worst = [0]*n
                    for seq in events:
                        lost = [w for w, points in seq if points & d and not points & x]
                        for w in set(lost):
                            worst[w-1] = max(worst[w-1], lost.count(w))
                    self.assertEqual(worst, [loss_bound(n, d, x, w) for w in range(1, n+1)])
        self.assertEqual(checked, 4706)

    def test_integer_bounds(self):
        rng = random.Random(20261227)
        for _ in range(45):
            n = 200
            pts = rng.sample(range(3, n-3), 12)
            old, locks, q = set(pts[:5]), {pts[0]}, set(pts[5:])
            p = SimpleNamespace(n=n, d=old, p=locks, q=q, boxes=[])
            y = np.zeros(n, dtype=int)
            for t in pts:
                if rng.random() < .65:
                    y[t:t+rng.choice([1, 2, 6, 70])] = 1
            e = Events(p, runs(y))
            for patch, retain, universal, normal, single in [
                    (True, True, True, True, False), (False, True, True, True, False),
                    (True, True, True, True, True), (True, False, True, False, False),
                    (True, True, False, True, False)]:
                best = 0
                for drop in powerset(old-locks):
                    for add in map(set, combinations(q, len(drop))):
                        if len({t//60 for t in add}) < len(add):
                            continue
                        x = old-drop | add
                        if normal and e.normal(x) > e.old_norm:
                            continue
                        if (e.old if retain else e.old & e.long)-e.hits(x):
                            continue
                        anchors = x if patch else old-drop
                        if universal and any(any(i <= t < i+61 for t in old)
                                             and not any(i <= t < i+61 for t in anchors)
                                             for i in range(n-60)):
                            continue
                        best = max(best, len((e.hits(x)-e.old) & (e.single if single else e.short)))
                self.assertEqual(optimize(e, q, patch, normal, single, 4, retain, universal), best)

    def test_conditioned_control(self):
        # Removing 60 opens windows. All draws must patch the hole and have distinct cells.
        p = SimpleNamespace(n=240, d={15, 60, 87, 105}, cells={0: [5, 40], 1: [63, 98], 2: [140]},
                            raw=np.arange(240, dtype=float))
        drop = [60, 87]
        raw, draws = control(p, drop, 72)
        options = []
        for a, b in combinations(p.cells.values(), 2):
            for x, y in product(a, b):
                if all(not any(i <= t < i+61 for t in p.d)
                       or any(i <= t < i+61 for t in (15, 105, x, y)) for i in range(180)):
                    options.append((x, y))
        self.assertEqual(sum(raw), max(map(sum, options)))
        self.assertEqual(set(map(tuple, draws)), set(options))

    def test_public_tables(self):
        root = Path(__file__).resolve().parent/"results"
        def data(name):
            with (root/(name+".csv")).open() as file:
                return list(csv.DictReader(file))
        for name, size in (("fixed", 123), ("added", 4), ("grid", 216), ("extension", 48)):
            rows = data(name)
            self.assertEqual(len({(r["panel"], r["arm"]) for r in rows}), 3*size)
            for r in rows:
                self.assertEqual(sum(int(r[k]) for k in ("short", "long", "normal", "dup")), int(r["K"]))
                self.assertEqual(int(r["new_s"])-int(r["lost_s"]), int(r["net"]))
                self.assertEqual(int(r["lost_l"])+int(r["risk_61"]), 0)
        for r in data("funnel"):
            seq = [int(r[k]) for k in ("reach", "keep_hit_long", "universal_long", "keep_old", "clean")]
            self.assertEqual(seq, sorted(seq, reverse=True))


if __name__ == "__main__":
    unittest.main()
