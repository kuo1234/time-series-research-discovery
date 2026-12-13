import unittest
from itertools import combinations, product

import numpy as np
from graph import audit, edge_rows, prefixes
from plc import episodes
from pulse import area, forecast, peaks, solve_block, swap
from score import hits, intervals


class Matching(unittest.TestCase):
    def test_exhaustive(self):
        for mask in range(512):
            rows = [[j for j in range(3) if mask & (1 << (3 * i + j))] for i in range(3)]
            for n, (m, g, o) in enumerate(prefixes(rows), 1):
                lack = max(
                    len(S) - len(set().union(*(rows[i] for i in S)))
                    for k in range(n + 1)
                    for S in combinations(range(n), k)
                )
                self.assertEqual(m, n - lack)
                ordered = max(
                    sum(v >= 0 for v in path)
                    for path in product(*[[-1] + row for row in rows[:n]])
                    if [j for j in path if j >= 0] == sorted({j for j in path if j >= 0})
                )
                self.assertEqual(ordered, o)
                self.assertLessEqual(g, m)

    def test_interval_greedy(self):
        for w in product([(i, j) for i in range(4) for j in range(i, 4)], repeat=3):
            windows = sorted(w, key=lambda x: x[1])
            for m, g, _ in prefixes(edge_rows(windows, [0, 1, 3])):
                self.assertEqual(m, g)

    def test_issue_deadline(self):
        w = [(3, 5), (5, 7), (1, 9)]
        t = [2, 5, 8]
        d = audit(w, t, edge_rows(w, t))
        self.assertEqual(d["first"]["hidden"], 7)
        self.assertNotIn("timeout", d["first"])
        self.assertNotIn("count", d["first"])
        self.assertEqual(d["first"]["edf"], 7)
        self.assertEqual(d["deficit"], 1)

    def test_hidden_excludes_count_at_same_deadline(self):
        d = audit([(1, 2), (2, 3)], [2], [[0], [0]])
        self.assertEqual(d["first"]["count"], 3)
        self.assertEqual(d["first"]["strict"], 3)
        self.assertNotIn("hidden", d["first"])

    def test_hidden_stays_excluded_if_count_later_recovers(self):
        w = [(1, 2), (2, 3), (4, 6)]
        t = [2, 4, 5]
        d = audit(w, t, edge_rows(w, t))
        self.assertEqual(d["first"]["strict"], 3)
        self.assertNotIn("hidden", d["first"])

    def test_hidden_preserves_earlier_valid_witness(self):
        w = [(3, 5), (5, 7), (6, 8)]
        t = [2, 5]
        d = audit(w, t, edge_rows(w, t))
        self.assertEqual(d["first"]["hidden"], 7)
        self.assertEqual(d["first"]["count"], 8)

    def test_non_contiguous(self):
        # Greedy assigns 0 to the first request. An augmenting path moves
        # it to 2, freeing 0 for the second request.
        self.assertEqual(list(prefixes([[0, 2], [0], [1]]))[-1], (3, 2, 2))

    def test_separate_physical_ids(self):
        r = edge_rows([(1, 3), (1, 3)], [2, 2])
        self.assertEqual(list(prefixes(r))[-1][0], 2)
        r = edge_rows([(1, 3), (1, 3)], [2])
        self.assertEqual(list(prefixes(r))[-1][0], 1)

    def test_separate_empty_and_collision(self):
        d = audit([(0, 0), (1, 2), (1, 3)], [1], [[], [0], [0]])
        self.assertEqual((d["empty"], d["deficit"]), (1, 2))
        self.assertIn("extra", d["first"])
        self.assertNotIn("strict", d["first"])

    def test_alternative_template(self):
        modes = [[(0, 2), (2, 3)], [(0, 2), (3, 5)]]
        t = [2, 4]
        self.assertEqual(min(audit(w, t, edge_rows(w, t))["deficit"] for w in modes), 0)

    def test_delay(self):
        # Event time differs from arrival time. Logging delay can create
        # an apparent timeout if arrivals are used without a watermark.
        w = [(1, 5)]
        self.assertEqual([audit(w, t, edge_rows(w, t))["deficit"] for t in ([4], [6])], [0, 1])


class Inputs(unittest.TestCase):
    def test_retry_cancel_censor(self):
        starts, s = episodes(
            [1, 2, 6, 11, 16], [3], [7], [i == 11 for i in range(18)], list(range(18)), 3
        )
        self.assertEqual(starts, [1])
        self.assertEqual(s, {"high": 1, "cancelled": 1, "retry": 1, "tail": 1})

    def test_plateau_and_dropout(self):
        self.assertEqual(peaks(np.array([0, 0, 1, 1, 1, 0, 0]), 0.9), [2])
        self.assertIsNone(solve_block(np.ones(512), np.ones(256)))
        self.assertIsNone(solve_block(np.ones(512), np.repeat(np.nan, 256)))

    def test_normal_speeds_and_prefix(self):
        for p in [16, 24, 32]:
            x = np.cos(2 * np.pi * np.arange(1024) / p)
            full = forecast(x)
            self.assertEqual(forecast(x[:768])[0], full[0])
            self.assertIsNotNone(full[0]["fit"])
            self.assertNotIn("match", full[0]["fit"]["arms"]["wide"]["first"])

    def test_exchange(self):
        meta = {"n": 1440, "k": 2, "starts": [0, 120, 840]}
        self.assertIsNone(swap(meta, [840]))
        self.assertEqual(swap(meta, [240]), None)
        self.assertEqual(area([0, 120]), 360)
        a, b = intervals(np.array([1, 0, 0, 1]))
        self.assertEqual(hits([1], a, b), {1})


if __name__ == "__main__":
    unittest.main()
