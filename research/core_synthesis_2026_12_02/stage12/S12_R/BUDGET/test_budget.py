import unittest

import numpy as np

from replay import clusters, evaluate, policies, schedule
from tables import units


class BudgetTests(unittest.TestCase):
    def test_gap_and_full_ranking(self):
        ranks = {"B0": [0, 1, 2, 3, 4], "OM": [0, 1, 2, 3, 4]}
        self.assertEqual(schedule(ranks, 3, 2, second="OM"), [(0, "B0"), (2, "OM"), (4, "B0")])

    def test_touch_and_overlap(self):
        picks = [(0, "B0"), (2, "OM"), (6, "B0")]
        self.assertEqual(clusters(picks), [[0, 2, 6]])
        starts = np.arange(7)*60
        y = np.zeros(600, bool)
        y[[120, 359]] = True
        alarms = {"B0": np.arange(600) == 119, "OM": np.arange(600) == 121}
        left = np.searchsorted([121, 360], starts, "right")
        right = np.searchsorted([120, 359], starts+240)
        r = evaluate(picks, starts, y, alarms, left, right)
        self.assertEqual((r["union"], r["runs"], r["hits"], r["normal_windows"],
                          r["repeat_credits"], r["p99"], r["p99_runs"]), (600, 1, 2, 1, 1, 2, 2))

    def test_floor_and_shape(self):
        ranks = {a: list(range(300)) for a in ("B0", "OM", "W6", "B0_max", "B0+W6_mean")}
        results = {name: picks for name, picks, _ in policies(ranks, 3)}
        self.assertEqual(len(results["floor.gap480"]), 2)
        self.assertEqual(clusters(results["run.OM"]), [[0, 2, 4]])

    def test_transitive(self):
        meta = {s: dict(group=g, label_sha=h) for s, g, h in zip("abcd", "ABBC", "xxyy")}
        self.assertEqual(len(set(units(meta, meta, "linked").values())), 1)


if __name__ == "__main__":
    unittest.main()
