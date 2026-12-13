"""Safety of time alignment, shared memory, controls and score aggregation."""

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from io_data import CMDS, DELAY, motions
from metrics import ap, budget, event_flags
from model import (
    ALL,
    Bank,
    W,
    ages,
    duration_table,
    features,
    partition,
    rolling,
    thresholds,
    transition,
)
from synthetic import CUT, cases


class RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = np.eye(3)[np.arange(180) % 3]
        cls.b = Bank(cls.x[:60], 3)

    def test_current_observation_does_not_pick_own_prior(self):
        x = self.x.copy()
        y = x.copy()
        y[122] = x[123]
        a, b = partition(x, 3), partition(y, 3)
        i = 122 - a["cut"]
        self.assertNotEqual(a["observed"][i], b["observed"][i])
        self.assertEqual(a["expected"][i], b["expected"][i])
        self.assertNotEqual(a["expected"][i + 1], b["expected"][i + 1])
        self.assertEqual(a["score"][i, 3], b["score"][i, 3])
        self.assertLess(a["score"][i, 4], b["score"][i, 4])

    def test_future_cannot_change_q_or_past(self):
        y = self.x.copy()
        y[-10:] = 1e4
        a, b = partition(self.x), partition(y)
        np.testing.assert_array_equal(a["q"], b["q"])
        for key in ["score", "expected", "observed", "age", "tail", "surprise"]:
            np.testing.assert_array_equal(a[key][:-10], b[key][:-10])

    def test_memory_and_table_immutable(self):
        memory = self.b.memory.copy()
        p = self.b.P.copy()
        self.b.predict(np.full((200, 3), 9.0))
        np.testing.assert_array_equal(self.b.memory, memory)
        np.testing.assert_array_equal(self.b.P, p)

    def test_ablation_identities(self):
        a = self.b.predict(self.x)
        score = a["score"]
        same = a["observed"] == a["expected"]
        r = score[:, ALL.index("history_only")]
        np.testing.assert_array_equal(score[same, 3], r[same])
        np.testing.assert_allclose(score[:, 4], r + 0.25 * a["surprise"])
        np.testing.assert_allclose(score[:, 5], score[:, 4] + 0.25 * a["tail"])
        np.testing.assert_allclose(
            score[:, ALL.index("surprise_only")], score[:, 3] + 0.25 * a["surprise"]
        )
        np.testing.assert_array_equal(score[:, ALL.index("transition_alone")], a["surprise"])

    def test_first_step_resets_at_batch_boundary(self):
        a = self.b.predict(self.x[1:])
        self.assertEqual(a["expected"][0], self.b.pi.argmax())
        self.assertAlmostEqual(a["surprise"][0], -np.log(self.b.pi[a["observed"][0]]))
        self.assertEqual(a["age"][0], 1)

    def test_shuffles_touch_only_transition_table(self):
        b = Bank(self.x[:60], 3)
        y = b.predict(self.x)["score"]
        self.assertFalse(np.allclose(b.shuffled[0], b.P))
        b.shuffled = [b.P for _ in b.shuffled]
        v = b.predict(self.x)["score"]
        loc = ALL.index("shuffle0")
        np.testing.assert_array_equal(y[:, :loc], v[:, :loc])
        for column in v[:, loc:].T:
            np.testing.assert_array_equal(column, v[:, 4])

    def test_censored_duration_and_tail(self):
        s = np.array([0, 0, 1, 1, 1, 0, 0, 1])
        np.testing.assert_array_equal(ages(s), [1, 2, 1, 2, 3, 1, 2, 1])
        d = duration_table(s, 2)
        np.testing.assert_array_equal(d[0], [2])
        np.testing.assert_array_equal(d[1], [3])
        a = Bank(np.eye(2)[s], 2).predict(np.eye(2)[[1, 1, 1, 1]])
        np.testing.assert_allclose(a["tail"], [0, 0, 0, np.log(2)])

    def test_sparse_and_flat_prefix(self):
        a = partition(np.ones((120, 3)))
        self.assertEqual(a["k"], 1)
        np.testing.assert_array_equal(a["score"], 0)
        p = transition(np.array([0, 1, 1]), 3)
        np.testing.assert_allclose(p.sum(1), 1)
        np.testing.assert_allclose(p[2], 1 / 3)

    def test_rolling_excludes_current_and_older_history(self):
        a = rolling(np.array([[100.0], [1.0], [3.0], [6.0]]), history=2)
        self.assertEqual(a[-1], 4.0)
        self.assertEqual(a[0], 100.0)

    def test_window_boundaries(self):
        x = np.arange(W * 2 + 1)
        a = features(x)
        self.assertEqual(a.shape, (2, 8))
        np.testing.assert_array_equal(a[:, 2], [0, W])
        np.testing.assert_array_equal(a[:, 4], [W - 1, W - 1])


class EvaluationTests(unittest.TestCase):
    def test_ap_ties_against_reference(self):
        rng = np.random.default_rng(119)
        y = rng.random(100) < 0.25
        z = rng.integers(0, 6, (len(y), 9))
        z[:, 0] = 1
        np.testing.assert_allclose(ap(y, z), [average_precision_score(y, s) for s in z.T])
        self.assertTrue(np.isnan(ap(y & False, z)).all())

    def test_event_end_and_deduplication(self):
        a = np.array([[True], [False], [True]])
        overlap, by_end = event_flags([0, 4, 5, 6, 8], [1, 5, 6, 9, 12], 3, a, 4)
        np.testing.assert_array_equal(overlap[:, 0], [1, 0, 0, 1, 1])
        np.testing.assert_array_equal(by_end[:, 0], [0, 0, 0, 0, 1])
        o, t = event_flags([0], [12], 3, a, 4)
        self.assertEqual(o.sum(), 1)
        self.assertEqual(t.sum(), 1)
        self.assertEqual(event_flags([], [], 3, a, 4)[0].shape, (0, 1))

    def test_tie_budget_and_strict_threshold(self):
        z = np.ones((101, 4))
        a = budget(z)
        self.assertTrue(a[:2].all() and not a[2:].any())
        self.assertFalse((z > thresholds(z)).any())

    def test_physical_deadline_is_inclusive_and_future_safe(self):
        df = pd.DataFrame({k: np.zeros(4) for pair in CMDS for k in pair})
        df["t"] = [0, 40, 40 + DELAY, 41 + DELAY]
        df["YA_p"] = [0, 1, 1, 1]
        before = motions(df)
        df["a1"] = [0, 0, 0, 1]
        after = motions(df)
        np.testing.assert_array_equal(before[0], after[0])
        self.assertEqual(after[0][0, -1], 0)
        df["a1"] = [0, 0, 1, 1]
        x, i, deadline = motions(df)
        self.assertEqual(x[0, -1], 1)
        self.assertEqual(i[0], 1)
        self.assertEqual(deadline[0], 40 + DELAY)

    def test_swaps_preserve_the_samples_and_change_only_order(self):
        data = {k: (v, y) for k, v, y, _ in cases(119)}
        clean, _ = data["legal_cycle"]
        for case in ("swapped_pair", "swap_rotating"):
            x, y = data[case]
            self.assertFalse(y[:CUT].any())
            np.testing.assert_array_equal(x[~y], clean[~y])
            self.assertCountEqual([r.tobytes() for r in x], [r.tobytes() for r in clean])
            z = partition(features(x.ravel()), 3)["score"]
            aps = ap(y[CUT:], z)
            self.assertGreater(aps[4], aps[3])


if __name__ == "__main__":
    unittest.main()
