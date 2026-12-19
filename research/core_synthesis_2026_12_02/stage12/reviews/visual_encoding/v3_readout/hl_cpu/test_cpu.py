"""Data-free tests, plus an optional check against the pinned evaluation_utils.py."""

import argparse
import importlib.util
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import rules
import run


class Reference:
    @staticmethod
    def window_wise_metrics(truth, alerts):
        # Explicit closed sets for small examples, independent of matrix indexing.
        gold = [set(range(a, b + 1)) for a, b in truth]
        preds = [set(range(a, b + 1)) for a, b in alerts]
        return {
            "TP": sum(bool(g & p) for g in gold for p in preds),
            "FP": sum(all(not p & g for g in gold) for p in preds),
            "FN": sum(all(not p & g for p in preds) for g in gold),
        }

    @staticmethod
    def compute_detection_intervals(x, alpha, smoothing):
        assert smoothing
        ix, smooth, *_ = run.probe.detect(x, alpha)
        return [(a, b - 1) for a, b in ix], None, smooth


evaluator = Reference


class Checks(unittest.TestCase):
    def test_filters(self):
        ix = np.array([[10, 12], [60, 63], [80, 83]])
        sm, h, local = np.zeros((3, 200), dtype=np.float32)
        sm[10:12], sm[60:63], sm[80:83] = 20, 1, 2
        h[82], local[61:63], local[180] = 6, 10, 10
        main, loc, keep, support = rules.decide(ix, sm, h, local)
        self.assertEqual(main.tolist(), [10, 60, 80])
        self.assertEqual(loc.tolist(), [10, 61, 80])
        for k, chosen in {
            "P": [0, 1, 2],
            "HL": [0, 1],
            "CORE": [0],
            "HH": [0, 2],
            "RANK": [0, 2],
            "SHIFT": [0, 2],
        }.items():
            self.assertEqual(np.flatnonzero(keep[k]).tolist(), chosen)
        truth = np.array([[11, 12], [61, 62], [63, 64]])
        rows, e, logs = rules.assess({}, truth, ix, main, loc, keep, support, evaluator)
        counts = {r["arm"]: (r["TP"], r["FP"], r["FN"]) for r in rows}
        self.assertEqual(counts["P"], (2, 1, 1))
        self.assertEqual(counts["HL"], (2, 0, 1))
        self.assertEqual(counts["RANK"], (1, 1, 2))
        self.assertEqual((e[1]["H_peak"], e[1]["HL_peak"], e[2]["HL_hit"]), (0, 1, 0))
        self.assertEqual([r["pairs"] for r in logs], [1, 1, 0])
        sm[80:83] = 1
        self.assertEqual(
            np.flatnonzero(rules.decide(ix, sm, h, local)[2]["RANK"]).tolist(), [0, 1]
        )

    def test_many_to_many(self):
        truth = np.array([[0, 1], [3, 7], [10, 11]])
        ix = np.array([[0, 4], [5, 7], [8, 10]])
        v = np.zeros(11)
        main, loc, keep, support = rules.decide(ix, v, v, v)
        rows, e, logs = rules.assess({}, truth, ix, main, loc, keep, support, evaluator)
        self.assertEqual([r["pairs"] for r in logs], [2, 1, 0])
        self.assertEqual(rows[0], {"arm": "P", "TP": 3, "FP": 1, "FN": 1})
        self.assertEqual(rows[2], {"arm": "HL", "TP": 0, "FP": 0, "FN": 3})
        self.assertEqual(sum(r["P_hit"] for r in e), 2)
        self.assertEqual(rules.capacity(ix[:1], truth), 1)
        self.assertEqual(rules.capacity(ix, truth), 2)

    def test_capacity(self):
        rng = np.random.default_rng(17)
        for _ in range(250):
            a, b = [
                np.sort(
                    rng.choice(100, size=int(rng.integers(1, 20)) * 2, replace=False)
                ).reshape(-1, 2)
                for _ in range(2)
            ]
            pairs = (a[:, 0, None] < b[:, 1]) & (b[:, 0] < a[:, 1, None])
            best = linear_sum_assignment(pairs.astype(int), maximize=True)
            self.assertEqual(rules.capacity(a, b), pairs[best].sum())

    def test_full_series(self):
        rng = np.random.default_rng(1234)
        for truth in (
            np.array([[0, 1], [21, 27], [121, 200], [499, 500]]),
            np.empty((0, 2), int),
        ):
            for blank in (True, False):
                signals = {
                    k: np.zeros(500) if blank else rng.normal(size=500).astype("f")
                    for k in rules.BASE
                }
                s, m, b, e, logs, limits = run.score_one(
                    {"dataset": "toy", "key": "toy"}, truth, signals, evaluator
                )
                self.assertEqual(
                    (len(s), len(e), len(b), len(limits)),
                    (39, len(truth) * 3, len(truth) * 21, 24),
                )
                self.assertEqual(bool(logs), not blank)
                self.assertEqual(bool(m), bool(len(truth)))
                for alpha in rules.ALPHAS:
                    counts = {
                        r["arm"]: tuple(r[c] for c in run.METRICS)
                        for r in s
                        if r["alpha"] == alpha
                    }
                    self.assertEqual(counts["H"], counts["P"])
                    if alpha < 0.1:
                        self.assertTrue(
                            all(counts[k] == counts["H"] for k in rules.NEW)
                        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("do not disable checks")
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", type=Path)
    path = p.parse_args().upstream
    if path:
        assert (
            run.digest(path.read_bytes())
            == "1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae"
        )
        spec = importlib.util.spec_from_file_location("eu", path)
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
    unittest.main(argv=["test_cpu.py"])
