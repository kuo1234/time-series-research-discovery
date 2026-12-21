"""Run on the lab CPU with the pinned upstream source on PYTHONPATH."""
import hashlib
from pathlib import Path
import unittest

import numpy as np
from TSB_AD.evaluation import metrics
from TSB_AD.utils.slidingWindows import find_length_rank

from tsb_score import SPEC, score_series, window_for


class TSBReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(metrics.__file__).resolve().parents[2]
        for line in Path(__file__).with_name("upstream.sha256").read_text().splitlines():
            expected, name = line.split()
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"upstream source mismatch {name}")
        cls.x = np.sin(np.arange(48) * 0.6)
        cls.y = np.zeros(48, dtype=bool)
        cls.y[[0, 9, 10, 11, 25, 27, 47]] = True
        cls.h = np.linspace(0.0, 1.0, 48)
        cls.h[[0, 11, 25]] = 1.0
        cls.masks = {0.1: cls.h > 0.7, 0.01: cls.h > 0.99, 0.001: cls.h > 1.0}

    def test_official_calls(self):
        self.assertEqual(window_for(self.x), find_length_rank(self.x[:, None], rank=1))
        y = self.y.astype(np.int64)
        original = metrics.get_metrics(self.h, y, slidingWindow=5, pred=None, version="opt", thre=250)
        fixed = {a: metrics.get_metrics_pred(self.h, y, m.astype(np.int64), slidingWindow=5)
                 for a, m in self.masks.items()}
        for name, curve in (("ORIG", self.h), ("FULL", None)):
            rows = score_series(name, self.y, 5, curve, self.masks)
            self.assertEqual(len(rows), 33)
            self.assertEqual(len({(r["mode"], r["alpha"], r["metric"]) for r in rows}), 33)
            for r in rows:
                if r["mode"] == "fixed":
                    expected = fixed[r["alpha"]][r["metric"]]
                elif curve is None:
                    self.assertEqual((r["status"], r["value"]), ("NO_CURVE", None))
                    continue
                else:
                    expected = original[r["metric"]]
                if np.isfinite(expected):
                    self.assertEqual(r["status"], "OK")
                    self.assertAlmostEqual(r["value"], float(expected), places=12)
                else:
                    self.assertEqual((r["status"], r["value"]), ("UNDEFINED", None))

    def test_empty_alarm_and_single_class(self):
        for bit, reason in ((0, "NO_POSITIVE"), (1, "NO_NEGATIVE")):
            rows = score_series("N6", np.full(48, bit), 5, self.h, self.masks)
            self.assertEqual({(r["status"], r["value"]) for r in rows}, {(reason, None)})
        rows = score_series("V2", self.y, 5, None, self.masks)
        empty = {r["metric"]: r["value"] for r in rows if r["alpha"] == 0.001}
        self.assertEqual(empty["Standard-F1"], 0.0)
        self.assertIsNone(empty["VUS-Precision"])

    def test_reject_invalid_inputs(self):
        self.assertEqual(SPEC["tsb_primary"], "VUS-PR")
        for method, curve, masks in (
            ("FULL", self.h, self.masks), ("N7", None, self.masks),
            ("N0", self.h[:-1], self.masks), ("N0", np.full(48, np.nan), self.masks),
            ("N1", self.h, {0.1: self.y}), ("N1", self.h, {**self.masks, 0.1: self.h}),
        ):
            with self.assertRaises(ValueError):
                score_series(method, self.y, 5, curve, masks)


if __name__ == "__main__":
    unittest.main()
