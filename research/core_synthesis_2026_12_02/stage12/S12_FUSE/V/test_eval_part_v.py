"""Synthetic only. No cohort or benchmark files."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import eval_part_v as v


class Evaluation(unittest.TestCase):
    def test_review6_constant_tail(self):
        x = np.r_[np.linspace(.25, .43, 600), np.full(600, .38)].astype("<f4")
        signals, _ = v.systems(dict.fromkeys(v.r.REQUIRED_ARMS, x), 600)
        for name in v.SYSTEMS:
            with self.subTest(system=name):
                pool = "max" if name == "B0_max" else "mean"
                self.assertEqual(v.select(signals[name], v.grid(1200, 600), pool), ([600], 0))

    def test_identical_windows_ignore_prefix(self):
        window = np.linspace(.1, .7, 240)
        for prefix in (0., 1e16):
            x = np.r_[prefix, window, np.zeros(240), window]
            self.assertEqual(v.select(x, np.array([481, 1]), "mean"), ([1], 0))

    def test_isolated_missing_keeps_budget(self):
        x = np.full(6240, .1)  # 101 candidates; four invalid, K remains two.
        for missing in (np.nan, np.inf, -np.inf):
            x[239] = missing
            self.assertEqual(v.select(x, v.grid(len(x), 0), "mean"), ([240, 360], 4))

    def test_real_small_difference(self):
        x = np.ones(480)
        x[240:] += 1e-14
        self.assertEqual(v.select(x, np.array([0, 240]), "mean"), ([240], 0))

    def test_prefix_and_b0(self):
        x = np.arange(600, dtype=float)
        y = np.zeros(500, int)
        y[1] = 1
        before = v.burden(x, 100, y)
        x[-50:] = 1e12
        self.assertEqual(before, v.burden(x, 100, y))
        self.assertEqual(before["p99_false_segments"], 2)
        self.assertEqual(before["p99_false_points"], 499)
        scores = dict.fromkeys(v.r.REQUIRED_ARMS, x)
        signals, _ = v.systems(scores, 100)
        self.assertEqual(*(v.burden(signals[s], 100, y) for s in ("B0", "B0_max")))
        x[:100] = np.nan
        self.assertIsNone(v.burden(x, 100, y)["p99_false_points"])

    def test_sed236(self):
        starts = v.grid(39999, 3740)
        self.assertEqual(len(starts), 600)
        selected, bad = v.select(np.ones(39999), starts, "mean")
        self.assertEqual(selected, [3740 + 120*i for i in range(6)])
        self.assertEqual(bad, 0)

    def test_bad_window_is_local(self):
        x = np.ones(600)
        x[[0, 60]] = np.nan
        for pool in ("mean", "max"):
            self.assertEqual(v.select(x, v.grid(600, 60), pool), ([120], 1))

    def test_lifecycle(self):
        with tempfile.TemporaryDirectory(dir=v.r.HERE) as d:
            out = Path(d)
            work = Mock(side_effect=RuntimeError("interrupt"))
            with self.assertRaisesRegex(RuntimeError, "interrupt"):
                v.once(out, "abc", "", work)
            first = (out/"first_open.json").read_bytes()
            with self.assertRaisesRegex(RuntimeError, "resume-reason"):
                v.once(out, "abc", "", work)
            with self.assertRaisesRegex(RuntimeError, "SHA"):
                v.once(out, "changed", "retry", work)

            def finish(progress):
                (out/"result").write_text("ok")
                return ["result"]

            v.once(out, "abc", "power loss", finish)
            self.assertEqual(first, (out/"first_open.json").read_bytes())
            times = {p: p.stat().st_mtime_ns for p in out.iterdir()}
            v.once(out, "abc", "", work)
            self.assertEqual(times, {p: p.stat().st_mtime_ns for p in out.iterdir()})
            work.assert_called_once()
            (out/"result").write_text("bad")
            with self.assertRaisesRegex(RuntimeError, "SHA"):
                v.once(out, "abc", "", work)

    def test_corrupt_npz(self):
        with tempfile.TemporaryDirectory(dir=v.r.HERE) as d:
            path = Path(d)/"a.npz"
            row = dict(id="a", T=10, train_end=1)
            data = dict.fromkeys(v.r.REQUIRED_ARMS, np.ones(10, "<f4"))
            timing = dict(x_sha256="x", baseline_sha256="b",
                          score_sha256={k: v.digest(x.tobytes()) for k, x in data.items()})
            v.r.save_score(path, path.with_suffix(".json"), row, data, timing, {})
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(RuntimeError, "mismatched"):
                v.verify_one(path, row, "x", "b", {}, timing["score_sha256"]["L12_B0"])

    def test_official_failure_and_pairing(self):
        mock = Mock()
        mock.events_from_label.return_value = [(0, 1), (499, 500)]
        mock.evaluate_one.return_value = [
            dict(method=s, metric=m, value=.5 if s != "W6" else np.nan, scope="whole_series")
            for s in v.SYSTEMS for m in v.RANK
        ] + [dict(method="W6", metric="official_error", value="error", scope="whole_series")]
        x = np.arange(600, dtype=float)
        y = np.zeros(500, int)
        y[[0, -1]] = 1
        rows, events = v.evaluate(dict(id="a", group="g", stratum="s", T=600, train_end=100),
                                  dict.fromkeys(v.r.REQUIRED_ARMS, x), x[100:], y, mock)
        self.assertEqual([e["coverable"] for e in events], [1, 0])
        result = v.statistics(rows)
        self.assertFalse(result["eventful_lists_match"])
        self.assertEqual(result["decision"], "V_NO_GAIN")
        pair = next(p for p in result["estimates"] if p["left"] == "W6"
                    and p["right"] == v.MAIN and p["metric"] == "VUS-PR")
        self.assertEqual(pair["valid"], 0)
        self.assertIn("official_error", pair["excluded"]["a"])

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory(dir=v.r.HERE) as d:
            root = Path(d)
            out = root/"eval_review4"
            out.mkdir()
            x = np.arange(600, dtype=float)
            y = np.zeros(600, dtype=int)
            y[100] = 1
            np.savez(root/"raw.npz", id="synthetic", x=x, label=y)
            scores = dict.fromkeys(v.r.REQUIRED_ARMS, x.astype("<f4"))
            np.savez(root/"scores.npz", id="synthetic", **scores)
            info = dict(id="synthetic", group="g", stratum="s", T=600, train_end=100,
                        raw=root/"raw.npz", path=root/"scores.npz", x_sha=v.digest(x.tobytes()),
                        sha=v.r.sha256(root/"scores.npz"), timing=dict(n_views=7, elapsed_seconds=1.))
            official = Mock()
            official.events_from_label.return_value = [(0, 1)]
            official.evaluate_one.return_value = [
                dict(method=s, metric=m, value=.6 if s == v.MAIN else .4, scope="whole_series")
                for s in v.SYSTEMS for m in v.RANK]
            with patch.dict("sys.modules", s4_metrics=official):
                v.once(out, "abc", "", lambda p: v.run_evaluation(out, [info], "abc", p))
            self.assertEqual(v.check_complete(out), "abc")
            report = json.loads((out/"summary.json").read_text())
            self.assertEqual(report["version"], v.r.sha256(v.__file__))
            self.assertEqual(json.loads((out/"state.json").read_text())["version"], report["version"])
            self.assertTrue(report["ranking_gain_recall_uncertain"])
            self.assertFalse(report["part_L"]["match"])
            self.assertEqual(len(report["estimates"]), 54)


if __name__ == "__main__":
    unittest.main()
