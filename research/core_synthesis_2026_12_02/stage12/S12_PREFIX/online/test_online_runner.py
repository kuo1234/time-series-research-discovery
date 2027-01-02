import unittest
import tempfile
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from run_online import (
    clip_test_events,
    donor_selections,
    k_levels,
    labels_to_events,
    score_metrics,
    score_target,
    validate_cost_gates,
)
from synthetic_fixture import generate


class OnlineRunnerTests(unittest.TestCase):
    def test_labels_become_half_open_event_intervals(self):
        labels = np.array([1, 1, 0, 1, 0, 0, 1], dtype=np.uint8)
        np.testing.assert_array_equal(
            labels_to_events(labels), [[0, 2], [3, 4], [6, 7]]
        )

    def test_events_are_clipped_to_observed_test_region(self):
        np.testing.assert_array_equal(
            clip_test_events([[100, 200], [580, 620], [1180, 1300]], 600, 1200),
            [[600, 620], [1180, 1200]],
        )

    def test_metrics_use_release_time_and_report_top_one_percent_separately(self):
        result = score_metrics(
            starts=np.array([0, 60]),
            scores=np.array([1.0, 3.0]),
            calibration_record={
                "median": 0.0,
                "scale": 1.0,
                "threshold": 2.0,
                "n": 8,
            },
            events=np.array([[240, 300]]),
        )
        self.assertEqual(result["p99_alert_windows"], 1)
        self.assertEqual(result["p99_alert_segments"], 1)
        self.assertEqual(result["p99_event_delays"], [59])
        self.assertEqual(result["top1_event_hits"], 1)
        self.assertEqual(result["top1_event_count"], 1)

    def test_all_nonfinite_test_scores_are_unavailable_not_zero_alerts(self):
        result = score_metrics(
            starts=np.array([0, 60]),
            scores=np.array([np.nan, np.inf]),
            calibration_record={
                "median": 0.0,
                "scale": 1.0,
                "threshold": 2.0,
                "n": 8,
            },
            events=np.array([[240, 300]]),
        )
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["reason"], "no_scoreable_test_windows")

    def test_synthetic_period_shift_is_deterministic_and_label_interval_is_exact(self):
        spec = json.loads(Path(__file__).with_name("config.json").read_text())["synthetic"]
        x1, y1 = generate(spec)
        x2, y2 = generate(spec)
        self.assertEqual(x1.dtype, np.float32)
        self.assertEqual(x1.shape, (12000,))
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_array_equal(y1, y2)
        np.testing.assert_array_equal(labels_to_events(y1), [spec["event"]])

    def test_cost_gates_require_1500_self_only_and_fixed_256_cross_factorial(self):
        shared = {
            "status": "COST_GATE_PENDING_REVIEW",
            "labels_read": False,
            "target": {
                "id": "longest-E1",
                "group": "target",
                "x_sha256": "x" * 64,
                "record_sha256": "r" * 64,
            },
            "config_sha256": "config",
            "source_index_sha256": "index",
            "weights_sha256": "weights",
            "memory": {
                "gpu_fraction": 0.25,
                "host_mem_available_bytes_after": 8 * 1024**3,
                "gpu_peak_allocated_bytes": 3,
                "gpu_peak_reserved_bytes": 4,
            },
            "timing_seconds": {"end_to_end": 60},
            "source_sha256": {
                "cohort.csv": "c" * 64,
                "config.json": "j" * 64,
                "prefix.py": "p" * 64,
                "run_preflight.py": "old-preflight",
            },
        }
        self_gate = {
            **shared,
            "K": 1500,
            "self_only": True,
            "cross_source_status": "not_piloted_self_only",
            "arms": {
                "F1_Cself_Rself_K1500": {
                    "test_score_sha256": "s" * 64,
                    "valid_prefix_queries": 100,
                    "test_queries": 100,
                }
            },
        }
        cross_gate = {
            **shared,
            "K": 256,
            "self_only": False,
            "cross_source_status": "tested",
            "balanced_donor_counts": {"g1": 128, "g2": 128},
            "arms": {
                f"F1_C{c}_R{r}_K256": {
                    "test_score_sha256": (c[0] + r[0]) * 32,
                    "valid_prefix_queries": 100,
                    "test_queries": 100,
                }
                for c in ("self", "cross")
                for r in ("self", "cross")
            },
            "source_sha256": {
                **shared["source_sha256"],
                "run_preflight.py": "fixed-preflight",
            },
            "donors": [
                {
                    "id": "donor-1",
                    "group": "g1",
                    "selected_starts": list(range(128)),
                    "x_sha256": "x" * 64,
                    "record_sha256": "r" * 64,
                },
                {
                    "id": "donor-2",
                    "group": "g2",
                    "selected_starts": list(range(128)),
                    "x_sha256": "x" * 64,
                    "record_sha256": "r" * 64,
                },
            ],
        }
        with tempfile.TemporaryDirectory() as temp:
            self_path, cross_path = Path(temp) / "self.json", Path(temp) / "cross.json"
            self_path.write_text(json.dumps(self_gate))
            cross_path.write_text(json.dumps(cross_gate))
            result = validate_cost_gates(
                self_path, cross_path, expected_preflight_sha="fixed-preflight"
            )
            self.assertEqual(result["cross"]["K"], 256)

            cross_gate["arms"].pop("F1_Ccross_Rcross_K256")
            cross_path.write_text(json.dumps(cross_gate))
            with self.assertRaisesRegex(RuntimeError, "four C×R arms"):
                validate_cost_gates(
                    self_path, cross_path, expected_preflight_sha="fixed-preflight"
                )

    def test_1500_budget_is_self_only_even_when_actual_self_prefix_is_smaller(self):
        class NoDonorReads:
            def load(self, *args, **kwargs):
                raise AssertionError("K=1,500 must not try to create a cross-source bank")

        target = {"id": "target", "group": "target"}
        rows = [target, {"id": "donor", "group": "donor"}]
        selections, cache = donor_selections(
            rows,
            target,
            [(100, [1500])],
            NoDonorReads(),
            {"donor": 500},
        )
        self.assertIsNone(selections[1500])
        self.assertEqual(cache, {})

    def test_1500_self_cap_does_not_merge_with_a_fixed_budget_at_same_actual_k(self):
        self.assertEqual(
            k_levels(256),
            [(3, [3]), (16, [16]), (64, [64]), (256, [256]), (256, [1500])],
        )

    def test_fixed_256_keeps_its_donor_bank_when_1500_self_cap_is_also_256(self):
        class DonorSeries:
            @staticmethod
            def load(*args, **kwargs):
                return np.zeros(17000, dtype=np.float32)

        target = {"id": "target", "group": "target"}
        donor = {
            "id": "donor",
            "group": "donor",
            "T": "17000",
            "train_end": "16000",
        }
        selections, cache = donor_selections(
            [target, donor],
            target,
            [(256, [256]), (256, [1500])],
            DonorSeries(),
            {"donor": 500},
        )
        self.assertEqual(sum(len(item["starts"]) for item in selections[256]), 256)
        self.assertIsNone(selections[1500])
        self.assertEqual(set(cache), {"donor"})

    def test_score_target_preserves_cross_banks_and_1500_self_cap(self):
        row = {
            "id": "target",
            "group": "target-group",
            "E": "1",
            "T": "1200",
            "train_end": "600",
        }
        x = np.linspace(-1, 1, 1200, dtype=np.float32)
        events = np.array([[720, 840]], dtype=np.int64)
        fake_cuda = SimpleNamespace(
            empty_cache=lambda: None,
            max_memory_allocated=lambda: 100,
            max_memory_reserved=lambda: 200,
        )
        fake_torch = SimpleNamespace(cuda=fake_cuda)

        def encode(_x, starts, _model, _preprocess, _path):
            return np.asarray(starts, dtype=np.float32)[:, None]

        def score_range(_features, _joint_starts, refs, start, stop):
            return np.full(stop - start, float(np.sum(refs)))

        visual = SimpleNamespace(
            prefix_pcw=lambda tokens, _fit, _path, _device: np.asarray(tokens)
        )
        selections = {
            3: [{"row": {"id": "donor", "group": "donor-group"}}],
            16: None,
            64: None,
            256: None,
            1500: None,
        }
        with tempfile.TemporaryDirectory() as temp, patch(
            "run_online.encode_f1", side_effect=encode
        ), patch(
            "run_online.donor_selections", return_value=(selections, {})
        ), patch(
            "run_online.score_query_range", side_effect=score_range
        ), patch(
            "run_online.donor_bank",
            return_value=(
                np.arange(3, dtype=np.float32)[:, None],
                np.array([1440, 1680, 1920], dtype=np.int64),
                [{"id": "donor", "group": "donor-group"}],
            ),
        ), patch.dict(sys.modules, {"torch": fake_torch}):
            record, _arrays = score_target(
                row,
                x,
                events,
                "label-sha",
                "E1",
                [row],
                {},
                None,
                None,
                None,
                visual,
                Path(temp),
            )

        self_arm = record["arms"]["F1_Cself_Rself_K1500"]
        self.assertEqual(self_arm["actual_K"], 7)
        self.assertEqual(self_arm["status"], "scored")
        self.assertEqual(record["donors_by_requested_K"][1500], [])
        self.assertNotEqual(
            record["arms"]["F1_Cself_Rself_K3"]["test_score_sha256"],
            record["arms"]["F1_Cself_Rcross_K3"]["test_score_sha256"],
        )
        for c_name, r_name in (
            ("self", "cross"),
            ("cross", "self"),
            ("cross", "cross"),
        ):
            arm = record["arms"][f"F1_C{c_name}_R{r_name}_K1500"]
            # Review 6 §4.2: K=1,500 cross is self-only by design, not a capacity verdict.
            self.assertEqual(arm["status"], "not_run_by_design")
            self.assertIn("not_run_by_design", arm["reason"])
            self.assertNotIn("capacity_unavailable", arm["reason"])

    def test_score_target_handles_cross_bank_when_self_bank_is_unavailable(self):
        row = {
            "id": "short-prefix-target",
            "group": "target-group",
            "E": "1",
            "T": "1200",
            "train_end": "600",
        }
        x = np.linspace(-1, 1, 1200, dtype=np.float32)
        events = np.array([[720, 840]], dtype=np.int64)
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(
                empty_cache=lambda: None,
                max_memory_allocated=lambda: 100,
                max_memory_reserved=lambda: 200,
            )
        )

        def encode(_x, starts, _model, _preprocess, _path):
            return np.asarray(starts, dtype=np.float32)[:, None]

        def score_range(features, joint_starts, refs, start, stop):
            if not 0 <= start < stop <= len(joint_starts) == len(features):
                raise ValueError("query range must be a nonempty subset of the view range")
            return np.full(stop - start, float(np.sum(refs)))

        selections = {
            3: None,
            16: [{"row": {"id": "donor", "group": "donor-group"}}],
            64: None,
            256: None,
            1500: None,
        }
        with tempfile.TemporaryDirectory() as temp, patch(
            "run_online.encode_f1", side_effect=encode
        ), patch(
            "run_online.donor_selections", return_value=(selections, {})
        ), patch(
            "run_online.score_query_range", side_effect=score_range
        ), patch(
            "run_online.donor_bank",
            return_value=(
                np.arange(16, dtype=np.float32)[:, None],
                np.arange(16, dtype=np.int64) * 240 + 1440,
                [{"id": "donor", "group": "donor-group"}],
            ),
        ), patch.dict(sys.modules, {"torch": fake_torch}):
            record, _arrays = score_target(
                row,
                x,
                events,
                "label-sha",
                "E1",
                [row],
                {},
                None,
                None,
                None,
                SimpleNamespace(
                    prefix_pcw=lambda tokens, _fit, _path, _device: np.asarray(tokens)
                ),
                Path(temp),
            )

        cross_arm = record["arms"]["F1_Ccross_Rcross_K16"]
        self.assertEqual(cross_arm["status"], "scored")
        self.assertEqual(cross_arm["prefix_queries"], 7)
        self.assertEqual(cross_arm["test_queries"], 7)


if __name__ == "__main__":
    unittest.main()
