"""No-label contract tests for the O1-H4 CPU harness.

All arrays here are algebraic geometry fixtures, not time-series datasets or
anomaly labels.  The source-parity case calls the unchanged P0 stitch helper.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy as np

import h4_cpu_harness as h4


HERE = pathlib.Path(__file__).resolve().parent
P0_PATH = HERE.parent / "g2" / "g2_p0_harness.py"


def load_p0():
    spec = importlib.util.spec_from_file_location("h4_test_p0", P0_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class GeometryTests(unittest.TestCase):
    def test_mean_owner_and_center_aggregate_overlaps_without_last_write(self):
        maps = np.stack((np.zeros(240), np.full(240, 2.0)))

        mean, mask, multiplicity = h4.merge_pixel_maps(maps, [0, 1], 4, "MEAN")
        owner, _, _ = h4.merge_pixel_maps(maps, [0, 1], 4, "OWNER")
        center, _, _ = h4.merge_pixel_maps(maps, [0, 1], 4, "CENTER")
        maximum, _, _ = h4.merge_pixel_maps(maps, [0, 1], 4, "MAX")
        minimum, _, _ = h4.merge_pixel_maps(maps, [0, 1], 4, "MIN")

        self.assertTrue(mask[90])
        self.assertEqual(multiplicity[90], 2)
        self.assertEqual(mean[90], 1.0)
        self.assertEqual(owner[90], 0.0)  # view 0 is farther from its boundary
        self.assertAlmostEqual(center[90], 31.0 / 61.0)
        self.assertEqual(maximum[90], 2.0)
        self.assertEqual(minimum[90], 0.0)

    def test_random_owner_is_deterministic_and_never_reads_unavailable_views(self):
        maps = np.stack((np.zeros(240), np.full(240, 2.0)))
        first = h4.merge_pixel_maps(maps, [0, 1], 4, "RANDOM_OWNER", seed=20261025)
        second = h4.merge_pixel_maps(maps, [0, 1], 4, "RANDOM_OWNER", seed=20261025)

        np.testing.assert_array_equal(first[1], second[1])
        self.assertTrue(np.all(np.isin(first[0][first[1]], (0.0, 2.0))))
        self.assertFalse(first[1][480:].any())

    def test_interpolation_requires_both_pixel_endpoints_and_keeps_tail_missing(self):
        values = np.arange(480, dtype=np.float64)
        observed = np.zeros(480, dtype=bool)
        observed[:10] = True
        observed[9] = False

        aligned, mask = h4.align_global_to_time(values, observed, n_windows=5, T=60)

        self.assertTrue(mask[0])
        self.assertFalse(mask[1])  # x(1) is between pixels 8 and 9
        self.assertEqual(aligned[0], 0.0)
        self.assertTrue(np.isnan(aligned[1]))
        self.assertFalse(mask[56:].any())

    def test_mean_alignment_matches_unchanged_p0_local_stitch_values_and_mask(self):
        p0 = load_p0()
        views = [3, 10, 20]
        maps = np.stack(
            [np.asarray([(view * 13 + pixel * 7) % 29,][0], dtype=np.float64)
             for view in views for pixel in range(240)]
        ).reshape(len(views), 240)
        global_values, global_mask, _ = h4.merge_pixel_maps(maps, views, 60, "MEAN")
        actual, actual_mask = h4.align_global_to_time(global_values, global_mask, n_windows=60, T=500)
        expected = p0.local_stitch_align(maps, views, 60, 500, None)
        expected_mask = np.isfinite(expected)

        self.assertTrue(np.array_equal(actual_mask, expected_mask))
        self.assertLessEqual(float(np.max(np.abs(actual[actual_mask] - expected[expected_mask]))), 1e-6)

    def test_last_anchor_uses_previous_window_and_does_not_replenish(self):
        self.assertEqual(h4.views_for_anchors([236], n_windows=237), [235, 236])
        self.assertEqual(h4.views_for_anchors([236], n_windows=237, reserve=10), [235, 236])

    def test_candidate_ties_and_top_five_rerank_by_lower_index(self):
        coarse = np.zeros(1680, dtype=np.float64)
        sets = h4.select_view_sets(coarse, n_windows=237, series_id="A3Benchmark-TS2")

        self.assertEqual(sets["P5"], [0, 1, 4, 5, 8, 9, 12, 13, 16, 17])
        self.assertEqual(sets["S10"], [0, 4, 8, 12, 16, 20, 24, 28, 32, 36])
        self.assertEqual(sets["UNIFORM10"], [0, 26, 52, 79, 105, 131, 157, 184, 210, 236])
        self.assertEqual(sets["RANDOM10"], [12, 49, 66, 74, 107, 116, 145, 161, 185, 208])
        self.assertEqual(sets, h4.select_view_sets(coarse, 237, "A3Benchmark-TS2"))

    def test_view_multiplicity_and_config_union_are_counted_exactly(self):
        report = h4.coverage_geometry({"P5": [0, 1], "S10": [0, 4]}, n_windows=5)

        self.assertEqual(report["P5"]["unique_pixels"], 300)
        self.assertEqual(report["P5"]["multiplicity"]["1"], 120)
        self.assertEqual(report["P5"]["multiplicity"]["2"], 180)
        self.assertEqual(report["P5"]["overlap_pixels"], 180)
        self.assertEqual(report["P5"]["union_vs_S10_dropped_pixels"], 180)


class PreflightAndNumericsTests(unittest.TestCase):
    def test_project_root_resolves_the_checkout_root(self):
        self.assertEqual(h4.PROJECT_ROOT, HERE.parents[2])

    def test_partial_and_full_score_summaries_keep_selector_metadata_from_records(self):
        # Mirrors the deliberate split in _score_all_series: selection inputs
        # stay in `records`, while `scored` contains only score outputs.
        def make_record(position):
            return {
                "T": 1680,
                "nA": 25,
                "nB": h4.WINDOW_COUNT,
                "views": {"P5": [position, position + 1]},
                "S10_candidates": [position + i for i in range(10)],
                "P5_anchors": [position + i for i in range(5)],
                "A_M12": [position + i for i in range(12)],
                "B_common_M12": [position + i for i in range(12)],
                "geometry": {"fixture_position": position},
                "deployment_cost": {"P5": {"deployment_count": 47}},
            }

        def make_score(position):
            digest = f"fixture-{position}"
            return {
                "T": 1680,
                "nA": 25,
                "nB": h4.WINDOW_COUNT,
                "coarse": np.zeros(1680, dtype=np.float64),
                "views": {"P5": [position, position + 1]},
                "A_M12": [position + i for i in range(12)],
                "B_common_M12": [position + i for i in range(12)],
                "geometry": {"fixture_position": position},
                "deployment_cost": {"P5": {"deployment_count": 47}},
                "parity": {},
                "cache_tensor_validation": {},
                "actual_coverage": {},
                "cache_sha256_verified": digest,
                "cache_bytes_verified": 100 + position,
                "coarse_sha256_observed": digest,
                "coarse_bytes_observed": 200 + position,
                "coarse_sha256_historical": "UNAVAILABLE_IN_H3_INVENTORY",
            }

        records = {series: make_record(i) for i, series in enumerate(h4.SERIES)}
        scored_all = {series: make_score(i) for i, series in enumerate(h4.SERIES)}

        for count, expected_status in ((1, "IN_PROGRESS"), (len(h4.SERIES), "NO_LABEL_SCORE_PREFLIGHT_PASS")):
            with self.subTest(completed=count):
                completed = dict(list(scored_all.items())[:count])
                summary = h4._preflight_summary(completed, records)

                self.assertEqual(summary["status"], expected_status)
                self.assertEqual(summary["series_complete"], list(completed))
                self.assertEqual(summary["all_five_complete"], count == len(h4.SERIES))
                self.assertEqual(summary["labels_read"], 0)
                self.assertEqual(summary["new_encodes"], 0)
                for series in completed:
                    entry = summary["series"][series]
                    source_record = records[series]
                    self.assertEqual(entry["S10_candidates"], source_record["S10_candidates"])
                    self.assertEqual(entry["P5_anchors"], source_record["P5_anchors"])
                    self.assertEqual(entry["A_M12_positions"], source_record["A_M12"])
                    self.assertEqual(entry["B_common_M12_positions"], source_record["B_common_M12"])

    def test_score_all_series_persists_partial_and_complete_summaries(self):
        class FakeTorch:
            @staticmethod
            def load(_path, map_location, weights_only):
                self.assertEqual(map_location, "cpu")
                self.assertTrue(weights_only)
                return {"cache": "synthetic"}

        records = {}
        cache_validation = {}
        series_position = {series: index for index, series in enumerate(h4.SERIES)}
        for position, series in enumerate(h4.SERIES):
            coarse = np.arange(1680, dtype=np.float64) + position
            candidates, maxima = h4._top_candidates(coarse, h4.WINDOW_COUNT)
            anchors = sorted(candidates, key=lambda index: (-float(maxima[index]), index))[:h4.ANCHORS]
            views = h4._view_sets_from_selection(candidates, anchors, h4.WINDOW_COUNT, series)
            m12 = list(range(12))
            records[series] = {
                "coarse": coarse,
                "T": len(coarse),
                "nA": 25,
                "nB": h4.WINDOW_COUNT,
                "views": views,
                "S10_candidates": candidates,
                "P5_anchors": anchors,
                "A_M12": m12,
                "B_common_M12": m12,
                "geometry": {"fixture_position": position},
                "deployment_cost": {"P5": {"deployment_count": 47}},
                "coarse_sha256_observed": f"coarse-{position}",
                "coarse_bytes_observed": 1680 * 8,
                "coarse_sha256_historical": "UNAVAILABLE_IN_H3_INVENTORY",
                "cache_sha256_verified": f"cache-{position}",
                "cache_bytes_verified": 100 + position,
            }
            cache_validation[series] = {"all_finite": True, "fixture_position": position}

        original_write_json = h4.write_json
        persisted_snapshots = []

        def capture_summary(path, payload):
            original_write_json(path, payload)
            if path.name == "no_label_preflight.json":
                persisted_snapshots.append(json.loads(path.read_text(encoding="utf-8")))

        def synthetic_vectors(_p0, _cache_blob, _memory, views, _torch, _utils, series):
            offset = series_position[series]
            return np.stack([
                np.full(h4.PIXEL_WIDTH, float(view + offset), dtype=np.float64)
                for view in views
            ])

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cache_root = root / "cache"
            cache_root.mkdir()
            for series in h4.SERIES:
                (cache_root / f"{series}.pt").write_bytes(b"synthetic cache placeholder")
            output = root / "output"
            output.mkdir()
            with mock.patch.object(h4, "_load_module", return_value=object()), \
                    mock.patch.object(h4, "_score_vector_maps", side_effect=synthetic_vectors), \
                    mock.patch.object(h4, "_parity_check", return_value={"pass": True}), \
                    mock.patch.object(h4, "write_json", side_effect=capture_summary), \
                    mock.patch.object(h4, "_load_five_labels", side_effect=AssertionError("labels accessed")):
                scored = h4._score_all_series(
                    records,
                    time.monotonic() + 60,
                    output,
                    (FakeTorch(), object(), object(), root),
                    cache_root,
                    cache_validation,
                )
            disk_summary = json.loads((output / "no_label_preflight.json").read_text(encoding="utf-8"))

        self.assertEqual(list(scored), list(h4.SERIES))
        self.assertEqual(len(persisted_snapshots), len(h4.SERIES))
        for count, snapshot in ((1, persisted_snapshots[0]), (len(h4.SERIES), persisted_snapshots[-1])):
            with self.subTest(persisted=count):
                expected = list(h4.SERIES[:count])
                self.assertEqual(snapshot["series_complete"], expected)
                self.assertEqual(snapshot["status"], "IN_PROGRESS" if count == 1 else "NO_LABEL_SCORE_PREFLIGHT_PASS")
                self.assertEqual(snapshot["all_five_complete"], count == len(h4.SERIES))
                self.assertEqual(snapshot["labels_read"], 0)
                self.assertEqual(snapshot["new_encodes"], 0)
                for series in expected:
                    entry = snapshot["series"][series]
                    self.assertEqual(entry["S10_candidates"], records[series]["S10_candidates"])
                    self.assertEqual(entry["P5_anchors"], records[series]["P5_anchors"])

        self.assertEqual(disk_summary, persisted_snapshots[-1])

    def test_h3_inventory_reads_the_fixed_p0_cache_records(self):
        inventory = h4._inventory_rows()

        self.assertEqual(tuple(inventory), h4.SERIES)
        self.assertTrue(all(len(inventory[name]["cache"]["sha256"]) == 64 for name in h4.SERIES))
        self.assertTrue(all("large" in inventory[name]["tensors"] for name in h4.SERIES))

    def test_actual_fc_candidates_match_helper_on_algebraic_coarse_fixtures(self):
        fc = h4._load_pinned_fc()
        algebraic_coarse = (
            np.zeros(1680, dtype=np.float64),
            np.asarray([(i * 17 + (i % 11) * 7) % 31 for i in range(1680)], dtype=np.float64),
        )

        for coarse in algebraic_coarse:
            with self.subTest(fixture="ties" if not coarse.any() else "algebraic"):
                selected, maxima = h4.fc_candidate_source_parity(fc, coarse, h4.WINDOW_COUNT)
                self.assertEqual(selected, fc.candidates(coarse, h4.WINDOW_COUNT))
                self.assertEqual(len(selected), h4.TOP_K)
                self.assertEqual(maxima.shape, (h4.WINDOW_COUNT,))

    def test_fc_candidate_source_mismatch_stops_before_memory_pool_selection(self):
        class IncorrectFC:
            @staticmethod
            def candidates(coarse, n_windows):
                return list(range(1, h4.TOP_K * 4 + 1, 4))

        coarse = np.zeros(1680, dtype=np.float64)
        with self.assertRaisesRegex(h4.RunBlocked, "FC candidates differ from fixed selector"):
            h4.fc_candidate_source_parity(IncorrectFC, coarse, h4.WINDOW_COUNT)

    def test_evaluate_all_passes_orion_context_to_coarse_without_running_metrics(self):
        class ReachedCoarseArm(Exception):
            pass

        series = h4.SERIES[0]
        context = types.ModuleType("orion.evaluation.contextual")
        orion_package = types.ModuleType("orion")
        evaluation_package = types.ModuleType("orion.evaluation")
        orion_package.__path__ = []
        evaluation_package.__path__ = []
        evaluation_package.contextual = context
        coarse = np.asarray([2.0])
        labels_sentinel = object()
        truth_sentinel = object()
        series_data = {
            "T": 1,
            "coarse": coarse,
            "A_fused": {mode: np.asarray([1.0]) for mode in h4.MERGE_ARMS},
            "A_mask": np.asarray([True]),
            "A_fine": {mode: np.asarray([1.0]) for mode in h4.MERGE_ARMS},
            "A_affine": {},
            "B": {
                config: {"fused": np.asarray([1.0]), "mask": np.asarray([True])}
                for config in h4.VIEW_CONFIGS
            },
        }
        label_data = {
            "T": 1,
            "labels": labels_sentinel,
            "intervals": truth_sentinel,
            "series_source_sha256": "fixture-series-hash",
            "selected_event_text_sha256": "fixture-events-hash",
        }

        def strict_evaluator(scores, coarse_scores, labels, truth, evaluation, orion_context,
                             observed_mask=None, fine_values=None):
            self.assertIs(orion_context, context)
            self.assertIs(labels, labels_sentinel)
            self.assertIs(truth, truth_sentinel)
            if scores is coarse:
                raise ReachedCoarseArm
            return {}

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(h4, "SOURCE_ROOT", pathlib.Path(tmp)), \
                mock.patch.object(sys, "path", list(sys.path)), \
                mock.patch.object(h4, "_evaluate_series_arm", side_effect=strict_evaluator), \
                mock.patch.object(h4, "_coverage_label_counts", side_effect=AssertionError("label metrics executed")), \
                mock.patch.dict(sys.modules, {
                    "orion": orion_package,
                    "orion.evaluation": evaluation_package,
                    "orion.evaluation.contextual": context,
                }):
            with self.assertRaises(ReachedCoarseArm):
                h4._evaluate_all({series: series_data}, {series: label_data}, object(), pathlib.Path(tmp))

    def test_event_support_loss_counts_partial_drop_despite_offsetting_gain(self):
        # One S10-supported point is dropped while P5 gains the other point.
        counts = h4._event_support_loss_counts(
            [(0, 1)],
            np.asarray([False, True]),
            np.asarray([True, False]),
        )

        self.assertEqual(counts["partly_dropped_event_count"], 1)
        self.assertEqual(counts["fully_dropped_event_count"], 0)

    def test_preflight_checks_fc_parity_before_constructing_any_memory_pool(self):
        class IncorrectFC:
            calls = 0

            @staticmethod
            def candidates(coarse, n_windows):
                IncorrectFC.calls += 1
                selected, _ = h4._top_candidates(coarse, n_windows)
                if IncorrectFC.calls == len(h4.SERIES):
                    return [index + 1 for index in selected]
                return selected

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cache_root = root / "cache"
            cache_root.mkdir()
            upstream_root = root / "upstream"
            coarse_paths = {}
            inventory = {}
            for position, series in enumerate(h4.SERIES):
                coarse_path = root / f"{position}.npy"
                np.save(coarse_path, np.zeros(1680, dtype=np.float64))
                coarse_paths[series] = coarse_path
                cache_path = cache_root / f"{series}.pt"
                cache_path.write_bytes(f"algebraic cache fixture {position}".encode())
                inventory[series] = {
                    "cache": {
                        "sha256": h4._sha256_bytes(cache_path.read_bytes()),
                        "bytes": cache_path.stat().st_size,
                    }
                }
            seal = {"expected_cache_sha256": {name: row["cache"]["sha256"] for name, row in inventory.items()}}

            with mock.patch.object(h4, "_inventory_rows", return_value=inventory), mock.patch.object(
                h4, "_load_pinned_fc", return_value=IncorrectFC
            ), mock.patch.object(
                h4, "_coarse_path", side_effect=lambda series, _root: coarse_paths[series]
            ), mock.patch.object(
                h4, "memory_positions"
            ) as select_memory:
                with self.assertRaisesRegex(h4.RunBlocked, "FC candidates differ from fixed selector"):
                    h4._load_all_preflight(time.monotonic() + 30, seal, cache_root, upstream_root)

            self.assertEqual(IncorrectFC.calls, len(h4.SERIES))
            select_memory.assert_not_called()

    def test_a_memory_is_shared_and_b_memory_uses_one_common_exclusion_pool(self):
        views = {"P5": [20, 21, 60, 61], "S10": list(range(0, 40, 4)),
                 "UNIFORM10": list(range(100, 140, 4)), "RANDOM10": list(range(160, 200, 4))}
        a = h4.memory_positions(237, {"P5": views["P5"]}, series_id="A3Benchmark-TS2")
        b = h4.memory_positions(237, views, series_id="A3Benchmark-TS2")

        self.assertEqual(len(a), 12)
        self.assertEqual(a, h4.memory_positions(237, {"P5": views["P5"]}, series_id="A3Benchmark-TS2"))
        self.assertEqual(a, [4, 8, 38, 88, 120, 133, 142, 157, 164, 176, 184, 233])
        excluded = {idx for config in views.values() for view in config for idx in range(view - 3, view + 4)}
        self.assertEqual(len(b), 12)
        self.assertEqual(b, [41, 44, 54, 80, 94, 143, 149, 156, 201, 204, 207, 233])
        self.assertTrue(set(b).isdisjoint(excluded))
        with self.assertRaises(h4.RunBlocked):
            h4.memory_positions(20, {"P5": list(range(0, 10, 2)), "S10": list(range(10, 20, 2))},
                                series_id="A3Benchmark-TS2")

    def test_deployment_budget_is_per_config_and_uses_fixed_cached_coarse_count(self):
        budget = h4.deployment_cost(nA=25, memory_count=12, view_counts={"P5": 10, "S10": 10})

        self.assertEqual(budget["P5"]["cached_nA"], 25)
        self.assertEqual(budget["P5"]["deployment_count"], 47)
        self.assertEqual(budget["P5"]["ratio"], 1.88)
        self.assertTrue(budget["P5"]["within_2x"])
        self.assertEqual(budget["S10"]["deployment_count"], 47)
        self.assertFalse(h4.deployment_cost(4, 12, {"P5": 10})["P5"]["within_2x"])

    def test_shared_owner_affine_uses_population_std_and_one_mapping(self):
        coarse = np.asarray([0.0, 2.0, 4.0, 6.0])
        owner = np.asarray([1.0, 3.0, 5.0, 7.0])
        mean = np.asarray([2.0, 4.0, 6.0, 8.0])

        params, mapped = h4.shared_owner_affine(coarse, owner, {"OWNER": owner, "MEAN": mean}, np.ones(4, bool))

        self.assertEqual(params["ddof"], 0)
        self.assertEqual(params["scale"], 1.0)
        self.assertEqual(params["offset"], -1.0)
        np.testing.assert_array_equal(mapped["OWNER"], coarse)
        np.testing.assert_array_equal(mapped["MEAN"], np.asarray([1.0, 3.0, 5.0, 7.0]))

    def test_threshold_and_ewma_freeze_ddof_zero_adjust_true_and_strict_comparison(self):
        coarse = np.asarray([0.0, 2.0, 4.0, 6.0])
        tau = h4.coarse_phase_threshold(coarse, alpha=0.01)
        smoothed = h4.ewma_adjust_true(np.asarray([2.0, 4.0, 8.0]), span=2)

        self.assertAlmostEqual(tau, 3.0 + 2.3263478740408408 * np.sqrt(5.0))
        np.testing.assert_allclose(smoothed, [2.0, 3.5, 86.0 / 13.0], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(h4.alerts_strict(np.asarray([1.0, 2.0, 3.0]), 2.0),
                                      np.asarray([False, False, True]))

    def test_signed_mechanism_interpretation_and_method_gate_are_separate(self):
        self.assertEqual(h4.signed_mechanism_gate([0.04, 0.03, 0.025, 0.021, -0.001]),
                         "H4_AVERAGING_HELPS")
        self.assertEqual(h4.signed_mechanism_gate([-0.04, -0.03, -0.025, -0.021, 0.001]),
                         "H4_AVERAGING_HARMS")
        self.assertEqual(h4.signed_mechanism_gate([0.01, 0.0, -0.01, 0.01, 0.0]),
                         "H4_NO_ACTIONABLE_AGGREGATION_EFFECT_IN_THIS_PILOT")
        owner = {"post_ap": 0.5, "event_f1": 0.6, "fp": 10, "event_coverage": 0.8}
        passing = {"post_ap": 0.48, "event_f1": 0.58, "fp": 12, "event_coverage": 0.75}
        self.assertTrue(h4.a_method_alerts_gate(passing, owner))
        self.assertIsNone(h4.b_method_alerts_gate(passing, owner))  # B has no end-to-end quality gate


class AuthorizationTests(unittest.TestCase):
    def test_orion_common_blob_constant_matches_protocol_pin(self):
        expected = "6d85c35e86fa4c2b617732a48d5a0e84c699b8b5"

        self.assertIn(f"common.py `{expected}`", h4.PROTOCOL_PATH.read_text(encoding="utf-8"))
        self.assertEqual(h4.ORION_COMMON_BLOB, expected)

    def test_orion_source_pin_uses_official_bytes_without_requiring_a_git_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "orion_eval"
            package = root / "orion" / "evaluation"
            package.mkdir(parents=True)
            (root / "orion" / "__init__.py").write_bytes(b"")
            (package / "__init__.py").write_bytes(b"")
            common = package / "common.py"
            contextual = package / "contextual.py"
            common.write_text("CONTRACT = 1\n")
            contextual.write_text("EVALUATOR = 2\n")
            common_blob = h4._git_blob_sha1(common)
            contextual_blob = h4._git_blob_sha1(contextual)

            with mock.patch.object(h4, "ORION_COMMON_BLOB", common_blob), mock.patch.object(
                h4, "ORION_CONTEXTUAL_BLOB", contextual_blob
            ):
                result = h4._check_fixed_orion(pathlib.Path(tmp))

            self.assertEqual(result["common_blob"], common_blob)
            self.assertEqual(result["contextual_blob"], contextual_blob)
            self.assertEqual(result["source_ref_not_repo_HEAD"], h4.ORION_REF)
            contextual.write_text("EVALUATOR = 3\n")
            with self.assertRaises(h4.RunBlocked):
                with mock.patch.object(h4, "ORION_COMMON_BLOB", common_blob), mock.patch.object(
                    h4, "ORION_CONTEXTUAL_BLOB", contextual_blob
                ):
                    h4._check_fixed_orion(pathlib.Path(tmp))

    def test_authorization_requires_exact_pushed_head_protocol_seal_and_fixed_series(self):
        auth = {
            "schema_version": "o1-h4-run-authorization-v1",
            "authorized": True,
            "authorization_id": "reviewed-run-1",
            "protocol_sha256": "d" * 64,
            "seal_sha256": "e" * 64,
            "expected_git_head_sha": "a" * 40,
            "remotely_pushed_commit_sha": "a" * 40,
            "remote_branch": h4.REMOTE_BRANCH,
            "series_ids": list(h4.SERIES),
        }
        h4.validate_authorization(auth, "d" * 64, "e" * 64, "a" * 40)
        for field, value in (
            ("protocol_sha256", "f" * 64),
            ("seal_sha256", "0" * 64),
            ("remotely_pushed_commit_sha", "b" * 40),
        ):
            changed = dict(auth)
            changed[field] = value
            with self.subTest(field=field), self.assertRaises(h4.AuthorizationError):
                h4.validate_authorization(changed, "d" * 64, "e" * 64, "a" * 40)
        auth["series_ids"] = list(reversed(h4.SERIES))
        with self.assertRaises(h4.AuthorizationError):
            h4.validate_authorization(auth, "d" * 64, "e" * 64, "a" * 40)

    def test_output_marker_is_created_once_and_existing_output_is_never_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "fresh-run"
            run_root = pathlib.Path(tmp) / "fixed-run-root"
            run_root.mkdir()
            marker = h4.create_one_run_marker(run_root, out, "auth-7", "a" * 40)
            self.assertTrue(marker.is_file())
            marker_data = json.loads(marker.read_text())
            self.assertEqual(marker_data["status"], "RUN_STARTED")
            with self.assertRaises(h4.RunBlocked):
                h4.create_one_run_marker(run_root, pathlib.Path(tmp) / "second-out", "auth-8", "b" * 40)
            self.assertFalse((pathlib.Path(tmp) / "second-out").exists())

    def test_post_claim_failure_keeps_partial_counts_traceback_and_permanent_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_root = pathlib.Path(tmp) / "run-root"
            run_root.mkdir()
            out = pathlib.Path(tmp) / "out"
            marker = h4.create_one_run_marker(run_root, out, "auth-9", "a" * 40)
            try:
                raise RuntimeError("geometry preflight stopped")
            except RuntimeError as exc:
                h4._write_failure(out, marker, "geometry_preflight", exc, {"labels_read": 2}, 1.25)

            failure = json.loads((out / "partial_failure.json").read_text())
            marker_record = json.loads(marker.read_text())
            self.assertEqual(failure["labels_read"], 2)
            self.assertEqual(failure["stage"], "geometry_preflight")
            self.assertIn("RuntimeError", failure["traceback"])
            self.assertFalse(failure["retry_allowed"])
            self.assertEqual(marker_record["status"], "H4_TECH_BLOCKED")
            self.assertTrue(marker.is_file())

    def test_default_cli_refuses_before_touching_output_or_input_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "must-not-exist"

            code = h4.main(["run", "--out", str(out)])

            self.assertNotEqual(code, 0)
            self.assertFalse(out.exists())

    def test_selftest_only_emits_non_quality_geometry_summary(self):
        output = h4.selftest_summary()

        self.assertEqual(output["status"], "MOCK_GEOMETRY_ONLY")
        self.assertEqual(output["labels_read"], 0)
        self.assertEqual(output["new_encodes"], 0)
        self.assertNotIn("average_precision", output)
        self.assertNotIn("quality", output)

    def test_mock_fixture_file_contains_geometry_only_records(self):
        fixture = json.loads(h4.FIXTURE_PATH.read_text())

        self.assertEqual(fixture["schema_version"], "o1-h4-mock-geometry-v1")
        self.assertIsNone(fixture["labels"])
        self.assertIsNone(fixture["anomaly_intervals"])
        self.assertIsNone(fixture["dataset"])
        self.assertEqual(h4.selftest_summary()["geometry_fixtures_loaded"], 3)


if __name__ == "__main__":
    unittest.main()
