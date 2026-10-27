"""Pure numeric contract tests: fixed arrays, no series, labels, or model."""
from __future__ import annotations

import json
import importlib.util
import pathlib
import unittest

import numpy as np

import h5_cpu_contracts as h5

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = json.loads((HERE / "h5_mock_fixtures.json").read_text())


def load_p0_projection_helper():
    source = HERE.parent / "g2" / "g2_p0_harness.py"
    spec = importlib.util.spec_from_file_location("h5_test_p0_projection", source)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the unchanged P0 stitch helper")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P0_HELPER = load_p0_projection_helper()


def identity_resize(values):
    return np.asarray(values).copy()


def top_quartile_by_column(values):
    array = np.asarray(values, dtype=np.float64)
    k = max(1, int(np.ceil(array.shape[0] * 0.25)))
    return np.sort(array, axis=0)[-k:, :].mean(axis=0)


def bilinear_resize_height_align_corners_false(values, target_height):
    """Small deterministic bilinear fixture; actual runtime callback is upstream F.interpolate."""
    array = np.asarray(values, dtype=np.float64)
    source_h, width = array.shape
    positions = (np.arange(target_height, dtype=np.float64) + 0.5) * source_h / target_height - 0.5
    positions = np.clip(positions, 0.0, source_h - 1.0)
    low = np.floor(positions).astype(int)
    high = np.minimum(low + 1, source_h - 1)
    fraction = positions - low
    return array[low] * (1.0 - fraction[:, None]) + array[high] * fraction[:, None]


def component(view, interval, peak, score, *, ranks=(0.2, 0.3, 0.4), edge=0.9):
    return {
        "view": view,
        "interval": interval,
        "peak_time": peak,
        "score": np.asarray(score, dtype=np.float64),
        "branch_ranks": ranks,
        "edge_exposure": edge,
    }


class CoverageTests(unittest.TestCase):
    def test_eight_of_ten_is_exactly_the_nonprotective_floor(self):
        fixture = FIXTURE["coverage_floor"]
        result = h5.coverage_floor_diagnostic(
            fixture["initial_unique_points"], fixture["s10_unique_points"]
        )
        self.assertEqual(result["fraction"], fixture["expected_fraction"])
        self.assertTrue(result["passes"])
        self.assertTrue(result["at_floor"])
        self.assertTrue(result["exactly_nonprotective_at_floor"])
        self.assertEqual(result["slack_above_floor"], 0.0)
        self.assertEqual(result["interpretation"], "INITIAL_COVERAGE_INVARIANT_NONPROTECTIVE")

    def test_p0_constant_map_geometry_reproduces_the_exact_nonprotective_floor(self):
        fixture = FIXTURE["coverage_geometry"]
        k10 = fixture["k10"]
        s10 = fixture["s10"]
        self.assertEqual(set(k10), set(s10))
        self.assertTrue(set(k10[:8]).issubset(s10))
        initial_map = np.ones((8, 240), dtype=np.float64)
        s10_map = np.ones((10, 240), dtype=np.float64)
        initial = P0_HELPER.local_stitch_align(
            initial_map, k10[:8], fixture["n_windows"], fixture["time_steps"], None,
        )
        s10 = P0_HELPER.local_stitch_align(
            s10_map, s10, fixture["n_windows"], fixture["time_steps"], None,
        )
        initial_points = int(np.isfinite(initial).sum())
        s10_points = int(np.isfinite(s10).sum())
        self.assertEqual(initial_points, fixture["initial_unique_points"])
        self.assertEqual(s10_points, fixture["s10_unique_points"])
        result = h5.coverage_floor_diagnostic(initial_points, s10_points)
        self.assertEqual(result["fraction"], fixture["expected_initial_fraction"])
        self.assertTrue(result["exactly_nonprotective_at_floor"])


class ActionLedgerTests(unittest.TestCase):
    def setUp(self):
        fixture = FIXTURE["view_lattice"]
        self.k10 = fixture["k10"]
        self.n_windows = fixture["n_windows"]
        self.ledger = h5.initial_action_ledger(self.k10, self.n_windows)
        self.peaks = {int(anchor): int(anchor * 7 + 7) for anchor in self.k10}

    def test_initial_view_cost_and_two_sequential_slots_are_exact(self):
        self.assertEqual(len(self.ledger["paid_views"]), 8)
        self.assertEqual(len(set(self.ledger["paid_views"])), 8)
        ninth = self.k10[8]
        self.ledger = h5.action_ledger_step(self.ledger, {"type": "new", "view": ninth}, {})
        anchor = self.k10[0]
        q = h5.verification_view(anchor, self.peaks[anchor], self.ledger["paid_views"], self.n_windows)
        self.assertEqual(q, FIXTURE["view_lattice"]["expected_verification_view"])
        self.ledger = h5.action_ledger_step(
            self.ledger, {"type": "verify", "anchor": anchor, "view": q}, {anchor: self.peaks[anchor]}
        )
        self.assertEqual(len(self.ledger["paid_views"]), 10)
        self.assertEqual(len(set(self.ledger["paid_views"])), 10)
        self.assertEqual(self.ledger["view_roles"][str(q)], "verification_q")
        self.assertEqual(h5.deployment_cost(25, self.ledger)["deployment_count"], 47)
        with self.assertRaisesRegex(ValueError, "terminal ledger"):
            h5.action_ledger_step(self.ledger, {"type": "new", "view": self.k10[9]}, self.peaks)

    def test_new_query_is_next_anchor_only_and_duplicate_charge_is_denied(self):
        with self.assertRaisesRegex(ValueError, "next fixed K10 anchor"):
            h5.action_ledger_step(self.ledger, {"type": "new", "view": self.k10[9]}, {})
        self.ledger = h5.action_ledger_step(
            self.ledger, {"type": "new", "view": self.k10[8]}, {}
        )
        with self.assertRaisesRegex(ValueError, "charged or queried twice"):
            h5.action_ledger_step(
                self.ledger, {"type": "new", "view": self.k10[8]}, {}
            )

    def test_verification_cannot_chain_from_q_or_repeat_an_anchor(self):
        anchor = self.k10[0]
        q = h5.verification_view(anchor, self.peaks[anchor], self.ledger["paid_views"], self.n_windows)
        self.ledger = h5.action_ledger_step(
            self.ledger, {"type": "verify", "anchor": anchor, "view": q}, {anchor: self.peaks[anchor]}
        )
        with self.assertRaisesRegex(ValueError, "original K10 anchor"):
            h5.action_ledger_step(
                self.ledger, {"type": "verify", "anchor": q, "view": q + 2}, {}
            )
        with self.assertRaisesRegex(ValueError, "at most once"):
            h5.action_ledger_step(
                self.ledger, {"type": "verify", "anchor": anchor, "view": q + 1}, {anchor: self.peaks[anchor]}
            )

    def test_verification_direction_uses_paid_peak_and_cannot_use_unpaid_query_peak(self):
        anchor = self.k10[1]
        q = h5.verification_view(anchor, self.peaks[anchor], self.ledger["paid_views"], self.n_windows)
        wrong = anchor + 1 if q == anchor - 1 else anchor - 1
        with self.assertRaisesRegex(ValueError, "paid-peak direction rule"):
            h5.action_ledger_step(
                self.ledger, {"type": "verify", "anchor": anchor, "view": wrong}, {anchor: self.peaks[anchor]}
            )
        with self.assertRaisesRegex(ValueError, "already-paid original anchors"):
            h5.action_ledger_step(self.ledger, {"type": "new", "view": self.k10[8]}, {q: 4})
        with self.assertRaisesRegex(ValueError, "original K10 anchor"):
            h5.action_ledger_step(
                self.ledger, {"type": "verify", "anchor": q, "view": q + 2}, {}
            )

    def test_paid_peak_must_be_a_raw_integer_inside_its_anchor_window(self):
        anchor = self.k10[0]
        q = h5.verification_view(anchor, self.peaks[anchor], self.ledger["paid_views"], self.n_windows)
        for invalid_peak, message in ((7.0, "raw integer"), (True, "raw integer"), (28, "inside its already-paid")):
            with self.subTest(invalid_peak=invalid_peak):
                with self.assertRaisesRegex(ValueError, message):
                    h5.action_ledger_step(
                        self.ledger, {"type": "verify", "anchor": anchor, "view": q},
                        {anchor: invalid_peak},
                    )
        with self.assertRaisesRegex(ValueError, "raw integer"):
            h5.matched_action_count_null(
                "A3Benchmark-TS2", self.k10, self.n_windows,
                lambda _anchor, _paid: 7.0, ["verify", "new"],
            )

    def test_labels_and_uncontracted_payloads_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "label-like"):
            h5.action_ledger_step(
                self.ledger, {"type": "new", "view": self.k10[8], "labels": "FORBIDDEN_FIELD_MARKER"}, self.peaks
            )
        with self.assertRaisesRegex(ValueError, "unsupported fields"):
            h5.action_ledger_step(
                self.ledger, {"type": "new", "view": self.k10[8], "score": [1.0]}, self.peaks
            )

    def test_matched_action_count_null_has_zero_one_and_two_verify_schedules(self):
        def peak_reader(anchor, paid_views):
            self.assertIn(anchor, paid_views)
            return self.peaks.get(anchor)

        no_action = h5.matched_action_count_null("A3Benchmark-TS2", self.k10, self.n_windows, peak_reader, ["new", "new"])
        self.assertEqual(no_action["status"], "H5_NO_ACTION")
        self.assertFalse(no_action["query_mechanism_exercised"])
        self.assertNotIn("reliability_attributable", no_action)
        self.assertEqual(no_action["verify_count"], 0)

        for schedule, expected_count in ((["new", "new"], 0), (["verify", "new"], 1), (["verify", "verify"], 2), (["new", "verify"], 1)):
            with self.subTest(schedule=schedule):
                peak_reads = []
                def sequential_peak_reader(anchor, paid_views):
                    self.assertIn(anchor, paid_views)
                    self.assertTrue(set(paid_views).issubset(set(self.k10)))
                    peak_reads.append((anchor, tuple(paid_views)))
                    return self.peaks.get(anchor)
                result = h5.matched_action_count_null("A3Benchmark-TS4", self.k10, self.n_windows, sequential_peak_reader, schedule)
                self.assertEqual(result["verify_count"], expected_count)
                self.assertEqual(result["query_mechanism_exercised"], expected_count > 0)
                self.assertNotIn("reliability_attributable", result)
                self.assertEqual(len(result["paid_views"]), 8 + len(schedule))
                verify_actions = [item for item in result["actions"] if item["type"] == "verify"]
                self.assertEqual(len(verify_actions), expected_count)
                for item in verify_actions:
                    self.assertIn(item["anchor"], result["paid_views"][: result["paid_views"].index(item["view"])])
                    self.assertEqual(item["view"], h5.verification_view(
                        item["anchor"], self.peaks[item["anchor"]],
                        result["paid_views"][: result["paid_views"].index(item["view"])],
                        self.n_windows,
                    ))
                if schedule == ["new", "verify"]:
                    self.assertIn(self.k10[8], [anchor for anchor, _ in peak_reads])
                q_views = {item["view"] for item in verify_actions}
                for _anchor, paid_anchors in peak_reads:
                    self.assertTrue(q_views.isdisjoint(paid_anchors))

    def test_unmatchable_verify_is_not_replaced_by_a_new_action(self):
        result = h5.matched_action_count_null("A3Benchmark-TS2", self.k10, self.n_windows, lambda _anchor, _paid: None, ["verify", "new"])
        self.assertEqual(result["status"], "NOT_COMPARABLE")
        self.assertEqual(result["actions"][-1]["status"], "NOT_COMPARABLE")
        self.assertEqual(len(result["paid_views"]), 8)
        self.assertFalse(result["query_mechanism_exercised"])
        self.assertNotIn("reliability_attributable", result)

    def test_null_schedule_must_match_both_sequential_actions(self):
        with self.assertRaisesRegex(ValueError, "both sealed"):
            h5.matched_action_count_null("A3Benchmark-TS2", self.k10, self.n_windows, lambda _a, _v: None, [])

    def test_null_uses_the_presealed_series_round_anchor_hash(self):
        null_fixture = FIXTURE["view_lattice"]["matched_null"]
        result = h5.matched_action_count_null(
            null_fixture["series_id"], self.k10, self.n_windows,
            lambda anchor, _paid: anchor * 7 + 7, null_fixture["round_action_types"],
        )
        self.assertEqual(
            [item["anchor"] for item in result["actions"] if item["type"] == "verify"],
            null_fixture["expected_paid_anchor_origins"],
        )

    def test_cost_gate_fails_before_budgets_can_be_hidden(self):
        result = h5.deployment_cost(19, self.ledger)
        self.assertEqual(result["deployment_count"], 39)
        self.assertFalse(result["within_2x"])


class MapFirstTests(unittest.TestCase):
    def setUp(self):
        fixture = FIXTURE["branch_maps"]
        self.maps = {name: np.asarray(fixture[name], dtype=np.float64) for name in h5.BRANCH_NAMES}

    def test_average_maps_before_bilinear_resize_and_nonlinear_row_top_quartile(self):
        calls = []

        def resize(values):
            calls.append(np.asarray(values).copy())
            return bilinear_resize_height_align_corners_false(values, 8)

        result = h5.map_first_score(self.maps, resize, top_quartile_by_column)
        fused_expected = np.mean(np.stack(list(self.maps.values())), axis=0)
        np.testing.assert_allclose(result["fused_map"], fused_expected)
        np.testing.assert_allclose(calls[0], fused_expected)  # fused 2-D input is resized first
        self.assertEqual(list(result["resized_map"].shape), fixture_shape := FIXTURE["branch_maps"]["resized_expected_shape"])
        np.testing.assert_allclose(
            result["resized_map"][:, 0],
            FIXTURE["branch_maps"]["expected_bilinear_resized_fused_rows"],
        )
        np.testing.assert_allclose(result["score"], [4.0], atol=1e-12)
        naive = np.mean(np.stack(list(result["branch_diagnostics_only"].values())), axis=0)
        self.assertGreater(float(naive[0]), float(result["score"][0]))
        self.assertEqual(float(naive[0]), 9.5)
        self.assertTrue(np.all(result["fused_map"] == fused_expected))
        self.assertEqual(len(calls), 4)  # fused 2-D map plus three diagnostic maps
        self.assertIsInstance(fixture_shape, list)

    def test_branch_diagnostic_vectors_are_never_returned_as_the_p0_score(self):
        result = h5.map_first_score(self.maps, identity_resize, top_quartile_by_column)
        self.assertEqual(result["score"][0], 4.0)
        for value in result["branch_diagnostics_only"].values():
            self.assertEqual(value[0], 12.0)
        self.assertNotEqual(result["score"][0], np.mean([v[0] for v in result["branch_diagnostics_only"].values()]))


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.fixture = FIXTURE["admission"]
        self.length = self.fixture["length"]
        self.roles = {0: "new_anchor", 1: "verification_q"}
        self.base = component(
            0, tuple(self.fixture["anchor_interval"]), self.fixture["anchor_peak_time"],
            [np.nan if value is None else value for value in self.fixture["anchor_scores"]],
            ranks=(0.3, 0.4, 0.5), edge=0.9,
        )
        self.q = component(
            1, tuple(self.fixture["q_interval"]), self.fixture["q_peak_time"],
            [np.nan if value is None else value for value in self.fixture["q_scores"]],
            ranks=tuple(self.fixture["peak_branch_ranks"]), edge=0.9,  # q admission checks its three branch ranks; edge exposure is not the q gate.
        )

    def test_verification_admits_only_anchor_query_intersection_and_min_score(self):
        result = h5.admit_fine_components([self.base, self.q], self.roles, {0: 1}, self.length)
        self.assertEqual(result["accepted"][0]["source"], "VERIFIED_PAIR_INTERSECTION")
        expected_indices = self.fixture["expected_verified_intersection_indices"]
        self.assertEqual(np.flatnonzero(result["observed_mask"]).tolist(), expected_indices)
        np.testing.assert_allclose(result["score"][expected_indices], self.fixture["expected_min_scores"])
        self.assertEqual(result["stats"]["verify_success"], 1)
        self.assertEqual(result["stats"]["q_only_components_ignored"], 1)
        self.assertEqual(result["stats"]["q_only_admitted"], 0)

    def test_stable_query_component_cannot_create_q_only_alert(self):
        stable_q = {**self.q, "branch_ranks": (0.95, 0.96, 0.97), "edge_exposure": 0.1}
        result = h5.admit_fine_components([stable_q], self.roles, {}, self.length)
        self.assertEqual(result["accepted"], [])
        self.assertFalse(result["observed_mask"].any())
        self.assertEqual(result["stats"]["q_only_components_ignored"], 1)
        self.assertEqual(result["stats"]["q_only_admitted"], 0)
        self.assertEqual(result["status"], "H5_NO_ACTION")
        self.assertFalse(result["verification_attempted"])
        self.assertEqual(result["missing_status"], "NOT_OBSERVED")

    def test_stable_new_anchor_is_admitted_and_unobserved_remains_missing(self):
        stable_base = {**self.base, "branch_ranks": (0.95, 0.96, 0.97), "edge_exposure": 0.4}
        result = h5.admit_fine_components([stable_base], self.roles, {}, self.length)
        self.assertEqual(np.flatnonzero(result["observed_mask"]).tolist(), [2, 3, 4, 5])
        self.assertTrue(np.isnan(result["score"][[0, 1, 6, 7]]).all())

    def test_unstable_anchor_without_a_query_is_not_called_normal_or_admitted(self):
        result = h5.admit_fine_components([self.base], self.roles, {}, self.length)
        self.assertFalse(result["observed_mask"].any())
        self.assertEqual(result["stats"]["unverified"], 1)

    def test_bad_q_peak_offset_or_branch_gate_rejects_the_pair(self):
        shifted_scores = self.q["score"].copy()
        shifted_scores[5] = 1.3
        bad_offset = {**self.q, "peak_time": 5, "score": shifted_scores}
        result = h5.admit_fine_components([self.base, bad_offset], self.roles, {0: 1}, self.length)
        self.assertFalse(result["observed_mask"].any())
        bad_gate = {**self.q, "branch_ranks": (0.95, 0.89, 0.99)}
        result = h5.admit_fine_components([self.base, bad_gate], self.roles, {0: 1}, self.length)
        self.assertFalse(result["observed_mask"].any())

    def test_forged_component_peak_must_match_earliest_interval_argmax(self):
        forged = {**self.q, "peak_time": 3}
        with self.assertRaisesRegex(ValueError, "earliest maximum"):
            h5.admit_fine_components([self.base, forged], self.roles, {0: 1}, self.length)

    def test_peak_distance_one_with_disjoint_intervals_is_not_a_pair(self):
        anchor = component(0, (0, 1), 0, [0.8, np.nan, np.nan, np.nan])
        query = component(
            1, (1, 2), 1, [np.nan, 0.9, np.nan, np.nan],
            ranks=(0.95, 0.96, 0.97), edge=0.1,
        )
        result = h5.admit_fine_components(
            [anchor, query], {0: "new_anchor", 1: "verification_q"}, {0: 1}, 4,
        )
        self.assertFalse(result["observed_mask"].any())
        self.assertEqual(result["stats"]["verify_failure"], 1)

    def test_selected_earliest_q_component_with_empty_overlap_does_not_fall_through(self):
        anchor = component(0, (2, 4), 2, [np.nan, np.nan, 0.8, 0.7, np.nan, np.nan])
        earlier_disjoint_q = component(
            1, (0, 2), 1, [0.4, 0.5, np.nan, np.nan, np.nan, np.nan],
            ranks=(0.95, 0.96, 0.97), edge=0.1,
        )
        later_overlapping_q = component(
            1, (2, 4), 3, [np.nan, np.nan, 0.6, 0.9, np.nan, np.nan],
            ranks=(0.95, 0.96, 0.97), edge=0.1,
        )
        result = h5.admit_fine_components(
            [anchor, earlier_disjoint_q, later_overlapping_q],
            {0: "new_anchor", 1: "verification_q"}, {0: 1}, 6,
        )
        self.assertFalse(result["observed_mask"].any())
        self.assertEqual(result["stats"]["verify_failure"], 1)

    def test_overlapping_admitted_scores_use_pointwise_max(self):
        stable1 = {**self.base, "branch_ranks": (0.95, 0.96, 0.97), "edge_exposure": 0.4}
        values = np.full(self.length, np.nan); values[4:7] = [0.6, 1.4, 0.8]
        stable2 = component(8, (4, 7), 5, values, ranks=(0.91, 0.92, 0.93), edge=0.3)
        roles = {0: "new_anchor", 8: "new_anchor"}
        result = h5.admit_fine_components([stable1, stable2], roles, {}, self.length)
        reversed_result = h5.admit_fine_components(
            [stable2, stable1], {8: "new_anchor", 0: "new_anchor"}, {}, self.length,
        )
        np.testing.assert_allclose(result["score"], reversed_result["score"], equal_nan=True)
        self.assertEqual(result["score"][4], 0.8)  # max(0.8, 0.6)
        self.assertEqual(result["score"][5], 1.4)
        self.assertEqual(result["score"][6], 0.8)
        self.assertTrue(np.isnan(result["score"][0]))


if __name__ == "__main__":
    unittest.main()
