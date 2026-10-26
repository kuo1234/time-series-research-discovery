"""No-label policy tests: fixed geometry, paid views, and arm contracts."""
from __future__ import annotations

import importlib.util
import hashlib
import json
import pathlib
import time
import unittest

import numpy as np

try:
    import h5_policy as policy
except ModuleNotFoundError:
    policy = None


HERE = pathlib.Path(__file__).resolve().parent
SERIES = "A3Benchmark-TS2"
N_WINDOWS = 237
T = 1680
ARM_NAMES = {
    "COARSE", "B", "G3", "G3m", "G4", "GATE_OPEN", "BRANCH_ONLY",
    "S10", "P5", "UNIFORM10", "RANDOM10", "GREEDY", "OR", "MAX_E16",
    "REP_RAW", "REP_E7", "REP_E16", "CON_E16", "REP_SCAN", "CON_SCAN",
    "HYSTERESIS", "HARD_NMS", "SOFT_NMS",
}


def _load_p0():
    source = HERE.parent / "g2" / "g2_p0_harness.py"
    spec = importlib.util.spec_from_file_location("h5_policy_test_p0", source)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the unchanged P0 geometry helper")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P0 = _load_p0()


def _coarse():
    rng = np.random.default_rng(431)
    return rng.normal(size=T).astype(np.float64)


def _scorer_for(geometry, coarse, calls=None):
    calls = [] if calls is None else calls

    def score(view):
        calls.append(int(view))
        vector = np.zeros(240, dtype=np.float64)
        expected = geometry["masks"][int(view)]
        observed = np.flatnonzero(expected)
        if len(observed):
            vector[_pixel_for_time(int(view), int(observed[-1]))] = float(np.max(coarse) + 5.0)
        fine = P0.local_stitch_align(vector[None, :], [int(view)], N_WINDOWS, T, None)
        mask = np.isfinite(fine)
        if not np.array_equal(mask, expected):
            raise AssertionError("test vector projection differs from fixed geometry")
        branches = {}
        for branch in ("large", "mid", "patch"):
            values = np.full(T, np.nan, dtype=np.float64)
            values[mask] = np.linspace(0.0, 1.0, int(mask.sum()))
            branches[branch] = values
        edge = np.full(T, np.nan, dtype=np.float64)
        edge[mask] = 0.25
        return {
            "fine": fine,
            "branches": branches,
            "mask": mask,
            "edge": edge,
            "vector": vector,
            "parity": {"status": "MOCK_PASS"},
        }

    return score, calls


def _pixel_for_time(view, t):
    pixel_length = 60 * (N_WINDOWS - 1) + 240
    covered = 28 + 7 * (N_WINDOWS - 1)
    x = float(t) * (pixel_length - 1) / (covered - 1)
    return int(np.clip(np.floor(x - int(view) * 60 + 0.5), 0, 239))


def _disagreement_scorer(geometry, anchor, q, target, tau):
    def score(view):
        view = int(view)
        vector = np.full(240, tau + 1.0) if view in {anchor, q} else np.zeros(240)
        vector[_pixel_for_time(view, target)] += 1.0 if view in {anchor, q} else 0.0
        fine = P0.local_stitch_align(vector[None, :], [view], N_WINDOWS, T, None)
        mask = np.isfinite(fine)
        if not np.array_equal(mask, geometry["masks"][view]):
            raise AssertionError("test vector projection differs from fixed geometry")
        peak = int(np.nanargmax(fine))
        branches = {}
        for branch in policy.BRANCHES:
            values = np.full(T, np.nan)
            values[mask] = 0.0
            if view == anchor:
                values[peak] = {"large": 1.0, "mid": 0.0, "patch": -1.0}[branch]
            elif view == q:
                values[peak] = 1.0
            branches[branch] = values
        edge = np.full(T, np.nan)
        edge[mask] = 0.0
        if view == anchor:
            edge[peak] = 1.0
        elif view == q:
            edge[peak] = 0.2
        return {
            "fine": fine,
            "branches": branches,
            "mask": mask,
            "edge": edge,
            "vector": vector,
            "parity": {"status": "MOCK"},
        }

    return score


class PolicyModuleTests(unittest.TestCase):
    def test_h5_policy_module_is_available(self):
        self.assertIsNotNone(policy, "the H5 paid-view policy engine has not been implemented")


@unittest.skipIf(policy is None, "policy implementation is not present yet")
class PaidViewBrokerTests(unittest.TestCase):
    def test_view_is_charged_before_scorer_and_unpaid_cache_entries_are_inaccessible(self):
        backing_cache = {0: np.array([3.0]), 1: np.array([9.0])}
        holder = {}
        calls = []

        def scorer(view):
            self.assertIn(view, holder["broker"].paid_views)
            calls.append(view)
            return {"score": backing_cache[view]}

        holder["broker"] = policy.PaidViewBroker("B", scorer)
        broker = holder["broker"]
        with self.assertRaisesRegex(ValueError, "not paid"):
            broker.read(1)
        first = broker.acquire(0)
        self.assertEqual(calls, [0])
        self.assertEqual(float(first["score"][0]), 3.0)
        self.assertEqual(float(broker.read(0)["score"][0]), 3.0)
        self.assertEqual(calls, [0], "reading a paid view must not score it twice")

        independent = policy.PaidViewBroker("G3", scorer)
        with self.assertRaisesRegex(ValueError, "not paid"):
            independent.read(0)
        independent.acquire(0)
        self.assertEqual(independent.paid_views, {0})
        self.assertEqual(broker.paid_views, {0})
        self.assertEqual(calls, [0, 0], "each policy pays before it can see a cached score")

    def test_duplicate_payment_and_exhausted_budget_are_rejected(self):
        broker = policy.PaidViewBroker("fixture", lambda view: {"score": np.array([view])}, max_views=1)
        broker.acquire(4)
        with self.assertRaisesRegex(ValueError, "already paid"):
            broker.acquire(4)
        with self.assertRaisesRegex(ValueError, "budget"):
            broker.acquire(5)

    def test_progress_snapshots_record_charge_before_scorer_and_action_decision(self):
        events = []
        context = {"view_roles": {"6": "new_anchor"}, "actions": [{"type": "new", "view": 6}]}

        def scorer(view):
            self.assertEqual(events[-1]["event"], "paid_view_charged")
            self.assertIn(view, events[-1]["paid_views"])
            return {"score": np.array([view])}

        broker = policy.PaidViewBroker(
            "B", scorer, max_views=1, series_id=SERIES,
            on_progress=events.append, progress_context=lambda: context,
        )
        broker.emit_progress("action_decided", 6, {"chosen_type": "new", "chosen_view": 6, "chosen_gain": 0.2})
        broker.acquire(6)
        self.assertEqual([event["event"] for event in events], ["action_decided", "paid_view_charged"])
        self.assertEqual(events[0]["series_id"], SERIES)
        self.assertEqual(events[0]["view_roles"], {"6": "new_anchor"})
        self.assertEqual(events[1]["paid_views"], [6])

    def test_failed_score_keeps_the_pre_call_charge_snapshot(self):
        events = []
        broker = policy.PaidViewBroker(
            "B", lambda view: (_ for _ in ()).throw(RuntimeError("mock score failure")),
            max_views=1, series_id=SERIES, on_progress=events.append,
            progress_context=lambda: {"view_roles": {"4": "new_anchor"}, "actions": []},
        )
        with self.assertRaisesRegex(RuntimeError, "mock score failure"):
            broker.acquire(4)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event"], "paid_view_charged")
        self.assertEqual(events[0]["paid_views"], [4])
        self.assertEqual(events[0]["view_roles"], {"4": "new_anchor"})
        self.assertEqual(broker.score_failures, {4})


@unittest.skipIf(policy is None, "policy implementation is not present yet")
class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.coarse = _coarse()
        cls.geometry = policy.build_geometry(cls.coarse, N_WINDOWS, SERIES, T)

    def test_geometry_exposes_the_frozen_view_sets_and_common_memory_exclusion(self):
        geometry = self.geometry
        self.assertEqual(len(geometry["k10"]), 10)
        self.assertEqual(set(geometry["view_sets"]), {"S10", "P5", "UNIFORM10", "RANDOM10", "GREEDY"})
        self.assertEqual(len(geometry["view_sets"]["S10"]), 10)
        self.assertEqual(len(geometry["view_sets"]["P5"]), 10)
        self.assertEqual(len(geometry["view_sets"]["GREEDY"]), 10)
        for name in ("S10", "UNIFORM10", "RANDOM10", "GREEDY"):
            values = geometry["view_sets"][name]
            self.assertEqual(len(values), 10)
            self.assertEqual(len(set(values)), 10)
            self.assertTrue(all(abs(a - b) >= 4 for i, a in enumerate(values) for b in values[i + 1 :]))

        possible = set(geometry["possible_views"])
        required = set(v for values in geometry["view_sets"].values() for v in values)
        for view in geometry["k10"]:
            required.update(q for q in (view - 1, view + 1) if 0 <= q < N_WINDOWS)
        self.assertTrue(required.issubset(possible))
        self.assertEqual(set(geometry["masks"]), possible)
        memory = geometry["memory_exclusion"]
        self.assertEqual(len(memory["memory_positions"]), 12)
        for view in memory["reference_union"]:
            self.assertTrue(all(abs(view - item) > 3 for item in memory["memory_positions"]))
        self.assertGreaterEqual(len(memory["eligible_pool"]), 12)

    def test_per_view_masks_match_the_unchanged_p0_pixel_to_time_projection(self):
        for view in (self.geometry["k10"][0], self.geometry["k10"][4], 0, 236):
            expected = P0.local_stitch_align(
                np.ones((1, 240), dtype=np.float64), [view], N_WINDOWS, T, None,
            )
            self.assertTrue(np.array_equal(self.geometry["masks"][view], np.isfinite(expected)))

    def test_mean_scores_merge_native_maps_before_projection(self):
        views = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
        rng = np.random.default_rng(55)
        vectors = rng.normal(size=(len(views), 240)) * 1e12
        scores = {}
        projected = []
        for row, view in enumerate(views):
            fine = P0.local_stitch_align(vectors[row : row + 1], [view], N_WINDOWS, T, None)
            scores[view] = {"vector": vectors[row]}
            projected.append(fine)
        actual, observed = policy._mean_view_scores(scores, views, T)
        h4 = policy._h4()
        pixels, pixel_mask, pixel_counts = h4.merge_pixel_maps(vectors, views, N_WINDOWS, "MEAN")
        self.assertGreater(len(np.unique(pixel_counts[pixel_mask])), 1)
        expected, expected_mask = h4.align_global_to_time(pixels, pixel_mask, N_WINDOWS, T)
        self.assertTrue(np.array_equal(observed, expected_mask))
        self.assertTrue(np.array_equal(actual[observed], expected[observed]))

        # The previous time-space average groups floating point operations in
        # a different order; this multi-view overlap fixture must not be used
        # as an exact substitute for the frozen native-map MEAN path.
        stacked = np.stack(projected)
        finite_count = np.isfinite(stacked).sum(axis=0)
        naive = np.divide(
            np.nansum(stacked, axis=0), finite_count,
            out=np.full(T, np.nan), where=finite_count > 0,
        )
        self.assertGreater(float(np.max(np.abs(actual[observed] - naive[observed]))), 1e-6)


@unittest.skipIf(policy is None, "policy implementation is not present yet")
class RunnerPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.coarse = _coarse()
        cls.geometry = policy.build_geometry(cls.coarse, N_WINDOWS, SERIES, T)
        cls.record = {
            "series": SERIES,
            "T": T,
            "nA": 25,
            "nB": N_WINDOWS,
            "coarse": cls.coarse,
            "geometry": cls.geometry,
            "memory": {"positions": cls.geometry["memory_exclusion"]["memory_positions"]},
        }

    def test_all_frozen_arms_have_finite_dual_channels_and_explicit_alert_masks(self):
        scorer, calls = _scorer_for(self.geometry, self.coarse)
        result = policy.run_series(self.record, scorer, time.monotonic() + 60)
        self.assertEqual(result["T"], T)
        self.assertEqual(set(result["arms"]), ARM_NAMES)
        expected_alerts = {
            f"{phase}_{alpha:g}"
            for phase in ("raw", "ewma")
            for alpha in (0.01, 0.1, 0.001)
        }
        for name, arm in result["arms"].items():
            with self.subTest(arm=name):
                self.assertEqual(np.asarray(arm["raw"]).shape, (T,))
                self.assertEqual(np.asarray(arm["post"]).shape, (T,))
                self.assertTrue(np.isfinite(arm["raw"]).all())
                self.assertTrue(np.isfinite(arm["post"]).all())
                self.assertEqual(np.asarray(arm["observed_mask"]).shape, (T,))
                self.assertEqual(np.asarray(arm["fine"]).shape, (T,))
                self.assertEqual(set(arm["alerts"]), expected_alerts)
                self.assertTrue(all(np.asarray(mask).dtype == bool and np.asarray(mask).shape == (T,) for mask in arm["alerts"].values()))
        for name in ("B", "G3", "G3m", "G4", "GATE_OPEN", "BRANCH_ONLY"):
            self.assertEqual(result["arms"][name]["post_role"], "dual-channel/unsmoothed-fine")
            self.assertEqual(result["arms"][name]["admission_alpha"], 0.01)
            self.assertTrue(result["arms"][name]["ap_conditional_on_admission"])
        self.assertTrue({"B", "G3", "G3m", "S10", "P5", "UNIFORM10", "RANDOM10", "GREEDY"}.issubset(result["coverage_masks"]))
        self.assertTrue(all(np.asarray(mask).shape == (T,) for mask in result["coverage_masks"].values()))
        self.assertTrue({"verify_actions", "anchor_j_count", "pair_verified_components", "fine_added_intervals"}.issubset(result["prelabel_summary"]))
        self.assertTrue(result["prelabel_summary"]["verify_actions"] in (0, 1, 2))
        self.assertTrue(result["policies"]["B"]["actions"])
        for name in ("B", "G3", "G3m", "G4"):
            self.assertEqual(np.asarray(result["arms"][name]["raw_fine"]).shape, (T,))
            self.assertEqual(np.asarray(result["arms"][name]["raw_observed_mask"]).shape, (T,))
        self.assertEqual(set(result["verification_diagnostics"]), {"proposed", "retained", "retained_pair", "stable_single", "rejected"})
        self.assertTrue(all(np.asarray(mask).dtype == bool and np.asarray(mask).shape == (T,) for mask in result["verification_diagnostics"].values()))
        self.assertEqual(
            result["prelabel_summary"]["G3m_schedule_types"],
            result["policies"]["B"]["action_types"],
        )
        summary = result["prelabel_summary"]
        self.assertIn("policy_summaries", summary)
        self.assertEqual(summary["scorer_calls"], sum(
            len(result["policies"][name]["paid_views"])
            for name in ("B", "G3", "G3m", "S10", "P5", "UNIFORM10", "RANDOM10", "GREEDY")
        ))
        self.assertEqual(summary["global_unique_view_count"], len(set().union(*(
            set(result["policies"][name]["paid_views"])
            for name in ("B", "G3", "G3m", "S10", "P5", "UNIFORM10", "RANDOM10", "GREEDY")
        ))))
        self.assertIn("acquired", summary["B_mask_summary"])
        self.assertIn("admitted", summary["G3_mask_summary"])
        self.assertEqual(summary["B_verification_pair_units"], len(summary["B_verification_pairs"]))
        self.assertIn("view_summary", summary["policy_summaries"]["REP_E16"])
        if result["prelabel_summary"]["verify_actions"] == 0:
            self.assertEqual(result["prelabel_status"], "H5_NO_ACTION_FOR_SERIES")
        json.dumps(result["prelabel_summary"])
        json.dumps(result["policies"])
        self.assertTrue(calls)

    def test_q_role_never_creates_a_fine_alert_without_its_anchor(self):
        component = {
            "view": 21,
            "interval": (7, 10),
            "peak_time": 8,
            "score": np.array([np.nan] * 7 + [4.0, 8.0, 5.0] + [np.nan] * (T - 10)),
            "branch_ranks": (1.0, 1.0, 1.0),
            "edge_exposure": 0.1,
        }
        admitted = policy.admit_components(
            [component], {21: "verification_q"}, {}, T,
        )
        self.assertFalse(np.isfinite(admitted["fine"]).any())
        self.assertEqual(admitted["stats"]["q_only_components_ignored"], 1)


class FrozenComparatorTests(unittest.TestCase):
    def test_greedy_window_ties_use_the_smallest_legal_index(self):
        geometry = policy.build_geometry(np.zeros(T), N_WINDOWS, SERIES, T)
        self.assertEqual(geometry["k10"], list(range(0, 40, 4)))
        self.assertEqual(geometry["view_sets"]["GREEDY"][0], 0)

    def test_b_objective_uses_paid_disagreement_and_peak_edge_then_prefers_new_on_ties(self):
        coarse = _coarse()
        geometry = policy.build_geometry(coarse, N_WINDOWS, SERIES, T)
        k10 = geometry["k10"]
        anchor = k10[0]
        support = geometry["masks"][anchor] & (np.arange(T) >= anchor * 7) & (np.arange(T) < anchor * 7 + 28)
        peak = int(np.flatnonzero(support)[len(np.flatnonzero(support)) // 2])
        q = policy._contracts().verification_view(anchor, peak, k10[:8], N_WINDOWS)
        self.assertIsNotNone(q)
        geometry["coarse_weights"] = np.zeros(T, dtype=np.float64)
        geometry["coarse_weights"][peak] = 1.0
        record = {"series": SERIES, "T": T, "nA": 25, "nB": N_WINDOWS, "coarse": coarse, "geometry": geometry}
        tau = policy._thresholds(coarse)["raw_tau"][0.01]
        calls = []

        def scorer(view):
            calls.append(int(view))
            mask = geometry["masks"][int(view)]
            return _disagreement_scorer(geometry, anchor, q, peak, tau)(view)

        ledger, _scores, state = policy._select_b_actions(record, scorer, tau, time.monotonic() + 60)
        self.assertEqual([action["type"] for action in ledger["actions"]], ["verify", "new"])
        self.assertEqual(ledger["actions"][0]["anchor"], anchor)
        self.assertIn(q, ledger["paid_views"])
        first_decision = state["decisions"][0]
        self.assertEqual(first_decision["chosen_type"], "verify")
        self.assertGreater(first_decision["chosen_gain"], 0.0)
        self.assertEqual(len(calls), 10)
        self.assertEqual(len(set(calls)), 10)

    def test_verification_gain_only_uses_anchor_query_overlap(self):
        coarse = _coarse()
        geometry = policy.build_geometry(coarse, N_WINDOWS, SERIES, T)
        k10 = geometry["k10"]
        ledger = policy._contracts().initial_action_ledger(k10, N_WINDOWS)
        tau = policy._thresholds(coarse)["raw_tau"][0.01]
        anchor = None
        q = None
        peak = None
        for candidate in k10[:8]:
            support = np.flatnonzero(geometry["masks"][candidate])
            if not len(support):
                continue
            for candidate_peak in support:
                candidate_q = policy._contracts().verification_view(
                    candidate, int(candidate_peak), ledger["paid_views"], N_WINDOWS,
                )
                if candidate_q is None:
                    continue
                outside = np.flatnonzero(
                    geometry["masks"][candidate]
                    & ~geometry["masks"][candidate_q]
                    & (np.arange(T) >= candidate * 7)
                    & (np.arange(T) < candidate * 7 + 28)
                )
                if len(outside):
                    anchor, q, peak = candidate, candidate_q, int(candidate_peak)
                    outside_weight = int(outside[0])
                    break
            if anchor is not None:
                break
        self.assertIsNotNone(anchor, "fixture needs a legal q with anchor support outside the q projection")

        scores = {}
        for view in ledger["paid_views"]:
            mask = geometry["masks"][view]
            fine = np.full(T, np.nan)
            fine[mask] = tau - 1.0
            branches = {name: np.full(T, np.nan) for name in policy.BRANCHES}
            edge = np.full(T, np.nan)
            edge[mask] = 0.0
            if view == anchor:
                fine[mask] = tau + 1.0
                fine[peak] = tau + 2.0
                ranks = np.linspace(0.0, 1.0, int(mask.sum()))
                branches["large"][mask] = ranks
                branches["mid"][mask] = ranks[::-1]
                branches["patch"][mask] = 0.5
                edge[mask] = 1.0
            else:
                for name in policy.BRANCHES:
                    branches[name][mask] = 0.5
            scores[int(view)] = {"fine": fine, "mask": mask, "branches": branches, "edge": edge}

        weights = np.zeros(T)
        weights[outside_weight] = 1.0
        s10_mask = policy._union_mask(geometry["view_sets"]["S10"], geometry["masks"], T)
        candidates = policy._verification_candidates(
            ledger, scores, weights, tau, geometry["masks"], s10_mask, remaining_slots=2,
        )
        selected = next(item for item in candidates if item["anchor"] == anchor)
        self.assertEqual(selected["view"], q)
        self.assertGreater(selected["threshold_exceedance_count"], 0)
        self.assertEqual(selected["gain"], 0.0, "coarse weight outside q support must not affect verify gain")

    def test_run_series_failure_persists_ninth_charge_before_score_callback(self):
        coarse = _coarse()
        geometry = policy.build_geometry(coarse, N_WINDOWS, SERIES, T)
        record = {"series": SERIES, "T": T, "nA": 25, "nB": N_WINDOWS, "coarse": coarse, "geometry": geometry}
        valid_scorer, calls = _scorer_for(geometry, coarse)
        events = []

        def failing_scorer(view):
            if len(calls) == 8:
                calls.append(int(view))
                raise RuntimeError("mock ninth-view failure")
            return valid_scorer(view)

        with self.assertRaisesRegex(RuntimeError, "ninth-view"):
            policy.run_series(record, failing_scorer, time.monotonic() + 60, on_progress=events.append)
        charge = [event for event in events if event["policy"] == "B" and event["event"] == "paid_view_charged"][-1]
        self.assertEqual(len(charge["paid_views"]), 9)
        self.assertIn(charge["view"], charge["paid_views"])
        self.assertIn(str(charge["view"]), charge["view_roles"])
        self.assertTrue(any(event["policy"] == "B" and event["event"] == "action_decided" for event in events))

    def test_q_only_is_exposed_by_gate_open_and_g5_replays_include_paid_q(self):
        coarse = _coarse()
        geometry = policy.build_geometry(coarse, N_WINDOWS, SERIES, T)
        k10 = geometry["k10"]
        anchor = k10[0]
        support = geometry["masks"][anchor] & (np.arange(T) >= anchor * 7) & (np.arange(T) < anchor * 7 + 28)
        peak = int(np.flatnonzero(support)[len(np.flatnonzero(support)) // 2])
        q = policy._contracts().verification_view(anchor, peak, k10[:8], N_WINDOWS)
        geometry["coarse_weights"] = np.zeros(T, dtype=np.float64)
        geometry["coarse_weights"][peak] = 1.0
        record = {"series": SERIES, "T": T, "nA": 25, "nB": N_WINDOWS, "coarse": coarse, "geometry": geometry}
        tau = policy._thresholds(coarse)["raw_tau"][0.01]

        scorer = _disagreement_scorer(geometry, anchor, q, peak, tau)

        result = policy.run_series(record, scorer, time.monotonic() + 60)
        b_roles = result["policies"]["B"]["view_roles"]
        q_views = [int(view) for view, role in b_roles.items() if role == "verification_q"]
        self.assertTrue(q_views)
        self.assertTrue(np.array_equal(result["coverage_masks"]["HYSTERESIS"], result["coverage_masks"]["B_ACQUIRED"]))
        self.assertTrue(np.array_equal(result["arms"]["HYSTERESIS"]["observed_mask"], result["coverage_masks"]["B_ACQUIRED"]))
        self.assertGreater(result["prelabel_summary"]["GATE_OPEN_stats"]["q_only_admitted"], 0)
        self.assertGreater(int(result["verification_diagnostics"]["proposed"].sum()), 0)
        self.assertGreater(int(result["verification_diagnostics"]["retained_pair"].sum()), 0)

    def test_component_proposals_use_strict_tau(self):
        mask = np.ones(5, dtype=bool)
        score = np.array([0.0, 5.0, 0.0, 5.0001, 0.0])
        record = {
            "fine": score,
            "mask": mask,
            "branches": {name: np.arange(5, dtype=np.float64) for name in policy.BRANCHES},
            "edge": np.full(5, 0.2),
        }
        components = policy._components_for_policy({4: record}, {"4": "new_anchor"}, 5.0)
        self.assertEqual([component["interval"] for component in components], [(3, 4)])

    def test_g4_tuple_permutation_is_the_fixed_series_component_hash_replay(self):
        components = [
            {"view": view, "interval": (view, view + 1), "branch_ranks": ranks, "edge_exposure": edge}
            for view, ranks, edge in (
                (3, (0.1, 0.2, 0.3), 0.4),
                (7, (0.4, 0.5, 0.6), 0.7),
                (12, (0.7, 0.8, 0.9), 1.0),
            )
        ]
        actual = policy._g4_tuple_permutation(SERIES, components)
        again = policy._g4_tuple_permutation(SERIES, components)
        self.assertEqual(actual, again)
        ordered = sorted(components, key=lambda item: (item["view"], item["interval"][0], item["interval"][1]))
        source_order = sorted(range(len(ordered)), key=lambda index: hashlib.sha256(
            f"20261025:{SERIES}:G4:{ordered[index]['view']}:{ordered[index]['interval'][0]}:{ordered[index]['interval'][1]}".encode("utf-8")
        ).digest())
        expected = {
            (ordered[i]["view"], *ordered[i]["interval"]): (
                tuple(float(v) for v in ordered[source_order[i]]["branch_ranks"]),
                float(ordered[source_order[i]]["edge_exposure"]),
            )
            for i in range(len(ordered))
        }
        self.assertEqual(actual, expected)

    def test_s1_rep_max_and_con_comparators_keep_the_frozen_formulas(self):
        coarse = np.arange(1.0, 9.0)
        observed = np.array([True, False, True, True, False, True, False, True])
        fine = np.full(8, np.nan)
        fine[observed] = [2.0, 9.0, 4.0, 3.0, 7.0]
        rep, maximum = policy._replace_and_max_arms(coarse, fine, observed, {})
        matched = (fine[observed] - fine[observed].mean()) / fine[observed].std(ddof=0) * coarse[observed].std(ddof=0) + coarse[observed].mean()
        expected_rep = coarse.copy()
        expected_rep[observed] = matched
        expected_max = coarse.copy()
        expected_max[observed] = np.maximum(coarse[observed], matched)
        self.assertTrue(np.allclose(rep, expected_rep))
        self.assertTrue(np.allclose(maximum, expected_max))

        scores = {}
        for view, indices, vals in (
            (1, [0, 1, 2, 3], [7.0, 4.0, 9.0, 5.0]),
            (2, [2, 3, 4, 5], [8.0, 6.0, 3.0, 7.0]),
        ):
            mask = np.zeros(8, dtype=bool)
            values = np.full(8, np.nan)
            mask[indices] = True
            values[indices] = vals
            scores[view] = {"mask": mask, "fine": values}
        conserved, con_mask = policy._conserve(coarse, scores, [2, 1], {})
        baseline = np.median(coarse)
        positive = np.maximum(coarse - baseline, 0.0)
        expected = coarse.copy()
        for view in (1, 2):
            indices = np.flatnonzero(scores[view]["mask"])
            values = scores[view]["fine"][indices]
            shifted = values - values.min()
            if shifted.sum() <= 0:
                shifted = np.ones_like(shifted)
            expected[indices] = baseline + positive[indices].sum() * shifted / shifted.sum()
        self.assertTrue(np.array_equal(con_mask, np.any([scores[1]["mask"], scores[2]["mask"]], axis=0)))
        self.assertTrue(np.allclose(conserved, expected))

    def test_scan_matches_centered_rolling_sample_standardization(self):
        values = np.array([1.0, 3.0, 2.0, 7.0, 4.0, 8.0, 5.0, 9.0, 2.0])
        expected = np.full(len(values), -np.inf)
        for width in policy.SCAN_WINDOWS:
            half = width // 2
            rolling = np.array([
                values[max(0, i - half):min(len(values), i + half + 1)].mean()
                for i in range(len(values))
            ])
            std = rolling.std(ddof=1)
            if std > 0:
                expected = np.maximum(expected, (rolling - rolling.mean()) / std)
        self.assertTrue(np.allclose(policy._scan(values), expected))

    def test_hysteresis_and_nms_use_independent_fixed_interval_rules(self):
        T = 20
        mask = np.ones(T, dtype=bool)
        values = np.zeros(T)
        values[3:6] = [3.0, 7.0, 3.0]
        values[9:11] = [4.0, 4.0]
        score = {"mask": mask, "fine": values}
        hysteresis = policy._hysteresis_mask({0: score}, [0], 5.0, 2.0, T)
        expected = np.zeros(T, dtype=bool)
        expected[3:6] = True
        self.assertTrue(np.array_equal(hysteresis, expected))

        def interval_score(start, end, peak):
            view_mask = np.zeros(T, dtype=bool)
            view_mask[start:end] = True
            fine = np.full(T, np.nan)
            fine[start:end] = 5.0
            fine[peak] = 10.0 if start == 5 else 9.0
            return {"mask": view_mask, "fine": fine}

        overlapping = {1: interval_score(5, 11, 8), 2: interval_score(6, 12, 9)}
        hard = policy._nms_mask(overlapping, [1, 2], 1.0, T, soft=False)
        soft = policy._nms_mask(overlapping, [1, 2], 1.0, T, soft=True)
        self.assertEqual(int(hard.sum()), 6)
        self.assertEqual(int(soft.sum()), 7)


if __name__ == "__main__":
    unittest.main()
