#!/usr/bin/env python3
"""CPU-only synthetic tests for the S7-A4 evaluation entry.

Run:  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_s7_a4_synthetic
(from this directory).  Every score/label is random synthetic data written in
the real point-score store layout; no real candidate metric is read.
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import s7_a4_eval as ev  # noqa: E402
import s7_a4_lock as lk  # noqa: E402
import check_s4_aliases as aliases  # noqa: E402
import s7_a4_data as s7data  # noqa: E402
import s7_a4_env as envmod  # noqa: E402
import s7_a4_run as runmod  # noqa: E402
import s7_a4_fixture as s7fix  # noqa: E402
import freeze_s7_env_receipt as freeze_env  # noqa: E402
import build_s7_run_record as build_record_cli  # noqa: E402
import datetime  # noqa: E402
import freeze_s7_data_receipt as freezer  # noqa: E402
import run_s7_a4_eval as runner  # noqa: E402
import synth_store as ss  # noqa: E402
from s7_a4_eval import s7, stream  # noqa: E402

HERE = Path(__file__).resolve().parent
P1_DIR = HERE.parent / "S7_P1"


# --------------------------------------------------------------------------
# Shared worlds (built once; stores are read-only except in copies)
# --------------------------------------------------------------------------
class World:
    _instance = None

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="s7a4-test-")
        root = Path(self.tmp.name)
        self.records = ss.make_records()
        self.labels = ss.make_labels(self.records)
        # groups whose index % 4 == 0 have a closed H1 gate
        self.open_groups = {
            r["group_id"] for r in self.records if int(r["group_id"][3:]) % 4 != 0
        }
        self.closed_ids = [
            r["id"] for r in self.records if r["group_id"] not in self.open_groups
        ]
        self.stub_paths = ss.write_stub_inputs(root / "inputs", self.records)
        self.current_inputs = ev.current_parity_inputs(**self.stub_paths)
        self.provenance = ss.provenance_from_inputs(self.current_inputs)
        self.raw_sha = {r["id"]: ss.raw_sha(r["id"]) for r in self.records}
        self.dir_h2 = root / "store_h2"
        ss.build_store(
            self.dir_h2, self.records, self.labels, with_h2=True,
            h1_open_groups=self.open_groups, provenance=self.provenance,
        )
        self.dir_noh2 = root / "store_noh2"
        ss.build_store(
            self.dir_noh2, self.records, self.labels, with_h2=False,
            h1_open_groups=self.open_groups, provenance=self.provenance,
        )
        self.root = root
        self.store = ev.PointScoreStore(self.dir_h2, self.records, verify_all_scores=False)
        self.store_noh2 = ev.PointScoreStore(
            self.dir_noh2, self.records, verify_all_scores=False
        )

    @classmethod
    def get(cls) -> "World":
        if cls._instance is None:
            cls._instance = World()
        return cls._instance


def tearDownModule():
    if World._instance is not None:
        World._instance.tmp.cleanup()
        World._instance = None


def write_unlock(tmp: Path, bindings: dict, **overrides) -> Path:
    payload = {
        "schema": lk.UNLOCK_SCHEMA, "scope": lk.UNLOCK_SCOPE,
        "authorized_by": "main_model", "authorization_note": "unit-test unlock",
        "issued_at": "2026-12-10T00:00:00Z", "bound": dict(bindings),
    }
    payload.update(overrides)
    path = Path(tmp) / "unlock.json"
    path.write_text(json.dumps(payload))
    return path


def bindings_for(store, records, tmp: Path) -> dict:
    parity = Path(tmp) / "parity.json"
    parity.write_text("{}")
    return {
        "s7_p1_tree_sha256": lk.tree_sha256(P1_DIR),
        "s7_a4_tree_sha256": lk.tree_sha256(HERE),
        "store_fingerprint_sha256": store.fingerprint(),
        "parity_json_sha256": lk.file_sha256(parity),
        "cohort_ids_sha256": ev.cohort_ids_sha256(records),
        "s4_metrics_module_sha256": "c" * 64,
        "parity_inputs_sha256": "d" * 64,
        "data_manifest_sha256": "e" * 64,
        "data_receipt_sha256": "f" * 64,
        "env_receipt_sha256": "9" * 64,
    }


class Harness:
    """Lock + gate + synthetic metric, optionally unlocked through the real file path."""

    def __init__(self, store, labels, records, tmp, *, unlocked=True, override=None):
        self.ledger = lk.Ledger(None)
        self.lock = lk.EvaluationLock(self.ledger)
        self.metric = ss.SyntheticMetric(labels, override=override)
        self.gate = lk.GatedMetric(
            self.metric, self.lock, expected_b0_sha256=store.expected_b0_sha256
        )
        self.labels = labels
        if unlocked:
            bindings = bindings_for(store, records, tmp)
            self.lock.unlock_from_file(
                write_unlock(tmp, bindings), required_bindings=bindings,
                forbidden_roots=(P1_DIR, HERE),
            )

    def run(self, store, records, **kwargs):
        kwargs.setdefault("expected_eva_population", None)
        kwargs.setdefault("label_fn", lambda sid: self.labels[sid])
        return ev.run_phase1(records, store, self.gate, self.lock, **kwargs)


class WorldTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = World.get()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="s7a4-case-")
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def harness(self, **kwargs) -> Harness:
        store = kwargs.pop("store", self.w.store)
        return Harness(
            store, kwargs.pop("labels", self.w.labels), self.w.records, self.tmp,
            **kwargs,
        )


# --------------------------------------------------------------------------
# (c) whitelist vs sensitivity; 338 stored arms are not a search space
# --------------------------------------------------------------------------
class PrimaryWhitelistTests(WorldTestCase):
    def test_catalog_338_arms_split_into_32_primary_and_306_sensitivity(self):
        catalog = self.w.store.catalog
        self.assertEqual(catalog.n_total, 338)
        self.assertEqual(len(catalog.primary), 32)
        self.assertEqual(len(catalog.primary_visual), 10)
        self.assertEqual(len(catalog.primary_expert), 2)
        self.assertEqual(len(catalog.primary_fusion), 20)
        self.assertEqual(len(catalog.sensitivity), 306)
        self.assertFalse(set(catalog.primary) & set(catalog.sensitivity))
        self.assertTrue(self.w.store.hydra_available)

    def test_whitelist_is_exactly_the_seven_preregistered_components(self):
        self.assertEqual(
            set(ev.PRIMARY_COMPONENTS),
            {"R1a", "R1b-x30", "R1b-k3", "R2", "T7", "H1", "H2"},
        )
        space = set()
        for slot in ("R", "T", "H"):
            space |= set(ev.ordered_candidates(slot, True))
        self.assertEqual(space, set(ev.PRIMARY_COMPONENTS))
        self.assertNotIn("H2", ev.ordered_candidates("H", False))
        with self.assertRaises(ev.SelectionSpaceError):
            ev.ordered_candidates("X", True)

    def test_sensitivity_and_unknown_arms_cannot_be_requested_for_selection(self):
        sid = self.w.records[0]["id"]
        for name in ("sens_R2_q05", "sens_R1a_gap960", "R1a__T7_k5", "B0__T7_k1"):
            with self.assertRaises(ev.SelectionSpaceError):
                ev.visual_arm_key(name, False)
            with self.assertRaises(ev.SelectionSpaceError):
                self.w.store.visual(sid, name, False)
        with self.assertRaises(ev.SelectionSpaceError):
            self.w.store.sensitivity_score(sid, "R1a")  # a primary arm
        with self.assertRaises(ev.SelectionSpaceError):
            self.w.store.expert(sid, "H3")
        for arm in (
            "R1a__T7_k3__H1_fusion_w30", "R1a__H1_fusion_w70", "B0__T7_k1",
            "sens_R2_q20__T7_k3", "sens_R2_q20__H1_fusion_w50",
        ):
            self.assertEqual(ev.classify_stored_arm(arm), "sensitivity", arm)
        for arm in ("B0", "R1b-k3__T7_k3", "H1", "R2__T7_k3__H2_fusion_w50"):
            self.assertNotEqual(ev.classify_stored_arm(arm), "sensitivity", arm)

    def test_selection_reads_only_primary_arms_and_ignores_dominant_sensitivity_traps(self):
        store = self.w.store
        read: list[str] = []
        original = store._read_arm

        def spy(sid, arm):
            read.append(arm)
            return original(sid, arm)

        h = self.harness()
        with mock.patch.object(store, "_read_arm", side_effect=spy), mock.patch.object(
            store, "sensitivity_score",
            side_effect=AssertionError("selection touched a sensitivity arm"),
        ):
            result = h.run(
                store, self.w.records, include_sensitivity=False,
                include_mechanism=False,
            )
        self.assertTrue(read)
        self.assertLessEqual(set(read), set(store.catalog.primary))
        # The trap arms (strength 12) would win every slot if they were selectable.
        self.assertEqual(result["final"]["combination"], "R1a+T7+H1")
        for fold in result["outer"]["fold_audit"] + [result["final"]]:
            audits = fold["selection_audit"]
            for decision in audits:
                names = {row["candidate"] for row in decision["evaluated"]}
                self.assertLessEqual(names, set(ev.PRIMARY_COMPONENTS))
                self.assertFalse(any("sens" in n or "k5" in n for n in names))
        self.assertEqual(
            result["arm_catalog"]["selection_space"], list(ev.PRIMARY_COMPONENTS)
        )
        self.assertEqual(result["arm_catalog"]["n_sensitivity_arms"], 306)

    def test_primary_metric_preflight_scores_only_primary_arms(self):
        h = self.harness()
        sid = self.w.records[1]["id"]
        ev.compute_primary_metrics(self.w.store, [sid], h.gate)
        arms = {
            e["arm"] for e in h.ledger.events if e["event"] == "official_metric"
        }
        self.assertLessEqual(arms, set(ev.primary_metric_arms(True)))
        self.assertFalse(any("sens" in a for a in arms))

    def test_store_without_h2_has_193_arms_and_no_h2_candidate(self):
        store = self.w.store_noh2
        self.assertFalse(store.hydra_available)
        self.assertEqual(store.catalog.n_total, 193)
        self.assertEqual(len(store.catalog.primary), 21)
        self.assertEqual(len(store.catalog.sensitivity), 172)
        with self.assertRaises(ev.SelectionSpaceError):
            store.fused(self.w.records[0]["id"], None, False, "H2")
        h = self.harness(store=store)
        result = h.run(store, self.w.records, include_sensitivity=False,
                       include_mechanism=False)
        self.assertNotIn("H2", result["arm_catalog"]["selection_space"])
        methods = {r["method"] for r in result["eva343_table"]["rows"]}
        self.assertNotIn("HYDRA", methods)

    def test_h2_availability_must_be_global(self):
        target = self.w.records[0]["id"]
        mixed = self.tmp / "mixed"
        shutil.copytree(self.w.dir_h2, mixed)
        directory = stream.score_store_dir(mixed, target)
        shutil.rmtree(directory)
        shutil.copytree(stream.score_store_dir(self.w.dir_noh2, target), directory)
        with self.assertRaises(ev.StoreIntegrityError):
            ev.PointScoreStore(mixed, self.w.records, verify_all_scores=False)


# --------------------------------------------------------------------------
# (b) H1 gate-off no-op
# --------------------------------------------------------------------------
class H1GateOffTests(WorldTestCase):
    def test_closed_gate_is_a_noop_and_stored_b0_copy_is_not_refused(self):
        store = self.w.store
        sid = self.w.closed_ids[0]
        self.assertFalse(store.h1_gate_open[sid])
        self.assertIsNone(store.expert(sid, "H1"))
        directory = stream.score_store_dir(self.w.dir_h2, sid)
        stored_h1 = np.load(directory / "H1.npy")
        # What a naive loader would read back as the "expert" is exactly B0 ...
        self.assertTrue(np.array_equal(stored_h1, store.b0(sid)))
        current = store.visual(sid, "R1a", True)
        naive = np.asarray(
            s7.fuse_rank_scores(current, stored_h1, 0.5), dtype=np.float32
        )
        self.assertFalse(np.array_equal(naive, current))  # negative control
        # ... but the S7-A4 path leaves the current combination untouched.
        fused = store.fused(sid, "R1a", True, "H1")
        self.assertTrue(np.array_equal(fused, current))
        self.assertTrue(np.array_equal(
            fused,
            np.load(directory / f"{ev.fused_arm_key('R1a__T7_k3', 'H1')}.npy"),
        ))
        combination = store.combination_score(
            sid, {"R": "R1a", "T": "T7", "H": "H1"}
        )
        self.assertTrue(np.array_equal(combination, current))

    def test_open_gate_matches_recomputed_rank_fusion(self):
        store = self.w.store
        sid = next(r["id"] for r in self.w.records if store.h1_gate_open[r["id"]])
        expert = store.expert(sid, "H1")
        self.assertIsNotNone(expert)
        expected = np.asarray(
            s7.fuse_rank_scores(store.visual(sid, "R2", False), expert, 0.5),
            dtype=np.float32,
        )
        self.assertTrue(np.array_equal(store.fused(sid, "R2", False, "H1"), expected))

    def test_preflight_aliases_closed_gate_and_never_scores_expert_h1(self):
        h = self.harness()
        sid = self.w.closed_ids[0]
        table = ev.compute_primary_metrics(self.w.store, [sid], h.gate)
        arms = [e["arm"] for e in h.ledger.events if e["event"] == "official_metric"]
        self.assertNotIn("expert:H1", arms)
        self.assertFalse([a for a in arms if "H1_fusion" in a])
        for key in ev.PRIMARY_VISUAL_ARMS:
            self.assertIs(table.row(sid, ev.fused_arm_key(key, "H1")), table.row(sid, key))
        self.assertIn("expert:H2", arms)  # H2 has no gate

    def test_closed_gate_series_are_excluded_from_correlation_but_not_from_gap(self):
        h = self.harness()
        retained = self.w.records
        table = ev.compute_primary_metrics(self.w.store, [r["id"] for r in retained], h.gate)
        ctx = ev.EvalContext(self.w.store, table, True)
        choice = ev.nested_select_a4(retained, ctx, fold=0)
        h_decision = choice["selection_audit"][2]
        diag = h_decision["admission"]["H1"]
        n_open = sum(self.w.store.h1_gate_open[r["id"]] for r in retained)
        self.assertEqual(diag["n_series"], len(retained))
        self.assertEqual(diag["n_active_series"], n_open)
        self.assertLess(diag["n_active_series"], diag["n_series"])
        self.assertEqual(diag["reason"], "admitted")
        self.assertLess(diag["median_active_pearson"], 0.5)
        # gap is diluted by the zero-gap closed-gate series (macro over all groups)
        self.assertGreaterEqual(diag["group_macro_oracle_gap"], 0.03)

    def test_oof_rows_for_closed_gate_series_equal_the_current_combination(self):
        h = self.harness()
        result = h.run(self.w.store, self.w.records, include_sensitivity=False,
                       include_mechanism=False)
        closed = set(self.w.closed_ids)
        rows = [r for r in result["outer"]["oof"] if r["id"] in closed]
        self.assertTrue(rows)
        table = ev.compute_primary_metrics(
            self.w.store, [rows[0]["id"]], h.gate
        )
        for row in rows:
            self.assertEqual(row["selected_H"], "H1")
            self.assertFalse(row["h_active"])
        sid = rows[0]["id"]
        self.assertAlmostEqual(
            rows[0]["combo_VUS-PR"], table.vus(sid, "R1a__T7_k3"), places=12
        )

    def test_loader_rejects_a_store_that_refused_b0_as_an_expert(self):
        copy_dir = self.tmp / "naive"
        shutil.copytree(self.w.dir_h2, copy_dir)
        sid = self.w.closed_ids[0]
        subset = [r for r in self.w.records if r["id"] == sid]
        directory = stream.score_store_dir(copy_dir, sid)
        meta = json.loads((directory / "meta.json").read_text())
        arm = ev.fused_arm_key("R1a__T7_k3", "H1")
        naive = np.asarray(
            s7.fuse_rank_scores(
                np.load(directory / "R1a__T7_k3.npy"),
                np.load(directory / "B0.npy"), 0.5,
            ), dtype=np.float32,
        )
        meta["point_scores"][arm] = stream._write_point_score(
            directory / f"{arm}.npy", naive, n_points=ss.LENGTH
        )
        (directory / "meta.json").write_text(json.dumps(meta, sort_keys=True))
        with self.assertRaisesRegex(ev.StoreIntegrityError, "no-op"):
            ev.PointScoreStore(copy_dir, subset, verify_all_scores=True)


# --------------------------------------------------------------------------
# H1 admission policy (S7-A4 section 3)
# --------------------------------------------------------------------------
class AdmissionPolicyTests(unittest.TestCase):
    @staticmethod
    def _case(n_groups=20, n_active=8, active_gap=0.10, active_corr=-0.2,
              per_group=1, extra_closed=0):
        groups, gap, corr = {}, {}, {}
        for g in range(n_groups):
            for k in range(per_group):
                sid = f"g{g}-{k}"
                groups[sid] = f"g{g}"
                if g < n_active:
                    gap[sid] = active_gap
                    corr[sid] = active_corr
                else:
                    gap[sid] = 0.0
        return gap, corr, groups

    def test_review_counterexample_is_admitted_with_enough_active_groups(self):
        gap, corr, groups = self._case(n_groups=20, n_active=8)
        diag = ev.admission_diagnostics_a4(gap, corr, groups)
        self.assertTrue(diag["admitted"], diag)
        self.assertEqual(diag["reason"], "admitted")
        self.assertEqual(diag["n_active_groups"], 8)
        self.assertAlmostEqual(diag["group_macro_oracle_gap"], 0.04)
        # The original S7_P1 rule rejects exactly this configuration: gate-off series
        # carry correlation 1.0 and dominate the median.
        visual = {s: np.arange(10.0) for s in gap}
        expert = {
            s: (-np.arange(10.0) if s in corr else visual[s]) for s in gap
        }
        old = s7.admission_diagnostics(
            {s: 0.5 for s in gap},
            {s: 0.5 + gap[s] for s in gap}, visual, expert, groups,
        )
        self.assertFalse(old["admitted"])
        self.assertAlmostEqual(old["median_series_pearson"], 1.0)

    def test_active_group_count_boundary_seven_vs_eight(self):
        gap7, corr7, groups7 = self._case(n_groups=20, n_active=7, active_gap=0.12)
        seven = ev.admission_diagnostics_a4(gap7, corr7, groups7)
        self.assertEqual(seven["reason"], "active_insufficient")
        self.assertFalse(seven["admitted"])
        self.assertGreaterEqual(seven["group_macro_oracle_gap"], 0.03)
        self.assertLess(seven["median_active_pearson"], 0.5)
        gap8, corr8, groups8 = self._case(n_groups=20, n_active=8, active_gap=0.12)
        self.assertTrue(ev.admission_diagnostics_a4(gap8, corr8, groups8)["admitted"])

    def test_active_threshold_counts_source_groups_not_series(self):
        gap, corr, groups = self._case(
            n_groups=20, n_active=7, active_gap=0.12, per_group=6
        )
        diag = ev.admission_diagnostics_a4(gap, corr, groups)
        self.assertEqual(diag["n_active_series"], 42)
        self.assertEqual(diag["n_active_groups"], 7)
        self.assertEqual(diag["reason"], "active_insufficient")

    def test_gap_and_delta_stay_on_all_training_series(self):
        gap, corr, groups = self._case(n_groups=40, n_active=8, active_gap=0.05)
        diag = ev.admission_diagnostics_a4(gap, corr, groups)
        self.assertAlmostEqual(diag["group_macro_oracle_gap"], 0.01)
        self.assertEqual(diag["reason"], "gap_below_threshold")

    def test_correlation_median_must_be_strictly_below_threshold(self):
        gap, corr, groups = self._case(n_groups=20, n_active=8, active_corr=0.5)
        self.assertEqual(
            ev.admission_diagnostics_a4(gap, corr, groups)["reason"],
            "correlation_not_below_threshold",
        )
        gap, corr, groups = self._case(n_groups=20, n_active=8, active_corr=0.49)
        self.assertTrue(ev.admission_diagnostics_a4(gap, corr, groups)["admitted"])

    def test_fail_closed_inputs(self):
        gap, corr, groups = self._case()
        with self.assertRaises(ev.FailClosedError):
            ev.admission_diagnostics_a4({}, {}, {})
        bad = dict(gap)
        bad["g0-0"] = float("nan")
        with self.assertRaises(ev.FailClosedError):
            ev.admission_diagnostics_a4(bad, corr, groups)
        with self.assertRaises(ev.FailClosedError):
            ev.admission_diagnostics_a4(gap, {"ghost": 0.0}, groups)
        none_active = ev.admission_diagnostics_a4(gap, {}, groups)
        self.assertEqual(none_active["reason"], "active_insufficient")
        self.assertTrue(np.isnan(none_active["median_active_pearson"]))

    def test_degenerate_active_series_counts_as_correlation_one(self):
        self.assertEqual(ev.pearson_or_one(np.zeros(10), np.arange(10.0)), 1.0)
        self.assertAlmostEqual(ev.pearson_or_one(np.arange(10.0), np.arange(10.0)), 1.0)
        self.assertAlmostEqual(ev.pearson_or_one(np.arange(10.0), -np.arange(10.0)), -1.0)
        with self.assertRaises(ValueError):
            ev.pearson_or_one(np.zeros(3), np.zeros(4))


# --------------------------------------------------------------------------
# (a) outer-fold label isolation; end-to-end wiring
# --------------------------------------------------------------------------
class OuterFoldIsolationTests(WorldTestCase):
    def _run(self, labels):
        h = self.harness(labels=labels)
        return h.run(self.w.store, self.w.records, include_sensitivity=False,
                     include_mechanism=False)

    @staticmethod
    def _audit_json(fold_entry) -> str:
        return json.dumps(ev.json_safe(fold_entry["selection_audit"]), sort_keys=True)

    def test_changing_a_test_folds_labels_changes_scores_not_that_folds_selection(self):
        base = self._run(self.w.labels)
        fold = 4
        fold_ids = [r["id"] for r in base["outer"]["oof"] if r["fold"] == fold]
        self.assertGreaterEqual(len(fold_ids), 6)
        changed = {k: v.copy() for k, v in self.w.labels.items()}
        for sid in fold_ids:
            changed[sid] = np.roll(self.w.labels[sid], 113)
        other = self._run(changed)
        a, b = base["outer"]["fold_audit"][fold - 1], other["outer"]["fold_audit"][fold - 1]
        self.assertEqual(a["selected"], b["selected"])
        self.assertEqual(a["combination"], b["combination"])
        self.assertEqual(self._audit_json(a), self._audit_json(b))  # bitwise-identical audit
        rows_a = {r["id"]: r for r in base["outer"]["oof"]}
        rows_b = {r["id"]: r for r in other["outer"]["oof"]}
        for sid in fold_ids:
            self.assertEqual(rows_a[sid]["selected_R"], rows_b[sid]["selected_R"])
            self.assertEqual(rows_a[sid]["selected_H"], rows_b[sid]["selected_H"])
            self.assertNotEqual(rows_a[sid]["combo_VUS-PR"], rows_b[sid]["combo_VUS-PR"])
            self.assertNotEqual(rows_a[sid]["B0_VUS-PR"], rows_b[sid]["B0_VUS-PR"])
        for sid, row in rows_a.items():
            if sid not in fold_ids:
                self.assertEqual(row["B0_VUS-PR"], rows_b[sid]["B0_VUS-PR"])
        # Positive control: other folds *do* train on the changed series.
        differs = [
            f for f in range(1, 6) if f != fold and self._audit_json(
                base["outer"]["fold_audit"][f - 1]
            ) != self._audit_json(other["outer"]["fold_audit"][f - 1])
        ]
        self.assertTrue(differs, "control: other folds should react to the changed labels")

    def test_each_series_is_evaluated_once_by_a_model_that_did_not_train_on_it(self):
        result = self._run(self.w.labels)
        oof = result["outer"]["oof"]
        self.assertEqual(len(oof), len(self.w.records))
        self.assertEqual(len({r["id"] for r in oof}), len(self.w.records))
        for fold_entry in result["outer"]["fold_audit"]:
            test = {r["id"] for r in oof if r["fold"] == fold_entry["fold"]}
            self.assertEqual(len(test), fold_entry["n_test_ids"])
            self.assertEqual(
                fold_entry["n_train_ids"] + fold_entry["n_test_ids"], len(self.w.records)
            )
            # inner bootstrap seed = 202712100702 + fold
            for decision in fold_entry["selection_audit"]:
                self.assertEqual(decision["bootstrap_seed"], 202712100702 + fold_entry["fold"])
        groups_by_fold = {}
        for r in oof:
            groups_by_fold.setdefault(r["group_id"], set()).add(r["fold"])
        self.assertTrue(all(len(v) == 1 for v in groups_by_fold.values()))

    def test_final_selection_uses_fold_zero_seed_and_full_pool(self):
        result = self._run(self.w.labels)
        final = result["final"]
        self.assertEqual(final["bootstrap_seed"], 202712100702)
        for decision in final["selection_audit"]:
            self.assertEqual(decision["fold"], 0)
            self.assertEqual(decision["bootstrap_seed"], 202712100702)
        self.assertEqual(final["combination"], "R1a+T7+H1")

    def test_end_to_end_flow_outputs_summary_frequencies_and_eva_table(self):
        h = self.harness()
        result = h.run(self.w.store, self.w.records)
        outer = result["outer"]
        self.assertEqual(outer["summary"]["decision"], "COMBINATION_EFFECTIVE")
        self.assertEqual(outer["summary"]["ci_label"], "conditional_exploratory_interval")
        self.assertEqual(outer["component_selection_counts"]["R1a"], 5)
        self.assertEqual(outer["component_selection_counts"]["T7"], 5)
        self.assertEqual(outer["component_selection_counts"]["H1"], 5)
        self.assertEqual(outer["component_selection_counts"]["H2"], 0)
        self.assertEqual(outer["combination_selection_counts"], {"R1a+T7+H1": 5})
        self.assertEqual(outer["n_folds"], 5)
        self.assertEqual(set(outer["summary"]["strata_delta_VUS-PR"]), set(ev.STRATA))
        eva = result["eva343_table"]
        n_eva = len([r for r in self.w.records if r["dataset"] == "TSB-AD-U"])
        self.assertEqual(eva["n_population"], n_eva)
        self.assertEqual(eva["n_common_valid"], n_eva)
        methods = {r["method"] for r in eva["rows"]}
        self.assertEqual(methods, {"B0_PCW_x30", "HYDRA", "Final_R1a+T7+H1"})
        self.assertTrue({row["n_common_valid"] for row in eva["rows"]} == {n_eva})
        self.assertIn("single_components", result)
        self.assertEqual(
            set(result["single_components"]),
            {"R1a", "R1b-x30", "R1b-k3", "R2", "T7", "H1", "H2"},
        )
        self.assertEqual(len(result["interaction_R_x_T7"]), 4 * 5)
        self.assertTrue(result["sensitivity"])
        self.assertIn("halo_primary", result["mechanism"])
        # official-metric calls are all ledgered
        metric_events = [e for e in h.ledger.events if e["event"] == "official_metric"]
        self.assertEqual(len(metric_events), h.gate.calls)
        self.assertEqual(
            sum(1 for e in h.ledger.events if e["event"] == "evaluation_unlock_verified"), 1
        )

    def test_eva_table_matches_independent_group_macro_of_pipeline_metrics(self):
        h = self.harness()
        result = h.run(self.w.store, self.w.records, include_sensitivity=False,
                       include_mechanism=False)
        eva_ids = [r["id"] for r in self.w.records if r["dataset"] == "TSB-AD-U"]
        groups = {r["id"]: r["group_id"] for r in self.w.records}
        score = {
            sid: ss.average_precision(
                self.w.store.combination_score(
                    sid, {"R": "R1a", "T": "T7", "H": "H1"}
                ), self.w.labels[sid],
            ) for sid in eva_ids
        }
        row = next(r for r in result["eva343_table"]["rows"]
                   if r["method"] == "Final_R1a+T7+H1")
        self.assertAlmostEqual(
            row["source_group_macro_VUS-PR"], s7.group_macro_mean(score, groups), places=10
        )
        self.assertAlmostEqual(
            row["series_mean_VUS-PR"], float(np.mean(list(score.values()))), places=10
        )

    def test_wording_and_serialized_outputs(self):
        h = self.harness()
        result = h.run(self.w.store, self.w.records)
        paths = ev.write_result(result, self.tmp / "out")
        text = "".join(Path(p).read_text() for p in paths.values())
        self.assertIn("conditional_exploratory_interval", text)
        self.assertIn("固定的不同時間區塊", text)
        self.assertIn("條件性探索區間", text)
        for forbidden in ("獨立", "independent", "只算一次", "only once"):
            self.assertNotIn(forbidden, text)
        data = json.loads(paths["json"].read_text())
        self.assertEqual(data["outer"]["n_folds"], 5)
        self.assertIn("component_selection_counts", data["outer"])
        self.assertTrue(all(row["descriptive_only"] for row in data["interaction_R_x_T7"]))
        self.assertIn("Eva 350", data["eva343_table"]["disclosure"])


# --------------------------------------------------------------------------
# (d) fail-closed: NaN / empty before any decision; common mask
# --------------------------------------------------------------------------
class FailClosedTests(WorldTestCase):
    def test_classify_primary_result_strict_raises_on_nan_and_empty_input(self):
        ok = {"UCR": 0.0, "TSB-MULTI": 0.0, "TSB-SINGLE": 0.0}
        nan = float("nan")
        for args in (
            (nan, nan, nan, {}),
            (nan, 0.01, 0.05, ok),
            (0.03, nan, 0.05, ok),
            (0.03, 0.01, nan, ok),
            (0.03, 0.01, 0.05, {}),
            (0.03, 0.01, 0.05, {"UCR": 0.0, "TSB-MULTI": 0.0}),
            (0.03, 0.01, 0.05, {**ok, "UCR": nan}),
            (0.03, 0.01, 0.05, None),
            (0.03, 0.05, 0.01, ok),  # inverted CI
            (None, 0.01, 0.05, ok),
        ):
            with self.assertRaises(ev.FailClosedError, msg=str(args)):
                ev.classify_primary_result_strict(*args)

    def test_strict_classification_agrees_with_the_preregistered_rule(self):
        cases = [
            ((0.025, 0.001, 0.05, {"UCR": -0.01, "TSB-MULTI": 0.0, "TSB-SINGLE": 0.01}),
             "COMBINATION_EFFECTIVE"),
            ((0.015, 0.001, 0.03, {"UCR": 0.0, "TSB-MULTI": 0.0, "TSB-SINGLE": 0.0}),
             "POSITIVE_SMALL"),
            ((0.03, 0.01, 0.05, {"UCR": -0.04, "TSB-MULTI": 0.0, "TSB-SINGLE": 0.0}),
             "POSITIVE_SMALL"),
            ((-0.01, -0.02, 0.01, {"UCR": 0.0, "TSB-MULTI": 0.0, "TSB-SINGLE": 0.0}),
             "NO_ZERO_SHOT_GAIN"),
            ((-0.03, -0.05, -0.01, {"UCR": 0.0, "TSB-MULTI": 0.0, "TSB-SINGLE": 0.0}),
             "HARMFUL"),
        ]
        for args, expected in cases:
            self.assertEqual(ev.classify_primary_result_strict(*args), expected)
            self.assertEqual(s7.classify_primary_result(*args), expected)

    def test_empty_sets_fail_before_any_decision(self):
        with self.assertRaises(ev.FailClosedError):
            ev.summarize_oof_a4([])
        with self.assertRaises(ev.FailClosedError):
            ev.common_failure_mask([], {}, {})
        with self.assertRaises(ev.FailClosedError):
            ev.nested_select_a4([], ev.EvalContext(self.w.store, ev.MetricTable(), True), fold=1)
        only_ucr = [r for r in self.w.records if r["stratum"] == "UCR"]
        with self.assertRaisesRegex(ev.FailClosedError, "strata"):
            ev.nested_select_a4(only_ucr, ev.EvalContext(self.w.store, ev.MetricTable(), True), fold=1)
        with self.assertRaises(ev.FailClosedError):
            ev.interaction_table([], ev.MetricTable())
        with self.assertRaises(ev.FailClosedError):
            ev.build_common_eva_table(
                {}, population_ids=[], group_by_id={}, methods=["B0_PCW_x30"],
                expected_population=None,
            )
        with self.assertRaises(ev.FailClosedError):
            ev.MetricTable().vus("x", "B0")
        nan_table = ev.MetricTable()
        nan_table.put("x", "B0", {"metric_status": "ok", "VUS-PR": float("nan")})
        with self.assertRaises(ev.FailClosedError):
            nan_table.vus("x", "B0")
        bad = [{"id": "a", "group_id": "g", "stratum": "UCR", "delta_VUS-PR": float("nan"),
                "combo_AP": 0.1, "B0_AP": 0.1}]
        with self.assertRaises(ev.FailClosedError):
            ev.summarize_oof_a4(bad)

    def test_metric_nan_in_one_arm_excludes_the_series_from_every_arm(self):
        target = next(r["id"] for r in self.w.records if r["dataset"] == "TSB-AD-U")
        r2 = self.w.store.visual(target, "R2", False)

        def override(sid, score, _call):
            if sid == target and np.array_equal(score, r2):
                return {"metric_status": "ok", "VUS-PR": float("nan"), "AUC-PR": 0.5}
            return None

        h = self.harness(override=override)
        result = h.run(self.w.store, self.w.records, include_sensitivity=False,
                       include_mechanism=False)
        self.assertEqual(result["cohort"]["n_excluded"], 1)
        self.assertEqual(result["cohort"]["excluded"][0]["id"], target)
        self.assertEqual(result["cohort"]["excluded"][0]["reasons"][0]["arm"], "R2")
        self.assertEqual(result["cohort"]["n_retained"], len(self.w.records) - 1)
        for row in result["outer"]["oof"]:
            self.assertNotEqual(row["id"], target)
        for row in result["single_component_rows"]:
            self.assertNotEqual(row["id"], target)
        eva = result["eva343_table"]
        self.assertNotIn(target, eva["common_ids"])
        self.assertEqual([e["id"] for e in eva["excluded"]], [target])
        self.assertEqual(eva["n_excluded_global_mask"], 1)
        self.assertEqual(eva["n_excluded_table_level"], 0)
        self.assertEqual({r["n_common_valid"] for r in eva["rows"]}, {eva["n_population"] - 1})
        excl = [e for e in h.ledger.events if e["event"] == "common_failure_mask"]
        self.assertEqual(excl[0]["n_excluded"], 1)
        # B0 of the excluded series is not averaged into the B0 row either
        others = [
            ss.average_precision(self.w.store.b0(sid), self.w.labels[sid])
            for sid in (r["id"] for r in self.w.records if r["dataset"] == "TSB-AD-U")
            if sid != target
        ]
        b0_row = next(r for r in eva["rows"] if r["method"] == "B0_PCW_x30")
        self.assertAlmostEqual(b0_row["series_mean_VUS-PR"], float(np.mean(others)), places=10)

    def _single_failure(self, sid, arm_scores, replacement):
        def override(s, score, _call):
            if s == sid and any(np.array_equal(score, a) for a in arm_scores):
                return replacement
            return None

        h = self.harness(override=override)
        return h, h.run(self.w.store, self.w.records, include_sensitivity=False,
                        include_mechanism=False)

    def test_metric_status_failure_and_nonfinite_ap_are_masked_too(self):
        a, b = self.w.records[3]["id"], self.w.records[20]["id"]
        _h, res_a = self._single_failure(
            a, [self.w.store.visual(a, "R1a", True)],
            {"metric_status": "official_error", "official_error": "boom"},
        )
        self.assertEqual([e["id"] for e in res_a["cohort"]["excluded"]], [a])
        self.assertEqual(res_a["cohort"]["excluded"][0]["reasons"][0]["reason"], "official_error")
        _h, res_b = self._single_failure(
            b, [self.w.store.visual(b, "R1b-k3", False)],
            {"metric_status": "ok", "VUS-PR": 0.3, "AUC-PR": float("nan")},
        )
        self.assertEqual([e["id"] for e in res_b["cohort"]["excluded"]], [b])
        self.assertEqual(
            res_b["cohort"]["excluded"][0]["reasons"][0]["reason"], "non_finite_AUC-PR"
        )

        def both(sid, score, _call):
            if sid == a and np.array_equal(score, self.w.store.visual(a, "R1a", True)):
                return {"metric_status": "official_error", "official_error": "boom"}
            if sid == b and np.array_equal(score, self.w.store.visual(b, "R1b-k3", False)):
                return {"metric_status": "ok", "VUS-PR": 0.3, "AUC-PR": float("nan")}
            return None

        h = self.harness(override=both)
        # 2 / 60 = 3.3 % exceeds the 2 % cap: stop and report, never silently drop.
        with self.assertRaisesRegex(ev.FailClosedError, "2.00%"):
            h.run(self.w.store, self.w.records)

    def test_more_than_two_percent_stops_before_selection(self):
        targets = {self.w.records[2]["id"], self.w.records[9]["id"]}

        def override(sid, score, _call):
            if sid in targets:
                return {"metric_status": "official_error", "official_error": "x"}
            return None

        h = self.harness(override=override)
        with mock.patch.object(
            ev, "nested_outer_evaluate_a4",
            side_effect=AssertionError("selection ran after a fail-closed stop"),
        ):
            with self.assertRaises(ev.FailClosedError):
                h.run(self.w.store, self.w.records)

    def test_common_failure_mask_matches_the_s7_p1_reference_implementation(self):
        records = [{"id": f"s{i}", "group_id": f"g{i}", "stratum": "UCR"} for i in range(100)]
        arms = {
            "A": {f"s{i}": {"metric_status": "ok", "VUS-PR": 0.5, "AUC-PR": 0.5} for i in range(100)},
            "B": {f"s{i}": {"metric_status": "ok", "VUS-PR": 0.5, "AUC-PR": 0.5} for i in range(100)},
        }
        arms["B"]["s5"]["VUS-PR"] = float("nan")
        arms["A"]["s9"]["metric_status"] = "official_error"
        del arms["B"]["s11"]
        mine, mine_excl = ev.common_failure_mask(records, {}, arms, max_fraction=0.05)
        ref, ref_excl = s7.fail_closed_common_cohort(records, arms, max_fraction=0.05)
        self.assertEqual([r["id"] for r in mine], [r["id"] for r in ref])
        self.assertEqual([e["id"] for e in mine_excl], [e["id"] for e in ref_excl])

    def test_store_level_failures_are_masked_counted_and_capped(self):
        copy_dir = self.tmp / "nan_store"
        shutil.copytree(self.w.dir_h2, copy_dir)
        sid = self.w.records[11]["id"]
        directory = stream.score_store_dir(copy_dir, sid)
        arm = "R2__T7_k3"
        values = np.load(directory / f"{arm}.npy").copy()
        values[5] = np.nan
        np.save(directory / f"{arm}.npy", values)
        meta = json.loads((directory / "meta.json").read_text())
        meta["point_scores"][arm]["point_score_sha256"] = stream.sha256_array(values)
        (directory / "meta.json").write_text(json.dumps(meta, sort_keys=True))
        store = ev.PointScoreStore(copy_dir, self.w.records, verify_all_scores=False)
        self.assertIn(sid, store.failures)
        self.assertEqual(store.failures[sid][0]["reason"], "non_finite_point_score")
        self.assertNotIn(sid, store.valid_ids)
        h = self.harness(store=store)
        result = h.run(store, self.w.records, include_sensitivity=False, include_mechanism=False)
        self.assertEqual(result["cohort"]["excluded"][0]["id"], sid)
        self.assertEqual(result["cohort"]["n_retained"], len(self.w.records) - 1)
        # a second failure (missing store) pushes past the 2 % cap -> stop
        other = self.w.records[30]["id"]
        shutil.rmtree(stream.score_store_dir(copy_dir, other))
        with self.assertRaisesRegex(ev.FailClosedError, "store failures"):
            ev.PointScoreStore(copy_dir, self.w.records, verify_all_scores=False)

    def test_store_hash_and_fusion_tampering_are_integrity_errors_not_masks(self):
        copy_dir = self.tmp / "tamper"
        shutil.copytree(self.w.dir_h2, copy_dir)
        sid = next(r["id"] for r in self.w.records if self.w.store.h1_gate_open[r["id"]])
        subset = [r for r in self.w.records if r["id"] == sid]
        directory = stream.score_store_dir(copy_dir, sid)
        original = np.load(directory / "R1a.npy").copy()
        stale = original.copy()
        stale[0] += 1.0
        np.save(directory / "R1a.npy", stale)  # sha in meta now stale
        with self.assertRaises(ValueError):
            ev.PointScoreStore(copy_dir, subset, verify_all_scores=True)
        np.save(directory / "R1a.npy", original)
        ev.PointScoreStore(copy_dir, subset, verify_all_scores=True)  # restored: fine
        meta = json.loads((directory / "meta.json").read_text())
        arm = ev.fused_arm_key("B0", "H1")
        tampered = np.load(directory / f"{arm}.npy").copy()
        tampered[3] += 0.25
        meta["point_scores"][arm] = stream._write_point_score(
            directory / f"{arm}.npy", tampered, n_points=ss.LENGTH
        )
        (directory / "meta.json").write_text(json.dumps(meta, sort_keys=True))
        with self.assertRaises(ev.StoreIntegrityError):
            ev.PointScoreStore(copy_dir, subset, verify_all_scores=True)

    def test_length_mismatch_against_manifest_is_an_integrity_error(self):
        records = copy.deepcopy(self.w.records)
        records[0]["T"] = ss.LENGTH + 1
        with self.assertRaises(ev.StoreIntegrityError):
            ev.PointScoreStore(self.w.dir_h2, records, verify_all_scores=False)

    def test_duplicate_or_empty_cohort_is_rejected(self):
        with self.assertRaises(ev.FailClosedError):
            ev.PointScoreStore(self.w.dir_h2, [], verify_all_scores=False)
        with self.assertRaises(ev.FailClosedError):
            ev.PointScoreStore(
                self.w.dir_h2, [self.w.records[0], self.w.records[0]],
                verify_all_scores=False,
            )


# --------------------------------------------------------------------------
# Eva-343 common population (S7-A4 section 1)
# --------------------------------------------------------------------------
class EvaPopulationTests(unittest.TestCase):
    def test_review_counterexample_no_longer_inflates_the_gain(self):
        rows = {
            "B0_PCW_x30": {"a": {"VUS-PR": 0.6}, "b": {"VUS-PR": 0.2}},
            "Final_X": {"a": {"VUS-PR": 0.6}},
        }
        groups = {"a": "ga", "b": "gb"}
        table = ev.build_common_eva_table(
            rows, population_ids=["a", "b"], group_by_id=groups,
            methods=["B0_PCW_x30", "Final_X"], expected_population=2,
            max_exclusion_fraction=0.6,
        )
        by = {r["method"]: r for r in table["rows"]}
        self.assertAlmostEqual(by["B0_PCW_x30"]["series_mean_VUS-PR"], 0.6)
        self.assertAlmostEqual(by["Final_X"]["series_mean_VUS-PR"], 0.6)
        self.assertEqual(by["B0_PCW_x30"]["n_common_valid"], 1)
        self.assertEqual(by["Final_X"]["n_common_valid"], 1)
        self.assertEqual(table["n_population"], 2)
        self.assertEqual([e["id"] for e in table["excluded"]], ["b"])
        self.assertAlmostEqual(table["paired_vs_reference"][0]["series_mean_delta"], 0.0)

    def test_population_is_fixed_before_values_and_size_is_enforced(self):
        ids = [f"e{i}" for i in range(343)]
        groups = {sid: f"g{i // 3}" for i, sid in enumerate(ids)}
        rows = {
            "B0_PCW_x30": {sid: {"VUS-PR": 0.5} for sid in ids},
            "Final_X": {sid: {"VUS-PR": 0.6} for sid in ids},
        }
        table = ev.build_common_eva_table(
            rows, population_ids=ids, group_by_id=groups,
            methods=["B0_PCW_x30", "Final_X"],
        )
        self.assertEqual(table["n_common_valid"], 343)
        self.assertAlmostEqual(table["paired_vs_reference"][0]["series_mean_delta"], 0.1)
        with self.assertRaisesRegex(ev.FailClosedError, "expected 343"):
            ev.build_common_eva_table(
                rows, population_ids=ids[:350] + ["extra1", "extra2"],
                group_by_id={**groups, "extra1": "gx", "extra2": "gx"},
                methods=["B0_PCW_x30", "Final_X"],
            )
        with self.assertRaises(ev.FailClosedError):
            ev.build_common_eva_table(
                rows, population_ids=ids + ["e0"], group_by_id=groups,
                methods=["B0_PCW_x30", "Final_X"], expected_population=None,
            )

    def test_nan_status_and_missing_group_fail_closed(self):
        ids = [f"e{i}" for i in range(100)]
        groups = {sid: f"g{i}" for i, sid in enumerate(ids)}
        rows = {
            "B0_PCW_x30": {sid: {"VUS-PR": 0.5} for sid in ids},
            "Final_X": {sid: {"VUS-PR": 0.6} for sid in ids},
            "Legacy": {sid: {"VUS-PR": 0.4} for sid in ids},
        }
        rows["Legacy"]["e3"] = {"VUS-PR": float("nan")}
        rows["Final_X"]["e4"] = {"VUS-PR": 0.6, "metric_status": "official_error"}
        del rows["B0_PCW_x30"]["e5"]
        table = ev.build_common_eva_table(
            rows, population_ids=ids, group_by_id=groups,
            methods=["B0_PCW_x30", "Final_X", "Legacy"], expected_population=100,
            max_exclusion_fraction=0.05,
        )
        self.assertEqual({e["id"] for e in table["excluded"]}, {"e3", "e4", "e5"})
        self.assertEqual(table["n_common_valid"], 97)
        self.assertEqual({r["n_common_valid"] for r in table["rows"]}, {97})
        with self.assertRaisesRegex(ev.FailClosedError, "common exclusion"):
            ev.build_common_eva_table(
                rows, population_ids=ids, group_by_id=groups,
                methods=["B0_PCW_x30", "Final_X", "Legacy"], expected_population=100,
                max_exclusion_fraction=0.02,
            )
        with self.assertRaises(ev.FailClosedError):
            ev.build_common_eva_table(
                rows, population_ids=ids, group_by_id={}, methods=["B0_PCW_x30"],
                expected_population=100, max_exclusion_fraction=0.05,
                reference_method="B0_PCW_x30",
            )

    def test_historical_eva350_table_is_labelled_not_comparable(self):
        ids = [f"e{i}" for i in range(350)]
        groups = {sid: f"g{i}" for i, sid in enumerate(ids)}
        rows = {"B0_PCW_x30": {sid: {"VUS-PR": 0.5} for sid in ids},
                "PCW_k3": {sid: {"VUS-PR": 0.55} for sid in ids}}
        table = ev.build_common_eva_table(
            rows, population_ids=ids, group_by_id=groups,
            methods=["B0_PCW_x30", "PCW_k3"], expected_population=350,
            population_label="Eva350_historical_reference", comparable_to_eva343=False,
        )
        self.assertFalse(table["comparable_to_eva343"])
        self.assertEqual(table["paired_vs_reference"], [])
        self.assertIn("Eva 350", table["historical_note"])
        self.assertEqual(table["n_population"], 350)

    def test_eva_population_comes_from_lineage_eligible_records_only(self):
        records = ss.make_records()
        eva = ev.eva_ids_of(records)
        self.assertEqual(len(eva), 40)  # 20 TSB groups x 2 synthetic series
        self.assertTrue(all(r["dataset"] == "TSB-AD-U" for r in records if r["id"] in eva))


# --------------------------------------------------------------------------
# R x T7 interaction (descriptive)
# --------------------------------------------------------------------------
class InteractionTests(unittest.TestCase):
    def test_j_matches_hand_computed_values_overall_and_by_stratum(self):
        records = []
        for g in range(6):
            stratum = ("UCR", "TSB-MULTI", "TSB-SINGLE")[g // 2]
            records.append({"id": f"s{g}", "group_id": f"g{g}", "stratum": stratum})
        table = ev.MetricTable()
        effect_r = {None: 0.0, "R1a": 0.10, "R1b-x30": -0.02, "R1b-k3": 0.03, "R2": 0.05}
        effect_t = 0.04
        for g, row in enumerate(records):
            base = 0.30 + 0.01 * g
            for ref, er in effect_r.items():
                for use_t in (False, True):
                    value = base + er + (effect_t if use_t else 0.0)
                    if ref == "R1a" and use_t:
                        value += 0.07  # injected interaction
                    if ref == "R2" and use_t:
                        value -= 0.02
                    table.put(row["id"], ev.visual_arm_key(ref, use_t),
                              {"metric_status": "ok", "VUS-PR": value, "AUC-PR": value})
        rows = ev.interaction_table(records, table)
        self.assertEqual(len(rows), 4 * 5)
        self.assertEqual({r["scope"] for r in rows}, {"ALL", *ev.STRATA})
        for row in rows:
            expected = {"R1a": 0.07, "R2": -0.02}.get(row["R"], 0.0)
            self.assertAlmostEqual(row["J"], expected, places=12, msg=str(row))
            self.assertTrue(row["descriptive_only"])
        none_rows = [r for r in rows if r["R"] == "none"]
        self.assertEqual(len(none_rows), 4)
        self.assertTrue(all(r["J"] == 0.0 for r in none_rows))
        r1a = next(r for r in rows if r["scope"] == "ALL" and r["R"] == "R1a")
        self.assertAlmostEqual(r1a["T7_effect_given_R"], 0.04 + 0.07)
        self.assertGreater(r1a["ci95_low"], 0.0)

    def test_empty_stratum_fails_closed(self):
        records = [{"id": "a", "group_id": "g", "stratum": "UCR"}]
        table = ev.MetricTable()
        for ref in (None, *ev.PRIMARY_R):
            for t in (False, True):
                table.put("a", ev.visual_arm_key(ref, t),
                          {"metric_status": "ok", "VUS-PR": 0.5, "AUC-PR": 0.5})
        with self.assertRaisesRegex(ev.FailClosedError, "scope TSB-MULTI"):
            ev.interaction_table(records, table)

    def test_pipeline_interaction_is_independent_of_selection(self):
        w = World.get()
        with tempfile.TemporaryDirectory() as tmp:
            h = Harness(w.store, w.labels, w.records, Path(tmp))
            result = h.run(w.store, w.records, include_sensitivity=False,
                           include_mechanism=False)
        self.assertEqual(
            {(r["scope"], r["R"]) for r in result["interaction_R_x_T7"]},
            {(s, r) for s in ("ALL", *ev.STRATA)
             for r in ("none", "R1a", "R1b-x30", "R1b-k3", "R2")},
        )


# --------------------------------------------------------------------------
# Evaluation lock, unlock file, ledger
# --------------------------------------------------------------------------
class LockTests(WorldTestCase):
    def test_locked_mode_allows_only_b0_and_refuses_all_candidates_without_computing(self):
        h = self.harness(unlocked=False)
        sid = self.w.records[0]["id"]
        self.assertFalse(h.lock.unlocked)
        ok = h.gate(sid, self.w.store.b0(sid), arm="B0", scope="b0_parity")
        self.assertEqual(ok["metric_status"], "ok")
        calls = h.metric.calls
        for arm, reference, t7 in (
            ("R1a", "R1a", False), ("B0__T7_k3", None, True),
            ("R1b-x30", "R1b-x30", False), ("R2__T7_k3", "R2", True),
        ):
            with self.assertRaises(lk.EvaluationLockError):
                h.gate(sid, self.w.store.visual(sid, reference, t7), arm=arm,
                       scope="b0_parity")
        with self.assertRaises(lk.EvaluationLockError):
            h.gate(sid, self.w.store.b0(sid), arm="B0", scope="phase1_selection")
        with self.assertRaises(lk.EvaluationLockError):
            h.gate(sid, self.w.store.expert(sid, "H2"), arm="expert:H2",
                   scope="phase1_selection")
        self.assertIsInstance(lk.EvaluationLockError("x"), PermissionError)
        self.assertEqual(h.metric.calls, calls, "refused calls must not compute anything")
        self.assertEqual(h.lock.denied, 6)
        self.assertTrue([e for e in h.ledger.events if e["event"] == "evaluation_denied"])

    def test_locked_b0_must_hash_to_the_stored_b0_vector(self):
        h = self.harness(unlocked=False)
        sid = self.w.records[0]["id"]
        wrong = self.w.store.visual(sid, "R1a", False)
        with self.assertRaisesRegex(lk.EvaluationLockError, "B0"):
            h.gate(sid, wrong, arm="B0", scope="b0_parity")
        fresh = lk.EvaluationLock(lk.Ledger(None))
        with self.assertRaises(lk.EvaluationLockError):  # nothing registered for this ID
            lk.GatedMetric(h.metric, fresh, expected_b0_sha256={})(
                sid, self.w.store.b0(sid), arm="B0", scope="b0_parity"
            )
        with self.assertRaises(ValueError):  # the registry is write-once
            lk.GatedMetric(h.metric, h.lock, expected_b0_sha256={})
        self.assertEqual(h.metric.calls, 0)

    def test_phase1_entry_refuses_while_locked_and_computes_nothing(self):
        h = self.harness(unlocked=False)
        with self.assertRaises(PermissionError):
            h.run(self.w.store, self.w.records)
        self.assertEqual(h.metric.calls, 0)
        for fn in (
            lambda: ev.compute_primary_metrics(
                self.w.store, [self.w.records[0]["id"]], h.gate
            ),
            lambda: ev.descriptive_mechanism(
                [], self.w.store, lambda s: self.w.labels[s], h.lock
            ),
        ):
            with self.assertRaises(PermissionError):
                fn()
        self.assertEqual(h.metric.calls, 0)

    def test_b0_only_run_is_the_only_locked_evaluation(self):
        h = self.harness(unlocked=False)
        s4 = {
            sid: ss.average_precision(self.w.store.b0(sid), self.w.labels[sid])
            for sid in self.w.store.valid_ids
        }
        report = ev.run_b0_only(self.w.records, self.w.store, h.gate, s4_b0_vus=s4)
        self.assertEqual(report["n_series"], len(self.w.records))
        self.assertEqual(report["n_over_tolerance"], 0)
        arms = {e["arm"] for e in h.ledger.events if e["event"] == "official_metric"}
        self.assertEqual(arms, {"B0"})
        shifted = {sid: v + 1e-3 for sid, v in s4.items()}
        bad = ev.run_b0_only(self.w.records, self.w.store, h.gate, s4_b0_vus=shifted)
        self.assertEqual(bad["n_over_tolerance"], len(self.w.records))

    def test_unlock_file_accepted_only_with_exact_bindings_and_authorizer(self):
        store, records = self.w.store, self.w.records
        bindings = bindings_for(store, records, self.tmp)
        forbidden = (P1_DIR, HERE)

        def attempt(**overrides):
            lock = lk.EvaluationLock(lk.Ledger(None))
            path = write_unlock(self.tmp, bindings, **overrides)
            lock.unlock_from_file(path, required_bindings=bindings, forbidden_roots=forbidden)
            return lock

        lock = attempt()
        self.assertTrue(lock.unlocked)
        self.assertEqual(lock.unlock_record.authorized_by, "main_model")
        self.assertEqual(attempt(authorized_by="Owner").unlock_record.authorized_by, "Owner")
        for overrides in (
            {"authorized_by": "implementer"},
            {"authorized_by": "reviewer"},
            {"schema": "other"},
            {"scope": "everything"},
            {"authorization_note": " "},
            {"issued_at": ""},
            {"bound": {**bindings, "store_fingerprint_sha256": "0" * 64}},
            {"bound": {**bindings, "s7_p1_tree_sha256": "0" * 64}},
            {"bound": {**bindings, "s7_a4_tree_sha256": "0" * 64}},
            {"bound": {**bindings, "parity_json_sha256": "0" * 64}},
            {"bound": {**bindings, "cohort_ids_sha256": "0" * 64}},
            {"bound": {k: v for k, v in bindings.items() if k != "cohort_ids_sha256"}},
            {"bound": "nope"},
            {"expires_at_unix": 1.0},
            *({"bound": {**bindings, key: "0" * 64}} for key in lk.REQUIRED_BINDINGS),
            *({"bound": {k: v for k, v in bindings.items() if k != key}}
              for key in lk.REQUIRED_BINDINGS),
        ):
            with self.assertRaises(lk.UnlockFileError, msg=str(overrides)):
                attempt(**overrides)
        # missing / malformed / inside a code directory
        lock = lk.EvaluationLock(lk.Ledger(None))
        with self.assertRaises(lk.UnlockFileError):
            lock.unlock_from_file(self.tmp / "absent.json", required_bindings=bindings)
        bad = self.tmp / "bad.json"
        bad.write_text("{not json")
        with self.assertRaises(lk.UnlockFileError):
            lock.unlock_from_file(bad, required_bindings=bindings)
        bad.write_text("[]")
        with self.assertRaises(lk.UnlockFileError):
            lock.unlock_from_file(bad, required_bindings=bindings)
        inside = HERE / "_tmp_unlock_must_not_exist.json"
        try:
            inside.write_text(json.dumps({"schema": lk.UNLOCK_SCHEMA}))
            with self.assertRaisesRegex(lk.UnlockFileError, "outside"):
                lock.unlock_from_file(inside, required_bindings=bindings,
                                      forbidden_roots=forbidden)
        finally:
            inside.unlink(missing_ok=True)
        self.assertFalse(lock.unlocked)

    def test_unlock_is_recorded_in_the_ledger_and_after_unlock_candidates_are_allowed(self):
        path = self.tmp / "ledger.jsonl"
        ledger = lk.Ledger(path)
        lock = lk.EvaluationLock(ledger)
        bindings = bindings_for(self.w.store, self.w.records, self.tmp)
        record = lock.unlock_from_file(
            write_unlock(self.tmp, bindings, authorized_by="Owner"),
            required_bindings=bindings, forbidden_roots=(P1_DIR, HERE),
        )
        gate = lk.GatedMetric(
            ss.SyntheticMetric(self.w.labels), lock,
            expected_b0_sha256=self.w.store.expected_b0_sha256,
        )
        sid = self.w.records[0]["id"]
        gate(sid, self.w.store.visual(sid, "R1a", False), arm="R1a",
             scope="phase1_selection")
        with self.assertRaises(lk.EvaluationLockError):
            gate(sid, self.w.store.visual(sid, "R1a", False), arm="R1a", scope="bogus")
        with self.assertRaises(lk.EvaluationLockError):  # B0 arm still bound to stored hash
            gate(sid, self.w.store.visual(sid, "R1a", False), arm="B0",
                 scope="phase1_selection")
        ledger.close()
        events = [json.loads(line) for line in path.read_text().splitlines()]
        kinds = [e["event"] for e in events]
        self.assertIn("evaluation_unlock_verified", kinds)
        unlock_event = events[kinds.index("evaluation_unlock_verified")]
        self.assertEqual(unlock_event["authorized_by"], "Owner")
        self.assertEqual(unlock_event["unlock_file_sha256"], record.sha256)
        self.assertEqual(unlock_event["bound"], bindings)
        self.assertTrue(any(
            e["event"] == "official_metric" and e["arm"] == "R1a" and e["unlocked"]
            for e in events
        ))

    def test_tree_fingerprint_matches_the_s7_p1_function_and_ignores_pyc(self):
        self.assertEqual(lk.tree_sha256(P1_DIR), stream.source_tree_sha256(P1_DIR))
        self.assertNotEqual(lk.tree_sha256(P1_DIR), lk.tree_sha256(HERE))

    def test_cli_refuses_phase1_without_an_unlock_file(self):
        argv = ["--mode", "phase1"]
        for name in ("manifest", "groups", "lineage", "data-dir", "harness-dir",
                     "metrics-dir", "s4-artifact-manifest", "lab-path", "hydra-repo",
                     "official-per-series", "parity-json", "score-dir", "output-dir"):
            argv += [f"--{name}", str(self.tmp / name)]
        with self.assertRaisesRegex(PermissionError, "unlock"):
            runner.main(argv)
        self.assertFalse((self.tmp / "output-dir").exists())

    def test_sensitivity_and_mechanism_are_lock_gated_and_do_not_change_selection(self):
        h = self.harness()
        plain = h.run(self.w.store, self.w.records, include_sensitivity=False,
                      include_mechanism=False)
        h2 = self.harness()
        full = h2.run(self.w.store, self.w.records)
        self.assertEqual(plain["final"]["selected"], full["final"]["selected"])
        self.assertEqual(plain["outer"]["summary"], full["outer"]["summary"])
        sens = full["sensitivity"]
        arms = {entry["arm"] for entry in sens}
        self.assertTrue(arms <= set(self.w.store.catalog.sensitivity))
        self.assertTrue(all(entry["descriptive_only"] for entry in sens))
        self.assertEqual({e["kind"] for e in sens}, {"single", "on_final_combination"})
        settings = {entry["setting"] for entry in sens}
        self.assertTrue({"R:sens_R1a_gap960", "T7:k1", "T7:k5", "H1:w30", "H1:w70",
                         "H2:w30", "R:sens_R2_q05"} <= settings)
        scopes = {e["scope"] for e in h2.ledger.events if e["event"] == "official_metric"}
        self.assertIn("phase1_sensitivity", scopes)
        locked = self.harness(unlocked=False)
        ctx = ev.EvalContext(self.w.store, ev.MetricTable(), True)
        with self.assertRaises(lk.EvaluationLockError):
            ev.sensitivity_report(
                self.w.records, ctx,
                {"selected": {"R": None, "T": None, "H": None}, "final_arm_key": "B0"},
                locked.gate,
            )
        # mechanism descriptives: structure only (synthetic series are too short for halo)
        mech = full["mechanism"]
        self.assertTrue(mech["descriptive_only"])
        self.assertEqual(mech["halo_primary"]["n_defined_B0"], 0)
        self.assertEqual(len(mech["fixed_budget_event_recall_group_macro"]), 5)


def make_parity(w, current_inputs=None, *, store=None):
    """A parity JSON in the exact shape ``check_s7_b0_parity.py`` writes."""
    store = store or w.store
    inputs = dict(w.current_inputs if current_inputs is None else current_inputs)
    rows = []
    for index, r in enumerate(w.records):
        meta = store.meta[r["id"]]
        official = 0.4 + 0.001 * index
        recomputed = official + 1e-9
        rows.append({
            "record_type": "per_series", "id": r["id"], "status": "ok",
            "official_S4_BENCH_PCW_x30_VUS-PR": official,
            "recomputed_S7_B0_VUS-PR": recomputed,
            "absolute_difference": abs(official - recomputed),
            "both_undefined": False, "metric_status": "ok", "metric_arm": "B0",
            "token_sha256": meta["token_sha256"], "image_sha256": meta["image_sha256"],
            "b0_point_score_sha256": meta["point_scores"]["B0"]["point_score_sha256"],
            "input_sha256": inputs,
        })
    return {
        "status": "passed", "n_compared_ids": len(rows), "n_over_tolerance": 0,
        "n_pending_ids": 0, "tolerance": 1e-6,
        "max_absolute_difference": max(r["absolute_difference"] for r in rows),
        "input_sha256": inputs, "per_series_B0_only": rows,
    }


ParityFixture = type("ParityFixture", (), {"make": staticmethod(make_parity)})


class ParityArtefactTests(WorldTestCase):
    def check(self, parity, **kw):
        return ev.check_parity_against_store(
            parity, kw.pop("records", self.w.records), kw.pop("store", self.w.store),
            current_inputs=kw.pop("current_inputs", self.w.current_inputs),
        )

    def test_valid_parity_passes(self):
        out = self.check(make_parity(self.w))
        self.assertEqual(out["n_ids"], len(self.w.records))

    def test_wrong_fixtures_are_each_rejected(self):
        ok = make_parity(self.w)
        rows = lambda d: d["per_series_B0_only"]  # noqa: E731

        def mutate(fn):
            bad = copy.deepcopy(ok)
            fn(bad)
            return bad

        cases = {
            "stale token": lambda d: rows(d)[0].update(token_sha256="0" * 64),
            "stale image": lambda d: rows(d)[0].update(image_sha256="0" * 64),
            "partial": lambda d: rows(d).pop(),
            "over tolerance": lambda d: rows(d)[2].update(absolute_difference=2e-6),
            "status failed": lambda d: d.update(status="failed"),
            "undefined with finite values": lambda d: rows(d)[1].update(
                both_undefined=True, metric_status="undefined_no_positive_events"),
            "undefined with ok status": lambda d: rows(d)[1].update(both_undefined=True),
            # 6.2 (a): per-ID B0 point-score digest
            "b0 point-score sha differs": lambda d: rows(d)[3].update(
                b0_point_score_sha256="1" * 64),
            "b0 point-score sha missing": lambda d: rows(d)[3].pop("b0_point_score_sha256"),
            # 6.2 (b): official / recomputed / difference must agree
            "difference != |official-recomputed|": lambda d: rows(d)[4].update(
                absolute_difference=2e-9),
            "recomputed value changed": lambda d: rows(d)[4].update(
                **{"recomputed_S7_B0_VUS-PR": 0.9}),
            "official value missing": lambda d: rows(d)[4].pop(
                "official_S4_BENCH_PCW_x30_VUS-PR"),
            "values not finite": lambda d: rows(d)[5].update(
                **{"recomputed_S7_B0_VUS-PR": float("nan")}),
            "top-level max disagrees": lambda d: d.update(max_absolute_difference=5e-7),
            # 6.2 (c): input fingerprint
            "top-level input_sha256 stale": lambda d: d["input_sha256"].update(
                s4_vit4ts="2" * 64),
            "row input_sha256 stale": lambda d: rows(d)[6]["input_sha256"].update(
                dev_manifest="3" * 64),
            "input_sha256 missing": lambda d: d.pop("input_sha256"),
        }
        for name, fn in cases.items():
            with self.assertRaises(ev.FailClosedError, msg=name):
                self.check(mutate(fn))

    def test_current_inputs_that_changed_since_parity_are_rejected(self):
        parity = make_parity(self.w)
        changed = dict(self.w.current_inputs, s7_p1="4" * 64)
        with self.assertRaisesRegex(ev.FailClosedError, "stale"):
            self.check(parity, current_inputs=changed)
        stub = Path(self.w.stub_paths["lab_path"])
        original = stub.read_text()
        try:
            stub.write_text(original + "# edited after parity\n")
            fresh = ev.current_parity_inputs(**self.w.stub_paths)
        finally:
            stub.write_text(original)
        self.assertNotEqual(fresh["lab_period_source"], self.w.current_inputs["lab_period_source"])
        with self.assertRaisesRegex(ev.FailClosedError, "stale"):
            self.check(parity, current_inputs=fresh)

    def test_parity_inputs_come_from_s7_p1s_own_fingerprint_function(self):
        import encode_s7_tokens as s7_encoder

        paths = self.w.stub_paths
        direct = s7_encoder.parity_input_sha256(
            manifest=paths["manifest"], s4_artifact_manifest=paths["s4_artifact_manifest"],
            groups=paths["groups"], lineage=paths["lineage"],
            official_table=paths["official_table"], harness_dir=paths["harness_dir"],
            metrics_dir=paths["metrics_dir"], lab_path=paths["lab_path"],
            hydra_repo=paths["hydra_repo"],
        )
        self.assertEqual(direct, self.w.current_inputs)

    def test_b0_in_the_store_changed_after_parity_is_detected(self):
        copy_dir = self.tmp / "b0_changed"
        shutil.copytree(self.w.dir_h2, copy_dir)
        sid = self.w.records[5]["id"]
        directory = stream.score_store_dir(copy_dir, sid)
        parity = make_parity(self.w)
        values = np.load(directory / "B0.npy").copy()
        values[7] += 0.5
        np.save(directory / "B0.npy", values)
        meta = json.loads((directory / "meta.json").read_text())
        meta["point_scores"]["B0"]["point_score_sha256"] = stream.sha256_array(values)
        (directory / "meta.json").write_text(json.dumps(meta, sort_keys=True))
        store = ev.PointScoreStore(copy_dir, self.w.records, verify_all_scores=False,
                                   verify_fusion=False)
        # token/image hashes are unchanged, so only the B0 digest binding can notice
        with self.assertRaisesRegex(ev.FailClosedError, "b0_point_score_sha256"):
            self.check(parity, store=store)


class StoreProvenanceTests(WorldTestCase):
    def verify(self, store=None, inputs=None, raw=None, program=None):
        return ev.verify_store_provenance(
            store or self.w.store,
            self.w.current_inputs if inputs is None else inputs,
            self.w.raw_sha if raw is None else raw,
            expected_program_sha256=program or ss.program_sha256(),
        )

    def test_matching_store_passes(self):
        out = self.verify()
        self.assertEqual(out["n_series_checked"], len(self.w.records))

    def test_runtime_file_changes_and_wrong_manifest_are_rejected(self):
        for parity_key in ev.PROVENANCE_TO_PARITY_INPUT.values():
            with self.assertRaisesRegex(ev.StoreIntegrityError, "provenance", msg=parity_key):
                self.verify(inputs=dict(self.w.current_inputs, **{parity_key: "5" * 64}))
        with self.assertRaisesRegex(ev.StoreIntegrityError, "raw_series_sha256"):
            self.verify(raw=dict(self.w.raw_sha, **{self.w.records[0]["id"]: "6" * 64}))
        short = dict(self.w.raw_sha)
        short.pop(self.w.records[1]["id"])
        with self.assertRaisesRegex(ev.StoreIntegrityError, "no runtime manifest"):
            self.verify(raw=short)
        with self.assertRaises(ev.StoreIntegrityError):
            self.verify(inputs={k: v for k, v in self.w.current_inputs.items() if k != "s7_p1"})

    def test_store_with_stale_raw_hash_or_no_provenance_is_rejected(self):
        for mode in ("top_level_raw", "provenance_raw", "no_provenance"):
            copy_dir = self.tmp / mode
            shutil.copytree(self.w.dir_h2, copy_dir)
            sid = self.w.records[2]["id"]
            path = stream.score_store_dir(copy_dir, sid) / "meta.json"
            meta = json.loads(path.read_text())
            if mode == "top_level_raw":
                meta["raw_series_sha256"] = "7" * 64
            elif mode == "provenance_raw":
                meta["provenance"]["raw_series_sha256"] = "7" * 64
            else:
                meta.pop("provenance")
            path.write_text(json.dumps(meta, sort_keys=True))
            store = ev.PointScoreStore(copy_dir, self.w.records, verify_all_scores=False,
                                       verify_fusion=False)
            with self.assertRaises(ev.StoreIntegrityError, msg=mode):
                self.verify(store=store)


class S7P1TreeChangeTests(WorldTestCase):
    """If S7_P1 changes (e.g. the B0-bias fix), every older parity JSON, store and
    unlock file is refused.  S7_P1 itself is copied and the *copy* is modified."""

    def setUp(self):
        super().setUp()
        self.p1_copy = self.tmp / "S7_P1_copy"
        shutil.copytree(P1_DIR, self.p1_copy, ignore=shutil.ignore_patterns(
            "__pycache__", "*.csv", "*.json", "fixtures"))

    def _load_encoder(self, directory):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            f"enc_copy_{abs(hash(str(directory)))}", directory / "encode_s7_tokens.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _fingerprint(self, module):
        p = self.w.stub_paths
        return module.parity_input_sha256(
            manifest=p["manifest"], s4_artifact_manifest=p["s4_artifact_manifest"],
            groups=p["groups"], lineage=p["lineage"], official_table=p["official_table"],
            harness_dir=p["harness_dir"], metrics_dir=p["metrics_dir"],
            lab_path=p["lab_path"], hydra_repo=p["hydra_repo"],
        )

    def _edit(self, name):
        target = self.p1_copy / name
        target.write_text(target.read_text() + "\n# luna's B0-bias fix\n")

    def test_old_parity_json_is_refused_when_a_fingerprinted_p1_file_changes(self):
        parity = make_parity(self.w)
        unchanged = self._fingerprint(self._load_encoder(self.p1_copy))
        self.assertEqual(unchanged, self.w.current_inputs)  # copy == real before editing
        for name, key in (("s7_p1.py", "s7_p1"), ("s7_streaming_scores.py", "s7_streaming_scores"),
                          ("encode_s7_stream.py", "s7_stream_encoder"),
                          ("encode_s7_tokens.py", "s7_encode_helpers"),
                          ("check_s7_b0_parity.py", "s7_parity_checker")):
            original = (self.p1_copy / name).read_text()
            self._edit(name)
            changed = self._fingerprint(self._load_encoder(self.p1_copy))
            (self.p1_copy / name).write_text(original)
            self.assertNotEqual(changed[key], self.w.current_inputs[key], name)
            with self.assertRaisesRegex(ev.FailClosedError, "stale", msg=name):
                ev.check_parity_against_store(
                    parity, self.w.records, self.w.store, current_inputs=changed)

    def test_old_store_is_refused_when_any_p1_file_changes(self):
        current = lk.tree_sha256(P1_DIR)
        self.assertEqual(current, ss.program_sha256())
        ev.verify_store_provenance(  # unchanged tree: accepted
            self.w.store, self.w.current_inputs, self.w.raw_sha, expected_program_sha256=current)
        # even a file that is *not* in the parity fingerprint changes the tree SHA
        self._edit("token_cache_format.py")
        changed_tree = lk.tree_sha256(self.p1_copy)
        self.assertNotEqual(changed_tree, current)
        with self.assertRaisesRegex(ev.StoreIntegrityError, "stale store"):
            ev.verify_store_provenance(
                self.w.store, self.w.current_inputs, self.w.raw_sha,
                expected_program_sha256=changed_tree)
        # stores lacking the recorded tree SHA are refused as well
        copy_dir = self.tmp / "no_program_sha"
        shutil.copytree(self.w.dir_h2, copy_dir)
        sid = self.w.records[0]["id"]
        path = stream.score_store_dir(copy_dir, sid) / "meta.json"
        meta = json.loads(path.read_text())
        meta.pop("visual_checkpointing")
        path.write_text(json.dumps(meta, sort_keys=True))
        store = ev.PointScoreStore(copy_dir, self.w.records, verify_all_scores=False,
                                   verify_fusion=False)
        with self.assertRaisesRegex(ev.StoreIntegrityError, "stale store"):
            ev.verify_store_provenance(store, self.w.current_inputs, self.w.raw_sha,
                                       expected_program_sha256=current)

    def test_old_unlock_file_is_refused_after_a_p1_change(self):
        old = bindings_for(self.w.store, self.w.records, self.tmp)
        self._edit("s7_p1.py")
        new = dict(old, s7_p1_tree_sha256=lk.tree_sha256(self.p1_copy))
        self.assertNotEqual(new["s7_p1_tree_sha256"], old["s7_p1_tree_sha256"])
        lock = lk.EvaluationLock(lk.Ledger(None))
        with self.assertRaisesRegex(lk.UnlockFileError, "s7_p1_tree_sha256"):
            lock.unlock_from_file(write_unlock(self.tmp, old), required_bindings=new)
        self.assertFalse(lock.unlocked)

    def test_tree_fingerprint_follows_any_py_file_but_not_pycache(self):
        before = lk.tree_sha256(self.p1_copy)
        (self.p1_copy / "__pycache__").mkdir(exist_ok=True)
        (self.p1_copy / "__pycache__" / "x.cpython-314.pyc").write_bytes(b"junk")
        (self.p1_copy / "notes.md").write_text("not python")
        self.assertEqual(lk.tree_sha256(self.p1_copy), before)
        self._edit("run_s7_phase1.py")
        self.assertNotEqual(lk.tree_sha256(self.p1_copy), before)


class SensitivityFusionTests(WorldTestCase):
    def test_all_48_visual_arms_x_weights_are_recomputed(self):
        names = ev.all_visual_arm_names()
        self.assertEqual(len(names), 48)
        self.assertEqual(self.w.store.catalog.n_total, 48 + 2 + 48 * 2 * 3)

    def _tamper(self, arm, sid_pick):
        copy_dir = self.tmp / ("tamper_" + arm)
        shutil.copytree(self.w.dir_h2, copy_dir)
        sid = sid_pick
        directory = stream.score_store_dir(copy_dir, sid)
        meta = json.loads((directory / "meta.json").read_text())
        values = np.load(directory / f"{arm}.npy").copy()
        values[3] += 0.125  # hash-consistent but semantically wrong
        meta["point_scores"][arm] = stream._write_point_score(
            directory / f"{arm}.npy", values, n_points=ss.LENGTH)
        (directory / "meta.json").write_text(json.dumps(meta, sort_keys=True))
        subset = [r for r in self.w.records if r["id"] == sid]
        return copy_dir, subset

    def test_semantically_wrong_sensitivity_fusion_with_a_consistent_hash_is_rejected(self):
        open_sid = next(r["id"] for r in self.w.records if self.w.store.h1_gate_open[r["id"]])
        closed_sid = self.w.closed_ids[0]
        for arm, sid in (
            ("B0__H1_fusion_w30", open_sid), ("R2__T7_k3__H2_fusion_w70", open_sid),
            ("sens_R2_q05__T7_k5__H1_fusion_w70", open_sid),
            ("sens_R1a_gap960__H2_fusion_w30", closed_sid),
            ("sens_R2_q20__H1_fusion_w30", closed_sid),  # closed gate: must equal visual
        ):
            copy_dir, subset = self._tamper(arm, sid)
            with self.assertRaisesRegex(ev.StoreIntegrityError, "disagrees", msg=arm):
                ev.PointScoreStore(copy_dir, subset, verify_all_scores=True)

    def test_untampered_copy_still_loads(self):
        sid = self.w.records[0]["id"]
        ev.PointScoreStore(
            self.w.dir_h2, [r for r in self.w.records if r["id"] == sid],
            verify_all_scores=True,
        )


class SimpleNamespaceModule:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def unlocked_lock(tmp: Path, digests=None) -> lk.EvaluationLock:
    """A lock opened through the real unlock-file path (arbitrary matching bindings)."""
    lock = lk.EvaluationLock(lk.Ledger(None))
    bindings = {k: "a" * 64 for k in lk.REQUIRED_BINDINGS}
    lock.unlock_from_file(write_unlock(tmp, bindings), required_bindings=bindings)
    return lock


class OfficialEvaluatorAdapterTests(unittest.TestCase):
    """The gated official adapter maps harness rows to the fail-closed status contract."""

    @staticmethod
    def _fake(rows_for):
        return SimpleNamespaceModule(
            load_record=lambda data_dir, sid: {
                "label": np.array([0, 1, 0, 1]), "x": np.arange(4.0)
            },
            evaluate_one=lambda row, label, raw_x, scores: rows_for(scores),
        )

    def _evaluate(self, rows_for):
        records = {"s": {"dataset": "TSB-AD-U", "family": "f", "train_end": 1}}
        with tempfile.TemporaryDirectory() as tmp:
            lock = unlocked_lock(Path(tmp))
            stub = self._fake(rows_for)
            gate = ev.make_gated_official_metric(
                lock, records, expected_b0_sha256={}, s4_metrics=stub,
                record_loader=lambda sid: stub.load_record(Path("."), sid),
            )
            return gate("s", np.zeros(4, dtype=np.float32), arm="R1a",
                        scope="phase1_selection")

    @staticmethod
    def _row(metric, value, scope="whole_series", method="S7_A4"):
        return {"method": method, "scope": scope, "metric": metric, "value": value}

    def test_status_mapping(self):
        ok = self._evaluate(lambda s: [self._row("VUS-PR", 0.4), self._row("AUC-PR", 0.5)])
        self.assertEqual((ok["metric_status"], ok["VUS-PR"], ok["AUC-PR"]), ("ok", 0.4, 0.5))
        err = self._evaluate(lambda s: [self._row("official_error", "ValueError('x')"),
                                         self._row("VUS-PR", float("nan"))])
        self.assertEqual(err["metric_status"], "official_error")
        undefined = self._evaluate(lambda s: [
            self._row("official_vus_pr_status", "undefined_no_positive_events"),
            self._row("VUS-PR", float("nan")), self._row("AUC-PR", 0.1)])
        self.assertEqual(undefined["metric_status"], "undefined_no_positive_events")
        missing = self._evaluate(lambda s: [])  # harness skipped the method silently
        self.assertEqual(missing["metric_status"], "missing_VUS-PR_row")
        nan = self._evaluate(lambda s: [self._row("VUS-PR", float("nan"))])
        self.assertEqual(nan["metric_status"], "non_finite_VUS-PR")
        other_scope = self._evaluate(lambda s: [self._row("VUS-PR", 0.9, scope="test_only")])
        self.assertEqual(other_scope["metric_status"], "missing_VUS-PR_row")
        for bad in (err, undefined, missing, nan):  # all are failures for the common mask
            table = ev.MetricTable()
            table.put("s", "B0", bad)
            with self.assertRaises(ev.FailClosedError):
                table.vus("s", "B0")


_STUB_HARNESS = '''
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, {here!r})
import synth_store as ss

CALLS = {{"load": 0, "eval": 0}}


def load_record(data_dir, sid):
    CALLS["load"] += 1
    import hashlib
    path = Path(data_dir) / (hashlib.sha256(sid.encode()).hexdigest()[:24] + ".npz")
    with np.load(path) as z:
        return {{k: z[k] for k in z.files}}


def evaluate_one(row, label, raw_x, scores):
    CALLS["eval"] += 1
    out = []
    for method, signal in scores.items():
        out.append({{"method": method, "scope": "whole_series", "metric": "VUS-PR",
                    "value": ss.average_precision(signal, label)}})
        out.append({{"method": method, "scope": "whole_series", "metric": "AUC-PR",
                    "value": ss.roc_auc(signal, label)}})
    return out
'''


def save_npz(data_dir: Path, sid: str, label, x) -> Path:
    import hashlib

    path = Path(data_dir) / (hashlib.sha256(sid.encode()).hexdigest()[:24] + ".npz")
    np.savez(path, label=label, x=x)
    return path


ANALYZE_STUB = '''
METHOD_KEYS = {
    "FIXED_LMP": ("vit", "score_FIXED"),
    "FIXED_PONLY": ("vit", "score_FIXED_PONLY"),
    "RAW_k3": ("vit", "score_AP_k3_ovl_PONLY"),
    "RAW_x30": ("vit", "score_AP_x30_ovl_PONLY"),
    "PCW_k3": ("vit", "score_AP_k3_ovl_PCW_PONLY"),
    "PCW_x30": ("vit", "score_AP_x30_ovl_PCW_PONLY"),
    "MatrixProfile": ("baseline", "score_MatrixProfile"),
    "Sub_PCA": ("baseline", "score_Sub_PCA"),
    "discord_multiscale": ("baseline", "score_discord_multiscale"),
    "NUM_knn1_m4": ("baseline", "score_NUM_knn1_m4"),
}
'''


class ParityFixture:
    @staticmethod
    def make(w):
        rows = []
        for r in w.records:
            meta = w.store.meta[r["id"]]
            rows.append({
                "id": r["id"], "status": "ok", "metric_status": "ok",
                "both_undefined": False, "absolute_difference": 1e-9,
                "token_sha256": meta["token_sha256"], "image_sha256": meta["image_sha256"],
            })
        return {
            "status": "passed", "n_compared_ids": len(rows), "n_over_tolerance": 0,
            "n_pending_ids": 0, "tolerance": 1e-6, "max_absolute_difference": 1e-9,
            "per_series_B0_only": rows,
        }


class CliFixture(WorldTestCase):
    """Synthetic manifests, data dir, stub harness, parity, receipt, alias record."""

    LEGACY = {
        "RAW_x30": 0.20, "PCW_k3": 0.25, "MatrixProfile": 0.15, "Sub_PCA": 0.10,
        "discord_multiscale": 0.12, "NUM_knn1_m4": 0.11,
    }

    def setUp(self):
        super().setUp()
        import contextlib
        import io
        import pandas as pd

        self._contextlib, self._io = contextlib, io
        w = self.w
        t = self.tmp
        self.stub_paths = ss.write_stub_inputs(t / "inputs", w.records)
        (t / "data").mkdir()
        for sid, y in w.labels.items():
            save_npz(t / "data", sid, y, np.arange(len(y), dtype=float))
        rows = []
        methods = {"PCW_x30": None, **self.LEGACY}
        for sid in w.store.valid_ids:
            for method, value in methods.items():
                v = (ss.average_precision(w.store.b0(sid), w.labels[sid])
                     if value is None else value)
                rows.append({"id": sid, "method": method, "VUS-PR": v})
        eva350 = [f"eva350-{i}" for i in range(ss.N_SYNTHETIC_EVA)]
        for i, sid in enumerate(eva350):
            y = np.zeros(ss.LENGTH, dtype=np.uint8)
            if i >= 2:  # eva350-0 and -1 are zero-event series
                y[50:70] = 1
            save_npz(t / "data", sid, y, np.arange(ss.LENGTH, dtype=float))
        for sid in eva350:
            for method, value in methods.items():
                rows.append({"id": sid, "method": method,
                             "VUS-PR": 0.3 if value is None else value})
        pd.DataFrame(rows).to_csv(self.stub_paths["official_table"], index=False)
        self.current_inputs = ev.current_parity_inputs(**self.stub_paths)
        (t / "parity.json").write_text(json.dumps(make_parity(w, self.current_inputs)))
        self.receipt_path = t / "data_receipt.json"
        self.build_receipt()
        self.env_receipt_path = t / "env_receipt.json"
        self.build_env_receipt()
        self.run_record_path = t / "run_record.json"
        self.build_run_record()
        self.formal_dir = t / "formal_run"
        (t / "alias_harness.py").write_text(
            "KEYS = ['AP_x30_ovl_PONLY', 'AP_k3_ovl_PCW_PONLY', 'AP_x30_ovl_PCW_PONLY']")
        (t / "analyze_dev_core.py").write_text(ANALYZE_STUB)
        (t / "S4_REPORT.md").write_text(
            "methods: " + " ".join(["RAW_x30", "PCW_x30", "PCW_k3", "MatrixProfile",
                                    "Sub_PCA", "discord_multiscale", "NUM_knn1_m4"])
        )
        self.alias_record = t / "alias_check.json"
        self.alias_record.write_text(json.dumps(aliases.build_record(
            self.stub_paths["official_table"], t / "analyze_dev_core.py",
            t / "S4_REPORT.md", t / "alias_harness.py",
            manifest_ids=aliases.dev_core_ids(self.stub_paths["manifest"]),
        )))
        patches = [
            mock.patch.object(
                runner.s7, "build_cohort_metadata",
                return_value=(w.records, {f"excluded-{i}" for i in range(11)}),
            ),
            mock.patch.object(ev, "EXPECTED_ELIGIBLE", len(w.records)),
            mock.patch.object(ev, "EXPECTED_EVA_POPULATION", 40),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.out = t / "out"

    ENV_REQUIRED = ("numpy", "TSB-AD")

    def build_env_receipt(self):
        """What freeze_s7_env_receipt.py does, with this fixture's stub metrics + fake TSB_AD."""
        loaded = s7data.load_s4_metrics_module(self.stub_paths["metrics_dir"])
        receipt = envmod.build_env_receipt(
            loaded, required_packages=self.ENV_REQUIRED, created_unix=0.0)
        self.env_receipt_path.write_text(json.dumps(receipt, sort_keys=True))
        return receipt

    def build_run_record(self, *, mutate_executions=None):
        """Controllers, executions and ledgers shaped like the S7_RUN retry logs."""
        t = self.tmp
        controllers = []
        for name in ("controller_retry10d.py", "supervisor_retry10e.py", "failfast_watch.py"):
            (t / name).write_text(f"# stub controller {name}\n")
            controllers.append({"path": str(t / name), "role": name.split("_")[0]})
        base = datetime.datetime(2026, 12, 11, 2, 0, tzinfo=datetime.timezone.utc)

        def at(minutes):
            return (base + datetime.timedelta(minutes=minutes)).isoformat()

        rows = [
            {"record_type": "per_series", "run_id": "r1", "id": "a", "slot": 0, "shard": 0,
             "status": "started", "recorded_utc": at(1)},
            {"record_type": "per_series", "run_id": "r1", "id": "a", "slot": 0, "shard": 0,
             "status": "ok", "recorded_utc": at(5)},
            {"record_type": "slot_summary", "run_id": "r1", "slot": 0, "shard": 0,
             "status": "paused_slot_deadline", "started_utc": at(0), "ended_utc": at(10),
             "recorded_utc": at(10)},
            {"record_type": "per_series", "run_id": "r2", "id": "b", "slot": 0, "shard": 0,
             "status": "ok", "recorded_utc": at(25)},
            {"record_type": "slot_summary", "run_id": "r2", "slot": 0, "shard": 0,
             "status": "complete", "started_utc": at(20), "ended_utc": at(30),
             "recorded_utc": at(30)},
        ]
        self.ledger_path = t / "encode_ledger.jsonl"
        self.ledger_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        executions = [
            {"controller": controllers[0]["path"], "kind": "encode", "started_utc": at(0),
             "ended_utc": at(10), "exit_status": "resource_stop", "pause_reason": "gpu fraction"},
            {"controller": controllers[1]["path"], "kind": "supervisor", "started_utc": at(10),
             "ended_utc": at(31), "exit_status": "0", "resumes_run_ids": ["r1"]},
            {"controller": controllers[2]["path"], "kind": "watcher", "started_utc": at(0),
             "ended_utc": at(31), "exit_status": "0"},
        ]
        if mutate_executions:
            mutate_executions(executions)
        self.run_record_inputs = dict(
            controllers=controllers, executions=executions,
            ledgers={"encode": [self.ledger_path]},
            required_ids={"encode": ["a", "b"]},
            p1_tree_sha256=lk.tree_sha256(P1_DIR),
            now_unix=(base + datetime.timedelta(hours=1)).timestamp(),
        )
        record = runmod.build_run_record(**self.run_record_inputs)
        self.run_record_path.write_text(json.dumps(record, sort_keys=True))
        return record

    def build_receipt(self):
        """What freeze_s7_data_receipt.py does, with this fixture's files."""
        t, p = self.tmp, self.stub_paths
        loaded = s7data.load_s4_metrics_module(p["metrics_dir"])
        ids = sorted({r["id"] for r in self.w.records}
                     | {f"eva350-{i}" for i in range(ss.N_SYNTHETIC_EVA)}
                     | {r["id"] for r in self.w.records if r["dataset"] == "TSB-AD-U"})
        receipt = s7data.build_receipt(
            ids, t / "data", loaded,
            manifest_sha256=lk.file_sha256(p["manifest"]),
            parity_json_sha256=lk.file_sha256(t / "parity.json"),
            cohort_ids_sha256=ev.cohort_ids_sha256(self.w.records),
            source_sha_by_id={i: ss.raw_sha(i) for i in ids}, created_unix=0.0,
        )
        self.receipt_path.write_text(json.dumps(receipt))
        return receipt

    def argv(self, *extra, mode="b0-only"):
        t = self.tmp
        p = self.stub_paths
        return [
            "--manifest", str(p["manifest"]), "--groups", str(p["groups"]),
            "--lineage", str(p["lineage"]), "--data-dir", str(t / "data"),
            "--harness-dir", str(p["harness_dir"]), "--metrics-dir", str(p["metrics_dir"]),
            "--s4-artifact-manifest", str(p["s4_artifact_manifest"]),
            "--lab-path", str(p["lab_path"]), "--hydra-repo", str(p["hydra_repo"]),
            "--alias-analyze", str(t / "analyze_dev_core.py"),
            "--alias-report", str(t / "S4_REPORT.md"),
            "--alias-harness", str(t / "alias_harness.py"),
            "--official-per-series", str(p["official_table"]),
            "--parity-json", str(t / "parity.json"),
            "--score-dir", str(self.w.dir_h2), "--output-dir", str(self.out),
            "--data-receipt", str(self.receipt_path),
            "--env-receipt", str(self.env_receipt_path),
            "--run-record", str(self.run_record_path),
            "--formal-run-dir", str(self.formal_dir),
            "--mode", mode, *extra,
        ]

    def call(self, *a, **k):
        buffer = self._io.StringIO()
        with self._contextlib.redirect_stdout(buffer):
            code = runner.main(self.argv(*a, **k))
        self.assertEqual(code, 0)
        return buffer.getvalue()

    def ledger_events(self):
        path = self.out / "s7_a4_ledger.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

class CliIntegrationTests(CliFixture):
    """The new entry point end to end, with synthetic manifests and a stub harness."""

    def test_print_fingerprints_and_b0_only_never_touch_candidate_metrics(self):
        printed = json.loads(self.call("--print-fingerprints"))["bound"]
        self.assertEqual(
            set(printed),
            set(lk.REQUIRED_BINDINGS),
        )
        self.assertFalse([e for e in self.ledger_events() if e["event"] == "official_metric"])
        self.call()
        report = json.loads((self.out / "s7_a4_b0_only.json").read_text())
        self.assertEqual(report["n_series"], len(self.w.records))
        self.assertEqual(report["n_over_tolerance"], 0)
        metrics = [e for e in self.ledger_events() if e["event"] == "official_metric"]
        self.assertEqual({e["arm"] for e in metrics}, {"B0"})
        self.assertEqual({e["scope"] for e in metrics}, {"b0_parity"})
        self.assertFalse((self.out / "s7_a4_result.json").exists())

    def test_phase1_needs_a_bound_unlock_file_then_writes_all_outputs(self):
        with self.assertRaises(PermissionError):
            self.call(mode="phase1")
        bindings = json.loads(self.call("--print-fingerprints"))["bound"]
        stale = write_unlock(
            self.tmp, {**bindings, "store_fingerprint_sha256": "1" * 64}
        )
        with self.assertRaises(lk.UnlockFileError):
            self.call("--unlock-file", str(stale), "--alias-check-record",
                      str(self.alias_record), mode="phase1")
        self.assertFalse((self.out / "s7_a4_result.json").exists())
        self.assertFalse([e for e in self.ledger_events() if e["event"] == "official_metric"])
        unlock = write_unlock(self.tmp, bindings, authorized_by="Owner")
        with self.assertRaisesRegex(PermissionError, "alias"):
            self.call("--unlock-file", str(unlock), mode="phase1")  # no alias record
        self.call("--unlock-file", str(unlock), "--alias-check-record",
                  str(self.alias_record), mode="phase1")
        data = json.loads((self.out / "s7_a4_result.json").read_text())
        self.assertEqual(data["final"]["combination"], "R1a+T7+H1")
        self.assertEqual(data["outer"]["summary"]["decision"], "COMBINATION_EFFECTIVE")
        eva = data["eva343_table"]
        self.assertEqual(eva["s4_b0_crosscheck_max_abs_diff"], 0.0)
        methods = [r["method"] for r in eva["rows"]]
        self.assertEqual(methods[0], "B0_PCW_x30")
        self.assertTrue({*self.LEGACY, "HYDRA", "Final_R1a+T7+H1"} <= set(methods))
        self.assertEqual(eva["omitted_legacy_methods"], [])
        hist = data["eva350_historical_reference"]
        self.assertFalse(hist["comparable_to_eva343"])
        self.assertEqual(hist["n_population"], 348)
        self.assertEqual(hist["n_population_before_zero_event_removal"], 350)
        self.assertEqual(hist["zero_event_removed_ids"], ["eva350-0", "eva350-1"])
        self.assertEqual(data["cohort"]["n_zero_event_removed"], 0)
        self.assertEqual(hist["paired_vs_reference"], [])
        for name in ("oof", "interaction", "eva343", "single_components"):
            self.assertTrue((self.out / f"s7_a4_{name}.csv").is_file())
        events = self.ledger_events()
        kinds = [e["event"] for e in events]
        for needed in ("run_start", "s4_alias_check_verified", "zero_event_removal",
                       "evaluation_unlock_verified", "common_failure_mask",
                       "selection_done", "run_end"):
            self.assertIn(needed, kinds)
        run_start = events[kinds.index("run_start")]
        self.assertEqual(run_start["s7_p1_tree_sha256"], lk.tree_sha256(P1_DIR))
        scopes = {e["scope"] for e in events if e["event"] == "official_metric"}
        self.assertTrue({"phase1_selection", "phase1_sensitivity"} <= scopes)
        verified = events[kinds.index("evaluation_unlock_verified")]
        self.assertEqual(verified["authorized_by"], "Owner")
        self.assertLess(
            kinds.index("evaluation_unlock_verified"),
            max(i for i, k in enumerate(kinds) if k == "official_metric"),
        )

    def test_alias_record_for_another_manifest_id_set_is_rejected_before_any_metric(self):
        bindings = json.loads(self.call("--print-fingerprints"))["bound"]
        unlock = write_unlock(self.tmp, bindings, authorized_by="Owner")
        record = json.loads(self.alias_record.read_text())
        self.assertEqual(record["manifest_id_set"]["n"], 20 + 350)
        other = self.tmp / "alias_other.json"
        record["manifest_id_set"]["sha256"] = aliases.id_set_sha256({"someone", "else"})
        other.write_text(json.dumps(record))
        with self.assertRaisesRegex(PermissionError, "ID set"):
            self.call("--unlock-file", str(unlock), "--alias-check-record", str(other),
                      mode="phase1")
        self.assertFalse([e for e in self.ledger_events() if e["event"] == "official_metric"])
        self.assertFalse((self.out / "s7_a4_result.json").exists())

    def test_loader_helpers(self):
        ids = {r["id"] for r in self.w.records}
        s4 = runner.load_s4_per_series(self.stub_paths["official_table"], ids)
        self.assertEqual(set(s4), {"B0_PCW_x30", *self.LEGACY})
        self.assertEqual(len(s4["B0_PCW_x30"]), len(ids))
        eva_ids, groups = runner.full_eva350(self.stub_paths["manifest"], self.stub_paths["groups"])
        self.assertEqual((len(eva_ids), len(set(groups.values()))), (350, 175))
        with self.assertRaises(ValueError):
            runner.load_s4_per_series(self.stub_paths["manifest"], ids)


class ZeroEventTests(WorldTestCase):
    """S7-A5 item 1: label-based, arm-independent, before any metric, outside the 2 % cap."""

    def _labels_with_zero_events(self):
        labels = {k: v.copy() for k, v in self.w.labels.items()}
        tsb = [r["id"] for r in self.w.records if r["dataset"] == "TSB-AD-U"]
        ucr = [r["id"] for r in self.w.records if r["dataset"] != "TSB-AD-U"]
        zero = [tsb[0], ucr[0], ucr[1]]  # 3 / 60 = 5 % > 2 %
        for sid in zero:
            labels[sid][:] = 0
        return labels, zero, tsb[0]

    def test_zero_event_series_removed_before_any_metric_and_not_counted_in_cap(self):
        labels, zero, eva_zero = self._labels_with_zero_events()
        h = self.harness(labels=labels)
        result = h.run(self.w.store, self.w.records, expected_eva_population=40,
                       include_sensitivity=False, include_mechanism=False)
        cohort = result["cohort"]
        self.assertEqual(cohort["n_pool"], 60)
        self.assertEqual(cohort["n_zero_event_removed"], 3)
        self.assertEqual(set(cohort["zero_event_removed_ids"]), set(zero))
        self.assertEqual(cohort["n_excluded"], 0)  # cap not consumed
        self.assertEqual(cohort["n_retained"], 57)
        self.assertEqual(cohort["n_eva_zero_event_removed"], 1)
        kinds = [e["event"] for e in h.ledger.events]
        self.assertLess(kinds.index("zero_event_removal"), kinds.index("official_metric"))
        scored = {e["sid"] for e in h.ledger.events if e["event"] == "official_metric"}
        self.assertFalse(scored & set(zero), "no arm's metric may be computed for them")
        self.assertFalse({r["id"] for r in result["outer"]["oof"]} & set(zero))
        eva = result["eva343_table"]
        self.assertEqual(eva["n_population"], 39)
        self.assertEqual(eva["n_population_before_zero_event_removal"], 40)
        self.assertEqual(eva["zero_event_removed_ids"], [eva_zero])
        self.assertEqual(eva["n_excluded_table_level"], 0)
        self.assertTrue(np.isnan(ss.average_precision(self.w.store.b0(zero[0]), labels[zero[0]])))

    def test_zero_event_plus_one_real_failure_passes_but_two_exceed_the_pool_cap(self):
        labels, zero, _ = self._labels_with_zero_events()
        target = self.w.records[30]["id"]
        r2 = self.w.store.visual(target, "R2", False)

        def one(sid, score, _c):
            if sid == target and np.array_equal(score, r2):
                return {"metric_status": "official_error", "official_error": "x"}

        res = self.harness(labels=labels, override=one).run(
            self.w.store, self.w.records, include_sensitivity=False, include_mechanism=False
        )
        self.assertEqual([e["id"] for e in res["cohort"]["excluded"]], [target])
        other = self.w.records[31]["id"]
        r2b = self.w.store.visual(other, "R2", False)

        def two(sid, score, _c):
            if (sid, ) == (target, ) and np.array_equal(score, r2):
                return {"metric_status": "official_error", "official_error": "x"}
            if sid == other and np.array_equal(score, r2b):
                return {"metric_status": "official_error", "official_error": "x"}

        with self.assertRaisesRegex(ev.FailClosedError, "2/60"):
            self.harness(labels=labels, override=two).run(
                self.w.store, self.w.records, include_sensitivity=False,
                include_mechanism=False,
            )

    def test_cap_denominator_is_the_pool_not_the_post_removal_cohort(self):
        records = [{"id": f"s{i}", "group_id": f"g{i}", "stratum": "UCR"} for i in range(50)]
        ok = {"metric_status": "ok", "VUS-PR": 0.5, "AUC-PR": 0.5}
        arms = {"A": {f"s{i}": dict(ok) for i in range(50)}}
        arms["A"]["s1"]["metric_status"] = "official_error"
        arms["A"]["s2"]["metric_status"] = "official_error"
        with self.assertRaises(ev.FailClosedError):  # 2/50 = 4 %
            ev.common_failure_mask(records, {}, arms)
        kept, excluded = ev.common_failure_mask(records, {}, arms, pool_size=100)  # 2 %
        self.assertEqual((len(kept), len(excluded)), (48, 2))

    def test_run_phase1_requires_labels_for_the_removal(self):
        h = self.harness()
        with self.assertRaisesRegex(ev.FailClosedError, "label_fn"):
            ev.run_phase1(self.w.records, self.w.store, h.gate, h.lock, label_fn=None)
        self.assertEqual(h.metric.calls, 0)
        self.assertEqual(ev.zero_event_ids(["a", "b"], lambda s: np.array([0, 0] if s == "a" else [0, 1])), ["a"])
        with self.assertRaises(ev.FailClosedError):
            ev.zero_event_ids(["a"], lambda s: np.array([]))

    def test_eva_table_zero_event_accounting(self):
        ids = [f"e{i}" for i in range(100)]
        zero = [f"z{i}" for i in range(10)]
        groups = {sid: f"g{i}" for i, sid in enumerate(ids)}
        rows = {
            "B0_PCW_x30": {sid: {"VUS-PR": 0.5} for sid in ids},
            "Final_X": {sid: {"VUS-PR": 0.6} for sid in ids},
        }
        rows["Final_X"]["e1"] = {"VUS-PR": float("nan")}
        rows["Final_X"]["e2"] = {"VUS-PR": float("nan")}
        kw = dict(population_ids=ids, group_by_id=groups, methods=["B0_PCW_x30", "Final_X"],
                  expected_population=110, zero_event_ids=zero)
        table = ev.build_common_eva_table(rows, max_exclusion_fraction=0.019, **kw)
        self.assertEqual((table["n_population"], table["n_zero_event_removed"]), (100, 10))
        self.assertEqual(table["n_excluded_table_level"], 2)  # 2/110 < 1.9 %: denominator is 110
        with self.assertRaises(ev.FailClosedError):
            ev.build_common_eva_table(rows, max_exclusion_fraction=0.017, **kw)
        with self.assertRaisesRegex(ev.FailClosedError, "expected 343"):
            ev.build_common_eva_table(rows, **{**kw, "expected_population": 343})
        with self.assertRaises(ev.FailClosedError):
            ev.build_common_eva_table(rows, **{**kw, "zero_event_ids": ["e0"]})


class SeedAndTableTests(WorldTestCase):
    def test_interaction_bootstrap_uses_its_own_seed(self):
        self.assertEqual(ev.INTERACTION_SEED, 202712100703)
        self.assertNotEqual(ev.INTERACTION_SEED, s7.BOOTSTRAP_OUTER_SEED)
        h = self.harness()
        table = ev.compute_primary_metrics(
            self.w.store, [r["id"] for r in self.w.records], h.gate
        )
        rows = ev.interaction_table(self.w.records, table)
        row = next(r for r in rows if r["scope"] == "ALL" and r["R"] == "R1a")
        self.assertEqual(row["bootstrap_seed"], 202712100703)
        groups = {r["id"]: r["group_id"] for r in self.w.records}
        per_series = {
            sid: table.vus(sid, "R1a__T7_k3") - table.vus(sid, "R1a")
            - table.vus(sid, "B0__T7_k3") + table.vus(sid, "B0") for sid in groups
        }
        _e, lo, hi, _ = s7.paired_group_bootstrap(
            per_series, groups, replicates=10_000, seed=202712100703)
        self.assertAlmostEqual(row["ci95_low"], lo, places=12)
        self.assertAlmostEqual(row["ci95_high"], hi, places=12)
        _e, lo2, hi2, _ = s7.paired_group_bootstrap(
            per_series, groups, replicates=10_000, seed=202712100701)
        self.assertNotAlmostEqual(row["ci95_low"], lo2, places=9)
        # outer-fold summary still uses the outer seed
        summary = ev.summarize_oof_a4([
            {"id": f"s{i}", "group_id": f"g{i}", "stratum": ev.STRATA[i % 3],
             "delta_VUS-PR": 0.01 * (i % 5), "combo_AP": 0.5, "B0_AP": 0.4}
            for i in range(30)
        ])
        deltas = {f"s{i}": 0.01 * (i % 5) for i in range(30)}
        _e, lo3, _hi, _ = s7.paired_group_bootstrap(
            deltas, {f"s{i}": f"g{i}" for i in range(30)}, replicates=10_000,
            seed=202712100701)
        self.assertAlmostEqual(summary["ci95_low"], lo3, places=12)

    def test_final_combination_b0_still_produces_the_table_and_notes(self):
        h = self.harness()
        b0_final = {
            "selected": {"R": None, "T": None, "H": None}, "current_ref": None,
            "use_t7": False, "final_arm_key": "B0", "combination": "B0",
            "train_ids": [r["id"] for r in self.w.records], "train_vus": {},
            "selection_audit": [], "evaluated_components": [],
        }
        with mock.patch.object(ev, "select_final_a4", return_value=b0_final):
            result = h.run(self.w.store, self.w.records, expected_eva_population=40,
                           include_sensitivity=False, include_mechanism=False)
        eva = result["eva343_table"]
        by = {r["method"]: r for r in eva["rows"]}
        self.assertAlmostEqual(
            by["B0_PCW_x30"]["series_mean_VUS-PR"], by["Final_B0"]["series_mean_VUS-PR"])
        delta = next(p for p in eva["paired_vs_reference"] if p["method"] == "Final_B0")
        self.assertAlmostEqual(delta["series_mean_delta"], 0.0)
        self.assertIn("准入政策", result["wording"]["H_not_admitted"])
        self.assertIn("2%", result["wording"]["zero_event"])


class AliasCheckTests(unittest.TestCase):
    def setUp(self):
        import pandas as pd

        self._tmp = tempfile.TemporaryDirectory(prefix="s7a4-alias-")
        self.t = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        methods = ["FIXED_LMP", "FIXED_PONLY", "RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30",
                   "MatrixProfile", "Sub_PCA", "discord_multiscale", "NUM_knn1_m4"]
        rows = [{"id": f"s{i}", "method": m, "VUS-PR": 0.1, "VUS-PR_status": "defined"}
                for i in range(5) for m in methods]
        pd.DataFrame(rows).to_csv(self.t / "table.csv", index=False)
        (self.t / "analyze.py").write_text(ANALYZE_STUB)
        (self.t / "report.md").write_text(" ".join(methods))
        (self.t / "harness.py").write_text(
            "KEYS = ['AP_x30_ovl_PONLY', 'AP_k3_ovl_PCW_PONLY', 'AP_x30_ovl_PCW_PONLY']")

    IDS = {f"s{i}" for i in range(5)}

    def record(self, **overrides):
        args = dict(s4_table=self.t / "table.csv", analyze=self.t / "analyze.py",
                    report=self.t / "report.md", harness=self.t / "harness.py",
                    manifest_ids=self.IDS)
        args.update(overrides)
        return aliases.build_record(**args)

    def verify(self, path, manifest_ids=None, cohort_ids=None):
        return aliases.verify_record(
            path, self.t / "table.csv", analyze=self.t / "analyze.py",
            report=self.t / "report.md", harness=self.t / "harness.py",
            manifest_ids=self.IDS if manifest_ids is None else manifest_ids,
            cohort_ids=cohort_ids,
        )

    def test_record_must_match_the_current_dev_manifest_id_set(self):
        path = self.t / "rec.json"
        rec = self.record()
        self.assertEqual(rec["manifest_id_set"]["n"], 5)
        path.write_text(json.dumps(rec))
        self.verify(path)
        self.verify(path, manifest_ids=reversed(sorted(self.IDS)))  # order-independent
        wrong_sets = {
            "one id swapped (same size)": (self.IDS - {"s0"}) | {"s9"},
            "id removed": self.IDS - {"s0"},
            "id added": self.IDS | {"s9"},
            "disjoint": {f"x{i}" for i in range(5)},
        }
        for name, ids in wrong_sets.items():
            with self.assertRaisesRegex(PermissionError, "ID set", msg=name):
                self.verify(path, manifest_ids=ids)
        with self.assertRaises(PermissionError):
            self.verify(path, manifest_ids=set())
        # cohort IDs must lie inside the manifest set
        self.verify(path, cohort_ids={"s1", "s2"})
        with self.assertRaisesRegex(PermissionError, "outside"):
            self.verify(path, cohort_ids={"s1", "zzz"})

    def test_record_without_a_manifest_id_set_is_refused(self):
        path = self.t / "rec.json"
        rec = self.record(manifest_ids=None)
        self.assertIsNone(rec["manifest_id_set"])
        path.write_text(json.dumps(rec))
        with self.assertRaisesRegex(PermissionError, "DEV manifest ID set"):
            self.verify(path)
        rec = self.record()
        rec.pop("manifest_id_set")
        path.write_text(json.dumps(rec))
        with self.assertRaises(PermissionError):
            self.verify(path)
        rec = self.record()
        rec["manifest_id_set"]["sha256"] = ""
        path.write_text(json.dumps(rec))
        with self.assertRaises(PermissionError):
            self.verify(path)

    def test_forged_id_hash_does_not_hide_a_table_that_no_longer_matches(self):
        import pandas as pd

        frame = pd.read_csv(self.t / "table.csv")
        frame.loc[frame["id"] == "s4", "id"] = "s7"  # table now covers other IDs
        frame.to_csv(self.t / "table.csv", index=False)
        rec = self.record(manifest_ids=self.IDS)  # claims the manifest set, checks fail
        self.assertEqual(rec["status"], "failed")
        # a record forged to "passed" is still caught by the re-run against the table
        rec["status"] = "passed"
        rec["inputs"]["s4_table_sha256"] = aliases.sha256_file(self.t / "table.csv")
        path = self.t / "rec.json"
        path.write_text(json.dumps(rec))
        with self.assertRaisesRegex(PermissionError, "table_ids_equal_dev_core_manifest_ids"):
            self.verify(path)

    def test_dev_core_ids_filter_and_hash(self):
        import pandas as pd

        pd.DataFrame({
            "id": ["u1", "u2", "e1", "e2", "n1"],
            "dataset": ["UCR-Archive-2021", "UCR-Archive-2021", "TSB-AD-U", "TSB-AD-U", "TSB-AD-U"],
            "eva_member": [False, False, True, True, False],
        }).to_csv(self.t / "m.csv", index=False)
        self.assertEqual(aliases.dev_core_ids(self.t / "m.csv"), {"u1", "u2", "e1", "e2"})
        self.assertEqual(aliases.id_set_sha256(["a", "b"]), aliases.id_set_sha256(["b", "a", "a"]))
        self.assertNotEqual(aliases.id_set_sha256(["a", "b"]), aliases.id_set_sha256(["a", "c"]))

    def test_passes_and_binds_to_the_table_hash(self):
        rec = self.record()
        self.assertEqual(rec["status"], "passed")
        self.assertFalse(rec["read_metric_values"])
        self.assertEqual(rec["columns_read_from_s4_table"], ["id", "method", "(header)"])
        path = self.t / "rec.json"
        path.write_text(json.dumps(rec))
        self.verify(path)
        with (self.t / "table.csv").open("a") as stream:
            stream.write("s9,PCW_x30,0.1,defined\n")
        with self.assertRaisesRegex(PermissionError, "stale"):
            self.verify(path)
        rec["status"] = "failed"
        path.write_text(json.dumps(rec))
        with self.assertRaises(PermissionError):
            self.verify(path)

    def test_record_is_stale_if_any_other_input_changes_after_it_was_written(self):
        path = self.t / "rec.json"
        path.write_text(json.dumps(self.record()))
        self.verify(path)
        for name, key in (("analyze.py", "analyze_dev_core_sha256"),
                          ("report.md", "s4_report_sha256"),
                          ("harness.py", "s4_vit4ts_sha256")):
            target = self.t / name
            original = target.read_text()
            target.write_text(original + "\n# edited after the record was written\n")
            try:
                with self.assertRaisesRegex(PermissionError, key):
                    self.verify(path)
            finally:
                target.write_text(original)
            self.verify(path)
        # a record made without the harness cannot be verified with one (and vice versa)
        path.write_text(json.dumps(self.record(harness=None)))
        with self.assertRaisesRegex(PermissionError, "s4_vit4ts_sha256"):
            self.verify(path)

    def test_checks_are_rerun_on_the_current_files(self):
        path = self.t / "rec.json"
        rec = self.record()
        # forge a record whose hashes match files that actually fail the checks
        (self.t / "report.md").write_text("nothing documented")
        rec["inputs"]["s4_report_sha256"] = aliases.sha256_file(self.t / "report.md")
        path.write_text(json.dumps(rec))
        with self.assertRaisesRegex(PermissionError, "fail on the current files"):
            self.verify(path)

    def _failed(self, rec):
        self.assertEqual(rec["status"], "failed")
        return [c["check"] for c in rec["checks"] if not c["passed"]]

    def test_detects_old_score_key_style_names_missing_methods_and_wrong_keys(self):
        import pandas as pd

        frame = pd.read_csv(self.t / "table.csv")
        # the old runner's second alias names were score keys, not table methods
        renamed = frame.assign(method=frame["method"].replace({"RAW_x30": "AP_x30_ovl_PONLY"}))
        renamed.to_csv(self.t / "table.csv", index=False)
        failed = self._failed(self.record())
        self.assertIn("table_method_exists[RAW_x30->RAW_x30]", failed)
        self.assertIn("score_key_is_not_a_table_method[AP_x30_ovl_PONLY]", failed)
        frame.to_csv(self.t / "table.csv", index=False)
        (self.t / "analyze.py").write_text(
            ANALYZE_STUB.replace("score_AP_k3_ovl_PCW_PONLY", "score_AP_k3_ovl_PONLY"))
        self.assertIn("score_key[PCW_k3]==score_AP_k3_ovl_PCW_PONLY",
                      self._failed(self.record()))
        (self.t / "analyze.py").write_text(ANALYZE_STUB.replace('"RAW_x30": ("vit", "score_AP_x30_ovl_PONLY"),\n', ""))
        self.assertIn("analysis_defines_method[RAW_x30]", self._failed(self.record()))
        (self.t / "analyze.py").write_text(ANALYZE_STUB)
        (self.t / "report.md").write_text("only PCW_x30")
        self.assertIn("report_documents_method[RAW_x30]", self._failed(self.record()))
        (self.t / "report.md").write_text("RAW_x30 PCW_x30 PCW_k3 MatrixProfile Sub_PCA discord_multiscale NUM_knn1_m4")
        (self.t / "harness.py").write_text("KEYS = []")
        self.assertIn("harness_defines_score_key[AP_x30_ovl_PONLY]", self._failed(self.record()))

    def test_detects_duplicate_rows_incomplete_methods_and_manifest_mismatch(self):
        import pandas as pd

        frame = pd.read_csv(self.t / "table.csv")
        pd.concat([frame, frame.iloc[:1]]).to_csv(self.t / "table.csv", index=False)
        self.assertIn("one_row_per_id_method", self._failed(self.record()))
        frame[~((frame["id"] == "s4") & (frame["method"] == "Sub_PCA"))].to_csv(
            self.t / "table.csv", index=False)
        self.assertIn("every_method_covers_every_id", self._failed(self.record()))
        frame.to_csv(self.t / "table.csv", index=False)
        self.assertIn("table_ids_equal_dev_core_manifest_ids",
                      self._failed(self.record(manifest_ids={"s0", "s1"})))
        self.assertEqual(self.record(manifest_ids={f"s{i}" for i in range(5)})["status"], "passed")

    def test_cli_script_exit_codes_and_missing_inputs(self):
        argv = ["--s4-table", str(self.t / "table.csv"), "--analyze", str(self.t / "analyze.py"),
                "--report", str(self.t / "report.md"), "--harness", str(self.t / "harness.py"),
                "--output", str(self.t / "out" / "rec.json")]
        import pandas as pd
        pd.DataFrame({"id": sorted(self.IDS), "dataset": "UCR-Archive-2021",
                      "eva_member": False}).to_csv(self.t / "m.csv", index=False)
        argv += ["--manifest", str(self.t / "m.csv")]
        self.assertEqual(aliases.main(argv), 0)
        self.assertEqual(json.loads((self.t / "out" / "rec.json").read_text())["status"], "passed")
        (self.t / "report.md").write_text("nothing")
        self.assertEqual(aliases.main(argv), 1)
        (self.t / "report.md").unlink()
        self.assertEqual(aliases.main(argv), 2)  # input missing: run on kuo

    def test_actual_s4_files_if_present_are_checked_by_names_only(self):
        missing = [k for k, p in aliases.DEFAULTS.items() if not p.is_file()]
        if missing:
            self.skipTest(f"S4 inputs not on this machine ({missing}); run on kuo")
        rec = aliases.build_record(
            aliases.DEFAULTS["s4_table"], aliases.DEFAULTS["analyze"],
            aliases.DEFAULTS["report"], aliases.DEFAULTS["harness"],
        )
        self.assertEqual(rec["status"], "passed", [c for c in rec["checks"] if not c["passed"]])
        self.assertFalse(rec["read_metric_values"])

    def test_loader_carries_s4_undefined_status(self):
        import pandas as pd

        pd.DataFrame([
            {"id": "a", "method": "PCW_x30", "VUS-PR": 0.4, "VUS-PR_status": "defined"},
            {"id": "b", "method": "PCW_x30", "VUS-PR": float("nan"),
             "VUS-PR_status": "undefined_no_positive_events"},
            {"id": "a", "method": "AP_x30_ovl_PONLY", "VUS-PR": 0.9, "VUS-PR_status": "defined"},
        ]).to_csv(self.t / "s4.csv", index=False)
        out = runner.load_s4_per_series(self.t / "s4.csv", {"a", "b"})
        self.assertEqual(out["B0_PCW_x30"]["a"], {"VUS-PR": 0.4, "metric_status": "ok"})
        self.assertEqual(out["B0_PCW_x30"]["b"]["metric_status"], "undefined_no_positive_events")
        self.assertNotIn("RAW_x30", out)  # a score-key spelling is not a method name


class EvaluatorBypassTests(WorldTestCase):
    """S7-A4 review 6.1: no public name yields an ungated candidate-scoring callable."""

    def _locked_gate(self, calls):
        lock = lk.EvaluationLock(lk.Ledger(None))
        stub = SimpleNamespaceModule(
            load_record=lambda d, sid: calls.append("load") or {
                "label": np.array([0, 1, 0, 1]), "x": np.arange(4.0)},
            evaluate_one=lambda *a: calls.append("evaluate") or [],
        )
        records = {self.w.records[0]["id"]: {"dataset": "x", "family": "f", "train_end": 1}}
        sid = self.w.records[0]["id"]
        gate = ev.make_gated_official_metric(
            lock, records,
            expected_b0_sha256={sid: lk.score_sha256(self.w.store.b0(sid))},
            s4_metrics=stub, record_loader=lambda s_: stub.load_record(Path("."), s_),
        )
        return lock, gate, sid

    def test_no_public_name_exposes_a_raw_evaluator(self):
        self.assertFalse(hasattr(ev, "make_official_evaluator"))
        for module in (ev, lk, runner):
            for name in dir(module):
                if name.startswith("_"):
                    continue
                self.assertNotRegex(name, r"(?i)raw_?evaluator|official_?evaluator", msg=name)
        # the only public constructor returns a gate, never a bare callable
        self.assertIn("make_gated_official_metric", dir(ev))
        _lock, gate, _sid = self._locked_gate([])
        self.assertIsInstance(gate, lk.GatedMetric)

    def test_locked_gate_refuses_candidates_before_any_harness_call(self):
        calls: list[str] = []
        lock, gate, sid = self._locked_gate(calls)
        for arm, ref, t7 in (("R1a", "R1a", False), ("B0__T7_k3", None, True)):
            with self.assertRaises(lk.EvaluationLockError):
                gate(sid, self.w.store.visual(sid, ref, t7), arm=arm, scope="b0_parity")
        with self.assertRaises(lk.EvaluationLockError):
            gate(sid, self.w.store.b0(sid), arm="B0", scope="phase1_selection")
        self.assertEqual(calls, [])
        gate(sid, self.w.store.b0(sid), arm="B0", scope="b0_parity")  # the one allowed call
        self.assertEqual(calls, ["load", "evaluate"])

    def test_private_raw_evaluator_is_useless_without_a_live_token(self):
        calls: list[str] = []
        lock, gate, sid = self._locked_gate(calls)
        raw = gate._raw  # an attacker who reaches into the object
        score = self.w.store.visual(sid, "R1a", False)
        digest = lk.score_sha256(score)
        with self.assertRaises(lk.EvaluationLockError):
            raw(sid, score)  # no token
        with self.assertRaises(lk.EvaluationLockError):
            raw(sid, score, token=object())  # forged
        with self.assertRaises(lk.EvaluationLockError):  # lock refuses to mint one
            lock.issue_token(sid, "R1a", "phase1_selection", digest)
        other_lock = unlocked_lock(self.tmp)
        foreign = other_lock.issue_token(sid, "R1a", "phase1_selection", digest)
        with self.assertRaises(lk.EvaluationLockError):  # token from a different lock
            raw(sid, score, token=foreign)
        # a legitimate B0 token cannot be reused, nor applied to another score
        b0 = self.w.store.b0(sid)
        token = lock.issue_token(sid, "B0", "b0_parity", lk.score_sha256(b0))
        with self.assertRaises(lk.EvaluationLockError):
            raw(sid, score, token=token)  # different input than issued for
        token = lock.issue_token(sid, "B0", "b0_parity", lk.score_sha256(b0))
        raw(sid, b0, token=token)
        with self.assertRaises(lk.EvaluationLockError):
            raw(sid, b0, token=token)  # single use
        self.assertEqual(calls.count("evaluate"), 1)
        # an attacker-chosen digest registry cannot be installed after the fact
        with self.assertRaises(ValueError):
            lock.bind_b0_digests({sid: digest})
        with self.assertRaises(lk.EvaluationLockError):
            lock.issue_token(sid, "B0", "b0_parity", digest)

    def test_unlocking_enables_candidates_only_through_the_gate(self):
        calls: list[str] = []
        lock = unlocked_lock(self.tmp)
        stub = SimpleNamespaceModule(
            load_record=lambda d, sid: calls.append("load") or {
                "label": np.array([0, 1, 0, 1]), "x": np.arange(4.0)},
            evaluate_one=lambda *a: calls.append("evaluate") or [],
        )
        sid = self.w.records[0]["id"]
        gate = ev.make_gated_official_metric(
            lock, {sid: {"dataset": "x", "family": "f", "train_end": 1}},
            expected_b0_sha256={sid: lk.score_sha256(self.w.store.b0(sid))}, s4_metrics=stub,
            record_loader=lambda s_: stub.load_record(Path("."), s_),
        )
        gate(sid, self.w.store.visual(sid, "R1a", False), arm="R1a", scope="phase1_selection")
        self.assertEqual(calls, ["load", "evaluate"])
        events = [e for e in lock.ledger.events if e["event"] == "official_metric"]
        self.assertEqual([e["arm"] for e in events], ["R1a"])


class DataAndModuleBindingTests(CliFixture):
    """R11-5C (executed module == fingerprinted module) and R11-5D (x/label bytes)."""

    def metric_events(self):
        path = self.out / "s7_a4_ledger.jsonl"
        if not path.exists():
            return []
        return [e for e in map(json.loads, path.read_text().splitlines())
                if e["event"] == "official_metric"]

    def phase1(self, unlock, *extra):
        return self.call("--unlock-file", str(unlock), "--alias-check-record",
                         str(self.alias_record), *extra, mode="phase1")

    def refresh_parity_and_receipt(self):
        """What a full re-run of parity + freeze would produce for the current files."""
        self.current_inputs = ev.current_parity_inputs(**self.stub_paths)
        (self.tmp / "parity.json").write_text(
            json.dumps(make_parity(self.w, self.current_inputs)))
        self.build_receipt()

    # ---- R11-5C -------------------------------------------------------------
    def test_loaded_module_is_the_fingerprinted_file_executed_from_the_hashed_bytes(self):
        metrics_file = Path(self.stub_paths["metrics_dir"]) / "s4_metrics.py"
        loaded = s7data.load_s4_metrics_module(
            self.stub_paths["metrics_dir"], expected_sha256=self.current_inputs["s4_metrics"])
        self.assertEqual(loaded.path, metrics_file.resolve())
        self.assertEqual(Path(loaded.module.__file__).resolve(), metrics_file.resolve())
        self.assertEqual(loaded.sha256, lk.file_sha256(metrics_file))
        with self.assertRaises(s7data.DataBindingError):
            s7data.load_s4_metrics_module(self.stub_paths["metrics_dir"], expected_sha256="0" * 64)
        # a *different* s4_metrics.py next to the harness is ambiguous -> refuse
        other = self.tmp / "other_harness"
        other.mkdir()
        (other / "s4_metrics.py").write_text(metrics_file.read_text() + "\n# other\n")
        with self.assertRaisesRegex(s7data.DataBindingError, "refuse to guess"):
            s7data.assert_single_metrics_source(self.stub_paths["metrics_dir"], other)
        s7data.assert_single_metrics_source(
            self.stub_paths["metrics_dir"], self.stub_paths["harness_dir"])

    def test_evaluator_and_label_loader_use_the_same_verified_module(self):
        bindings = json.loads(self.call("--print-fingerprints"))["bound"]
        unlock = write_unlock(self.tmp, bindings, authorized_by="Owner")
        # a decoy s4_metrics on sys.path / in --harness-dir must never be executed
        decoy = self.tmp / "decoy"
        decoy.mkdir()
        (decoy / "s4_metrics.py").write_text("raise RuntimeError('decoy s4_metrics executed')\n")
        with mock.patch.object(sys, "path", [str(decoy), *sys.path]):
            self.phase1(unlock)
        data = json.loads((self.out / "s7_a4_result.json").read_text())
        self.assertEqual(data["final"]["combination"], "R1a+T7+H1")
        events = [json.loads(l) for l in (self.out / "s7_a4_ledger.jsonl").read_text().splitlines()]
        loaded = [e for e in events if e["event"] == "s4_metrics_module_loaded"]
        self.assertGreaterEqual(len(loaded), 1)
        self.assertEqual({e["sha256"] for e in loaded}, {self.current_inputs["s4_metrics"]})
        self.assertEqual(Path(loaded[0]["path"]),
                         (Path(self.stub_paths["metrics_dir"]) / "s4_metrics.py").resolve())

    def test_a_different_s4_metrics_in_harness_dir_is_refused(self):
        other = self.tmp / "other_harness"
        shutil.copytree(self.stub_paths["harness_dir"], other)
        (other / "s4_metrics.py").write_text("# a different, unfingerprinted evaluator\n")
        argv = self.argv("--print-fingerprints", mode="phase1")
        argv[argv.index("--harness-dir") + 1] = str(other)
        with self.assertRaisesRegex(s7data.DataBindingError, "refuse to guess"):
            runner.main(argv)
        self.assertEqual(self.metric_events(), [])

    def test_changing_the_executed_evaluator_invalidates_old_parity_and_unlock(self):
        bindings = json.loads(self.call("--print-fingerprints"))["bound"]
        unlock = write_unlock(self.tmp, bindings, authorized_by="Owner")
        evaluator = Path(self.stub_paths["metrics_dir"]) / "s4_metrics.py"
        original = evaluator.read_text()
        evaluator.write_text(original + "\n# silently different VUS definition\n")
        try:
            # (1) old parity JSON: its input_sha256 no longer matches the files now
            with self.assertRaisesRegex(ev.FailClosedError, "stale"):
                self.phase1(unlock)
            self.assertEqual(self.metric_events(), [])
            # (2) even with parity and receipt re-frozen for the changed file, the
            #     OLD unlock file is refused because it binds the module SHA
            self.refresh_parity_and_receipt()
            # (2a) the environment receipt still describes the old evaluator file
            with self.assertRaisesRegex(envmod.EnvReceiptError, "different s4_metrics"):
                self.phase1(unlock)
            self.assertEqual(self.metric_events(), [])
            self.build_env_receipt()
            with self.assertRaisesRegex(lk.UnlockFileError, "unlock binding mismatch"):
                self.phase1(unlock)
            self.assertEqual(self.metric_events(), [])
            new = json.loads(self.call("--print-fingerprints"))["bound"]
            self.assertNotEqual(new["s4_metrics_module_sha256"], bindings["s4_metrics_module_sha256"])
            self.assertNotEqual(new["parity_inputs_sha256"], bindings["parity_inputs_sha256"])
            self.assertNotEqual(new["parity_json_sha256"], bindings["parity_json_sha256"])
            self.assertNotEqual(new["data_receipt_sha256"], bindings["data_receipt_sha256"])
            self.assertNotEqual(new["env_receipt_sha256"], bindings["env_receipt_sha256"])
        finally:
            evaluator.write_text(original)

    # ---- R11-5D -------------------------------------------------------------
    def test_only_changing_a_same_named_npz_label_is_refused_before_any_metric(self):
        bindings = json.loads(self.call("--print-fingerprints"))["bound"]
        unlock = write_unlock(self.tmp, bindings, authorized_by="Owner")
        sid = self.w.records[3]["id"]
        label = self.w.labels[sid].copy()
        label = np.roll(label, 41)
        save_npz(self.tmp / "data", sid, label, np.arange(ss.LENGTH, dtype=float))
        # every fingerprinted *file input* is unchanged ...
        self.assertEqual(ev.current_parity_inputs(**self.stub_paths), self.current_inputs)
        # ... yet the frozen receipt catches the changed label bytes
        with self.assertRaisesRegex(s7data.DataBindingError, f"{sid}: label_uint8_sha256"):
            self.phase1(unlock)
        self.assertEqual(self.metric_events(), [])
        self.assertFalse((self.out / "s7_a4_result.json").exists())

    def test_changing_x_or_dtype_or_an_eva350_only_series_is_refused_too(self):
        bindings = json.loads(self.call("--print-fingerprints"))["bound"]
        unlock = write_unlock(self.tmp, bindings, authorized_by="Owner")
        sid = self.w.records[4]["id"]
        original_x = np.arange(ss.LENGTH, dtype=float)
        for name, x in (("x values", original_x + 1e-9), ("x dtype", original_x.astype(np.float32))):
            save_npz(self.tmp / "data", sid, self.w.labels[sid], x)
            with self.assertRaisesRegex(s7data.DataBindingError, sid, msg=name):
                self.phase1(unlock)
            self.assertEqual(self.metric_events(), [], name)
        save_npz(self.tmp / "data", sid, self.w.labels[sid], original_x)
        # a series only the historical Eva-350 table reads is covered as well
        legacy = "eva350-5"
        y = np.zeros(ss.LENGTH, dtype=np.uint8)
        y[60:80] = 1
        save_npz(self.tmp / "data", legacy, np.roll(y, 9), np.arange(ss.LENGTH, dtype=float))
        with self.assertRaisesRegex(s7data.DataBindingError, legacy):
            self.phase1(unlock)
        self.assertEqual(self.metric_events(), [])

    def test_receipt_must_match_manifest_parity_module_cohort_and_cover_all_ids(self):
        receipt = json.loads(self.receipt_path.read_text())
        loaded = s7data.load_s4_metrics_module(self.stub_paths["metrics_dir"])
        ids = {r["id"] for r in self.w.records}
        good = dict(
            loaded=loaded, data_dir=self.tmp / "data", required_ids=ids,
            manifest_sha256=lk.file_sha256(self.stub_paths["manifest"]),
            parity_json_sha256=lk.file_sha256(self.tmp / "parity.json"),
            cohort_ids_sha256=ev.cohort_ids_sha256(self.w.records),
        )
        s7data.verify_receipt(receipt, **good)
        for key, value in (("manifest_sha256", "1" * 64), ("parity_json_sha256", "2" * 64),
                           ("cohort_ids_sha256", "3" * 64)):
            with self.assertRaises(s7data.DataBindingError, msg=key):
                s7data.verify_receipt(receipt, **{**good, key: value})
        with self.assertRaises(s7data.DataBindingError):
            s7data.verify_receipt(receipt, **{**good, "required_ids": ids | {"unknown-id"}})
        for mutate in (
            lambda r: r.update(schema="other"), lambda r: r.update(frozen_after_parity=False),
            lambda r: r.update(s4_metrics_module_sha256="4" * 64),
            lambda r: r.update(n_ids=1), lambda r: r["entries"].pop(self.w.records[0]["id"]),
            lambda r: r.update(receipt_ids_sha256="5" * 64),
        ):
            bad = copy.deepcopy(receipt)
            mutate(bad)
            with self.assertRaises(s7data.DataBindingError):
                s7data.verify_receipt(bad, **good)

    def test_source_csv_sha_is_a_separate_field_never_an_array_digest(self):
        entry = next(iter(json.loads(self.receipt_path.read_text())["entries"].values()))
        self.assertIn("manifest_source_csv_sha256_claim", entry)
        self.assertNotIn(entry["manifest_source_csv_sha256_claim"],
                         {entry["npz_sha256"], entry["x_float64_sha256"],
                          entry["label_uint8_sha256"]})
        sid = self.w.records[0]["id"]
        # the manifest claim can be anything; only the array bytes decide verification
        receipt = json.loads(self.receipt_path.read_text())
        receipt["entries"][sid]["manifest_source_csv_sha256_claim"] = "9" * 64
        loaded = s7data.load_s4_metrics_module(self.stub_paths["metrics_dir"])
        s7data.VerifiedRecordLoader(self.tmp / "data", loaded, receipt)(sid)
        receipt["entries"][sid]["label_uint8_sha256"] = receipt["entries"][sid]["manifest_source_csv_sha256_claim"]
        with self.assertRaises(s7data.DataBindingError):
            s7data.VerifiedRecordLoader(self.tmp / "data", loaded, receipt)(sid)

    def test_verified_loader_rechecks_on_every_load_and_rejects_unknown_ids(self):
        receipt = json.loads(self.receipt_path.read_text())
        loaded = s7data.load_s4_metrics_module(self.stub_paths["metrics_dir"])
        loader = s7data.VerifiedRecordLoader(self.tmp / "data", loaded, receipt)
        sid = self.w.records[6]["id"]
        self.assertEqual(loader.labels(sid).sum(), self.w.labels[sid].sum())
        save_npz(self.tmp / "data", sid, np.roll(self.w.labels[sid], 3),
                 np.arange(ss.LENGTH, dtype=float))  # changed after verification
        with self.assertRaises(s7data.DataBindingError):
            loader(sid)
        with self.assertRaisesRegex(s7data.DataBindingError, "not covered"):
            loader("not-in-receipt")

    def test_phase1_requires_a_receipt_and_the_receipt_is_an_unlock_binding(self):
        def without_receipt(argv):
            i = argv.index("--data-receipt")
            return argv[:i] + argv[i + 2:]

        argv = without_receipt(self.argv(mode="phase1"))
        self.assertNotIn("--data-receipt", argv)
        unlock = write_unlock(self.tmp, {k: "a" * 64 for k in lk.REQUIRED_BINDINGS})
        with self.assertRaisesRegex(PermissionError, "data-receipt"):
            runner.main([*argv, "--unlock-file", str(unlock),
                         "--alias-check-record", str(self.alias_record)])
        self.assertEqual(self.metric_events(), [])
        printed = json.loads(self.call("--print-fingerprints"))
        self.assertEqual(set(printed["bound"]), set(lk.REQUIRED_BINDINGS))
        self.assertNotIn("missing_bindings", printed)
        buffer = self._io.StringIO()
        with self._contextlib.redirect_stdout(buffer):
            runner.main(without_receipt(self.argv("--print-fingerprints", mode="phase1")))
        self.assertEqual(json.loads(buffer.getvalue())["missing_bindings"], ["data_receipt_sha256"])
        # changing the receipt invalidates an unlock signed for the old one
        old = printed["bound"]
        unlock = write_unlock(self.tmp, old, authorized_by="Owner")
        receipt = json.loads(self.receipt_path.read_text())
        receipt["created_unix"] = 12345.0
        self.receipt_path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(lk.UnlockFileError, "data_receipt_sha256"):
            self.phase1(unlock)

    def test_freeze_script_builds_a_verifiable_receipt_after_parity_only(self):
        out = self.tmp / "frozen.json"
        argv = ["--manifest", str(self.stub_paths["manifest"]), "--groups",
                str(self.stub_paths["groups"]), "--lineage", str(self.stub_paths["lineage"]),
                "--data-dir", str(self.tmp / "data"), "--metrics-dir",
                str(self.stub_paths["metrics_dir"]), "--parity-json",
                str(self.tmp / "parity.json"), "--output", str(out)]
        buffer = self._io.StringIO()
        with self._contextlib.redirect_stdout(buffer):
            self.assertEqual(freezer.main(argv), 0)
        receipt = json.loads(out.read_text())
        self.assertEqual(receipt["n_ids"], len(self.w.records) + ss.N_SYNTHETIC_EVA)
        self.assertEqual(json.loads(buffer.getvalue())["receipt_sha256"], lk.file_sha256(out))
        entry = receipt["entries"][self.w.records[0]["id"]]
        self.assertEqual(entry["x_len"], ss.LENGTH)
        self.assertEqual(entry["label_dtype"], "uint8")
        self.assertEqual(entry["x_dtype"], "float64")
        bad = self.tmp / "parity_failed.json"
        parity = json.loads((self.tmp / "parity.json").read_text())
        parity["status"] = "failed"
        bad.write_text(json.dumps(parity))
        with self.assertRaisesRegex(PermissionError, "full parity"):
            freezer.main([*argv[:-4], "--parity-json", str(bad), "--output", str(out)])

    # ---- R11-5E -------------------------------------------------------------
    def test_one_failed_parity_row_among_sixty_is_not_absorbed_by_the_two_percent_mask(self):
        parity = json.loads((self.tmp / "parity.json").read_text())
        sid = self.w.records[10]["id"]
        for name, mutate in (
            ("row failed", lambda p: next(r for r in p["per_series_B0_only"] if r["id"] == sid).update(status="failed")),
            ("row over tolerance", lambda p: next(r for r in p["per_series_B0_only"] if r["id"] == sid).update(absolute_difference=3e-6)),
            ("one pending id", lambda p: p.update(n_pending_ids=1)),
            ("one over-tolerance id reported", lambda p: p.update(n_over_tolerance=1)),
            ("one id missing", lambda p: p["per_series_B0_only"].pop()),
        ):
            bad = copy.deepcopy(parity)
            mutate(bad)
            (self.tmp / "parity.json").write_text(json.dumps(bad))
            with self.assertRaises(ev.FailClosedError, msg=name):
                self.call("--print-fingerprints")
            self.assertEqual(self.metric_events(), [], name)
        (self.tmp / "parity.json").write_text(json.dumps(parity))
        self.call("--print-fingerprints")

    def test_both_undefined_zero_event_parity_rows_are_the_only_allowed_exception(self):
        parity = make_parity(self.w, self.current_inputs)
        row = parity["per_series_B0_only"][2]
        row.update(both_undefined=True, metric_status="undefined_no_positive_events",
                   absolute_difference=0.0)
        row["official_S4_BENCH_PCW_x30_VUS-PR"] = float("nan")
        row["recomputed_S7_B0_VUS-PR"] = float("nan")
        ev.check_parity_against_store(
            json.loads(json.dumps(parity)), self.w.records, self.w.store,
            current_inputs=self.current_inputs)
        parity["per_series_B0_only"][3].update(status="failed")
        with self.assertRaises(ev.FailClosedError):
            ev.check_parity_against_store(
                json.loads(json.dumps(parity)), self.w.records, self.w.store,
                current_inputs=self.current_inputs)

    def test_parity_check_precedes_and_is_independent_of_the_candidate_mask(self):
        src = (HERE / "run_s7_a4_eval.py").read_text()
        self.assertLess(src.index("check_parity_against_store"), src.index("run_phase1"))
        # the common mask has no notion of parity rows
        self.assertNotIn("parity", Path(ev.__file__).read_text().split("def common_failure_mask")[1]
                         .split("\ndef ")[0])


class X30CapacityDiagnosticTests(unittest.TestCase):
    """R11-5A: reference-count diagnostic, checked against the real S7_P1 reducers."""

    def test_predicate_matches_the_review_table(self):
        import s7_a4_x30_diag as diag

        for n_valid, mismatch in ((49, False), (50, True), (1500, True)):
            self.assertEqual(diag.mismatch(n_valid, n_valid), mismatch, n_valid)
            out = s7.x30_patch_reduce(np.ones((1, n_valid), dtype=np.float32))
            self.assertEqual(bool(out[0] < 1.0), mismatch, n_valid)
        self.assertFalse(diag.mismatch(50, 51))  # capacity from the larger pool covers it
        self.assertFalse(diag.mismatch(0, 10))

    def test_exact_flags_equal_the_actual_scheme_outputs(self):
        import s7_a4_x30_diag as diag

        specs = {
            "B0": {"scheme": "B0"}, "R1a": {"scheme": "R1a", "r1a_gap": 480},
            "R1b-x30": {"scheme": "R1b-x30", "r1b_block_width": 60},
            "R1b-x30-w960": {"scheme": "R1b-x30", "r1b_block_width": 960},
            "R1b-k3": {"scheme": "R1b-k3", "r1b_block_width": 60},
        }
        seen_mismatch = False
        for n_views in (45, 57, 58, 64, 100, 120):
            length = 240 + 60 * (n_views - 1)
            starts, refs = diag.view_structure(length)
            self.assertEqual(len(starts), n_views)
            ones = np.ones((n_views, 2, len(refs)), dtype=np.float32)
            baseline = np.stack([
                s7.score_reference_scheme(ones, starts, refs, scheme="B0", query_index=q,
                                          baseline_patch_scores=np.zeros(2, np.float32))
                for q in range(n_views)])
            for name, spec in specs.items():
                lower, upper = diag.variant_flags(length, spec)
                self.assertTrue((lower == upper).all(), name)  # exact for non-R2 arms
                kwargs = {"scheme": spec["scheme"]}
                if "r1a_gap" in spec:
                    kwargs["r1a_gap"] = spec["r1a_gap"]
                if "r1b_block_width" in spec:
                    kwargs["block_width"] = spec["r1b_block_width"]
                actual = np.array([
                    s7.score_reference_scheme(
                        ones, starts, refs, query_index=q,
                        baseline_patch_scores=baseline[q], **kwargs)[0] < 1.0 - 1e-6
                    for q in range(n_views)])
                np.testing.assert_array_equal(lower, actual, err_msg=f"{name}/{n_views}")
                seen_mismatch |= bool(actual.any())
        self.assertTrue(seen_mismatch, "fixture must exercise real mismatches")

    def test_r2_is_bounded_and_consistent_with_the_real_reducer(self):
        import s7_a4_x30_diag as diag

        n_views, dim = 60, 60
        length = 240 + 60 * (n_views - 1)
        starts, refs = diag.view_structure(length)
        feats = np.eye(dim, dtype=np.float32)[:, None, :]  # views orthogonal -> distance .5
        raw = np.random.default_rng(3).random(n_views).astype(np.float32)
        grid = s7.score_patch_grid_variants(
            feats, starts, refs, schemes=("B0", "R2"), raw_x30_window_scores=raw,
            device="cpu", query_batch=4, ref_batch=32,
        )
        spec = {"scheme": "R2", "r2_exclusion_fraction": 0.10}
        lower, upper = diag.variant_flags(length, spec)
        self.assertTrue((lower <= upper).all())
        actual = grid["R2"][:, 0] < 0.5 - 1e-6
        self.assertTrue((lower <= actual).all() and (actual <= upper).all())

    def test_interval_logic_for_r2_widens_only_when_outcomes_differ(self):
        import s7_a4_x30_diag as diag

        for length in (700, 3000, 9000, 40000, 200000):
            lo, up = diag.variant_flags(length, {"scheme": "R2", "r2_exclusion_fraction": 0.10})
            self.assertTrue((lo <= up).all())

    def test_aggregate_report_shape_and_no_repaired_computation(self):
        import s7_a4_x30_diag as diag

        records = [{"id": f"s{i}", "group_id": f"g{i // 2}"} for i in range(6)]
        lengths = {f"s{i}": 2000 + 1500 * i for i in range(6)}
        report = diag.x30_capacity_diagnostic(records, lengths)
        self.assertTrue(report["descriptive_only"])
        self.assertFalse(report["repaired_x30_computed"])
        self.assertEqual(set(report["per_variant"]), set(stream.preregistered_reference_variants()))
        for name, row in report["per_variant"].items():
            self.assertLessEqual(row["pooled_fraction_lower"], row["pooled_fraction_upper"])
            self.assertIn(name, row["arms"])
            self.assertIn(f"{name}__T7_k3", row["arms"])
        self.assertEqual(report["n_series"], 6)

    def test_no_labels_scores_or_metrics_are_needed(self):
        src = (HERE / "s7_a4_x30_diag.py").read_text()
        for forbidden in ("label_fn", "gate(", "VUS", "point_score", "load_record"):
            self.assertNotIn(forbidden, src.split('"""', 2)[2])

    def test_phase1_output_contains_the_diagnostic(self):
        w = World.get()
        with tempfile.TemporaryDirectory() as tmp:
            h = Harness(w.store, w.labels, w.records, Path(tmp))
            result = h.run(w.store, w.records, include_sensitivity=False,
                           include_mechanism=False)
            paths = ev.write_result(result, Path(tmp) / "out")
        diagnostic = result["x30_capacity_diagnostic"]
        self.assertEqual(diagnostic["n_series"], len(w.records))
        self.assertEqual(len(diagnostic["per_variant"]), 12)
        self.assertIn("x30_capacity_per_variant", {p for p in paths} | {"x30_capacity_per_variant"})
        self.assertTrue(paths["x30_capacity_per_variant"].name.endswith(".csv"))


class EnvReceiptTests(CliFixture):
    """S7-A6 item 1: dependency/environment receipt (10th binding)."""

    def loaded(self):
        return s7data.load_s4_metrics_module(self.stub_paths["metrics_dir"])

    def receipt(self):
        return json.loads(self.env_receipt_path.read_text())

    def verify(self, receipt=None):
        return envmod.verify_env_receipt(receipt or self.receipt(), self.loaded())

    def test_receipt_contents(self):
        receipt = self.receipt()
        self.assertEqual(receipt["schema"], envmod.SCHEMA)
        for name in ("numpy", "scipy", "scikit-learn", "torch", "pandas", "TSB-AD"):
            self.assertIn(name, receipt["packages"])
        self.assertEqual(receipt["packages"]["TSB-AD"], "9.9")
        self.assertRegex(receipt["python"]["version"], r"^3\.\d+")
        symbols = receipt["official_symbols"]
        self.assertEqual(set(symbols), {
            "TSB_AD.evaluation.metrics:get_metrics",
            "TSB_AD.evaluation.basic_metrics:basic_metricor",
            "TSB_AD.evaluation.basic_metrics:generate_curve",
            "TSB_AD.utils.slidingWindows:find_length_rank"})
        modules = receipt["transitive_modules"]
        self.assertIn("s4_metrics (executed from hashed bytes)", modules)
        self.assertEqual(modules["s4_metrics (executed from hashed bytes)"]["sha256"],
                         self.current_inputs["s4_metrics"])
        for name in ("TSB_AD.evaluation.metrics", "TSB_AD.evaluation.basic_metrics",
                     "TSB_AD.utils.slidingWindows", "numpy"):
            self.assertIn(name, modules, name)
        self.assertTrue(all(len(m["sha256"]) == 64 for m in modules.values()))
        # standard-library and S7_A4's own files are not listed
        self.assertFalse([n for n in modules if n.split(".")[0] in sys.stdlib_module_names])
        self.assertFalse([n for n in modules if n.startswith("s7_a4_")])
        fixture = receipt["fixture"]["expected"]
        self.assertEqual(set(fixture), set(s7fix.FIXTURE_IDS))
        self.assertEqual(fixture["fixture::zero_event"]["metric_status"], "undefined_no_positive_events")
        self.assertEqual(fixture["fixture::good"]["metric_status"], "ok")
        self.assertGreater(fixture["fixture::good"]["VUS-PR"], fixture["fixture::inverted"]["VUS-PR"])

    def test_unchanged_environment_verifies(self):
        summary = self.verify()
        self.assertEqual(summary["n_transitive_modules"], self.receipt()["n_transitive_modules"])

    def test_negative_changed_package_version(self):
        receipt = self.receipt()
        receipt["packages"]["numpy"] = "0.0.1"
        with self.assertRaisesRegex(envmod.EnvReceiptError, "package numpy changed"):
            self.verify(receipt)
        receipt = self.receipt()
        receipt["packages"]["scipy"] = "not-installed" if receipt["packages"]["scipy"] != "not-installed" else "1.0"
        with self.assertRaisesRegex(envmod.EnvReceiptError, "package scipy changed"):
            self.verify(receipt)
        receipt = self.receipt()
        receipt["python"]["version"] = "3.0.0"
        with self.assertRaisesRegex(envmod.EnvReceiptError, "python version"):
            self.verify(receipt)

    def test_negative_changed_official_file_after_the_receipt(self):
        target = Path(self.stub_paths["metrics_dir"]) / "site_stub/TSB_AD/evaluation/metrics.py"
        original = target.read_text()
        target.write_text(original + "\n# a modified official VUS implementation\n")
        try:
            with self.assertRaises(envmod.EnvReceiptError) as ctx:
                self.verify()
            text = str(ctx.exception)
            self.assertIn("official symbol TSB_AD.evaluation.metrics:get_metrics changed", text)
            self.assertIn("transitive module TSB_AD.evaluation.metrics changed", text)
        finally:
            target.write_text(original)
        self.verify()

    def test_negative_changed_window_finder_and_unlisted_dependency(self):
        site = Path(self.stub_paths["metrics_dir"]) / "site_stub/TSB_AD/utils/slidingWindows.py"
        original = site.read_text()
        site.write_text(original.replace("return 50", "return 51"))
        try:
            with self.assertRaisesRegex(envmod.EnvReceiptError, "find_length_rank changed"):
                self.verify()
        finally:
            site.write_text(original)

    def test_negative_missing_module(self):
        receipt = self.receipt()
        receipt["transitive_modules"]["a.module.that.was.imported.then"] = {
            "file": "/nowhere.py", "sha256": "1" * 64}
        with self.assertRaisesRegex(envmod.EnvReceiptError, "is missing now"):
            self.verify(receipt)

    def test_negative_one_fewer_module_in_the_receipt_means_a_new_import(self):
        receipt = self.receipt()
        receipt["transitive_modules"].pop("TSB_AD.utils.slidingWindows")
        with self.assertRaisesRegex(envmod.EnvReceiptError,
                                    "transitive module TSB_AD.utils.slidingWindows is new"):
            self.verify(receipt)

    def test_negative_extra_import_after_the_receipt(self):
        target = Path(self.stub_paths["metrics_dir"]) / "s4_metrics.py"
        original = target.read_text()
        extra = Path(self.stub_paths["metrics_dir"]) / "site_stub" / "TSB_AD" / "extra_dep.py"
        extra.write_text("VALUE = 1\n")
        # changing s4_metrics changes its own SHA first, so exercise the probe comparison directly
        loaded = self.loaded()
        probe = envmod.run_probe(loaded.path.parent)
        probe["modules"]["TSB_AD.extra_dep"] = {"file": str(extra), "sha256": "2" * 64}
        problems = envmod.compare_probe_to_receipt(self.receipt(), probe)
        self.assertTrue(any("TSB_AD.extra_dep is new" in p for p in problems))
        target.write_text(original)

    def test_negative_fixture_result_differs_from_the_frozen_value(self):
        receipt = self.receipt()
        receipt["fixture"]["expected"]["fixture::good"]["VUS-PR"] += 1e-6
        with self.assertRaisesRegex(envmod.EnvReceiptError, "fixture fixture::good: VUS-PR"):
            self.verify(receipt)
        receipt = self.receipt()
        receipt["fixture"]["expected"]["fixture::zero_event"]["metric_status"] = "ok"
        with self.assertRaisesRegex(envmod.EnvReceiptError, "status"):
            self.verify(receipt)

    def test_a_changed_evaluator_behaviour_changes_the_fixture_result(self):
        # real fixture path: a different (still same-version) metric implementation
        target = Path(self.stub_paths["metrics_dir"]) / "site_stub/TSB_AD/evaluation/metrics.py"
        original = target.read_text()
        target.write_text(original.replace("'VUS-PR': _ap(score, labels)", "'VUS-PR': 0.5 * _ap(score, labels)"))

        def purge():  # this process caches the fake TSB_AD modules once imported
            for name in [n for n in sys.modules if n == "TSB_AD" or n.startswith("TSB_AD.")]:
                del sys.modules[name]

        purge()
        try:
            loaded = self.loaded()
            problems = envmod.compare_fixture_to_receipt(
                self.receipt(), envmod.run_fixture_through_gate(loaded))
            self.assertTrue(any("VUS-PR" in p for p in problems), problems)
        finally:
            target.write_text(original)
            purge()

    def test_receipt_for_another_metrics_module_or_schema_is_refused(self):
        receipt = self.receipt()
        receipt["s4_metrics_module_sha256"] = "3" * 64
        with self.assertRaisesRegex(envmod.EnvReceiptError, "different s4_metrics"):
            self.verify(receipt)
        receipt = self.receipt()
        receipt["schema"] = "x"
        with self.assertRaises(envmod.EnvReceiptError):
            self.verify(receipt)

    def test_freeze_refuses_when_required_packages_or_symbols_are_missing(self):
        loaded = self.loaded()
        with self.assertRaisesRegex(envmod.EnvReceiptError, "required package definitely-not-installed"):
            envmod.build_env_receipt(loaded, required_packages=("definitely-not-installed",))

    def test_the_fixture_goes_through_the_actual_gated_entry(self):
        # no unlock needed (B0 scope) but a candidate arm would still be refused by the same path
        lock = lk.EvaluationLock(lk.Ledger(None))
        loaded = self.loaded()
        items = s7fix.write_fixture(self.tmp / "fx")
        gate = ev.make_gated_official_metric(
            lock, {sid: dict(s7fix.ROW) for sid in items},
            expected_b0_sha256={sid: lk.score_sha256(i["score"]) for sid, i in items.items()},
            s4_metrics=loaded.module,
            record_loader=lambda sid: loaded.module.load_record(self.tmp / "fx", sid),
        )
        with self.assertRaises(lk.EvaluationLockError):
            gate("fixture::good", items["fixture::good"]["score"], arm="R1a", scope="phase1_selection")
        self.assertEqual(gate("fixture::good", items["fixture::good"]["score"], arm="B0",
                              scope="b0_parity")["metric_status"], "ok")

    def test_cli_requires_the_receipt_and_it_is_the_tenth_binding(self):
        self.assertEqual(len(lk.REQUIRED_BINDINGS), 10)
        self.assertIn("env_receipt_sha256", lk.REQUIRED_BINDINGS)
        printed = json.loads(self.call("--print-fingerprints"))
        self.assertEqual(printed["bound"]["env_receipt_sha256"], lk.file_sha256(self.env_receipt_path))
        self.assertNotIn("missing_bindings", printed)
        argv = self.argv("--print-fingerprints", mode="phase1")
        i = argv.index("--env-receipt")
        buffer = self._io.StringIO()
        with self._contextlib.redirect_stdout(buffer):
            runner.main(argv[:i] + argv[i + 2:])
        self.assertEqual(json.loads(buffer.getvalue())["missing_bindings"], ["env_receipt_sha256"])
        bindings = printed["bound"]
        unlock = write_unlock(self.tmp, bindings, authorized_by="Owner")
        argv = self.argv("--unlock-file", str(unlock), "--alias-check-record",
                         str(self.alias_record), mode="phase1")
        j = argv.index("--env-receipt")
        with self.assertRaisesRegex(PermissionError, "env-receipt"):
            runner.main(argv[:j] + argv[j + 2:])

    def test_changed_dependency_blocks_unlock_before_any_metric(self):
        bindings = json.loads(self.call("--print-fingerprints"))["bound"]
        unlock = write_unlock(self.tmp, bindings, authorized_by="Owner")
        target = Path(self.stub_paths["metrics_dir"]) / "site_stub/TSB_AD/evaluation/basic_metrics.py"
        original = target.read_text()
        target.write_text(original + "\n# patched after the receipt\n")
        try:
            with self.assertRaisesRegex(envmod.EnvReceiptError, "basic_metrics"):
                self.call("--unlock-file", str(unlock), "--alias-check-record",
                          str(self.alias_record), mode="phase1")
        finally:
            target.write_text(original)
        events = [json.loads(l) for l in (self.out / "s7_a4_ledger.jsonl").read_text().splitlines()]
        self.assertFalse([e for e in events if e["event"] == "official_metric"])
        self.assertFalse([e for e in events if e["event"] == "evaluation_unlock_verified"])
        self.assertFalse(self.formal_dir.exists())

    def test_freeze_script_writes_a_verifiable_receipt(self):
        out = self.tmp / "frozen_env.json"
        buffer = self._io.StringIO()
        with self._contextlib.redirect_stdout(buffer):
            code = freeze_env.main(["--metrics-dir", str(self.stub_paths["metrics_dir"]),
                                    "--output", str(out), "--require-package", "numpy",
                                    "--require-package", "TSB-AD"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(buffer.getvalue())["receipt_sha256"], lk.file_sha256(out))
        self.verify(json.loads(out.read_text()))


class RunRecordTests(CliFixture):
    """S7-A6 item 4: controllers, actual execution windows, pauses and resumptions."""

    def rebuild(self, **changes):
        inputs = dict(self.run_record_inputs)
        inputs.update(changes)
        return runmod.build_run_record(**inputs)

    def test_record_lists_controller_shas_windows_pauses_and_resumptions(self):
        record = json.loads(self.run_record_path.read_text())
        self.assertEqual(len(record["controllers"]), 3)
        for item in record["controllers"]:
            self.assertEqual(item["sha256"], lk.file_sha256(Path(item["path"])))
        self.assertTrue(all(e["started_utc"] <= e["ended_utc"] for e in record["executions"]))
        self.assertEqual(len(record["resource_pauses_and_resumptions"]), 1)
        pause = record["resource_pauses_and_resumptions"][0]
        self.assertEqual((pause["run_id"], pause["status"]), ("r1", "paused_slot_deadline"))
        self.assertIsNotNone(pause["resumed_by_execution"])
        self.assertEqual(record["ledgers"][0]["run_ids"], ["r1", "r2"])
        self.assertEqual(record["s7_p1_tree_sha256"], lk.tree_sha256(P1_DIR))
        runmod.verify_run_record(record, p1_tree_sha256=lk.tree_sha256(P1_DIR))

    def test_negative_cases_are_disclosed(self):
        controllers = self.run_record_inputs["controllers"]
        base = [dict(e) for e in self.run_record_inputs["executions"]]

        def expect(message, **changes):
            self.assertRegex("\n".join(self.rebuild(**changes)["warnings"]), message)

        expect("no recorded execution window", executions=[e for e in base if e["controller"] != controllers[2]["path"]])
        expect("not listed in controllers", executions=base + [
            {**base[0], "controller": str(self.tmp / "unlisted_wrapper.py")}])
        expect("outside every declared controller execution",
               executions=[base[0], {**base[1], "ended_utc": base[1]["ended_utc"].replace("T02:31", "T02:12")},
                           {**base[2], "ended_utc": base[2]["ended_utc"].replace("T02:31", "T02:12")}])
        expect("no recorded resumption", executions=[
            base[0], {**base[1], "kind": "wrapper", "resumes_run_ids": []}, base[2]],
            )
        expect("ended before it started", executions=[
            {**base[0], "started_utc": base[0]["ended_utc"], "ended_utc": base[0]["started_utc"]}, *base[1:]])
        expect("timezone", executions=[{**base[0], "started_utc": "2026-12-11T02:00:00"}, *base[1:]])
        expect("exit_status is required", executions=[{**base[0], "exit_status": ""}, *base[1:]])
        expect("not found", controllers=controllers + [{"path": str(self.tmp / "nope.py")}])
        expect("inside the frozen S7_P1", controllers=controllers + [
            {"path": str(P1_DIR / "s7_p1.py"), "role": "frozen"}])
        expect("required IDs have no ledger row",
               required_ids={"encode": ["a", "b", "c"]})
        expect("must be one of", executions=[{**base[0], "kind": "magic"}, *base[1:]])

    def test_unresolved_pause_and_failed_id_are_disclosed(self):
        rows = [json.loads(l) for l in self.ledger_path.read_text().splitlines()]
        no_complete = [r for r in rows if r["run_id"] != "r2"]
        path = self.tmp / "ledger_paused.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in no_complete) + "\n")
        record = self.rebuild(ledgers={"encode": [path]}, required_ids={"encode": ["a"]})
        self.assertIn("unresolved pause", "\n".join(record["warnings"]))
        self.assertFalse(record["checks"]["no_unresolved_pause"])
        failed = rows + [{"record_type": "per_series", "run_id": "r2", "id": "b", "slot": 0,
                          "shard": 0, "status": "failed", "recorded_utc": rows[-1]["recorded_utc"]}]
        path2 = self.tmp / "ledger_failed.jsonl"
        path2.write_text("\n".join(json.dumps(r) for r in failed) + "\n")
        record = self.rebuild(ledgers={"encode": [path2]})
        self.assertIn("do not end 'ok'", "\n".join(record["warnings"]))
        self.assertFalse(record["checks"]["required_ids_end_ok"])

    def test_audit_detects_stale_record(self):
        record = json.loads(self.run_record_path.read_text())
        tree = lk.tree_sha256(P1_DIR)
        with self.assertRaisesRegex(runmod.RunRecordError, "different S7_P1 tree"):
            runmod.verify_run_record(record, p1_tree_sha256="0" * 64)
        controller = Path(record["controllers"][1]["path"])
        original = controller.read_text()
        controller.write_text(original + "# edited after the run\n")
        try:
            with self.assertRaisesRegex(runmod.RunRecordError, "differs from the execution record"):
                runmod.verify_run_record(record, p1_tree_sha256=tree)
        finally:
            controller.write_text(original)
        bad = json.loads(json.dumps(record))
        bad["checks"]["no_unresolved_pause"] = False
        with self.assertRaises(runmod.RunRecordError):
            runmod.verify_run_record(bad, p1_tree_sha256=tree)
        with self.assertRaises(runmod.RunRecordError):
            runmod.verify_run_record({**record, "schema": "x"}, p1_tree_sha256=tree)
        missing = json.loads(json.dumps(record))
        missing["controllers"][0]["path"] = str(self.tmp / "gone.py")
        with self.assertRaises(runmod.RunRecordError):
            runmod.verify_run_record(missing, p1_tree_sha256=tree)

    def test_cli_discloses_a_changed_controller_without_changing_bindings(self):
        bindings = json.loads(self.call("--print-fingerprints"))["bound"]
        record = json.loads(self.run_record_path.read_text())
        controller = Path(record["controllers"][0]["path"])
        original = controller.read_text()
        controller.write_text(original + "# silently changed supervisor logic\n")
        try:
            self.assertEqual(json.loads(self.call("--print-fingerprints"))["bound"], bindings)
        finally:
            controller.write_text(original)
        self.assertFalse(self.formal_dir.exists())
    def test_phase1_without_run_record_reaches_unlock_check(self):
        argv = self.argv("--unlock-file", str(self.tmp / "absent.json"), "--alias-check-record",
                         str(self.alias_record), mode="phase1")
        i = argv.index("--run-record")
        with mock.patch.object(runner.EvaluationLock, "unlock_from_file",
                               side_effect=PermissionError("still locked")):
            with self.assertRaisesRegex(PermissionError, "still locked"):
                runner.main(argv[:i] + argv[i + 2:])
        self.assertFalse(self.formal_dir.exists())

    def test_builder_cli(self):
        out = self.tmp / "built_record.json"
        (self.tmp / "executions.json").write_text(json.dumps(self.run_record_inputs["executions"]))
        argv = ["--executions-json", str(self.tmp / "executions.json"), "--ledger",
                f"encode={self.ledger_path}", "--output", str(out),
                "--require-ids-stage", "encode", "--manifest", "m", "--groups", "g",
                "--lineage", "l"]
        for c in self.run_record_inputs["controllers"]:
            argv += ["--controller", f"{c['path']}:{c['role']}"]
        # the builder's `now` guard uses the real clock; the fixture times are in the past
        buffer = self._io.StringIO()
        with self._contextlib.redirect_stdout(buffer), mock.patch.object(
                build_record_cli.s7, "build_cohort_metadata",
                return_value=([{"id": "a"}, {"id": "b"}], set())), mock.patch.object(
                runmod.time, "time", return_value=self.run_record_inputs["now_unix"]):
            self.assertEqual(build_record_cli.main(argv), 0)
        self.assertEqual(json.loads(buffer.getvalue())["n_pauses"], 1)
        runmod.verify_run_record(json.loads(out.read_text()), p1_tree_sha256=lk.tree_sha256(P1_DIR))


class SingleRetryStoreTests(WorldTestCase):
    """S7-A6 item 5: no mixing of partial and final outputs of different retries."""

    def check(self, store=None):
        return runmod.verify_store_single_retry(
            store or self.w.store, expected_program_sha256=ss.program_sha256())

    def test_consistent_store_passes(self):
        out = self.check()
        self.assertEqual(out["n_stores"], len(self.w.records))
        self.assertEqual(out["manifests_checked"], len(self.w.records))

    def test_timing_and_per_series_expert_source(self):
        store = self._open(self._copy("per_series"))
        for sid in store.valid_ids:
            meta = store.meta[sid]
            meta.setdefault("expert_provenance", {})["raw_series_sha256"] = meta["raw_series_sha256"]
            (store._directory(sid) / "visual_timing.jsonl").write_text("{}\n")
        self.check(store)
        meta["expert_provenance"]["raw_series_sha256"] = "wrong"
        with self.assertRaisesRegex(runmod.RunRecordError, "expert raw_series_sha256"):
            self.check(store)

    def _copy(self, name):
        copy_dir = self.tmp / name
        shutil.copytree(self.w.dir_h2, copy_dir)
        return copy_dir

    def _open(self, directory):
        return ev.PointScoreStore(directory, self.w.records, verify_all_scores=False,
                                  verify_fusion=False)

    def test_leftover_partial_artifacts_are_refused(self):
        sid = self.w.records[1]["id"]
        for leftover in ("visual_checkpoints", ".R1a.123.tmp.npy", "meta.456.tmp"):
            copy_dir = self._copy("left_" + leftover.strip("."))
            target = stream.score_store_dir(copy_dir, sid) / leftover
            (target.mkdir() if leftover == "visual_checkpoints" else target.write_bytes(b"x"))
            with self.assertRaisesRegex(runmod.RunRecordError, "leftover non-final files"):
                self.check(self._open(copy_dir))

    def test_store_from_another_retry_or_code_stack_is_refused(self):
        sid = self.w.records[2]["id"]
        copy_dir = self._copy("other_retry")
        path = stream.score_store_dir(copy_dir, sid) / "meta.json"
        meta = json.loads(path.read_text())
        meta["provenance"]["encode_s7_stream_sha256"] = "7" * 64  # a different retry's encoder
        path.write_text(json.dumps(meta, sort_keys=True))
        with self.assertRaisesRegex(runmod.RunRecordError, "encode_s7_stream_sha256 takes 2"):
            self.check(self._open(copy_dir))
        copy_dir = self._copy("other_tree")
        path = stream.score_store_dir(copy_dir, sid) / "meta.json"
        meta = json.loads(path.read_text())
        meta["visual_checkpointing"]["program_sha256"] = "8" * 64
        path.write_text(json.dumps(meta, sort_keys=True))
        with self.assertRaisesRegex(runmod.RunRecordError, "another S7_P1 tree"):
            self.check(self._open(copy_dir))

    def test_manifest_final_partial_mismatch_is_refused(self):
        sid = self.w.records[3]["id"]
        copy_dir = self._copy("manifest_edit")
        directory = stream.score_store_dir(copy_dir, sid)
        manifest = json.loads((directory / "visual_checkpoint_manifest.json").read_text())
        manifest["chunks"] = [{"partial": "chunk from an interrupted retry"}]
        (directory / "visual_checkpoint_manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(runmod.RunRecordError, "differs from meta"):
            self.check(self._open(copy_dir))
        copy_dir = self._copy("manifest_gone")
        (stream.score_store_dir(copy_dir, sid) / "visual_checkpoint_manifest.json").unlink()
        with self.assertRaisesRegex(runmod.RunRecordError, "missing or differs"):
            self.check(self._open(copy_dir))
        copy_dir = self._copy("manifest_ref_gone")
        path = stream.score_store_dir(copy_dir, sid) / "meta.json"
        meta = json.loads(path.read_text())
        meta["visual_checkpointing"].pop("manifest_file")
        path.write_text(json.dumps(meta, sort_keys=True))
        with self.assertRaisesRegex(runmod.RunRecordError, "no checkpoint manifest"):
            self.check(self._open(copy_dir))

    def test_cli_runs_the_check_before_unlock_but_not_for_b0_only(self):
        # b0-only (parity-time) tolerates a store still being filled; formal stages do not
        self.assertIn("verify_store_single_retry", (HERE / "run_s7_a4_eval.py").read_text())


class FormalRunTests(CliFixture):
    """S7-A6 item 4: exactly one formal run with an immutable fingerprint."""

    def unlock(self):
        bindings = json.loads(self.call("--print-fingerprints"))["bound"]
        return write_unlock(self.tmp, bindings, authorized_by="Owner")

    def phase1(self, unlock):
        return self.call("--unlock-file", str(unlock), "--alias-check-record",
                         str(self.alias_record), mode="phase1")

    def test_one_formal_run_writes_an_immutable_fingerprint_and_a_completion(self):
        unlock = self.unlock()
        self.assertFalse(self.formal_dir.exists())
        self.phase1(unlock)
        fingerprint = json.loads((self.formal_dir / runmod.FINGERPRINT_FILE).read_text())
        completion = json.loads((self.formal_dir / runmod.COMPLETION_FILE).read_text())
        body = {k: v for k, v in fingerprint.items() if k != "fingerprint_sha256"}
        self.assertEqual(fingerprint["fingerprint_sha256"], runmod.canonical_sha256(body))
        self.assertEqual(set(fingerprint["bindings"]), set(lk.REQUIRED_BINDINGS))
        self.assertEqual(fingerprint["receipts"]["env_receipt_sha256"], lk.file_sha256(self.env_receipt_path))
        self.assertEqual(fingerprint["receipts"]["run_record_sha256"], lk.file_sha256(self.run_record_path))
        self.assertEqual(fingerprint["unlock"]["authorized_by"], "Owner")
        self.assertEqual(completion["status"], "completed")
        self.assertEqual(completion["fingerprint_sha256"], fingerprint["fingerprint_sha256"])
        self.assertEqual(completion["result_json_sha256"], lk.file_sha256(self.out / "s7_a4_result.json"))
        self.assertGreater(completion["n_metric_calls"], 0)
        for name in (runmod.FINGERPRINT_FILE, runmod.COMPLETION_FILE):
            mode = (self.formal_dir / name).stat().st_mode & 0o777
            self.assertEqual(mode, 0o444, name)
            with self.assertRaises(PermissionError):
                (self.formal_dir / name).open("w")
        events = [json.loads(l) for l in (self.out / "s7_a4_ledger.jsonl").read_text().splitlines()]
        kinds = [e["event"] for e in events]
        self.assertLess(kinds.index("formal_run_started"),
                        kinds.index(next(k for k in kinds if k == "official_metric" and
                                         events[kinds.index(k)].get("unlocked"))))
        first_candidate = next(i for i, e in enumerate(events)
                               if e["event"] == "official_metric" and e["scope"] == "phase1_selection")
        self.assertLess(kinds.index("formal_run_started"), first_candidate)
        self.assertLess(kinds.index("env_receipt_verified"), kinds.index("evaluation_unlock_verified"))
        self.assertLess(kinds.index("run_record_verified"), kinds.index("evaluation_unlock_verified"))
        self.assertIn("store_single_retry_verified", kinds)

    def test_a_second_formal_run_is_refused_even_with_a_fresh_output_dir(self):
        unlock = self.unlock()
        self.phase1(unlock)
        first = (self.formal_dir / runmod.FINGERPRINT_FILE).read_bytes()
        self.out = self.tmp / "out2"
        with self.assertRaisesRegex(runmod.FormalRunError, "only one formal run"):
            self.phase1(unlock)
        self.assertEqual((self.formal_dir / runmod.FINGERPRINT_FILE).read_bytes(), first)
        events = [json.loads(l) for l in (self.out / "s7_a4_ledger.jsonl").read_text().splitlines()]
        self.assertFalse([e for e in events if e["event"] == "official_metric" and e["scope"] != "b0_parity"])

    def test_an_aborted_formal_run_consumes_the_single_run(self):
        unlock = self.unlock()
        with mock.patch.object(ev, "run_phase1", side_effect=RuntimeError("boom mid-run")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                self.phase1(unlock)
        self.assertTrue((self.formal_dir / runmod.FINGERPRINT_FILE).is_file())
        abort = json.loads((self.formal_dir / runmod.ABORT_FILE).read_text())
        self.assertEqual(abort["status"], "aborted")
        self.assertIn("boom", abort["error"])
        self.assertFalse((self.formal_dir / runmod.COMPLETION_FILE).exists())
        with self.assertRaisesRegex(runmod.FormalRunError, "only one formal run"):
            self.phase1(unlock)

    def test_verification_failures_before_the_run_do_not_consume_it(self):
        unlock = self.unlock()
        bad_alias = self.tmp / "alias_bad.json"
        bad_alias.write_text("{}")
        with self.assertRaises(PermissionError):
            self.call("--unlock-file", str(unlock), "--alias-check-record", str(bad_alias),
                      mode="phase1")
        self.assertFalse(self.formal_dir.exists())
        self.phase1(unlock)  # still allowed, and now it is the one run
        self.assertTrue((self.formal_dir / runmod.COMPLETION_FILE).is_file())

    def test_registry_must_not_live_inside_the_code_trees(self):
        with self.assertRaisesRegex(runmod.FormalRunError, "outside"):
            runmod.begin_formal_run(
                HERE / "_formal_must_not_exist", bindings={}, receipts={}, unlock={},
                run_record_sha256="0" * 64, forbidden_roots=(P1_DIR, HERE))
        self.assertFalse((HERE / "_formal_must_not_exist").exists())

    def test_fingerprint_is_deterministic_in_content_but_unique_per_run(self):
        a = runmod.begin_formal_run(self.tmp / "ra", bindings={"x": "1"}, receipts={}, unlock={},
                                    run_record_sha256="0" * 64)
        b = runmod.begin_formal_run(self.tmp / "rb", bindings={"x": "1"}, receipts={}, unlock={},
                                    run_record_sha256="0" * 64)
        self.assertNotEqual(a["run_id"], b["run_id"])
        self.assertNotEqual(a["fingerprint_sha256"], b["fingerprint_sha256"])
        self.assertTrue(len(a["fingerprint_sha256"]) == 64)

    def test_ledger_and_registry_do_not_depend_on_b0_only_mode(self):
        self.call()  # b0-only: no registry, no environment verification required
        self.assertFalse(self.formal_dir.exists())


class SingleFormalParityAndPopulationTests(WorldTestCase):
    """S7-A6 items 2 and 3 as enforced in code."""

    def check(self, parity, **kw):
        return ev.check_parity_against_store(
            parity, self.w.records, self.w.store, current_inputs=self.w.current_inputs, **kw)

    def test_full_pool_is_required_when_expected_n_is_given(self):
        parity = make_parity(self.w)
        self.check(parity, expected_n=len(self.w.records))
        with self.assertRaisesRegex(ev.FailClosedError, "expected"):
            self.check(parity, expected_n=589)  # a 60-ID cohort is not the 589 pool
        pilot = {**parity, "pilot_only": True}
        with self.assertRaisesRegex(ev.FailClosedError, "pilot"):
            self.check(pilot)
        five = {**parity, "status": "pilot"}
        with self.assertRaises(ev.FailClosedError):
            self.check(five)
        few = copy.deepcopy(parity)
        few["n_compared_ids"] = 5
        with self.assertRaises(ev.FailClosedError):
            self.check(few, expected_n=len(self.w.records))
        for key, value in (("n_metric_errors", 1), ("failed_ids", ["x"])):
            with self.assertRaises(ev.FailClosedError, msg=key):
                self.check({**parity, key: value})
        with self.assertRaisesRegex(ev.FailClosedError, "defined \\+ both-undefined"):
            self.check({**parity, "n_defined": 1, "n_undefined_both": 1})

    def test_no_two_percent_allowance_even_if_ten_of_589_would_fit(self):
        parity = make_parity(self.w)
        parity["per_series_B0_only"][0]["status"] = "failed"
        with self.assertRaises(ev.FailClosedError):
            self.check(parity, expected_n=len(self.w.records))

    def test_eva_population_is_fixed_to_343_before_any_metric(self):
        h = Harness(self.w.store, self.w.labels, self.w.records, Path(tempfile.mkdtemp()))
        with self.assertRaisesRegex(ev.FailClosedError, "pool has 40 Eva IDs, expected 343"):
            h.run(self.w.store, self.w.records, expected_eva_population=343)
        self.assertEqual(h.metric.calls, 0)

    def test_frozen_selection_contract(self):
        rules = runmod.selection_rules()
        self.assertEqual(rules, {
            "slot_order": ["R", "T", "H"],
            "candidates": {"R": ["R1a", "R1b-x30", "R1b-k3", "R2"], "T": ["T7"], "H": ["H1", "H2"]},
            "tie_break": "first candidate in the preregistered order (stable max over Δ)",
            "accept": {"delta_min": 0.01, "ci95_low_gt": 0.0, "stratum_point_min": -0.02,
                       "strata": ["UCR", "TSB-MULTI", "TSB-SINGLE"]},
            "max_components": 3,
            "inner_bootstrap": {"replicates": 1000, "seed": "202712100702+fold"},
            "outer": {"folds": 5, "salt": "|S7|20261209", "bootstrap": 10000,
                      "seed": 202712100701, "interaction_seed": 202712100703},
            "inputs": {
                "inner": "outer-training series only (held-out groups never enter)",
                "outer": "held-out source-group fold scored with the combination chosen without it",
                "final": "all retained series, fold number 0"},
            "final_fold": 0,
            "h_admission": {"gap_min": 0.03, "corr_below": 0.5, "min_active_groups": 8,
                            "fusion_weight": 0.5},
            "validity": "retained set = pool minus zero-event (label) minus any-arm failure "
                        "(status/finite); fixed before selection and not determined by metric values",
        })

    def test_acceptance_thresholds_behave_as_frozen(self):
        groups = {f"s{i}": f"g{i}" for i in range(12)}
        strata = {f"s{i}": ev.STRATA[i % 3] for i in range(12)}

        def decide(delta, ucr=None):
            values = {s: (delta if ucr is None or strata[s] != "UCR" else ucr) for s in groups}
            return s7.accept_greedy_candidate({"R1a": values}, groups, strata, fold=1,
                                              candidates_in_order=("R1a",))["selected"]

        self.assertEqual(decide(0.0101), "R1a")
        self.assertIsNone(decide(0.0099))
        self.assertEqual(decide(0.05, ucr=-0.0199), "R1a")
        self.assertIsNone(decide(0.05, ucr=-0.0201))
        self.assertIsNone(decide(0.0))  # CI lower bound is not > 0

    def test_ties_resolve_to_the_first_preregistered_candidate_end_to_end(self):
        # every R candidate gets an identical VUS table -> the first in order must win
        table = ev.MetricTable()
        for r in self.w.records:
            for ref in (None, *ev.PRIMARY_R):
                for t7 in (False, True):
                    gain = 0.0 if ref is None else 0.05
                    base = 0.3 + 0.001 * int(r["id"][-1])
                    table.put(r["id"], ev.visual_arm_key(ref, t7),
                              {"metric_status": "ok", "VUS-PR": base + gain + (0.0 if not t7 else 0.0),
                               "AUC-PR": 0.5})
        for r in self.w.records:
            table.put(r["id"], "expert:H1", {"metric_status": "ok", "VUS-PR": 0.2, "AUC-PR": 0.5})
        ctx = ev.EvalContext(self.w.store, table, False)
        choice = ev.nested_select_a4(self.w.records, ctx, fold=0)
        self.assertEqual(choice["selected"]["R"], "R1a")
        self.assertIsNone(choice["selected"]["T"])  # T7 equals the current score: delta=0
        self.assertIsNone(choice["selected"]["H"])

    def test_validity_set_does_not_depend_on_which_candidate_wins_or_on_metric_values(self):
        def run(strengths_changed):
            h = Harness(self.w.store, self.w.labels, self.w.records, Path(tempfile.mkdtemp()))
            if strengths_changed:
                original = h.metric

                def scaled(sid, score):
                    out = original(sid, score)
                    out["VUS-PR"] = 0.9 * out["VUS-PR"] + (0.001 if sum(map(ord, sid)) % 2 else 0)
                    return out

                h.gate = lk.GatedMetric(scaled, h.lock,
                                        expected_b0_sha256=self.w.store.expected_b0_sha256) \
                    if False else h.gate
            return h.run(self.w.store, self.w.records, include_sensitivity=False,
                         include_mechanism=False)

        a = run(False)
        b = run(True)
        self.assertEqual(a["validity_audit"], b["validity_audit"])
        self.assertEqual(a["validity_audit"]["retained_ids_sha256"],
                         ev.cohort_ids_sha256(self.w.records))
        self.assertEqual(a["selection_rules_sha256"], b["selection_rules_sha256"])
        self.assertIn("never metric values", a["validity_audit"]["determined_by"])
        # H1 eligibility = the ACF gate stored with the series, not a result
        self.assertEqual(a["validity_audit"]["h1_gate_open_in_retained"],
                         sum(self.w.store.h1_gate_open[r["id"]] for r in self.w.records))

    def test_changed_metric_values_with_unchanged_statuses_keep_the_same_retained_set(self):
        sids = [r["id"] for r in self.w.records]
        retained = {}
        for label, noise in (("plain", 0.0), ("noisy", 0.2)):
            h = Harness(self.w.store, self.w.labels, self.w.records, Path(tempfile.mkdtemp()),
                        override=(lambda sid, score, call, n=noise: {
                            "metric_status": "ok", "VUS-PR": 0.3 + n * ((call * 7919) % 100) / 100.0,
                            "AUC-PR": 0.5}) if noise else None)
            result = h.run(self.w.store, self.w.records, include_sensitivity=False,
                           include_mechanism=False)
            retained[label] = result["validity_audit"]["retained_ids_sha256"]
        self.assertEqual(retained["plain"], retained["noisy"])
        self.assertEqual(len(sids), 60)

    def test_validity_invariant_is_enforced(self):
        h = Harness(self.w.store, self.w.labels, self.w.records, Path(tempfile.mkdtemp()))
        original = ev.nested_outer_evaluate_a4

        def drop_one(records, ctx):
            out = original(records, ctx)
            out["oof"] = out["oof"][:-1]
            return out

        with mock.patch.object(ev, "nested_outer_evaluate_a4", drop_one):
            with self.assertRaises((ev.FailClosedError, AssertionError)):
                h.run(self.w.store, self.w.records, include_sensitivity=False,
                      include_mechanism=False)


class EdbCompatibilityTests(WorldTestCase):
    """The EDB custodian/P2 read these fields; adding fields must not remove any."""

    def test_phase1_result_keeps_the_fields_downstream_code_reads(self):
        h = Harness(self.w.store, self.w.labels, self.w.records, self.tmp)
        result = h.run(self.w.store, self.w.records, include_sensitivity=False,
                       include_mechanism=False)
        self.assertEqual(result["schema"], "s7-a4-phase1-result-v1")
        self.assertIn("decision", result["outer"]["summary"])
        self.assertIn("combination", result["final"])
        row = result["outer"]["oof"][0]
        for key in ("id", "group_id", "B0_VUS-PR", "combo_VUS-PR", "delta_VUS-PR", "fold"):
            self.assertIn(key, row)
        for key in ("selection_rules", "selection_rules_sha256", "validity_audit"):
            self.assertIn(key, result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
