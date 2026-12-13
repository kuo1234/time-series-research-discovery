#!/usr/bin/env python3
"""Synthetic-only tests for the S7 INCART guard tooling.

No INCART label, score, token or model is read.  Torch-dependent tests skip
when PyTorch is unavailable.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import incart_contract as c  # noqa: E402
import incart_custodian_eval as ev  # noqa: E402
import incart_model_adapter as adapter  # noqa: E402
import prepare_incart_s7_inputs as prep  # noqa: E402

try:
    import torch
except ModuleNotFoundError:
    torch = None

STAGE5_P5 = c.AGENTS.parents[1] / "stage5/agents/S5_P5/p5_db_evaluation.py"
CROP = 600  # 7 windows; the formal 40,000/663 geometry is checked by constants
TWO_CLASS = np.r_[np.zeros(CROP - 50, np.uint8), np.ones(50, np.uint8)]


def mean_metric(score, labels):  # stand-in for VUS-PR: the value is encoded in the score
    # Scores are frozen as float32; rounding recovers the intended float64 value.
    return round(float(np.mean(score)), 6)


def write_manifest(root: Path, ids, synthetic=True) -> dict:
    manifest = {"schema": c.INPUT_SCHEMA, "records": [{"record_id": r} for r in ids],
                "record_ids_sha256": c.id_list_sha256(ids), "synthetic": synthetic}
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    manifest["_path"] = str(path)
    return manifest


def freeze_constant(root: Path, name: str, values: dict, manifest: dict, synthetic=True):
    scores = {rid: np.full(CROP, v, np.float32) for rid, v in values.items()}
    return adapter._freeze(root, name, scores, kind="test", input_manifest=manifest,
                           extra={"synthetic_model": synthetic})


class GuardStatisticsTests(unittest.TestCase):
    """Patient weighting, single-class exclusion, threshold and fail-closed paths."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _setup(self, system_vals, control_vals, b0=0.4, labels=None, system="P4-ROUTE"):
        ids = sorted(system_vals)
        manifest = write_manifest(self.root, ids)
        freeze_constant(self.root, system, system_vals, manifest)
        freeze_constant(self.root, c.GUARD_CONTROL[system], control_vals, manifest)
        freeze_constant(self.root, "B0", {r: b0 for r in ids}, manifest)
        return ev.ArrayLabelSource(labels)

    def _run(self, source, system="P4-ROUTE", expected_scope=None):
        return ev.evaluate_guard(system=system, freeze_root=self.root, label_source=source,
                                 metric=mean_metric, expected_scope=expected_scope,
                                 allow_synthetic=True)

    def test_patient_equal_weighting(self):
        # patient 1: three records, within-patient diffs .1,.2,.6 -> mean .3; patient 2: -.1
        sys_vals = {"r1": .6, "r2": .7, "r3": 1.1, "r4": .4}
        ctl_vals = {"r1": .5, "r2": .5, "r3": .5, "r4": .5}
        labels = {r: (u, "INCART-S", TWO_CLASS) for r, u in
                  {"r1": "1", "r2": "1", "r3": "1", "r4": "2"}.items()}
        out = self._run(self._setup(sys_vals, ctl_vals, labels=labels))
        self.assertAlmostEqual(out["guard"]["point_estimate"], (0.3 - 0.1) / 2, places=12)
        self.assertNotAlmostEqual(out["guard"]["point_estimate"], 0.2, places=6)  # record-equal
        self.assertEqual(out["transfer_block"]["p5_db_bootstrap"]["n_units"], 2)
        self.assertEqual(out["guard"]["status"], c.STATUS_MET)
        self.assertEqual(out["transfer_block"]["contrast"], "P4-ROUTE - P2")
        self.assertIn("P4-ROUTE - B0", out["reference_vs_B0"])
        self.assertIn("P2 - B0", out["reference_vs_B0"])

    def test_single_class_records_are_excluded(self):
        sys_vals = {"r1": .6, "r2": .7, "r3": 1.1, "r4": .4, "r5": 0.0, "r6": 0.0}
        ctl_vals = {r: .5 for r in sys_vals}
        labels = {
            "r1": ("1", "INCART-S", TWO_CLASS), "r2": ("1", "INCART-S", TWO_CLASS),
            "r3": ("1", "INCART-S", TWO_CLASS), "r4": ("2", "INCART-P", TWO_CLASS),
            "r5": ("3", "INCART-E_or_S4noPos", np.zeros(CROP, np.uint8)),  # all normal
            "r6": ("1", "INCART-S", np.ones(CROP, np.uint8)),              # all anomalous
        }
        out = self._run(self._setup(sys_vals, ctl_vals, labels=labels))
        self.assertAlmostEqual(out["guard"]["point_estimate"], 0.1, places=12)
        scope = out["eligible_scope"]
        self.assertEqual((scope["records"], scope["units"]), (4, 2))
        self.assertEqual(scope["excluded_record_ids"], ["r5", "r6"])
        self.assertEqual({r["record_id"] for r in out["per_record_metrics"]}, {"r1", "r2", "r3", "r4"})

    def test_registered_scope_mismatch_is_unavailable(self):
        vals = {"r1": .5, "r2": .5}
        labels = {"r1": ("1", "S", TWO_CLASS), "r2": ("2", "S", TWO_CLASS)}
        out = self._run(self._setup(vals, vals, labels=labels), expected_scope=(56, 27))
        self.assertEqual(out["guard"]["status"], c.STATUS_UNAVAILABLE)
        self.assertIn("eligible_scope", out["guard"]["reason"])

    def test_threshold_boundary(self):
        self.assertEqual(ev.guard_status(-0.020), c.STATUS_MET)
        self.assertEqual(ev.guard_status(0.5 - 0.52), c.STATUS_MET)  # -0.020000000000000018
        self.assertEqual(ev.guard_status(-0.020 - 1e-9), c.STATUS_NOT_MET)
        self.assertEqual(ev.guard_status(-0.0199999), c.STATUS_MET)
        self.assertEqual(ev.guard_status(-0.0200001), c.STATUS_NOT_MET)
        self.assertEqual(ev.guard_status(float("nan")), c.STATUS_UNAVAILABLE)
        self.assertEqual(ev.guard_status(None), c.STATUS_UNAVAILABLE)
        labels = {"r1": ("1", "S", TWO_CLASS), "r2": ("2", "S", TWO_CLASS)}
        for control, expected in ((0.52, c.STATUS_MET),       # 0.5-0.52 = -0.020000000000000018
                                  (0.5199, c.STATUS_MET),
                                  (0.5201, c.STATUS_NOT_MET)):
            with self.subTest(control=control):
                for child in self.root.iterdir():
                    if child.is_dir():
                        for f in child.iterdir():
                            f.unlink()
                        child.rmdir()
                src = self._setup({"r1": .5, "r2": .5}, {"r1": control, "r2": control},
                                  labels=labels)
                out = self._run(src)
                self.assertEqual(out["guard"]["status"], expected, out["guard"])
                if control == 0.52:
                    self.assertEqual(out["guard"]["point_estimate"], 0.5 - 0.52)

    def test_missing_inputs_return_unavailable_without_reading_labels(self):
        labels = {"r1": ("1", "S", TWO_CLASS)}
        manifest = write_manifest(self.root, ["r1"])
        source = ev.ArrayLabelSource(labels)
        out = self._run(source)  # nothing frozen at all
        self.assertEqual(out["guard"]["status"], c.STATUS_UNAVAILABLE)
        self.assertIn("missing_score_freeze:P4-ROUTE", out["guard"]["reason"])
        freeze_constant(self.root, "P4-ROUTE", {"r1": .5}, manifest)
        freeze_constant(self.root, "B0", {"r1": .5}, manifest)
        out = self._run(source)  # control (P2) missing
        self.assertIn("missing_score_freeze:P2", out["guard"]["reason"])
        self.assertEqual(source.calls, 0)
        self.assertFalse(out["labels_read"])

    def test_tampered_freeze_is_unavailable(self):
        source = self._setup({"r1": .5}, {"r1": .5}, labels={"r1": ("1", "S", TWO_CLASS)})
        path = c.freeze_dir(self.root, "P2") / "scores.npz"
        np.savez(path, r1=np.full(CROP, 0.9, np.float32))
        out = self._run(source)
        self.assertEqual(out["guard"]["status"], c.STATUS_UNAVAILABLE)
        self.assertIn("invalid_score_freeze:P2", out["guard"]["reason"])
        self.assertEqual(source.calls, 0)

    def test_label_failures_are_unavailable(self):
        class Broken(ev.ArrayLabelSource):
            def load(self, ids, length):
                raise FileNotFoundError("custody path absent")

        self._setup({"r1": .5, "r2": .5}, {"r1": .5, "r2": .5}, labels={})
        out = self._run(Broken({}))
        self.assertEqual(out["guard"]["status"], c.STATUS_UNAVAILABLE)
        self.assertIn("labels_unavailable", out["guard"]["reason"])
        out = self._run(ev.ArrayLabelSource({"r1": ("1", "S", TWO_CLASS)}))  # r2 missing
        self.assertIn("record_sets_differ", out["guard"]["reason"])
        out = self._run(ev.ArrayLabelSource({"r1": ("1", "S", TWO_CLASS),
                                             "r2": ("1", "S", TWO_CLASS[:-1])}))
        self.assertIn("invalid_labels:r2", out["guard"]["reason"])
        nan_metric = ev.evaluate_guard(
            system="P4-ROUTE", freeze_root=self.root, allow_synthetic=True, expected_scope=None,
            label_source=ev.ArrayLabelSource({"r1": ("1", "S", TWO_CLASS), "r2": ("2", "S", TWO_CLASS)}),
            metric=lambda s, y: float("nan"))
        self.assertIn("non_finite_metric", nan_metric["guard"]["reason"])

    def test_all_single_class_is_unavailable(self):
        src = self._setup({"r1": .5}, {"r1": .5}, labels={"r1": ("1", "S", np.zeros(CROP, np.uint8))})
        out = self._run(src)
        self.assertEqual(out["guard"]["status"], c.STATUS_UNAVAILABLE)
        self.assertIn("no_two_class_records", out["guard"]["reason"])

    def test_formal_guard_rejects_synthetic_freezes(self):
        src = self._setup({"r1": .5}, {"r1": .5}, labels={"r1": ("1", "S", TWO_CLASS)})
        out = ev.evaluate_guard(system="P4-ROUTE", freeze_root=self.root, label_source=src,
                                metric=mean_metric, expected_scope=None)
        self.assertEqual(out["guard"]["status"], c.STATUS_UNAVAILABLE)
        self.assertEqual(src.calls, 0)

    def test_controls_follow_a9(self):
        self.assertEqual(c.GUARD_CONTROL, {"P2": "P1", "P3-RANK": "P2", "P3-PATH": "P2",
                                           "P4-ROUTE": "P2"})
        self.assertEqual(c.N_WINDOWS, 663)
        with self.assertRaises(ValueError):
            ev.evaluate_guard(system="P4-ROUTE+PT", freeze_root=self.root,
                              label_source=ev.ArrayLabelSource({}), metric=mean_metric)

    def test_selector_compatible_blocks(self):
        labels = {"r1": ("1", "S", TWO_CLASS), "r2": ("2", "S", TWO_CLASS)}
        for system in ("P2", "P3-RANK"):
            with self.subTest(system=system):
                root = self.root / system
                root.mkdir()
                manifest = write_manifest(root, ["r1", "r2"])
                for name, v in ((system, .6), (c.GUARD_CONTROL[system], .5), ("B0", .4)):
                    freeze_constant(root, name, {"r1": v, "r2": v}, manifest)
                out = ev.evaluate_guard(system=system, freeze_root=root, metric=mean_metric,
                                        label_source=ev.ArrayLabelSource(labels),
                                        expected_scope=None, allow_synthetic=True)
                block = out["transfer_block"]
                boot = block["p5_db_bootstrap"]
                self.assertEqual(block["custody_owner"], "S7 INCART-only adaptation of frozen S5-P5 D-B evaluator")
                self.assertEqual(block["unit"], "patient")
                self.assertEqual((boot["scope"], boot["left"], boot["right"]),
                                 ("INCART", system, c.GUARD_CONTROL[system]))
                self.assertEqual(boot["point_estimate"], boot["difference"])
        self.assertEqual(ev.TRANSFER_SCHEMA["P2"], "s7-p2-incart-transfer-v1")

    def test_unit_bootstrap_matches_frozen_p5_source(self):
        if not STAGE5_P5.is_file():
            self.skipTest("P5 D-B source not in this checkout")
        tree = ast.parse(STAGE5_P5.read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "_unit_bootstrap")
        namespace = {"np": np, "pd": pd, "BOOTSTRAPS": c.BOOTSTRAPS,
                     "BOOTSTRAP_SEED": c.BOOTSTRAP_SEED}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(STAGE5_P5), "exec"), namespace)
        rng = np.random.default_rng(1)
        frame = pd.DataFrame({"unit": rng.integers(0, 9, 40).astype(str),
                              "A": rng.random(40), "B": rng.random(40)})
        ours = ev.unit_bootstrap(frame, "A", "B", "INCART")
        ours.pop("point_estimate")
        self.assertEqual(ours, namespace["_unit_bootstrap"](frame, "A", "B", "INCART"))


class SyntheticBackend:
    name = "synthetic"

    def provenance(self):
        return {"backend": "synthetic"}

    def render_encode(self, record_id, x, work):
        starts = c.registered_starts(len(x))
        rng = np.random.default_rng(int(c.sha256_bytes(x.tobytes())[:8], 16))
        return rng.standard_normal((len(starts), 225, c.D_TOKEN)).astype(np.float32), starts, "0" * 64

    def visual_scores(self, record_id, tokens225, starts, image_sha, length, work):
        rng = np.random.default_rng(len(record_id))
        return {name: rng.random(length).astype(np.float32) for name in c.FIXED_SCORES}


def make_source(root: Path, n=3):
    numeric = root / "numeric"
    numeric.mkdir()
    rows = []
    for i in range(n):
        rid, pid = f"I{i + 1:02d}", str(1 + i // 2)
        x = np.sin(np.arange(CROP + 37) / (3 + i)) + 0.01 * i
        np.savez(numeric / f"{rid}.npz", x=x, record_id=rid, patient_id=pid, fs=257.0,
                 train_end=15420)
        rows.append({"record_id": rid, "patient_id": pid, "eligible": "SECRET",
                     "exclusion_reason": "SECRET", "labels_unsealed_s4": "SECRET",
                     "cohort": "INCART-S"})
    pd.DataFrame(rows).to_csv(root / "cohort.csv", index=False)
    pd.DataFrame(rows)[["record_id", "patient_id"]].to_csv(root / "patient_map.csv", index=False)
    return numeric


class PrepareWiringTests(unittest.TestCase):
    def test_prepare_and_load_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            numeric = make_source(root)
            rows = prep.build_source_index(cohort_csv=root / "cohort.csv",
                                           patient_map=root / "patient_map.csv",
                                           numeric_dir=numeric, crop_points=CROP,
                                           expected_cohort_sha256=None, formal=False)
            self.assertEqual([r["length"] for r in rows], [CROP] * 3)
            self.assertNotIn("eligible", rows[0])
            manifest = prep.prepare(rows, SyntheticBackend(), root / "inputs",
                                    scratch_dir=root / "scratch", formal=False)
            self.assertFalse(manifest["labels_read"])
            self.assertTrue(manifest["synthetic"])
            loaded_manifest, inputs = adapter.load_inputs(root / "inputs", formal=False)
            rec = inputs["I01"]
            self.assertEqual(rec["tokens"].shape, (7, 15, 896))
            self.assertEqual(rec["tokens"].dtype, np.float16)
            self.assertEqual(sorted(rec["scores"]), sorted(c.INPUT_SCORES))
            with self.assertRaises(c.IncartContractError):
                adapter.load_inputs(root / "inputs", formal=True)  # synthetic is never formal
            with self.assertRaises(c.IncartContractError):
                prep.prepare(rows, SyntheticBackend(), root / "inputs",
                             scratch_dir=root / "scratch", formal=False)  # no overwrite
            score_file = root / "inputs" / loaded_manifest["records"][0]["score_file"]
            np.savez(score_file, **{k: np.zeros(CROP, np.float32) for k in c.INPUT_SCORES})
            with self.assertRaises(c.IncartContractError):
                adapter.load_inputs(root / "inputs", formal=False)

    def test_reference_freezes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = prep.build_source_index(cohort_csv=root / "cohort.csv",
                                           patient_map=root / "patient_map.csv",
                                           numeric_dir=make_source(root), crop_points=CROP,
                                           expected_cohort_sha256=None, formal=False)
            prep.prepare(rows, SyntheticBackend(), root / "inputs", scratch_dir=root / "s",
                         formal=False)
            adapter.freeze_reference(root / "freeze", "B0", root / "inputs", formal=False)
            adapter.freeze_reference(root / "freeze", "P1", root / "inputs", formal=False,
                                     selection={"R": None, "T": "T7", "H": None})
            _, inputs = adapter.load_inputs(root / "inputs", formal=False)
            r1, p1 = c.load_verified_freeze(root / "freeze", "P1")
            self.assertEqual(r1["score_name"], "B0__T7_k3")
            np.testing.assert_array_equal(p1["I01"], inputs["I01"]["scores"]["B0__T7_k3"])
            with self.assertRaises(c.IncartContractError):
                adapter.p1_score_name({"R": "R2", "T": None, "H": None})

    def test_label_free_path_guard_and_columns(self):
        with self.assertRaises(c.IncartContractError):
            prep._assert_label_free_path(Path("/x/confirm_incart_v1/unsealed_s5/labels"))
        self.assertEqual(prep.COHORT_COLUMNS, ["record_id", "patient_id", "cohort"])


class SeparationTests(unittest.TestCase):
    @staticmethod
    def _imports(path: Path) -> set[str]:
        names = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split(".")[0])
            elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_import_stage7":
                names |= {a.value for a in node.args if isinstance(a, ast.Constant)}
        return names

    def test_static_import_separation(self):
        modelling = self._imports(HERE / "incart_model_adapter.py") | self._imports(
            HERE / "prepare_incart_s7_inputs.py")
        self.assertNotIn("incart_custodian_eval", modelling)
        custodian = self._imports(HERE / "incart_custodian_eval.py")
        self.assertFalse(custodian & {"torch", "incart_model_adapter", "p2_model", "p4_route",
                                      "prepare_incart_s7_inputs"})

    def test_audit_hook_blocks_custody_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            custody = Path(tmp) / "custody"
            custody.mkdir()
            (custody / "I01.npz").write_bytes(b"x")
            link = Path(tmp) / "alias"
            link.symlink_to(custody)
            code = (f"import sys; sys.path.insert(0, {str(HERE)!r}); import incart_model_adapter as a;"
                    f"a.install_label_guard([{str(custody)!r}]); open({str(link / 'I01.npz')!r})")
            done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("may not open custody path", done.stderr)


@unittest.skipIf(torch is None, "PyTorch unavailable")
class EndToEndTorchTests(unittest.TestCase):
    """Synthetic final models for every system -> freeze -> custodian guard."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.root = Path(cls.tmp.name)
        rows = prep.build_source_index(cohort_csv=root / "cohort.csv",
                                       patient_map=root / "patient_map.csv",
                                       numeric_dir=make_source(root, n=4), crop_points=CROP,
                                       expected_cohort_sha256=None, formal=False)
        prep.prepare(rows, SyntheticBackend(), root / "inputs", scratch_dir=root / "s",
                     formal=False)
        cls.fit_ids = [f"DEV{i}" for i in range(5)]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _p2_receipt(self, system, folder: Path, scaler_mean=0.0):
        p2_model, p3_model = adapter._import_stage7("p2_model", "p3_model")
        folder.mkdir(parents=True)
        training = []
        for seed in c.SEEDS:
            torch.manual_seed(seed)
            model = p3_model.P3PathModel(2) if system == "P3-PATH" else p2_model.P2EGRModel(2)
            path = folder / f"{system}_seed_{seed}.pt"
            ident = {"mode": "P2"} if system == "P2" else {"arm": system}
            torch.save({"state_dict": model.state_dict(), "training": {"test_ids": []},
                        "seed": seed, "fixed_expert_count": 2, **ident}, path)
            training.append({"seed": seed, "outer_fold": None, "test_ids": [],
                             "checkpoint": str(path), **ident})
        receipt = {
            "schema": "s7-p2-final-training-receipt-v1" if system == "P2"
            else "s7-p3-final-training-receipt-v1",
            "arm": system, "status": "PASS_SYNTHETIC_ONLY", "modes": ["P2"],
            "training": training, "cohort_ids_sha256": c.id_list_sha256(self.fit_ids),
            "context_scaler": {"fit_ids": self.fit_ids,
                               "fit_ids_sha256": c.id_list_sha256(self.fit_ids),
                               "mean": [scaler_mean] * 6, "scale": [1.0] * 6},
            "phase1_final_selection": {"R": None, "T": None, "H": None},
        }
        path = folder / "receipt.json"
        path.write_text(json.dumps(receipt))
        return path

    def _p4_dir(self, system, folder: Path):
        route, = adapter._import_stage7("p4_route")
        folder.mkdir(parents=True)
        dim = 21 if system == "P4-ROUTE+PT" else 18
        for seed in c.SEEDS:
            torch.manual_seed(seed)
            model = route.Route(system)
            torch.save(dict(state_dict=model.state_dict(), arm=system, experts=model.experts,
                            seed=seed, split="final",
                            scaler=dict(fit_ids=self.fit_ids, mean=[0.0] * dim, scale=[1.0] * dim)),
                       folder / f"route_{seed}.pt")
        return folder

    def test_all_systems_freeze_and_guard(self):
        freeze = self.root / "freeze_all"
        bundles = {}
        for system in ("P2", "P3-RANK", "P3-PATH"):
            bundles[system] = adapter.bundle_from_final_receipt(
                system, self._p2_receipt(system, self.root / "models" / system), synthetic_ok=True)
        for system in ("P4-ROUTE", "P4-ROUTE+PT"):
            bundles[system] = adapter.bundle_from_p4_final_dir(
                system, self._p4_dir(system, self.root / "models" / system), synthetic_ok=True)
        for system, bundle in bundles.items():
            with self.assertRaises(c.IncartContractError):
                adapter.freeze_system(freeze, bundle, self.root / "inputs", formal=True)
            receipt = adapter.freeze_system(freeze, bundle, self.root / "inputs", formal=False)
            self.assertEqual(receipt["seeds"], list(c.SEEDS))
            _, mean = c.load_verified_freeze(freeze, system)
            seeds = [np.load(c.freeze_dir(freeze, system) / f"seed_{s}.npz") for s in c.SEEDS]
            for rid, value in mean.items():
                self.assertEqual(value.shape, (CROP,))
                self.assertTrue(((value >= 0) | (system == "P4-ROUTE+PT")).all())
                stacked = np.stack([s[rid].astype(np.float64) for s in seeds])
                np.testing.assert_allclose(value, stacked.mean(0).astype(np.float32), rtol=0, atol=0)
                self.assertGreater(np.abs(stacked[0] - stacked[1]).max(), 0)  # seeds differ
        adapter.freeze_reference(freeze, "B0", self.root / "inputs", formal=False)
        adapter.freeze_reference(freeze, "P1", self.root / "inputs", formal=False,
                                 selection={"R": None, "T": None, "H": None})
        rng = np.random.default_rng(7)
        labels = {}
        for rid in ("I01", "I02", "I03", "I04"):
            y = np.zeros(CROP, np.uint8)
            y[rng.integers(0, CROP - 40):][:40] = 1
            labels[rid] = (str(1 + (int(rid[1:]) - 1) // 2), "INCART-S", y)
        from sklearn.metrics import average_precision_score

        for system in c.GUARDED_SYSTEMS:
            out = ev.evaluate_guard(system=system, freeze_root=freeze,
                                    label_source=ev.ArrayLabelSource(labels),
                                    metric=lambda s, y: float(average_precision_score(y, s)),
                                    expected_scope=(4, 2), allow_synthetic=True)
            self.assertIn(out["guard"]["status"], (c.STATUS_MET, c.STATUS_NOT_MET), out["guard"])
            self.assertEqual(out["eligible_scope"]["units"], 2)

    def test_prediction_is_per_record_and_uses_full_pool_scaler(self):
        _, inputs = adapter.load_inputs(self.root / "inputs", formal=False)
        base = adapter.bundle_from_final_receipt(
            "P2", self._p2_receipt("P2", self.root / "m_scaler0"), synthetic_ok=True)
        shifted = adapter.bundle_from_final_receipt(
            "P2", self._p2_receipt("P2", self.root / "m_scaler1", scaler_mean=3.0), synthetic_ok=True)
        full, _, _ = adapter.predict_system(base, inputs)
        alone, _, _ = adapter.predict_system(base, {"I02": inputs["I02"]})
        np.testing.assert_array_equal(full["I02"], alone["I02"])  # no cross-record leakage
        moved, _, _ = adapter.predict_system(shifted, inputs)
        self.assertGreater(np.abs(moved["I02"] - full["I02"]).max(), 0)

    def test_bundle_rejections(self):
        path = self._p2_receipt("P2", self.root / "m_bad")
        receipt = json.loads(path.read_text())
        bad = dict(receipt, training=receipt["training"][:2])
        path.write_text(json.dumps(bad))
        with self.assertRaises(c.IncartContractError):
            adapter.bundle_from_final_receipt("P2", path, synthetic_ok=True)
        bad = dict(receipt, cohort_ids_sha256="0" * 64)
        path.write_text(json.dumps(bad))
        with self.assertRaises(c.IncartContractError):
            adapter.bundle_from_final_receipt("P2", path, synthetic_ok=True)
        path.write_text(json.dumps(receipt))
        with self.assertRaises(c.IncartContractError):
            adapter.bundle_from_final_receipt("P2", path)  # synthetic receipt, formal call
        with self.assertRaises(c.IncartContractError):
            adapter.bundle_from_final_receipt("P2", path, synthetic_ok=True,
                                              expected_sha256="0" * 64)

    def test_cli_runs_under_label_guard(self):
        custody = self.root / "custody_labels"
        custody.mkdir(exist_ok=True)
        (custody / "I01.npz").write_bytes(b"secret")
        (custody / "manifest.json").write_text("{}")
        script = str(HERE / "incart_model_adapter.py")
        ok = subprocess.run([sys.executable, script, "--synthetic", "--inputs",
                             str(self.root / "inputs"), "--out", str(self.root / "freeze_cli"),
                             "--reference", "B0", "--custody-root", str(custody)],
                            capture_output=True, text=True)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        blocked = subprocess.run([sys.executable, script, "--synthetic", "--inputs",
                                  str(custody), "--out", str(self.root / "freeze_cli2"),
                                  "--reference", "B0", "--custody-root", str(custody)],
                                 capture_output=True, text=True)
        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn("may not open custody path", blocked.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
