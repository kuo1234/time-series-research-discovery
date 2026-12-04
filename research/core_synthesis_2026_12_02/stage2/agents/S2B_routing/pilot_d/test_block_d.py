#!/usr/bin/env python3
"""CPU-only no-op, invariance, integrity, and integer-FP tests for Block D."""
from __future__ import annotations

import sys
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "followup2"))

import score_block_d as d  # noqa: E402
import decide_block_d as decision  # noqa: E402
import run_part_a as primary  # noqa: E402


class BlockDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d_manifest, cls.sham_manifest, cls.masks = d._read_frozen_manifests()
        cls.items, _labels, _condition_meta, _metadata = d.h.build_data()
        cls.bases = cls.d_manifest["bases"]
        cls.conditions = cls.d_manifest["conditions"]
        cls.folds = cls.d_manifest["folds"]
        cls.indices = {
            (base, cond): i
            for i, (base, cond) in enumerate(zip(cls.bases, cls.conditions))
        }
        cls.main_rows = {
            (row["fold"], row["base"], row["condition"]): row
            for row in cls.d_manifest["main_repair_rows"]
        }
        cls.gates = d.h.normal_calibrations(cls.items)

    def test_d_none_exactly_reproduces_primary_for_all_144_held_cases(self):
        candidate = d.h.make_candidate("DET_TRIM", "NUM", "GATE")
        checked = 0
        for fold_i, held in enumerate(self.folds):
            for base, cond in zip(self.bases, self.conditions):
                if base != held:
                    continue
                item = self.items[(base, cond)]
                mask = self.masks[fold_i, self.indices[(base, cond)]]
                score = d.candidate_score(item, mask, "D_NONE")
                expected, _diag = primary.factor_score(
                    item, self.gates[held],
                    viewex=False, scale_safe=False, preserve=True,
                )
                self.assertTrue(np.array_equal(score, expected), (held, cond))
                _unused_score, diag = candidate(
                    d.h.make_cond_inputs(item, self.gates[held])
                )
                self.assertTrue(np.array_equal(mask, diag["mask"]), (held, cond))
                checked += 1
        self.assertEqual(checked, 144)

    def test_d_gate_uses_aligned_num_and_expanded_accessible_region(self):
        candidate = d.h.make_candidate("DET_TRIM", "NUM", "GATE")
        checked = 0
        for fold_i, held in enumerate(self.folds):
            for base, cond in zip(self.bases, self.conditions):
                if base != held:
                    continue
                item = self.items[(base, cond)]
                mask = self.masks[fold_i, self.indices[(base, cond)]]
                _route_score, diag = candidate(
                    d.h.make_cond_inputs(item, self.gates[held])
                )
                self.assertTrue(np.array_equal(mask, diag["mask"]), (held, cond))
                routed = item["lmp"].copy()
                expanded = d.h.local.expand_points(mask, 16)
                reachable = d.h.context_reachable(expanded)
                eligible = (~mask) & reachable
                aligned = d.rz_aligned_to(item["num"], item["lmp"])
                routed[eligible] = aligned[eligible]
                expected = d.strict_score(routed, item["lmp"], item["num"], mask)
                actual = d.candidate_score(item, mask, "D_GATE")
                self.assertTrue(np.array_equal(actual, expected), (held, cond))
                checked += 1
        self.assertEqual(checked, 144)

    def test_kb_and_interp_cached_noop_equal_d_none_exactly(self):
        checked = 0
        for fold_i, held in enumerate(self.folds):
            for base, cond in zip(self.bases, self.conditions):
                if base != held:
                    continue
                item = self.items[(base, cond)]
                mask = self.masks[fold_i, self.indices[(base, cond)]]
                ids = self.main_rows[(held, base, cond)][
                    "raster_nonempty_view_ids"
                ]
                expected = d.candidate_score(item, mask, "D_NONE")
                for method in ("D_KB", "D_INTERP"):
                    actual = d.candidate_score(
                        item, mask, method,
                        repaired_views=item["lmp_views"],
                        raster_view_ids=ids,
                    )
                    self.assertTrue(
                        np.array_equal(actual, expected),
                        (held, cond, method),
                    )
                checked += 1
        self.assertEqual(checked, 144)

    def test_sham_restoration_and_clamp_use_the_shifted_mask(self):
        original_mask = np.zeros(d.T, dtype=bool)
        original_mask[100] = True
        shifted = d._translate_mask(original_mask, 1200)
        self.assertEqual(int(np.flatnonzero(shifted)[0]), 1300)
        chosen_sha = d.sha_mask(shifted)
        self.assertEqual(chosen_sha, d.sha_mask(d._translate_mask(original_mask, 1200)))
        lmp = np.linspace(-1.0, 1.0, d.T)
        item = {
            "lmp_views": np.zeros((21, d.WIN)),
            "lmp": lmp,
            "num": -lmp,
        }
        actual = d.candidate_score(
            item, shifted, "D_KB_SHAM",
            repaired_views=item["lmp_views"], raster_view_ids=[],
        )
        expected = d.strict_score(np.zeros(d.T), lmp, -lmp, shifted)
        wrong_original_mask = d.candidate_score(
            item, original_mask, "D_KB_SHAM",
            repaired_views=item["lmp_views"], raster_view_ids=[],
        )
        self.assertTrue(np.array_equal(actual, expected))
        self.assertFalse(np.array_equal(actual, wrong_original_mask))

    def test_label_type_and_ctilde_fields_are_ignored_by_candidates(self):
        candidate_methods = (
            "D_NONE", "D_VIEWEX", "D_GATE", "D_KB", "D_INTERP",
        )
        fold_i = 0
        held = self.folds[fold_i]
        base, cond = held, "S|SHIFT128_a3|NEAR"
        item = self.items[(base, cond)]
        mask = self.masks[fold_i, self.indices[(base, cond)]]
        noisy = dict(item)
        noisy.update({
            "labels": {"events": [{"cls": "strong", "start": 0, "end": 1440}]},
            "condition_type": "N0",
            "cond_type": "BEN_AMP",
            "ctilde_lmp": np.full(1440, 9.0),
            "ctilde_available": False,
            "condition": "invented",
        })
        ids = self.main_rows[(held, base, cond)]["raster_nonempty_view_ids"]
        for method in candidate_methods:
            kwargs = {}
            if method in ("D_KB", "D_INTERP"):
                kwargs = {
                    "repaired_views": item["lmp_views"],
                    "raster_view_ids": ids,
                }
            ordinary = d.candidate_score(item, mask, method, **kwargs)
            perturbed = d.candidate_score(noisy, mask, method, **kwargs)
            self.assertTrue(np.array_equal(ordinary, perturbed), method)

    def test_matched_fp_integer_target_is_conservative_under_ties(self):
        values = np.array([0, 1, 1, 1, 2, 2, 3, 3], dtype=float)
        for target in range(0, 7):
            threshold = d.threshold_for_alarm_count(values, target)
            self.assertLessEqual(int((values > threshold).sum()), target)

    def test_frozen_manifests_agree_on_pairing_and_raster_cost(self):
        self.assertEqual(
            self.sham_manifest["main_manifest_sha256"],
            d.sha_file(d.D_MANIFEST),
        )
        self.assertEqual(
            self.sham_manifest["d_mask_npz_sha256"],
            d.sha_file(d.MASK_NPZ),
        )
        for row in self.sham_manifest["rows"]:
            if row["pairable"]:
                self.assertEqual(
                    len(row["sham_raster_nonempty_view_ids"]),
                    row["main_raster_nonempty_view_count"],
                )
                self.assertNotEqual(row["chosen_shift"], 0)
                self.assertIn(row["chosen_shift"], row["eligible_shifts"])

    def test_runner_result_manifest_provenance_is_required_for_repair_cache(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temp_name:
            root = Path(temp_name)
            prereg = root / "PREREG_V1P.md"
            prereg.write_text("# Frozen test prereg\n")
            prereg_sha = d.sha_file(prereg)
            prereg_sidecar = root / "PREREG_V1P.sha256"
            prereg_sidecar.write_text(f"{prereg_sha}\n")
            bundle = root / "FREEZE_BUNDLE_V1P.json"
            rel = lambda path: path.resolve().relative_to(ROOT).as_posix()
            frozen_bundle = {
                "format_version": 1,
                "files": {
                    name: d.sha_file(ROOT / name)
                    for name in d.REQUIRED_BUNDLE_FILES
                },
                "preregistration": {
                    "path": rel(prereg),
                    "sidecar_path": rel(prereg_sidecar),
                    "sha256": prereg_sha,
                    "sidecar_sha256": d.sha_file(prereg_sidecar),
                },
            }
            frozen_bundle["content_sha256"] = d.canonical_sha(frozen_bundle)
            bundle.write_text(json.dumps(frozen_bundle, sort_keys=True) + "\n")
            bundle_sha = d.sha_file(bundle)
            bundle_sidecar = root / "FREEZE_BUNDLE_V1P.sha256"
            bundle_sidecar.write_text(f"{bundle_sha}\n")
            frozen = d.verify_freeze_inputs(
                prereg, prereg_sidecar, bundle, bundle_sidecar
            )

            all_expected = d._expected_main_provenance(self.d_manifest)
            expected = all_expected["D_KB"]
            self.assertEqual(
                set(all_expected["D_KB"]), set(all_expected["D_INTERP"])
            )
            self.assertTrue(any(
                all_expected["D_KB"][key]["pixel_sha256"]
                != all_expected["D_INTERP"][key]["pixel_sha256"]
                for key in expected
            ))
            archive_path = root / "repair_view_scores.npz"
            arrays = {}
            cache_keys = {}
            for fold, base, cond, view in expected:
                cache_key = f"D_KB|{fold}|{base}|{cond}"
                cache_keys[(fold, base, cond)] = cache_key
                arrays.setdefault(cache_key, np.zeros((21, d.WIN), dtype=np.float64))
            for fold, base, cond, view in expected:
                arrays[cache_keys[(fold, base, cond)]][view] = np.full(
                    d.WIN, float(view), dtype=np.float64
                )
            rows = []
            for (fold, base, cond, view), provenance in sorted(expected.items()):
                cache_key = cache_keys[(fold, base, cond)]
                matrix = arrays[cache_key]
                score = matrix[view]
                rows.append({
                    "fold": fold, "arm": "D_KB", "base": base,
                    "condition": cond, "view": view,
                    "ref": "original_c_FINAL",
                    "original_pixel_sha256": provenance["original_pixel_sha256"],
                    "pixel_sha256": provenance["pixel_sha256"],
                    "repair_recipe_sha256": provenance["recipe_sha256"],
                    "repair_view_score_cache_key": cache_key,
                    "repair_view_score_cache_sha256": hashlib.sha256(
                        np.ascontiguousarray(matrix.astype("<f8")).view(np.uint8)
                    ).hexdigest(),
                    "score_sha256": hashlib.sha256(
                        np.ascontiguousarray(score.astype("<f8")).view(np.uint8)
                    ).hexdigest(),
                })
            np.savez(archive_path, **arrays)
            result_manifest = root / "result_manifest.json"
            manifest = {
                "format_version": 1, "phase": "D_main", "arm": "D_KB",
                "status": "ok", "bundle_sha256": bundle_sha,
                "output_sha256": {
                    archive_path.name: d.sha_file(archive_path),
                },
                "score_outputs": rows,
            }
            result_manifest.write_text(json.dumps(manifest, sort_keys=True) + "\n")
            cache, _provenance = d.load_repair_cache(
                [result_manifest], [d.sha_file(result_manifest)],
                d_manifest=self.d_manifest, sham_manifest=self.sham_manifest,
                masks=self.masks, freeze_metadata=frozen,
            )
            self.assertEqual(
                sum(len(view_rows) for view_rows in cache.values()), 676
            )

            manifest["score_outputs"][0].pop("pixel_sha256")
            result_manifest.write_text(json.dumps(manifest, sort_keys=True) + "\n")
            with self.assertRaisesRegex(ValueError, "pixel_sha256 missing or mismatched"):
                d.load_repair_cache(
                    [result_manifest], [d.sha_file(result_manifest)],
                    d_manifest=self.d_manifest, sham_manifest=self.sham_manifest,
                    masks=self.masks, freeze_metadata=frozen,
                )

    def test_holm_stepdown_uses_one_sided_p_and_stops_after_nonrejection(self):
        rows = []
        diffs = {
            "D_VIEWEX": np.zeros(6),
            "D_KB": np.array([
                1.33879306, 0.51895484, 1.21530097,
                1.68750944, 1.41507969, -1.19446688,
            ]),
            "D_INTERP": np.array([
                0.57759514, 1.42489650, 0.87064952,
                1.98840601, 1.92054043, -1.42644026,
            ]),
        }
        for base_i in range(6):
            for method, values in diffs.items():
                rows.append({
                    "base": f"base-{base_i}",
                    "group": "WS",
                    "metric": "weak_local_ap",
                    "method": method,
                    "value": 0.5 + values[base_i],
                    "fold": f"base-{base_i}",
                    "cond": "WS|synthetic",
                })
        holm, _draws = decision._primary_holm(pd.DataFrame(rows))
        by_arm = {row["arm"]: row for row in holm}
        self.assertAlmostEqual(by_arm["D_KB"]["bootstrap_one_sided_p"], 0.0332)
        self.assertAlmostEqual(by_arm["D_INTERP"]["bootstrap_one_sided_p"], 0.04)
        self.assertFalse(by_arm["D_KB"]["holm_pass"])
        self.assertTrue(by_arm["D_INTERP"]["stepdown_stopped"])
        self.assertFalse(by_arm["D_INTERP"]["holm_pass"])

    def test_safety_gate_flags_preregistered_s_coverage_loss(self):
        rows = []
        groups_metrics = {
            "S": ("strong_coverage_1pct", "shift128_inner64_coverage_1pct"),
            "N0": ("far_point_1pct", "fa_ep_per_1k_1pct"),
            "N1": ("far_point_1pct", "fa_ep_per_1k_1pct"),
            "BEN_LVL": ("far_point_1pct", "fa_ep_per_1k_1pct"),
            "BEN_AMP": ("far_point_1pct", "fa_ep_per_1k_1pct"),
            "W": ("far_point_1pct", "fa_ep_per_1k_1pct"),
        }
        for base_i in range(6):
            for group, metric_names in groups_metrics.items():
                for metric in metric_names:
                    for method in ("D_VIEWEX", "D_KB"):
                        diff = (
                            -0.06
                            if method == "D_KB"
                            and group == "S"
                            and metric == "strong_coverage_1pct"
                            else 0.0
                        )
                        rows.append({
                            "base": f"base-{base_i}",
                            "group": group,
                            "metric": metric,
                            "method": method,
                            "value": 0.5 + diff,
                        })
        failures = decision._safety_failures(
            pd.DataFrame(rows), "D_KB"
        )
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["metric"], "strong_coverage_1pct")


class DecisionCLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sham = json.loads(d.SHAM_MANIFEST.read_text())
        cls.full_pairable = [
            tuple(value.split("|", 2))
            for value in cls.sham["comparison_subset"]
        ]
        cls.ws_pairable = [
            row for row in cls.full_pairable if row[2].startswith("WS|")
        ]
        cls.bases = sorted(d.h.BASES)
        cls.bootstrap_ids = np.random.default_rng(
            decision.BOOT_SEED
        ).integers(0, 6, size=(decision.BOOT_N, 6))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=HERE)
        self.root = Path(self.temp.name)
        self.prereg = self.root / "PREREG_V1P.md"
        self.prereg.write_text("# Frozen preregistration\n§8.1 and §8.5\n")
        self.prereg_sha = hashlib.sha256(self.prereg.read_bytes()).hexdigest()
        self.prereg_sidecar = self.root / "PREREG_V1P.sha256"
        self.prereg_sidecar.write_text(f"{self.prereg_sha}  PREREG_V1P.md\n")
        rel = lambda path: path.resolve().relative_to(ROOT).as_posix()
        bound_files = {
            name: d.sha_file(ROOT / name)
            for name in d.REQUIRED_BUNDLE_FILES
        }
        self.bundle = self.root / "FREEZE_BUNDLE_V1P.json"
        bundle = {
            "format_version": 1,
            "files": bound_files,
            "preregistration": {
                "path": rel(self.prereg),
                "sidecar_path": rel(self.prereg_sidecar),
                "sha256": self.prereg_sha,
                "sidecar_sha256": d.sha_file(self.prereg_sidecar),
            },
        }
        bundle["content_sha256"] = d.canonical_sha(bundle)
        self.bundle.write_text(json.dumps(bundle, sort_keys=True) + "\n")
        self.bundle_sha = hashlib.sha256(self.bundle.read_bytes()).hexdigest()
        self.bundle_sidecar = self.root / "FREEZE_BUNDLE_V1P.sha256"
        self.bundle_sidecar.write_text(
            f"{self.bundle_sha}  FREEZE_BUNDLE_V1P.json\n"
        )

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _write_csv(path: Path, rows: list[dict]) -> None:
        pd.DataFrame(rows).to_csv(path, index=False)

    def _metric_fixture(
        self,
        kb_deltas: np.ndarray,
        interp_deltas: np.ndarray,
        *,
        safety_kb_delta: float = 0.0,
        pairable: bool = False,
        sham_delta: float | None = None,
        omit_one_sham_ws: bool = False,
    ) -> tuple[list[dict], list[dict]]:
        metrics, hashes = [], []
        if pairable:
            primary_keys = self.ws_pairable
        else:
            primary_keys = [
                (base, base, "WS|TEST|SAME") for base in self.bases
            ]
        for fold, base, cond in primary_keys:
            i = self.bases.index(base)
            values = {
                "D_VIEWEX": 0.5,
                "D_KB": 0.5 + float(kb_deltas[i]),
                "D_INTERP": 0.5 + float(interp_deltas[i]),
            }
            if sham_delta is not None:
                values["D_KB_SHAM"] = 0.5 + float(sham_delta)
            for method, value in values.items():
                if omit_one_sham_ws and method == "D_KB_SHAM" and i == 0:
                    continue
                metrics.append({
                    "fold": fold, "base": base, "cond": cond,
                    "group": "WS", "position": "SAME",
                    "method": method, "metric": "weak_local_ap",
                    "value": value,
                })

        safety = {
            "S": ("strong_coverage_1pct", "shift128_inner64_coverage_1pct"),
            "N0": ("far_point_1pct", "fa_ep_per_1k_1pct"),
            "N1": ("far_point_1pct", "fa_ep_per_1k_1pct"),
            "BEN_LVL": ("far_point_1pct", "fa_ep_per_1k_1pct"),
            "BEN_AMP": ("far_point_1pct", "fa_ep_per_1k_1pct"),
            "W": ("far_point_1pct", "fa_ep_per_1k_1pct"),
        }
        for i, base in enumerate(self.bases):
            for group, metrics_for_group in safety.items():
                for metric in metrics_for_group:
                    for method in ("D_VIEWEX", "D_KB", "D_INTERP"):
                        delta = (
                            safety_kb_delta
                            if method == "D_KB"
                            and group == "S"
                            and metric == "strong_coverage_1pct"
                            else 0.0
                        )
                        metrics.append({
                            "fold": base, "base": base,
                            "cond": f"{group}|TEST",
                            "group": group, "position": "",
                            "method": method, "metric": metric,
                            "value": 0.5 + delta,
                        })

        all_hash_keys = [
            (base, base, cond)
            for base in self.bases for cond in ("N0", "N1", "BEN_LVL", "BEN_AMP")
        ]
        all_hash_keys += [
            (fold, base, cond)
            for fold, base, cond in self.full_pairable
        ]
        # Additional held conditions ensure each main-arm result digest is a
        # complete, nonempty condition-level binding for the CLI fixture.
        all_hash_keys += [
            (base, base, f"WS|HASH|{j}") for base in self.bases for j in range(24)
        ]
        for method in ("D_KB", "D_INTERP"):
            for fold, base, cond in all_hash_keys:
                hashes.append({
                    "fold": fold, "base": base, "cond": cond,
                    "method": method, "score_sha256": "a" * 64,
                })
        if sham_delta is not None:
            for fold, base, cond in self.full_pairable:
                hashes.append({
                    "fold": fold, "base": base, "cond": cond,
                    "method": "D_KB_SHAM", "score_sha256": "b" * 64,
                })
        return metrics, hashes

    def _make_run(
        self,
        name: str,
        kb_deltas: np.ndarray,
        interp_deltas: np.ndarray,
        **fixture_options,
    ) -> Path:
        run_dir = self.root / name
        run_dir.mkdir()
        metrics, hashes = self._metric_fixture(
            kb_deltas, interp_deltas, **fixture_options
        )
        metrics_path = run_dir / "condition_metrics.csv"
        hashes_path = run_dir / "score_hashes.csv"
        self._write_csv(metrics_path, metrics)
        self._write_csv(hashes_path, hashes)
        run_manifest = {
            "runner_sha256": d.sha_file(HERE / "score_block_d.py"),
            "no_encode": True,
            "no_training": True,
            "prereg_sha256": self.prereg_sha,
            "freeze_bundle_sha256": self.bundle_sha,
            "sham_manifest_sha256": d.sha_file(d.SHAM_MANIFEST),
            "repair_result_provenance": [
                {
                    "arm": arm,
                    "result_manifest_sha256": (
                        "c" * 64 if arm == "D_KB" else "d" * 64
                    ),
                }
                for arm in decision.ARMS
            ],
            "output_sha256": {
                metrics_path.name: d.sha_file(metrics_path),
                hashes_path.name: d.sha_file(hashes_path),
            },
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(run_manifest, indent=2, sort_keys=True) + "\n"
        )
        (run_dir / "run_manifest.sha256").write_text(
            f"{d.sha_file(run_dir / 'run_manifest.json')}  run_manifest.json\n"
        )
        return run_dir

    def _run_cli(
        self, run_dir: Path, name: str, *, trigger: Path | None = None,
        expected_success: bool = True,
    ) -> tuple[subprocess.CompletedProcess, Path]:
        out_dir = self.root / name
        command = [
            sys.executable, str(HERE / "decide_block_d.py"),
            "--run-dir", str(run_dir), "--out-dir", str(out_dir),
            "--sham-manifest", str(d.SHAM_MANIFEST),
            "--prereg", str(self.prereg),
            "--prereg-sha", str(self.prereg_sidecar),
            "--bundle", str(self.bundle),
            "--bundle-sha", str(self.bundle_sidecar),
        ]
        if trigger is not None:
            command.extend(("--trigger", str(trigger)))
        env = os.environ.copy()
        env.update({
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        })
        completed = subprocess.run(
            command, text=True, capture_output=True, env=env, check=False
        )
        if expected_success and completed.returncode != 0:
            self.fail(f"decision CLI failed:\n{completed.stdout}\n{completed.stderr}")
        if not expected_success:
            self.assertNotEqual(completed.returncode, 0, completed.stdout)
        return completed, out_dir

    @staticmethod
    def _read_decision(out_dir: Path) -> dict:
        return json.loads((out_dir / "decision.json").read_text())

    @staticmethod
    def _approve_trigger(path: Path) -> None:
        trigger = json.loads(path.read_text())
        trigger["status"] = "APPROVED"
        trigger["approved_by"] = "root"
        trigger["approval_sha256"] = d.canonical_sha(trigger)
        path.write_text(json.dumps(trigger, indent=2, sort_keys=True) + "\n")
        path.with_suffix(".sha256").write_text(
            f"{d.sha_file(path)}  {path.name}\n"
        )

    def _positive_vs_negative(self):
        return np.full(6, 0.1), np.full(6, -0.1)

    def test_cli_both_arms_fail(self):
        deltas = np.full(6, -0.1)
        run = self._make_run("run-both-fail", deltas, deltas)
        _completed, out = self._run_cli(run, "out-both-fail")
        result = self._read_decision(out)
        self.assertEqual([r["status"] for r in result["arm_decisions"]], [
            "NOT_DEMONSTRATED", "NOT_DEMONSTRATED",
        ])
        self.assertFalse((out / "sham_trigger.json").exists())

    def test_scorer_test_only_missing_bundle_reads_no_result_inputs(self):
        missing_bundle = self.root / "ABSENT_FREEZE_BUNDLE_V1P.json"
        command = [
            sys.executable, str(HERE / "score_block_d.py"),
            "--prereg", str(self.prereg),
            "--prereg-sha", str(self.prereg_sidecar),
            "--bundle", str(missing_bundle),
            "--test-only-no-bundle",
            "--repair-result-manifest", str(self.root / "must-not-open.json"),
            "--repair-result-sha256", "0" * 64,
        ]
        # Supplying even an unreadable result is rejected before it can be opened.
        completed = subprocess.run(
            command, text=True, capture_output=True, check=False,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("cannot accept any result inputs", completed.stderr)

        command.remove("--repair-result-manifest")
        command.remove(str(self.root / "must-not-open.json"))
        command.remove("--repair-result-sha256")
        command.remove("0" * 64)
        completed = subprocess.run(
            command, text=True, capture_output=True, check=False,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.loads(completed.stdout)
        self.assertFalse(result["result_inputs_read"])
        self.assertIsNone(result["bundle_sha256"])

    def test_cli_single_arm_pending_and_both_arms_pending(self):
        positive, negative = self._positive_vs_negative()
        run = self._make_run("run-one-pending", positive, negative)
        _completed, out = self._run_cli(run, "out-one-pending")
        result = self._read_decision(out)
        by_arm = {r["arm"]: r for r in result["arm_decisions"]}
        self.assertEqual(by_arm["D_KB"]["status"], "PENDING_CONDITIONAL_SHAM")
        self.assertEqual(by_arm["D_INTERP"]["status"], "NOT_DEMONSTRATED")
        trigger = json.loads((out / "sham_trigger.json").read_text())
        self.assertEqual(trigger["pending_sham_arms"], ["D_SHAM_KB"])
        self.assertEqual(set(trigger["main_arm_result_sha256"]), set(decision.ARMS))
        self.assertEqual(
            d.sha_file(out / "sham_trigger.json"),
            (out / "sham_trigger.sha256").read_text().split()[0],
        )

        both = np.full(6, 0.1)
        run2 = self._make_run("run-both-pending", both, both)
        _completed, out2 = self._run_cli(run2, "out-both-pending")
        result2 = self._read_decision(out2)
        self.assertEqual(result2["trigger_arms"], ["D_KB", "D_INTERP"])
        holm = pd.read_csv(out2 / "holm_primary.csv")
        self.assertEqual(holm.iloc[0].arm, "D_KB")

    def test_cli_sol_holm_first_nonrejection_stops_second(self):
        kb = np.array([
            1.33879306, 0.51895484, 1.21530097,
            1.68750944, 1.41507969, -1.19446688,
        ])
        interp = np.array([
            0.57759514, 1.42489650, 0.87064952,
            1.98840601, 1.92054043, -1.42644026,
        ])
        run = self._make_run("run-sol-holm", kb, interp)
        _completed, out = self._run_cli(run, "out-sol-holm")
        holm = pd.read_csv(out / "holm_primary.csv").set_index("arm")
        self.assertAlmostEqual(holm.loc["D_KB", "bootstrap_one_sided_p"], 0.0332)
        self.assertAlmostEqual(holm.loc["D_INTERP", "bootstrap_one_sided_p"], 0.04)
        self.assertFalse(bool(holm.loc["D_KB", "holm_pass"]))
        self.assertTrue(bool(holm.loc["D_INTERP", "stepdown_stopped"]))
        self.assertFalse(bool(holm.loc["D_INTERP", "holm_pass"]))

    def test_cli_reports_equivalence_separately_from_non_demonstration(self):
        deltas = np.array([-0.005, 0.005, -0.003, 0.003, -0.004, 0.004])
        run = self._make_run("run-equivalent", deltas, deltas)
        _completed, out = self._run_cli(run, "out-equivalent")
        result = self._read_decision(out)
        for arm in result["arm_decisions"]:
            self.assertEqual(arm["status"], "NOT_DEMONSTRATED")
            self.assertTrue(arm["equivalence_90"]["equivalent_pm_0_02"])

    def test_cli_safety_failure_overrides_primary_pending(self):
        positive = np.full(6, 0.1)
        negative = np.full(6, -0.1)
        run = self._make_run(
            "run-safety", positive, negative, safety_kb_delta=-0.06
        )
        _completed, out = self._run_cli(run, "out-safety")
        result = self._read_decision(out)
        by_arm = {r["arm"]: r for r in result["arm_decisions"]}
        self.assertEqual(by_arm["D_KB"]["status"], "SAFETY_FAIL")

    def test_cli_sham_veto_and_confirmation(self):
        positive, negative = self._positive_vs_negative()
        initial_run = self._make_run("run-sham-trigger", positive, negative)
        _completed, initial_out = self._run_cli(
            initial_run, "out-sham-trigger"
        )
        trigger = initial_out / "sham_trigger.json"
        self._approve_trigger(trigger)
        for name, sham_delta, expected in (
            ("veto", 0.08, "NOT_DEMONSTRATED_NONSPECIFIC"),
            ("confirm", 0.01, "DEMONSTRATED"),
        ):
            run = self._make_run(
                f"run-sham-{name}", positive, negative,
                pairable=True, sham_delta=sham_delta,
            )
            _completed, out = self._run_cli(
                run, f"out-sham-{name}", trigger=trigger
            )
            result = self._read_decision(out)
            by_arm = {r["arm"]: r for r in result["arm_decisions"]}
            self.assertEqual(by_arm["D_KB"]["final_status"], expected)
            self.assertEqual(
                by_arm["D_KB"]["sham_effect"]["pairable_conditions_all"], 114
            )
            self.assertEqual(
                by_arm["D_KB"]["sham_effect"]["pairable_ws_conditions"], 72
            )

    def test_cli_marks_sham_not_evaluable_when_ws_rows_are_incomplete(self):
        positive, negative = self._positive_vs_negative()
        initial_run = self._make_run("run-sham-trigger-ne", positive, negative)
        _completed, initial_out = self._run_cli(
            initial_run, "out-sham-trigger-ne"
        )
        self._approve_trigger(initial_out / "sham_trigger.json")
        run = self._make_run(
            "run-sham-ne", positive, negative, pairable=True,
            sham_delta=0.01, omit_one_sham_ws=True,
        )
        _completed, out = self._run_cli(
            run, "out-sham-ne", trigger=initial_out / "sham_trigger.json"
        )
        result = self._read_decision(out)
        by_arm = {r["arm"]: r for r in result["arm_decisions"]}
        self.assertEqual(by_arm["D_KB"]["final_status"], "SHAM_NOT_EVALUABLE")


if __name__ == "__main__":
    unittest.main(verbosity=2)
