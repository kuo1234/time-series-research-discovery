from __future__ import annotations

import tempfile
import unittest
import csv
import json
from pathlib import Path

import numpy as np

import analyze_block_m as analysis


class BlockMAnalysisTests(unittest.TestCase):
    def test_noop_and_injected_difference_direction(self):
        result = analysis.validate_noop_and_injected_direction()
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["rho_noop"], 0.0)
        self.assertAlmostEqual(result["R_noop"], 0.0)
        self.assertGreater(result["rho_injected"], result["rho_noop"])
        self.assertGreater(result["R_injected"], result["R_noop"])

    def test_token_delta_uses_only_manifested_O_tokens(self):
        left = np.zeros((21, 225, 2), dtype=np.float32)
        right = np.zeros_like(left)
        left[..., 0] = 1
        right[..., 0] = 1
        right[4, 10, 0] = 0
        right[4, 10, 1] = 1
        delta, count = analysis.token_delta(left, right, {4: [10]})
        self.assertAlmostEqual(delta, 1.0)
        self.assertEqual(count, 1)
        self.assertAlmostEqual(analysis.rho_from_deltas(0.0, delta), 1.0)

    def test_fixed_reference_Q_noop_and_collapsed_injection(self):
        c = np.zeros((21, 225, 2), dtype=np.float32)
        ct = np.zeros_like(c)
        c[..., 0] = 1
        ct[..., 1] = 1

        def score(query, _reference):
            return np.repeat(query[..., 0].mean(axis=1)[:, None], 240, axis=1)

        h1 = np.ones(analysis.T, dtype=bool)
        q_final = analysis.paired_q(
            score, c, ct, c, h1, analysis.TokenScorer.stitch_windows
        )
        q_noop = analysis.paired_q(
            score, c, ct, c, h1, analysis.TokenScorer.stitch_windows
        )
        same = np.full_like(c, 0.5)
        q_injected = analysis.paired_q(
            score, same, same, c, h1, analysis.TokenScorer.stitch_windows
        )
        self.assertAlmostEqual(analysis.r_from_q(q_noop, q_final, 1), 0.0)
        self.assertGreater(analysis.r_from_q(q_injected, q_final, 1), 0.0)

    def test_final_token_pack_accepts_runner_layouts(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "final.npz"
            arr = np.ones((21, 15, 15, 4), dtype=np.float32)
            np.savez(path, **{"BASE|N0|c": arr})
            loaded = analysis.load_final_pack(path)
        self.assertEqual(loaded[("BASE", "N0", "c")].shape, (21, 225, 4))

    def test_real_condition_key_with_pipes_round_trips(self):
        condition = "S|SHIFT128_a3|SAME"
        final = np.ones((21, 225, 2), dtype=np.float32)
        arm = np.ones((225, 2), dtype=np.float32)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            final_path = root / "final.npz"
            arm_path = root / "arm.npz"
            np.savez(final_path, **{f"BASE|{condition}|c": final})
            np.savez(arm_path, **{f"BASE|{condition}|5|c": arm})
            self.assertIn(
                ("BASE", condition, "c"), analysis.load_final_pack(final_path)
            )
            self.assertIn(
                ("BASE", condition, 5, "c"), analysis.load_arm_pack(arm_path)
            )

    def test_fewer_than_five_finite_bases_is_not_evaluable(self):
        summary = analysis.base_bootstrap([0.8, np.nan, np.nan, np.nan, np.nan, np.nan])
        self.assertEqual(summary["n_base"], 1)
        self.assertIsNone(summary["ci95_low"])
        self.assertEqual(summary["status"], "not_evaluable_fewer_than_5_bases")

    @staticmethod
    def _synthetic_analysis_inputs(root: Path, *, inject_kb: bool):
        manifests = root / "manifests"
        manifests.mkdir(parents=True)
        conditions = [
            "N0",
            "S|SHIFT128_a3|SAME",
            "S|SHIFT128_a3|NEAR",
            "S|SHIFT128_a3|FAR",
            "S|SPIKE4_a5|SAME",
            "S|SPIKE4_a5|NEAR",
        ]
        bases = [f"BASE_{index}" for index in range(6)]
        view_rows = []
        interp_rows = []
        final_arrays = {}
        arm_arrays = {
            name: {} for name in (
                "KB_ALL", "KB_CLSOPEN", "KB_EARLY", "KB_LATE", "DISP", "ID3"
            )
        }
        interp_arrays = {}
        for base_index, base in enumerate(bases):
            for condition_index, condition in enumerate(conditions):
                for view in range(21):
                    scale = 0.5 + view * 0.025 + base_index * 0.001
                    final_c = np.zeros((225, 2), dtype=np.float32)
                    final_ct = np.zeros_like(final_c)
                    final_c[:, 0] = scale
                    final_ct[:, 1] = 1.0
                    final_arrays[f"{base}|{condition}|c"] = (
                        final_arrays.get(f"{base}|{condition}|c")
                    )
                    c_key, ct_key = f"{base}|{condition}|c", f"{base}|{condition}|ctilde"
                    if c_key not in final_arrays or final_arrays[c_key] is None:
                        final_arrays[c_key] = np.stack([final_c] * 21)
                        final_arrays[ct_key] = np.stack([final_ct] * 21)
                    row = {
                        "base": base,
                        "condition": condition,
                        "view": view,
                        "strong_span_start": 700,
                        "strong_span_end_exclusive": 720,
                        "K_patch_columns": [0],
                        "K_token_ids_row_major_ex_cls": [
                            patch for patch in range(225) if patch % 15 == 0
                        ],
                        "O_patch_ids_bitwise_equal": list(range(225)),
                        "O_equal_patch_ids_inside_K_excluded_from_outside_token_analysis": [
                            patch for patch in range(225) if patch % 15 == 0
                        ],
                        "O_patch_ids_bitwise_equal_outside_K": [
                            patch for patch in range(225) if patch % 15 != 0
                        ],
                        "DISP_status": "placed",
                        "DISP_patch_columns": [3],
                    }
                    view_rows.append(row)
                    for arm_name, arrays in arm_arrays.items():
                        if (
                            arm_name == "ID3"
                            and not condition.startswith("S|SHIFT128_a3|")
                        ):
                            continue
                        c_arm = final_c.copy()
                        if inject_kb and arm_name == "KB_ALL":
                            c_arm = final_ct.copy()
                        arrays[f"{base}|{condition}|{view}|c"] = c_arm
                        arrays[f"{base}|{condition}|{view}|ctilde"] = final_ct.copy()
                    interp_rows.append({
                        "base": base,
                        "condition": condition,
                        "view": view,
                        "raster_nonempty": view == 0,
                    })
                    if view == 0:
                        interp_token = final_c.copy()
                        interp_token[:, 0] *= 0.75
                        interp_arrays[f"{base}|{condition}|{view}|c_interp"] = interp_token
                        interp_arrays[
                            f"{base}|{condition}|{view}|ctilde_interp"
                        ] = interp_token.copy()

        m = {
            "n_conditions": 36,
            "views_per_condition": 21,
            "conditions": [
                f"{base}|{condition}" for base in bases for condition in conditions
            ],
        }
        counts = {
            "counts": {"M_scheduled_exact_unique_forwards": 2139},
            "INTERP": {"scheduled_forwards": 36},
        }
        (manifests / "m_manifest.json").write_text(json.dumps(m))
        (manifests / "m_forward_counts.json").write_text(json.dumps(counts))
        (manifests / "m_view_manifest.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in view_rows)
        )
        (manifests / "m_interp_view_manifest.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in interp_rows)
        )
        np.savez_compressed(root / "final.npz", **final_arrays)
        arm_dir = root / ("arms_injected" if inject_kb else "arms_noop")
        arm_dir.mkdir()
        for arm_name, arrays in arm_arrays.items():
            np.savez_compressed(arm_dir / f"{arm_name}.npz", **arrays)
        np.savez_compressed(arm_dir / "INTERP.npz", **interp_arrays)
        return manifests, root / "final.npz", arm_dir

    class _ToyScorer:
        @staticmethod
        def score_lmp_windows(query, _reference):
            score = np.asarray(query)[..., 0].mean(axis=1) + np.arange(21) * 0.1
            return np.repeat(score[:, None], 240, axis=1)

        @staticmethod
        def score_p_windows(query, _reference):
            score = np.asarray(query)[..., 0].mean(axis=1) + np.arange(21) * 0.1
            return np.repeat(score[:, None], 240, axis=1)

        stitch_windows = staticmethod(analysis.TokenScorer.stitch_windows)

    def test_integrated_noop_and_injected_decisions_with_official_schema(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifests, final_path, noop_dir = self._synthetic_analysis_inputs(
                root / "noop", inject_kb=False
            )
            noop = analysis.analyze(
                manifest_dir=manifests,
                final_pack_path=final_path,
                arm_pack_dir=noop_dir,
                scorer=self._ToyScorer(),
                out_dir=root / "noop_output",
            )
            self.assertIn("本介入未證實", noop["decision"])
            self.assertEqual(noop["decision_gates"]["token_path"], False)
            with (root / "noop_output/m_disp_spatial_specificity_condition_rows.csv").open() as handle:
                noop_disp = list(csv.DictReader(handle))
            self.assertEqual(len(noop_disp), 36)
            self.assertEqual(noop_disp[0]["n_O_tokens"], "4725")
            with (root / "noop_output/m_interp_repair_error_condition_rows.csv").open() as handle:
                interp_rows = list(csv.DictReader(handle))
            self.assertEqual(len(interp_rows), 36)
            self.assertNotIn("rho", interp_rows[0])
            self.assertIn("descriptive_repair_error_only", interp_rows[0]["interpretation"])
            self.assertTrue(
                (root / "noop_output/analysis_manifest.json").is_file()
            )

            manifests, final_path, injected_dir = self._synthetic_analysis_inputs(
                root / "injected", inject_kb=True
            )
            injected = analysis.analyze(
                manifest_dir=manifests,
                final_pack_path=final_path,
                arm_pack_dir=injected_dir,
                scorer=self._ToyScorer(),
                out_dir=root / "injected_output",
            )
            self.assertEqual(injected["decision"], "路徑成立")
            self.assertTrue(all(
                injected["decision_gates"][key]
                for key in ("token_path", "score_transmission", "spatial_specificity")
            ))

    def test_manifest_mismatch_rejects_extra_arm_view(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = [{
                "base": "BASE",
                "condition": "S|SHIFT128_a3|SAME",
                "view": 0,
                "K_patch_columns": [0],
                "DISP_status": "placed",
            }]
            pack = {
                ("BASE", "S|SHIFT128_a3|SAME", 0, "c"): np.ones((225, 2)),
                ("BASE", "S|SHIFT128_a3|SAME", 0, "ctilde"): np.ones((225, 2)),
                ("BASE", "S|SHIFT128_a3|SAME", 1, "c"): np.ones((225, 2)),
            }
            with self.assertRaisesRegex(analysis.AnalysisError, "extra=1"):
                analysis.validate_arm_pack_keys("KB_ALL", pack, manifest)


if __name__ == "__main__":
    unittest.main()
