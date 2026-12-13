from __future__ import annotations

import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
except ImportError:  # data-contract checks remain runnable on CPU-only dev hosts
    torch = None

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P5 = ROOT / "stage5" / "agents" / "S5_P5"
sys.path.insert(0, str(P5))

from w2q_data import (  # noqa: E402
    apply_renderer_fit,
    benign_context_replacement,
    benign_point_replacement,
    crossfade_context,
    fit_renderer,
    group_equal_positive_weight,
    inject_w1a_point,
    label_change_mask,
    point_to_column_targets,
    p5_reference_valid_mask,
    sample_group_epoch,
    unique_material_pool_row,
)
from w2q_store import (  # noqa: E402
    column_mean_tokens,
    compare_encoder_and_pcw_parity,
    finalize_sequence_token_memmap,
    load_sequence_tokens,
    token_store_lineage_sha256,
)
from w2q_materials import (  # noqa: E402
    build_w1a_paired_views,
    build_w1_probe_images,
    build_w1bp_paired_views,
)
from e1_probes import build_w1b_prime  # noqa: E402
from w1_probes import (  # noqa: E402
    QUERY_START,
    apply_fixed_renderer_fit,
    fit_fixed_renderer,
)
if torch is not None:
    from p5_models import APPPointModel  # noqa: E402
    from run_w2q_build_materials import _w1_material_rows  # noqa: E402
    from w2q_losses import (  # noqa: E402
        benign_context_nonincrease_hinge,
        context_margin_hinge,
        masked_nonincrease_hinge,
        p5_soft_bce,
        preserve_event_hinge,
    )
    from w2q_model import create_w2q_model  # noqa: E402

    class W2QModelTests(unittest.TestCase):
        def test_q0_is_exact_p5_app_head(self):
            torch.manual_seed(20261208)
            reference = APPPointModel().eval()
            model = create_w2q_model("Q0").eval()
            model.load_state_dict(reference.state_dict())
            tokens = torch.randn(3, 3, 15, 896)
            with torch.no_grad():
                expected = reference(tokens[:, 2])
                actual = model(tokens)
            self.assertTrue(torch.equal(actual, expected))

        def test_arms_emit_repeated_240_point_logits(self):
            tokens = torch.randn(2, 3, 15, 896)
            for arm in ("Q0", "Q1", "Q2", "Q3"):
                with self.subTest(arm=arm):
                    model = create_w2q_model(arm).eval()
                    output = model(tokens)
                    self.assertEqual(tuple(output.shape), (2, 240))
                    columns = model.column_logits(tokens)
                    self.assertTrue(
                        torch.equal(output, columns.repeat_interleave(16, dim=1))
                    )

    class W2QLossTests(unittest.TestCase):
        def test_soft_bce_matches_sixteen_point_column_targets(self):
            logits = torch.zeros(2, 240)
            labels = torch.zeros(2, 240)
            labels[0, 0] = 1
            labels[1, 16:32] = 1
            loss = p5_soft_bce(logits, labels, pos_weight=1.0)
            expected_targets = labels.reshape(2, 15, 16).mean(-1)
            expected = torch.nn.functional.binary_cross_entropy_with_logits(
                torch.zeros(2, 15), expected_targets, reduction="none"
            ).mean(1)
            self.assertTrue(torch.equal(loss, expected))

        def test_context_direction_is_incompatible_minus_compatible(self):
            correct = torch.zeros(2, 4, 240)
            correct[:, 1, 104:136] = 2
            correct[:, 2, 104:136] = 2
            self.assertEqual(float(context_margin_hinge(correct)), 0.0)
            reversed_cells = correct[:, [1, 0, 3, 2]]
            self.assertAlmostEqual(float(context_margin_hinge(reversed_cells)), 3.0)

        def test_nuisance_mask_excludes_only_changed_points(self):
            clean = torch.zeros(1, 240)
            changed = torch.ones(1, 240, requires_grad=True)
            mask = torch.ones(1, 240, dtype=torch.bool)
            mask[:, 60] = False
            loss = masked_nonincrease_hinge(clean, changed, mask)
            loss.backward()
            self.assertEqual(float(changed.grad[0, 60]), 0.0)
            self.assertGreater(float(changed.grad[0, 59]), 0.0)

        def test_q3_benign_context_penalizes_only_upward_change(self):
            clean = torch.zeros(2, 240)
            benign = clean.clone()
            benign[0, 104:136] = 2
            self.assertAlmostEqual(
                float(benign_context_nonincrease_hinge(clean, benign)), 1.0
            )

        def test_preserve_is_stop_gradient_teacher(self):
            student = torch.zeros(1, 240, requires_grad=True)
            teacher = torch.ones(1, 240, requires_grad=True)
            mask = torch.zeros(1, 240, dtype=torch.bool)
            mask[:, 20:30] = True
            loss = preserve_event_hinge(student, teacher, mask)
            loss.backward()
            self.assertTrue(torch.all(student.grad[mask] < 0))
            self.assertIsNone(teacher.grad)

        def test_preserve_reduces_valid_points_within_each_window_first(self):
            student = torch.zeros(2, 240)
            teacher = torch.zeros(2, 240)
            teacher[0, 0] = 1.0
            teacher[1, :10] = 2.0
            mask = torch.zeros(2, 240, dtype=torch.bool)
            mask[0, 0] = True
            mask[1, :10] = True
            self.assertAlmostEqual(float(preserve_event_hinge(student, teacher, mask)), 1.5)

    class W2QMaterialSelectionTests(unittest.TestCase):
        def test_w1_selection_excludes_w3_rows_without_copy_indices(self):
            materials = pd.DataFrame(
                {
                    "material_class": ["UCR"] * 16 + ["MULTI"] * 24 + ["W3_EXTRA"] * 30,
                    "copy_group_index": list(range(40)) + [pd.NA] * 30,
                    "source_data_sha256": ["d"] * 70,
                    "source_label_sha256": ["l"] * 70,
                    "segment_sha256_le_f64": ["s"] * 70,
                    "segment_label_sha256_u8": ["t"] * 70,
                }
            )
            selected = _w1_material_rows(materials)
            self.assertEqual(len(selected), 40)
            self.assertEqual(selected.material_class.value_counts().to_dict(), {
                "MULTI": 24,
                "UCR": 16,
            })
            self.assertTrue(selected.copy_group_index.notna().all())
else:
    class W2QModelTests(unittest.TestCase):
        @unittest.skip("torch is not installed")
        def test_requires_torch(self):
            pass

    class W2QLossTests(unittest.TestCase):
        @unittest.skip("torch is not installed")
        def test_requires_torch(self):
            pass

    class W2QMaterialSelectionTests(unittest.TestCase):
        @unittest.skip("torch is not installed")
        def test_requires_torch(self):
            pass


class W2QDataTests(unittest.TestCase):
    def test_material_pool_resolution_uses_series_when_group_has_multiple_rows(self):
        pool = pd.DataFrame(
            {
                "group": ["G-shared", "G-shared"],
                "series": ["series-a", "series-b"],
                "fold": [1, 2],
            }
        )
        selected = unique_material_pool_row(
            pool, group="G-shared", series="series-b"
        )
        self.assertEqual(selected["series"], "series-b")
        self.assertEqual(int(selected["fold"]), 2)
        with self.assertRaisesRegex(ValueError, "does not map to exactly one"):
            unique_material_pool_row(pool, group="G-shared", series="missing")

    @staticmethod
    def _draw(values):
        line = np.clip(np.asarray(values) * 255.0, 0, 255).astype(np.uint8)
        return np.repeat(line[None, :], 240, axis=0)

    def test_token_receipt_lineage_accepts_nested_schema_and_rejects_conflicts(self):
        expected = "frozen-lineage"
        self.assertEqual(
            token_store_lineage_sha256({"inputs": {"lineage_sha256": expected}}),
            expected,
        )
        self.assertEqual(
            token_store_lineage_sha256(
                {
                    "lineage_sha256": expected,
                    "inputs": {"lineage_sha256": expected},
                }
            ),
            expected,
        )
        self.assertIsNone(
            token_store_lineage_sha256(
                {
                    "lineage_sha256": "different",
                    "inputs": {"lineage_sha256": expected},
                }
            )
        )

    def test_w1a_materials_use_correct_spike_and_benign_labels(self):
        clean = np.sin(2.0 * np.pi * np.arange(1740) / 120.0)
        labels = np.zeros(1740, dtype=np.uint8)
        views = build_w1a_paired_views(
            clean,
            labels,
            series="s",
            group="g",
            fold=1,
            group_index=7,
            draw=self._draw,
        )
        views.validate()
        self.assertEqual(views.clean_images.shape, (1, 240, 240))
        self.assertEqual(int(views.intervention_labels[0, 60]), 1)
        self.assertEqual(np.count_nonzero(~views.valid_label_mask), 1)
        self.assertFalse(views.valid_label_mask[0, 60])
        self.assertTrue(views.benign_valid_label_mask.all())
        self.assertTrue(views.metadata["labels_retained"])
        self.assertAlmostEqual(views.metadata["nuisance_delta"], 6 * clean.std())

    def test_w1bp_materials_have_four_cells_and_label_safe_benign_pairs(self):
        clean = np.sin(2.0 * np.pi * np.arange(1740) / 120.0)
        labels = np.zeros(1740, dtype=np.uint8)
        views = build_w1bp_paired_views(
            clean,
            labels,
            series="s",
            group="g",
            fold=1,
            period=120,
            acf_at_period=0.95,
            draw=self._draw,
        )
        views.validate()
        self.assertEqual(views.q2_cell_images.shape, (4, 240, 240))
        self.assertEqual(views.q3_cell_images.shape, (4, 240, 240))
        self.assertEqual(views.masked_cell_images.shape, (4, 240, 240))
        self.assertTrue(views.metadata["labels_retained"])
        self.assertTrue(views.metadata["benign_seam_quality_pass"])
        self.assertTrue(views.metadata["pixel_check_pass"])
        self.assertTrue(
            all(value <= 0.50 for value in views.metadata["render_clipping_fractions"].values())
        )
        material = build_w1b_prime(clean, period=120, acf_at_period=0.95)
        expected = self._draw(
            apply_fixed_renderer_fit(
                material.windows["u0_c0"],
                absolute_start=QUERY_START,
                fit=fit_fixed_renderer(clean),
            )
        )
        self.assertTrue(np.array_equal(views.q2_cell_images[0], expected))

    def test_w1_probe_assets_include_common_anchors_and_normal_weak_queries(self):
        clean = np.sin(2.0 * np.pi * np.arange(1740) / 120.0)
        images = build_w1_probe_images(clean, group_index=7, draw=self._draw)
        self.assertEqual(images["w1_anchor_images"].shape, (11, 240, 240))
        for target in ("normal", "weak"):
            for arm in ("A", "C"):
                self.assertEqual(
                    images[f"w1a_probe_{target}_{arm}_images"].shape,
                    (1, 240, 240),
                )
        self.assertFalse(
            np.array_equal(
                images["w1a_probe_weak_A_images"][0],
                images["w1a_probe_normal_A_images"][0],
            )
        )

    def test_token_store_keeps_only_three_layer_column_means(self):
        layers = {
            layer: np.full((2, 225, 896), fill_value=layer, dtype=np.float32)
            for layer in (4, 8, 12)
        }
        tokens = column_mean_tokens(layers, expected_batch=2)
        self.assertEqual(tokens.shape, (2, 3, 15, 896))
        self.assertEqual(tokens.dtype, np.float32)
        self.assertTrue(np.array_equal(tokens[0, :, 0, 0], [4, 8, 12]))
        with tempfile.TemporaryDirectory() as directory:
            sequence_dir = Path(directory) / "sequences"
            sequence_dir.mkdir()
            temporary = sequence_dir / "s.npy.tmp.test"
            mapped = np.lib.format.open_memmap(
                temporary,
                mode="w+",
                dtype=np.float32,
                shape=(2, 3, 15, 896),
            )
            mapped[:] = tokens
            mapped.flush()
            del mapped
            record = finalize_sequence_token_memmap(
                directory,
                series="s",
                group="g",
                fold=1,
                starts=[0, 60],
                temporary_path=temporary,
            )
            loaded = load_sequence_tokens(record)
            self.assertEqual(loaded.shape, (2, 3, 15, 896))
            self.assertTrue(np.array_equal(loaded, tokens))

    def test_encoder_cache_parity_accounts_for_float16_storage(self):
        direct = np.linspace(-100.0, 100.0, 2 * 225 * 896, dtype=np.float32)
        direct = direct.reshape(2, 225, 896)
        cached = direct.astype(np.float16).astype(np.float32)
        identity = SimpleNamespace(
            fit_pcw_transform=lambda values: (np.zeros(1), np.ones(1), np.zeros(1)),
            apply_pcw_transform=lambda values, state: values,
            fit_pcw_state=lambda values: (np.zeros(1), np.ones(1), np.zeros(1)),
            apply_pcw_state=lambda values, state: values,
        )
        result = compare_encoder_and_pcw_parity(
            actual_layers={12: direct},
            cached_layer12=cached,
            p5_rr_module=identity,
            s6_scoring_module=identity,
        )
        self.assertEqual(result["status"], "PASS_ENCODER_PCW_PARITY")
        self.assertEqual(result["cache_storage_dtype"], "float16")
        self.assertEqual(result["layer12_encoder_cache_max_abs_difference"], 0.0)

    def test_renderer_fit_matches_fixed_w1_contract(self):
        clean = np.sin(np.arange(1740) / 31.0) + np.arange(1740) * 1e-3
        fit = fit_renderer(clean)
        window = clean[1500:1740]
        got = apply_renderer_fit(window, absolute_start=1500, fit=fit)
        t = np.arange(1500, 1740, dtype=np.float64)
        slope, intercept, lo, scale = fit
        expected = ((window - (slope * t + intercept) - lo) / scale).astype(np.float32)
        self.assertTrue(np.array_equal(got, expected))

    def test_w1bp_crossfade_geometry_and_labels(self):
        context = np.zeros(240)
        donor = np.arange(80, dtype=np.float64)
        output = crossfade_context(context, donor)
        self.assertTrue(np.array_equal(output[84:156], donor[4:76]))
        labels = point_to_column_targets(np.zeros(240, dtype=np.uint8))
        self.assertEqual(labels.shape, (15,))
        self.assertFalse(labels.any())

    def test_benign_replacements_remain_same_length_and_pass_seams(self):
        clean = np.sin(np.arange(1740, dtype=np.float64) / 27.0)
        window = clean[1500:1740].copy()
        point, _, point_jump, point_quality = benign_point_replacement(
            window, clean, jump_limit=10.0
        )
        context, _, jumps = benign_context_replacement(
            window, clean, jump_limit=10.0
        )
        self.assertEqual(point.shape, (240,))
        self.assertEqual(context.shape, (240,))
        self.assertLessEqual(point_jump, 10.0)
        self.assertTrue(point_quality)
        self.assertTrue(all(jump <= 10.0 for jump in jumps))
        self.assertEqual(len(point_to_column_targets(np.zeros(240, dtype=np.uint8))), 15)

    def test_benign_point_uses_and_marks_minimum_seam_fallback(self):
        clean = np.linspace(-1.0, 1.0, 1740, dtype=np.float64)
        window = np.zeros(240, dtype=np.float64)
        window[59] = 10.0
        window[61] = -10.0
        replaced, donor_index, seam, quality_pass = benign_point_replacement(
            window, clean, position=60, jump_limit=1.0
        )
        self.assertFalse(quality_pass)
        self.assertGreater(seam, 1.0)
        self.assertEqual(replaced[60], clean[donor_index])
        self.assertAlmostEqual(seam, 10.0, places=2)

    def test_w1a_plus_six_sigma_and_label_keep_mask(self):
        clean = np.zeros(240)
        changed = inject_w1a_point(clean, sigma=2.0)
        self.assertEqual(changed[60], 12.0)
        labels = np.zeros(240, dtype=np.uint8)
        keep = label_change_mask(labels, labels.copy())
        self.assertTrue(keep.all())
        altered = labels.copy()
        altered[60] = 1
        keep = label_change_mask(labels, altered)
        self.assertFalse(keep[60])
        self.assertTrue(keep[:60].all() and keep[61:].all())

    def test_p5_c0_mask_and_group_sampler(self):
        valid = p5_reference_valid_mask(np.arange(6) * 60)
        self.assertTrue(valid[0])
        self.assertTrue(valid[-1])
        refs = {"g1": ["a"], "g2": ["b", "c"]}
        samples, weights, steps = sample_group_epoch(refs, np.random.default_rng(1))
        self.assertEqual(len(samples), 512)
        self.assertEqual(steps, 2)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=6)
        self.assertEqual(sum(sample == "a" for sample in samples), 256)
        weight = group_equal_positive_weight(
            {
                "s1": np.array([1, 0], dtype=np.uint8),
                "s2": np.array([0, 0], dtype=np.uint8),
                "s3": np.array([1, 1], dtype=np.uint8),
            },
            {"s1": "g1", "s2": "g1", "s3": "g2"},
        )
        self.assertAlmostEqual(weight, 0.6)


if __name__ == "__main__":
    unittest.main()
