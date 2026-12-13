import sys
import unittest
from pathlib import Path

import numpy as np

CODE = Path.home() / "i96_r1" / "code_v5"
if not CODE.exists():
    CODE = (
        Path(__file__).resolve().parents[5]
        / "research"
        / "i96_r1_temporal_refinement_2026_11_27"
        / "code"
    )
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "vendor_i94"))

from s2_fork_encoder import (  # noqa: E402
    Intervention,
    build_forbidden_mask,
    footprint,
    raster_diff_footprint,
    repair_render,
    view_overlaps_mask,
)
import i94_pipeline as pl  # noqa: E402


class AttentionMaskTests(unittest.TestCase):
    def test_key_block_and_cls_directions(self):
        ordinary = build_forbidden_mask(
            Intervention(mode="key_block", key_tokens=[{1}]), 1, n_rows=2, n_cols=3
        )[0]
        inside_query, inside_key = 2, 2  # patch id 1 plus CLS offset
        self.assertFalse(ordinary[inside_query, 0])
        for patch_id in (0, 2, 3, 4, 5):
            self.assertTrue(ordinary[1 + patch_id, inside_key])
        self.assertFalse(ordinary[inside_query, 1 + 3])

        both = build_forbidden_mask(
            Intervention(
                mode="key_block",
                key_tokens=[{1}],
                cls_mode="both",
                symmetric=True,
            ),
            1,
            n_rows=2,
            n_cols=3,
        )[0]
        self.assertTrue(both[0, inside_key])  # CLS query blocked from inside
        self.assertTrue(both[1, 0])  # outside query blocked from CLS
        self.assertTrue(both[inside_query, 1])  # symmetric inside->outside
        self.assertFalse(np.diag(both).any())

    def test_identity_local_window_and_all_allowed(self):
        identity = build_forbidden_mask(
            Intervention(mode="identity", include_cls=False), 2, n_rows=1, n_cols=3
        )
        self.assertFalse(identity[:, 0, :].any())
        self.assertFalse(identity[:, 1, 1].any())
        self.assertTrue(identity[:, 1, 2].all())
        self.assertFalse(identity[:, 1, 0].any())  # patch->CLS remains open
        self.assertFalse(identity[:, 0, 2].any())  # CLS->patch remains open
        self.assertTrue(
            build_forbidden_mask(
                Intervention(mode="identity", include_cls=True), 1, n_rows=1, n_cols=3
            )[0, 0, 1]
        )
        isolated = build_forbidden_mask(
            Intervention(mode="identity", include_cls=True), 1, n_rows=1, n_cols=3
        )[0]
        self.assertTrue(isolated[1, 0])  # full isolation also blocks CLS edges

        local = build_forbidden_mask(
            Intervention(mode="local_window", window=1), 1, n_rows=2, n_cols=4
        )[0]
        q_col0 = 1  # first patch in row 0
        self.assertFalse(local[q_col0, 1])  # row 0, col 0
        self.assertFalse(local[q_col0, 2])  # row 0, col 1
        self.assertFalse(local[q_col0, 5])  # row 1, col 0
        self.assertFalse(local[q_col0, 6])  # row 1, col 1
        self.assertTrue(local[q_col0, 4])  # row 0, col 3
        self.assertTrue(local[q_col0, 0])  # CLS excluded

        allow = build_forbidden_mask(
            Intervention(mode="allow_all"), 3, n_rows=2, n_cols=3
        )
        self.assertFalse(allow.any())

    def test_invalid_key_indices_rejected(self):
        with self.assertRaises(ValueError):
            build_forbidden_mask(
                Intervention(mode="key_block", key_tokens=[{6}]),
                1,
                n_rows=2,
                n_cols=3,
            )


class TemporalGeometryTests(unittest.TestCase):
    def test_footprint_spill_and_majority(self):
        mask = np.zeros(600, dtype=bool)
        mask[15] = True
        any_fp = footprint(mask, view_start=0, spill_px=1, rule="any")
        self.assertEqual(any_fp.pixel_columns.tolist(), [14, 15, 16])
        self.assertEqual(any_fp.patch_columns.tolist(), [0, 1])
        self.assertEqual(len(any_fp.token_indices), 30)
        majority = footprint(mask, view_start=0, spill_px=1, rule="majority")
        self.assertEqual(majority.patch_columns.tolist(), [])

        mask[:9] = True
        majority = footprint(mask, view_start=0, spill_px=0, rule="majority")
        self.assertEqual(majority.patch_columns.tolist(), [0])
        self.assertEqual(majority.token_indices.tolist(), list(range(0, 225, 15)))

    def test_view_overlap(self):
        mask = np.zeros(600, dtype=bool)
        mask[239:241] = True
        self.assertTrue(view_overlaps_mask(mask, 0))
        self.assertTrue(view_overlaps_mask(mask, 60))
        self.assertTrue(view_overlaps_mask(mask, 240))
        self.assertFalse(view_overlaps_mask(mask, 241))

    def test_repair_uses_fixed_own_fit_and_only_overlapping_views(self):
        x = 0.002 * np.arange(480, dtype=float) + 0.1
        mask = np.zeros_like(x, dtype=bool)
        mask[120:130] = True
        own = pl.Own()
        fit = own.fit(x)
        result = repair_render(
            x, fit, mask, "linear_interp", own=own, starts=(0, 60, 120, 240), win=240
        )
        np.testing.assert_allclose(result.series, x, atol=1e-12)
        self.assertEqual(result.view_indices, (0, 1, 2))
        self.assertTrue(all(image.shape == (240, 240) for image in result.images_by_view.values()))

    def test_raster_diff_footprint_covers_antialiased_renderer_columns(self):
        x = 0.35 + 0.12 * np.sin(np.arange(240) / 7.3)
        original = pl.draw(x, 0)
        repaired = x.copy()
        repaired[45] = 0.80
        changed = pl.draw(repaired, 0)

        geometry = footprint(
            np.eye(1, len(x), 45, dtype=bool).ravel(), view_start=0, spill_px=1
        )
        raster = raster_diff_footprint(original, changed)
        missed = sorted(set(raster.patch_columns) - set(geometry.patch_columns))
        self.assertEqual(raster.pixel_columns.tolist(), list(range(42, 51)))
        self.assertEqual(raster.patch_columns.tolist(), [2, 3])
        self.assertEqual(geometry.patch_columns.tolist(), [2])
        self.assertEqual(missed, [3])
        self.assertEqual(raster.token_indices.tolist(), [r * 15 + c for r in range(15) for c in (2, 3)])

    def test_repair_spill_margin_changes_redraw_selection(self):
        x = np.linspace(0, 1, 480)
        mask = np.zeros(480, dtype=bool)
        mask[239] = True
        own = pl.Own()
        fit = own.fit(x)
        no_spill = repair_render(
            x, fit, mask, own=own, starts=(0, 240), spill_px=0
        )
        with_spill = repair_render(
            x, fit, mask, own=own, starts=(0, 240), spill_px=1
        )
        self.assertEqual(no_spill.view_indices, (0,))
        self.assertEqual(with_spill.view_indices, (0, 1))
        fixed = own.apply(with_spill.series, fit)
        np.testing.assert_array_equal(
            with_spill.images_by_view[1], pl.draw(fixed[240:480], 240)
        )

    def test_noise_repair_fixed_seed(self):
        rng = np.random.default_rng(12)
        x = np.linspace(0, 1, 480) + rng.normal(0, 0.02, 480)
        mask = np.zeros(480, dtype=bool)
        mask[120:145] = True
        own = pl.Own()
        fit = own.fit(x)
        a = repair_render(x, fit, mask, "linear_interp_noise", seed=7, own=own, starts=(0, 60), win=240)
        b = repair_render(x, fit, mask, "linear_interp_noise", seed=7, own=own, starts=(0, 60), win=240)
        np.testing.assert_array_equal(a.series, b.series)
        np.testing.assert_array_equal(a.series[mask], b.series[mask])


if __name__ == "__main__":
    unittest.main()
