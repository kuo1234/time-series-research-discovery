"""NumPy-only E1 tests (no torch): W1b' construction, period contract, W0 pixel check
with the real Stage 4 renderer, key-block mask logic (incl. equality with Stage 2).

Run:  python -m unittest test_e1_numpy -v   (from S6_E1/)
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from e1_env import get_draw  # noqa: E402
from e1_probes import (  # noqa: E402
    DONOR_BEGIN,
    DONOR_END,
    acf_curve,
    audit_group,
    balanced_contrast,
    build_w1b_prime,
    half_period,
    local_and_seam_detectors,
    period_contract,
    pixel_check,
    seam_jump_amounts,
    seam_quality_prime,
)
from e1_variants import (  # noqa: E402
    KB_CONDITIONS,
    build_blocked,
    key_block_condition_masks,
    mirror_control_columns,
    raster_diff_columns,
    tokens_of_columns,
)
from w1_probes import PREF_LENGTH, build_w1b, render_w1b_images  # noqa: E402


def periodic(period: float = 80.0, *, noise: float = 0.05, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(PREF_LENGTH, dtype=np.float64)
    return (
        0.7 * np.sin(2 * np.pi * t / period)
        + 0.15 * np.cos(2 * np.pi * t / (period * 0.37))
        + noise * rng.standard_normal(PREF_LENGTH)
    )


class PeriodContractTests(unittest.TestCase):
    def test_contract_equals_independent_recomputation(self):
        for period, seed in ((80, 1), (120, 2), (47, 3), (30, 4), (60, 5), (200, 6)):
            clean = periodic(period, seed=seed)
            c = period_contract(clean)
            acf = acf_curve(clean)
            lags = np.arange(30, 241)
            p = int(lags[np.argmax(acf[30:241])])
            self.assertEqual(c["period"], p)
            expected = (
                30 < p < 240
                and acf[p] > acf[p - 1]
                and acf[p] > acf[p + 1]
                and acf[p] >= 0.5
                and acf[(p + 1) // 2] <= 0.0
            )
            self.assertEqual(c["applicable"], bool(expected), (period, c))

    def test_clean_sine_is_applicable_and_boundary_period_is_not(self):
        self.assertTrue(period_contract(periodic(80.0))["applicable"])
        self.assertTrue(period_contract(periodic(120.0))["applicable"])
        boundary = period_contract(periodic(900.0))  # monotone ACF over 30..240 -> argmax at 30
        self.assertEqual(boundary["period"], 30)
        self.assertFalse(boundary["applicable"])
        self.assertIn("period_at_search_boundary", boundary["reasons"])

    def test_half_period_must_be_antiphase(self):
        # a fundamental plus an equal-strength second harmonic makes ACF(P/2) positive
        t = np.arange(PREF_LENGTH, dtype=np.float64)
        rng = np.random.default_rng(0)
        clean = np.cos(2 * np.pi * t / 100.0) + 1.2 * np.cos(2 * np.pi * t / 50.0)
        clean = clean + 0.01 * rng.standard_normal(PREF_LENGTH)
        contract = period_contract(clean)
        acf = acf_curve(clean)
        self.assertEqual(contract["acf_at_half_period"], float(acf[half_period(contract["period"])]))
        if contract["acf_at_half_period"] > 0:
            self.assertFalse(contract["applicable"])
            self.assertIn("half_period_acf_positive", contract["reasons"])

    def test_same_period_as_w1(self):
        from w1_probes import acf_period

        for seed in range(5):
            clean = periodic(90.0, seed=seed)
            self.assertEqual(period_contract(clean)["period"], acf_period(clean)["period"])

    def test_half_period_rounding_is_ties_up(self):
        self.assertEqual([half_period(p) for p in (30, 31, 80, 81)], [15, 16, 40, 41])


class BuilderTests(unittest.TestCase):
    def setUp(self):
        self.clean = periodic(80.0)
        contract = period_contract(self.clean)
        self.assertTrue(contract["applicable"])
        self.material = build_w1b_prime(
            self.clean, period=contract["period"], acf_at_period=contract["acf_at_period"]
        )

    def test_geometry(self):
        m = self.material
        half = half_period(m.period)
        self.assertEqual(m.context_starts, (630, 630 + half))
        self.assertEqual(m.donor_starts, (710 + m.period, 710 + half + m.period))
        self.assertEqual(set(m.windows), {"u0_c0", "u0_c1", "u1_c0", "u1_c1"})

    def test_hand_computed_crossfade_and_literal_donor(self):
        m = self.material
        clean = self.clean
        c0 = clean[630:870]
        d0 = clean[m.donor_starts[0] : m.donor_starts[0] + 80]
        w = m.windows["u0_c0"]
        for i in range(4):
            a = (i + 1) / 5.0
            self.assertAlmostEqual(w[80 + i], (1 - a) * c0[80 + i] + a * d0[i], places=14)
            self.assertAlmostEqual(w[156 + i], (1 - a) * d0[76 + i] + a * c0[156 + i], places=14)
        np.testing.assert_array_equal(w[84:156], d0[4:76])
        np.testing.assert_array_equal(w[:80], c0[:80])
        np.testing.assert_array_equal(w[160:], c0[160:])

    def test_same_u_is_identical_over_84_156_across_contexts(self):
        for u in ("u0", "u1"):
            np.testing.assert_array_equal(
                self.material.windows[f"{u}_c0"][84:156], self.material.windows[f"{u}_c1"][84:156]
            )
            self.assertFalse(
                np.array_equal(
                    self.material.windows[f"{u}_c0"][:80], self.material.windows[f"{u}_c1"][:80]
                )
            )

    def test_phase_relationship(self):
        # compatible cell: donor center is exactly one period after the context centre
        m = self.material
        self.assertEqual(m.donor_starts[0] + 40 - (630 + 120), m.period)
        self.assertEqual(m.donor_starts[1] + 40 - (m.context_starts[1] + 120), m.period)

    def test_masked_cells_keep_donor(self):
        for name, masked in self.material.masked_windows.items():
            np.testing.assert_array_equal(masked[60:180], self.material.windows[name][60:180])

    def test_balanced_contrast_sign_convention(self):
        cells = {"u0_c0": 1.0, "u0_c1": 4.0, "u1_c0": 5.0, "u1_c1": 2.0}
        self.assertEqual(balanced_contrast(cells), (4 - 1 + 5 - 2) / 2.0)

    def test_seam_quality_and_jumps_use_new_positions(self):
        quality = seam_quality_prime(self.material, self.clean)
        w = self.material.windows["u1_c0"]
        self.assertAlmostEqual(
            quality["seams"]["u1_c0"]["left_jump"], abs(w[DONOR_BEGIN] - w[DONOR_BEGIN - 1])
        )
        self.assertAlmostEqual(
            quality["seams"]["u1_c0"]["right_jump"], abs(w[DONOR_END] - w[DONOR_END - 1])
        )
        jumps = seam_jump_amounts(self.material)
        self.assertEqual(set(jumps), set(self.material.windows))
        for item in jumps.values():
            self.assertAlmostEqual(item["total_jump"], item["left_jump"] + item["right_jump"])

    def test_local48_detectors_have_exactly_zero_contrast(self):
        detectors = local_and_seam_detectors(self.material, self.clean)
        for feature, cells in detectors.items():
            contrast = balanced_contrast(cells)
            if feature.startswith("local48_"):
                self.assertEqual(contrast, 0.0, feature)
        # the seam supports are context dependent
        self.assertTrue(
            any(
                balanced_contrast(cells) != 0.0
                for feature, cells in detectors.items()
                if feature.startswith("seam_")
            )
        )


class RenderedPixelTests(unittest.TestCase):
    """Uses the real Stage 4 renderer (``lab.draw`` == ``pl.draw(.,0)``)."""

    @classmethod
    def setUpClass(cls):
        cls.draw = staticmethod(get_draw())
        cls.clean = periodic(80.0)

    def test_w1bp_columns_6_to_8_are_bitwise_identical_rows_all(self):
        audit = audit_group(self.clean, self.draw)
        self.assertTrue(audit["period_applicable"])
        self.assertTrue(audit["pixel_check_pass"], audit["pixel_check"])
        for donor, item in audit["pixel_check"]["donors"].items():
            lo, hi = item["identical_pixel_run"]
            self.assertLessEqual(lo, 96, donor)
            self.assertGreaterEqual(hi, 144, donor)
            self.assertEqual(item["left_sha256"], item["right_sha256"])
        images = audit["images"]
        for u in ("u0", "u1"):
            self.assertTrue(np.array_equal(images[f"{u}_c0"][:, 96:144], images[f"{u}_c1"][:, 96:144]))
            self.assertEqual(images[f"{u}_c0"].shape, (240, 240))
        # the seam columns do differ between contexts (the pixel check is not vacuous)
        self.assertTrue(
            any(
                d["seam_left_columns_differ"] or d["seam_right_columns_differ"]
                for d in audit["pixel_check"]["donors"].values()
            )
        )

    def test_original_w1b_construction_fails_the_columns_6_8_check(self):
        """Negative control: W1b's crossfade at [96,100)/[140,144) breaks columns 6 and 8."""
        contract = period_contract(self.clean)
        old = build_w1b(
            self.clean, period=contract["period"], acf_at_period=contract["acf_at_period"]
        )
        images = render_w1b_images(old, self.clean, self.draw)
        self.assertFalse(pixel_check(images)["pass"])
        # ...while W1b's own column-7 check ([112,128)) passed
        for u in ("u0", "u1"):
            self.assertTrue(np.array_equal(images[f"{u}_c0"][:, 112:128], images[f"{u}_c1"][:, 112:128]))

    def test_pixel_check_detects_a_single_changed_pixel(self):
        audit = audit_group(self.clean, self.draw)
        images = {k: v.copy() for k, v in audit["images"].items()}
        images["u0_c1"][100, 130] ^= 1
        self.assertFalse(pixel_check(images)["pass"])
        images = {k: v.copy() for k, v in audit["images"].items()}
        images["u0_c1"][100, 95] ^= 1  # column 5 is outside the contract
        self.assertTrue(pixel_check(images)["pass"])

    def test_raster_diff_columns_of_a_spike(self):
        from w1_probes import apply_fixed_renderer_fit, fit_fixed_renderer

        clean = self.clean
        fit = fit_fixed_renderer(clean)
        window = clean[1500:1740].copy()
        spiked = window.copy()
        spiked[60] += 6.0 * clean.std()
        q0 = self.draw(apply_fixed_renderer_fit(window, absolute_start=1500, fit=fit))
        q1 = self.draw(apply_fixed_renderer_fit(spiked, absolute_start=1500, fit=fit))
        columns = raster_diff_columns(q0, q1)
        self.assertGreater(len(columns), 0)
        self.assertTrue(set(columns) <= {2, 3, 4})
        # pixels only differ inside those patch columns
        changed = np.flatnonzero((q0 != q1).any(axis=0))
        self.assertTrue(set(changed // 16) == set(columns))


def _import_stage2():
    """Stage 2 ``s2_fork_encoder`` (the module whose key_block mask E1 mirrors)."""
    try:
        import s2_fork_encoder as fe

        return fe
    except ImportError:
        pass
    if os.environ.get("S4LAB_SP"):
        import lab  # noqa: F401  (adds assets/remote/{s2c,i96_code_v5,...} to sys.path)
    else:
        research = HERE.parents[4] / "research"
        sys.path.insert(0, str(research / "i96_r1_temporal_refinement_2026_11_27/code"))
        sys.path.insert(0, str(research / "core_synthesis_2026_12_02/stage2/agents/S2C_forkenc"))
    import s2_fork_encoder as fe

    return fe


class KeyBlockMaskTests(unittest.TestCase):
    def test_tokens_of_columns(self):
        tokens = tokens_of_columns([3, 4])
        self.assertEqual(len(tokens), 30)
        self.assertEqual(tokens[:2], [3, 4])
        self.assertEqual(tokens[-1], 14 * 15 + 4)

    def test_mirror_control_has_same_count_and_is_disjoint(self):
        for columns in ([3], [3, 4], [2, 3], [1]):
            control = mirror_control_columns(columns)
            self.assertEqual(len(control), len(columns))
            self.assertFalse(set(control) & set(columns))
            self.assertFalse(set(control) & {6, 7, 8})
            self.assertEqual(sorted(control), sorted(14 - c for c in columns))
            self.assertEqual(len(tokens_of_columns(control)), len(tokens_of_columns(columns)))

    def test_mirror_control_rejects_overlap_with_scored_columns(self):
        self.assertEqual(list(mirror_control_columns([5])), [9])  # valid
        with self.assertRaises(ValueError):
            mirror_control_columns([7])  # mirrors onto itself / scored column
        with self.assertRaises(ValueError):
            mirror_control_columns([8])  # mirror 6 is a scored column
        with self.assertRaises(ValueError):
            mirror_control_columns([0, 14])  # mirror 14 / 0 collides with the spike set

    def test_all_outside_scope_equals_stage2_build_forbidden_mask(self):
        fe = _import_stage2()
        keys = [tokens_of_columns([3]), tokens_of_columns([2, 3, 4]), tokens_of_columns([11])]
        for condition, (scope, cls_mode) in KB_CONDITIONS.items():
            if scope != "all_outside":
                continue
            mine = build_blocked(keys, scope=scope, cls_mode=cls_mode)
            theirs = fe.build_forbidden_mask(
                fe.Intervention(mode="key_block", key_tokens=keys, cls_mode=cls_mode),
                batch_size=len(keys),
            )
            np.testing.assert_array_equal(mine, theirs, condition)

    def test_target_only_scope_blocks_exactly_target_queries(self):
        keys = [tokens_of_columns([3])]
        mask = build_blocked(keys, scope="target_only", cls_mode="cls_blocked_from_in")[0]
        key_ids = np.asarray(keys[0]) + 1
        target = np.asarray([r * 15 + c for r in range(15) for c in (6, 7, 8)]) + 1
        expected = np.zeros_like(mask)
        expected[np.ix_(target, key_ids)] = True
        expected[0, key_ids] = True  # CLS cannot relay the spike
        np.fill_diagonal(expected, False)
        np.testing.assert_array_equal(mask, expected)
        self.assertEqual(int(mask[target][:, key_ids].sum()), 45 * 15)

    def test_blocked_count_matches_between_spike_and_control(self):
        columns = [[3], [3, 4]]
        for condition in KB_CONDITIONS:
            spike, spike_keys = key_block_condition_masks(columns, condition, control=False)
            ctrl, ctrl_keys = key_block_condition_masks(columns, condition, control=True)
            for b in range(len(columns)):
                self.assertEqual(len(spike_keys[b]), len(ctrl_keys[b]))
                self.assertEqual(int(spike[b].sum()), int(ctrl[b].sum()), condition)
                # control keys never include a spike token
                self.assertFalse(set(spike_keys[b]) & set(ctrl_keys[b]))

    def test_diagonal_stays_open(self):
        mask = build_blocked([tokens_of_columns([3])], scope="all_outside", cls_mode="both")[0]
        self.assertFalse(mask.diagonal().any())

    def test_target_only_rejects_key_set_overlapping_scored_columns(self):
        with self.assertRaises(ValueError):
            build_blocked([tokens_of_columns([7])], scope="target_only", cls_mode="none")


if __name__ == "__main__":
    unittest.main()
