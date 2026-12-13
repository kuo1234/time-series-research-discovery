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
from e1_analysis import (  # noqa: E402
    analyze_w1bp,
    in_subset,
    route_w1bp,
    apply_ratio_gate,
    key_block_version_report,
    specific_reduction,
    w1bp_estimand_rows,
)
from e1_variants import (  # noqa: E402
    KB_CONDITIONS,
    assert_batch_size,
    build_blocked,
    lock_batch_size,
    mask_for_key_columns,
    random_control_column_sets,
    release_batch_size_lock,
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
        key_ids = np.asarray(keys[0]) + 1
        target = np.asarray([r * 15 + c for r in range(15) for c in (6, 7, 8)]) + 1
        # primary KB_TARGET: scored patch queries only; CLS row and all other rows open
        mask = mask_for_key_columns([[3]], "KB_TARGET")[0]
        expected = np.zeros_like(mask)
        expected[np.ix_(target, key_ids)] = True
        np.fill_diagonal(expected, False)
        np.testing.assert_array_equal(mask, expected)
        self.assertEqual(int(mask[target][:, key_ids].sum()), 45 * 15)
        self.assertFalse(mask[0].any())  # CLS query row: nothing blocked
        self.assertFalse(mask[:, 0].any())  # nobody blocked from CLS as a key
        non_target = np.setdiff1d(np.arange(226), target)
        self.assertFalse(mask[non_target].any())  # every other query row open
        # the first-run variant additionally blocked CLS -> keys
        old = mask_for_key_columns([[3]], "KB_TARGET_CLSBLOCK")[0]
        expected_old = expected.copy()
        expected_old[0, key_ids] = True
        np.testing.assert_array_equal(old, expected_old)
        self.assertEqual(int(old.sum() - mask.sum()), 15)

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


class RandomControlSetTests(unittest.TestCase):
    def test_eight_distinct_matched_disjoint_reproducible_sets(self):
        for spike in ([3], [2, 3], [2, 3, 4], [0, 1]):
            sets = random_control_column_sets(spike, group_id="Gabc")
            self.assertEqual(len(sets), 8)
            self.assertEqual(len({tuple(c) for c in sets}), 8)
            for c in sets:
                self.assertEqual(len(c), len(spike))
                self.assertFalse(set(c.tolist()) & set(spike))
                self.assertFalse(set(c.tolist()) & {6, 7, 8})
                self.assertTrue(((c >= 0) & (c < 15)).all())
            again = random_control_column_sets(spike, group_id="Gabc")
            self.assertTrue(all(np.array_equal(x, y) for x, y in zip(sets, again)))
            other_group = random_control_column_sets(spike, group_id="Gxyz")
            self.assertFalse(all(np.array_equal(x, y) for x, y in zip(sets, other_group)))
            other_seed = random_control_column_sets(spike, group_id="Gabc", seed=1)
            self.assertFalse(all(np.array_equal(x, y) for x, y in zip(sets, other_seed)))

    def test_default_seed_is_20261216_and_changes_the_stream(self):
        from e1_variants import KB_CONTROL_SEED

        self.assertEqual(KB_CONTROL_SEED, 20261216)

    def test_token_and_blocked_pair_counts_match_the_spike(self):
        spike = [3, 4]
        for condition in KB_CONDITIONS:
            reference = mask_for_key_columns([spike], condition)
            for c in random_control_column_sets(spike, group_id="G1"):
                mask = mask_for_key_columns([c], condition)
                self.assertEqual(int(mask.sum()), int(reference.sum()), condition)
                self.assertEqual(len(tokens_of_columns(c)), len(tokens_of_columns(spike)))

    def test_target_scope_blocks_only_scored_queries(self):
        for c in random_control_column_sets([3], group_id="G1"):
            mask = mask_for_key_columns([c], "KB_TARGET")[0]
            self.assertFalse(mask[0].any())  # CLS row untouched for controls too
            queries = np.flatnonzero(mask.any(axis=1))
            self.assertTrue(queries.min() >= 1)  # no CLS row
            self.assertEqual(set(((queries - 1) % 15).tolist()), {6, 7, 8})
            self.assertEqual(len(queries), 45)  # all rows of the 3 scored columns
            self.assertTrue((mask[:, 0] == False).all())  # noqa: E712  nobody blocked from CLS

    def test_impossible_requests_raise(self):
        with self.assertRaises(ValueError):
            random_control_column_sets([], group_id="G")
        with self.assertRaises(ValueError):  # pool of 15-3-6=6 columns, choose 6 -> 1 set < 8
            random_control_column_sets([0, 1, 2, 3, 4, 5], group_id="G")


class BatchLockTests(unittest.TestCase):
    def tearDown(self):
        release_batch_size_lock()

    def test_mixed_batch_sizes_raise_only_under_lock(self):
        assert_batch_size(4)  # no lock: allowed
        lock_batch_size(8)
        assert_batch_size(8)
        with self.assertRaises(RuntimeError):
            assert_batch_size(4, "x")
        release_batch_size_lock()
        assert_batch_size(4)

    def test_fixed_batches_respects_the_lock_and_pads_to_full_batches(self):
        from e1_backbones import fixed_batches

        images = np.zeros((11, 240, 240), dtype=np.uint8)
        lock_batch_size(8)
        sizes = [(len(c), real) for c, _m, real in fixed_batches(images, None, 8)]
        self.assertEqual(sizes, [(8, 8), (8, 3)])
        with self.assertRaises(RuntimeError):
            list(fixed_batches(images, None, 4))

    def test_execute_rejects_noncanonical_batch_size(self):
        from run_e1 import execute

        with self.assertRaises(ValueError):
            execute([], visual=None, readout=None, draw=None, device="cpu", batch_size=4)


def _w1bp_record(group, c_value, *, seam, render=0.1, mask_value=0.0):
    """Synthetic W1b' record: raw cells whose balanced contrast equals ``c_value``."""
    cells = {"u0_c0": 0.0, "u0_c1": c_value, "u1_c0": c_value, "u1_c1": 0.0}
    masked = {"u0_c0": 0.0, "u0_c1": mask_value, "u1_c0": mask_value, "u1_c1": 0.0}
    local = {
        f"{prefix}_{feat}": dict(cells)
        for prefix in ("local48", "seam_left", "seam_right")
        for feat in ("raw_patch_knn", "amplitude")
    }
    for key in list(local):
        if key.startswith("local48"):
            local[key] = {"u0_c0": 1.0, "u0_c1": 1.0, "u1_c0": 2.0, "u1_c1": 2.0}
    return {
        "group_id": group,
        "period": 80,
        "quality_pass": seam,
        "render_clipping_fractions": {k: render for k in cells},
        "masked_render_clipping_fractions": {k: render for k in cells},
        "z_cells": dict(cells),
        "z_masked_cells": dict(masked),
        "raw_cells": dict(cells),
        "raw_masked_cells": dict(masked),
        "mad_cells": dict(cells),
        "mad_masked_cells": dict(masked),
        "local_cells": local,
        "seam_jumps": {k: {"total_jump": 1.0} for k in cells},
        "nearest_reference_offsets": {},
        "quality": {},
    }


class W1bpSubsetAndRoutingTests(unittest.TestCase):
    def records(self, n_seam=7, n_total=13, seam_value=1.0, other_value=1.0, render_fail=0):
        out = []
        for i in range(n_total):
            seam = i < n_seam
            out.append(
                _w1bp_record(
                    f"G{i:02d}",
                    seam_value if seam else other_value,
                    seam=seam,
                    render=0.9 if i >= n_total - render_fail else 0.1,
                    mask_value=0.25 if seam else 0.1,
                )
            )
        return out

    def test_subset_definitions_follow_s6_a8(self):
        recs = self.records(render_fail=2)
        self.assertEqual(len(w1bp_estimand_rows(recs, subset="primary")), 11)  # render only
        self.assertEqual(len(w1bp_estimand_rows(recs, subset="all_applicable")), 13)
        self.assertEqual(len(w1bp_estimand_rows(recs, subset="seam_sensitivity")), 7)
        self.assertTrue(in_subset(recs[0], "seam_sensitivity"))
        self.assertFalse(in_subset(recs[12], "primary"))

    def test_primary_is_13_and_seam_is_a_covariate(self):
        result = analyze_w1bp(self.records(), replicates=200)
        self.assertEqual(result["primary"]["n_groups"], 13)
        self.assertEqual(result["all_applicable"]["n_groups"], 13)
        self.assertEqual(result["seam_sensitivity"]["primary"]["n_groups"], 7)
        self.assertEqual(result["seam_quality_pass_groups"], 7)
        flags = [row["seam_quality_pass"] for row in result["primary"]["groups"]]
        self.assertEqual(sum(flags), 7)

    def test_sign_check_agrees_and_disagrees(self):
        agree = analyze_w1bp(self.records(seam_value=1.0, other_value=1.0), replicates=200)
        self.assertTrue(agree["seam_sign_check"]["all_same_sign"])
        # primary mean = (7*(-1) + 6*(+3))/13 > 0 but the seam subset is negative
        disagree = analyze_w1bp(self.records(seam_value=-1.0, other_value=3.0), replicates=200)
        self.assertGreater(disagree["seam_sign_check"]["estimates"]["c_ctx"]["estimate_primary"], 0)
        self.assertLess(disagree["seam_sign_check"]["estimates"]["c_ctx"]["estimate_seam_subset"], 0)
        self.assertFalse(disagree["seam_sign_check"]["all_same_sign"])

    def test_sign_check_not_estimable_without_seam_subset(self):
        result = analyze_w1bp(self.records(n_seam=0), replicates=200)
        self.assertIsNone(result["seam_sensitivity"])
        self.assertFalse(result["seam_sign_check"]["all_same_sign"])

    def _w1a_stub(self):
        def summary(est, lo, hi, p):
            return {"estimate": est, "ci": [lo, hi], "p_one_sided": p, "direction": "greater", "n_groups": 40}

        weak_df = summary(1.0, 0.5, 1.5, 0.001)
        return {
            "targets": {
                "normal": {"delta_q": summary(1.0, 0.5, 1.5, 0.001)},
                "weak": {
                    "delta_r": {**summary(-1.0, -1.5, -0.5, 0.001), "direction": "less"},
                    "df_minus_r1": weak_df,
                },
            }
        }

    def test_full_w2q_requires_sign_agreement(self):
        w1a = self._w1a_stub()
        strong = lambda seam_value, other_value: analyze_w1bp(  # noqa: E731
            [
                _w1bp_record(f"G{i:02d}", seam_value if i < 7 else other_value, seam=i < 7, mask_value=0.0)
                for i in range(13)
            ],
            replicates=2000,
        )
        # strongly positive everywhere -> original rule FULL_W2_Q and signs agree
        good = route_w1bp(w1a, strong(1.0, 1.0))
        # (every group has the same C_ctx' => bootstrap CI collapses to one point)
        self.assertEqual(good["routing"]["Q"]["decision_original_rule"], "FULL_W2_Q")
        self.assertEqual(good["routing"]["Q"]["decision"], "FULL_W2_Q")
        self.assertTrue(good["routing"]["Q"]["s6_a8_seam_sign_check_passed"])
        # seam subset negative but primary strongly positive -> downgraded
        bad_records = [
            _w1bp_record(f"G{i:02d}", -0.2 if i < 7 else 3.0, seam=i < 7, mask_value=0.0)
            for i in range(13)
        ]
        bad = route_w1bp(w1a, analyze_w1bp(bad_records, replicates=2000))
        if bad["routing"]["Q"]["decision_original_rule"] == "FULL_W2_Q":
            self.assertEqual(
                bad["routing"]["Q"]["decision"],
                "NARROW_ANTI_HALO_W2_Q_SEAM_SENSITIVITY_SIGN_DISAGREES",
            )
        self.assertFalse(bad["routing"]["Q"]["s6_a8_seam_sign_check_passed"])

    def test_route_not_estimable_without_primary_groups(self):
        out = route_w1bp(self._w1a_stub(), {"primary": {"n_groups": 0}})
        self.assertEqual(out["status"], "W1BP_NOT_ESTIMABLE")


class SpecificReductionTests(unittest.TestCase):
    def rows(self, scale, groups=12, key="normal_dq"):
        return {f"G{i}": {key: scale * (1.0 + 0.1 * i)} for i in range(groups)}

    def test_hand_values(self):
        none = self.rows(1.0)
        spike = self.rows(0.1)  # 90% reduction
        controls = [self.rows(0.9), self.rows(0.7), self.rows(0.5), self.rows(1.1)] * 2
        out = specific_reduction(none, spike, controls, estimands=("normal_dq",), replicates=500)
        e = out["normal_dq"]
        self.assertAlmostEqual(e["reduction_spike"]["point"], 0.9, places=12)
        reductions = [0.1, 0.3, 0.5, -0.1] * 2
        self.assertEqual(len(e["control_set_reductions"]), 8)
        for got, want in zip(e["control_set_reductions"], reductions):
            self.assertAlmostEqual(got, want, places=12)
        self.assertAlmostEqual(e["reduction_control_mean"]["point"], np.mean(reductions), places=12)
        self.assertAlmostEqual(e["specific_reduction"]["point"], 0.9 - np.mean(reductions), places=12)
        self.assertAlmostEqual(e["control_set_distribution"]["min"], -0.1, places=12)
        self.assertAlmostEqual(e["control_set_distribution"]["max"], 0.5, places=12)
        lo, hi = e["specific_reduction"]["ci"]
        self.assertLessEqual(lo, e["specific_reduction"]["point"] + 1e-9)
        self.assertGreaterEqual(hi, e["specific_reduction"]["point"] - 1e-9)

    def test_raw_differences_are_reported(self):
        none, spike = self.rows(1.0), self.rows(0.1)
        controls = [self.rows(0.9)] * 8
        e = specific_reduction(none, spike, controls, estimands=("normal_dq",), replicates=300)["normal_dq"]
        mean_none = np.mean([1.0 + 0.1 * i for i in range(12)])
        self.assertAlmostEqual(e["raw_difference"]["spike_minus_none"]["point"], -0.9 * mean_none, places=12)
        self.assertAlmostEqual(e["raw_difference"]["control_mean_minus_none"]["point"], -0.1 * mean_none, places=12)
        self.assertAlmostEqual(
            e["raw_difference"]["specific_raw_difference_control_minus_spike"]["point"], 0.8 * mean_none, places=12
        )
        self.assertEqual(len(e["raw_difference"]["control_set_means_minus_none"]), 8)
        lo, hi = e["raw_difference"]["specific_raw_difference_control_minus_spike"]["ci"]
        self.assertLessEqual(lo, 0.8 * mean_none + 1e-9)
        self.assertGreaterEqual(hi, 0.8 * mean_none - 1e-9)

    def test_ratio_gate_passes_and_fails_on_unblocked_ci_lower_bound(self):
        calib = {"epsilon_m": 0.01, "groups": {f"G{i}": {"iqr": 1.0} for i in range(12)}}
        # strongly positive unblocked dQ -> interpreted
        none = {f"G{i}": {"normal_dq": 1.0 + 0.1 * i, "weak_dq": 0.0} for i in range(12)}
        spike = {g: {k: v * 0.1 for k, v in r.items()} for g, r in none.items()}
        none["G0"]["weak_dq"] = 1.0
        for i in range(12):  # weak: zero-mean noise around 0 -> CI includes 0
            none[f"G{i}"]["weak_dq"] = (-1.0) ** i * 0.5
        spike = {g: {k: v * 0.1 for k, v in r.items()} for g, r in none.items()}
        controls = [{g: {k: v * 0.9 for k, v in r.items()} for g, r in none.items()}] * 8
        report = key_block_version_report(
            none, spike, controls, calib, estimands=("normal_dq", "weak_dq"), replicates=500
        )
        sr = report["specific_reduction"]
        self.assertEqual(sr["normal_dq"]["ratio_interpretation"]["status"], "interpreted")
        self.assertGreater(sr["normal_dq"]["ratio_interpretation"]["unblocked_raw_ci"][0], 0)
        self.assertEqual(sr["weak_dq"]["ratio_interpretation"]["status"], "not_interpreted")
        self.assertLessEqual(sr["weak_dq"]["ratio_interpretation"]["unblocked_raw_ci"][0], 0)
        # raw differences are present either way
        self.assertIn("raw_difference", sr["weak_dq"])
        # a CI lower bound of exactly 0 is NOT enough (strict >)
        fake = {"normal_dq": {"reduction_spike": {}}}
        apply_ratio_gate(fake, {"normal_dq": {"raw": {"ci": [0.0, 1.0]}}})
        self.assertEqual(fake["normal_dq"]["ratio_interpretation"]["status"], "not_interpreted")

    def test_zero_baseline_has_no_ratio(self):
        none = {f"G{i}": {"normal_dr": 0.0} for i in range(5)}
        other = {f"G{i}": {"normal_dr": 0.1} for i in range(5)}
        out = specific_reduction(none, other, [other] * 2, estimands=("normal_dr",), replicates=100)
        self.assertIsNone(out["normal_dr"]["reduction_spike"]["point"])
        self.assertIsNone(out["normal_dr"]["control_set_reductions"])


if __name__ == "__main__":
    unittest.main()
