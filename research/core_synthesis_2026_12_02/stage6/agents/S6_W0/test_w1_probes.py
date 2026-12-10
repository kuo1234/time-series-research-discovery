from __future__ import annotations

import unittest

import numpy as np

from clearclip import (
    _clearclip_visual_tokens_single_batch,
    clearclip_attention_only,
    clearclip_visual_tokens,
)
from prepare_materials import _clean_interval, _stratified_group_sample
from run_w0_real import _manifest_integer
from w0_checks import (
    pcw_fixed_state_check,
    renderer_clip_check,
    w1a_target_pixel_check,
)
from w1_probes import (
    PREF_LENGTH,
    QUERY_START,
    REFERENCE_STARTS,
    acf_period,
    build_w1a,
    build_w1b,
    denoise_k3_grid,
    denoise_reference_patch_mask,
    left_reference_indices,
    local_detector_features,
    filter_empty_denoise_references,
    render_w1b_images,
    seam_quality,
    w1b_renderer_clip_fractions,
    _copy_parameters,
    _df_reference,
    _similar_reference,
)


def periodic_fixture(length: int = PREF_LENGTH) -> np.ndarray:
    t = np.arange(length, dtype=np.float64)
    return (
        0.7 * np.sin(2 * np.pi * t / 80.0)
        + 0.15 * np.cos(2 * np.pi * t / 31.0)
        + 0.0001 * t
    )


def raster_fixture(window: np.ndarray) -> np.ndarray:
    scaled = np.clip(np.asarray(window, dtype=np.float64), 0.0, 1.0)
    column = np.rint(scaled * 255).astype(np.uint8)
    return np.broadcast_to(column[None, :], (240, 240)).copy()


class W1ProbeSyntheticTests(unittest.TestCase):
    def test_w1a_factorial_independence_df_and_equal_delete(self):
        clean = periodic_fixture()
        arms = build_w1a(clean, group_index=2, target="weak")
        self.assertEqual(set(arms), {"A", "B", "C", "D", "DF_Q0", "DF_Q1", "DELETE"})
        self.assertEqual(arms["A"].references.shape, (22, 240))
        self.assertEqual(arms["DELETE"].references.shape, (17, 240))
        self.assertTrue(np.array_equal(arms["A"].query, arms["B"].query))
        self.assertTrue(np.array_equal(arms["C"].query, arms["D"].query))
        self.assertTrue(np.array_equal(arms["A"].references, arms["C"].references))
        self.assertTrue(np.array_equal(arms["B"].references, arms["D"].references))
        for slot in range(22):
            if slot not in range(8, 13):
                self.assertTrue(np.array_equal(arms["A"].references[slot], arms["B"].references[slot]))
        self.assertEqual(int(np.ceil(0.30 * len(arms["A"].references))), 7)
        self.assertEqual(int(np.ceil(0.30 * len(arms["DELETE"].references))), 6)
        self.assertFalse(np.array_equal(arms["DF_Q0"].references, arms["B"].references))

    def test_s6_a2_weak_r1_and_df_share_additive_location_and_amplitude(self):
        clean = periodic_fixture()
        sigma = clean.std(ddof=0)
        group_index, slot = 2, 9
        amplitude, shift, _seed = _copy_parameters(group_index, slot)
        base = clean[REFERENCE_STARTS[slot] : REFERENCE_STARTS[slot] + 240]
        target_patch = clean[QUERY_START + 105 : QUERY_START + 135]
        start = 105 + shift

        r1 = _similar_reference(
            base,
            target_patch,
            target="weak",
            sigma=sigma,
            amplitude=amplitude,
            shift=shift,
        )
        df = _df_reference(
            base, sigma=sigma, amplitude=amplitude, shift=shift
        )
        expected_r1_delta = amplitude * (
            target_patch - target_patch.mean() + sigma
        )
        expected_df_delta = (
            amplitude
            * 2.0
            * sigma
            * np.sin(2.0 * np.pi * np.arange(30, dtype=np.float64) / 10.0)
        )
        self.assertTrue(
            np.allclose(r1[start : start + 30] - base[start : start + 30], expected_r1_delta)
        )
        self.assertTrue(
            np.allclose(df[start : start + 30] - base[start : start + 30], expected_df_delta)
        )
        outside = np.ones(240, dtype=bool)
        outside[start : start + 30] = False
        self.assertTrue(np.array_equal(r1[outside], base[outside]))
        self.assertTrue(np.array_equal(df[outside], base[outside]))

        normal = _similar_reference(
            base,
            target_patch,
            target="normal",
            sigma=sigma,
            amplitude=amplitude,
            shift=shift,
        )
        self.assertTrue(
            np.allclose(
                normal[start : start + 30],
                base[start : start + 30].mean()
                + amplitude * (target_patch - target_patch.mean()),
            )
        )

    def test_w1b_balanced_cells_fixed_pixels_mask_quality_and_detectors(self):
        clean = periodic_fixture()
        acf = acf_period(clean)
        self.assertTrue(acf["applicable"])
        material = build_w1b(
            clean,
            period=acf["period"],
            acf_at_period=acf["acf_at_period"],
        )
        self.assertEqual(set(material.windows), {"u0_c0", "u0_c1", "u1_c0", "u1_c1"})
        for donor in ("u0", "u1"):
            self.assertTrue(
                np.array_equal(
                    material.windows[f"{donor}_c0"][112:128],
                    material.windows[f"{donor}_c1"][112:128],
                )
            )
        for name, window in material.windows.items():
            masked = material.masked_windows[name]
            self.assertTrue(np.array_equal(masked[60:180], window[60:180]))
            self.assertTrue(np.all(masked[:60] == window.mean()))
            self.assertTrue(np.all(masked[180:] == window.mean()))
        images = render_w1b_images(material, clean, raster_fixture)
        masked_images = render_w1b_images(
            material, clean, raster_fixture, masked=True
        )
        clipping = w1b_renderer_clip_fractions(material, clean)
        self.assertEqual(set(clipping), {"unmasked", "masked"})
        self.assertEqual(set(clipping["unmasked"]), set(material.windows))
        self.assertTrue(
            all(
                0.0 <= fraction <= 1.0
                for section in clipping.values()
                for fraction in section.values()
            )
        )
        for donor in ("u0", "u1"):
            self.assertTrue(
                np.array_equal(
                    images[f"{donor}_c0"][:, 112:128],
                    images[f"{donor}_c1"][:, 112:128],
                )
            )
            self.assertTrue(
                np.array_equal(
                    images[f"{donor}_c0"][:, 112:128],
                    masked_images[f"{donor}_c0"][:, 112:128],
                )
            )
        quality = seam_quality(material, clean)
        self.assertEqual(set(quality["seams"]), set(material.windows))
        features = local_detector_features(material, clean)
        self.assertEqual(set(features), set(material.windows))
        for values in features.values():
            self.assertEqual(
                set(values),
                {"amplitude", "curvature", "spectrum_1", "spectrum_2", "spectrum_3", "raw_patch_knn"},
            )
            self.assertTrue(np.isfinite(list(values.values())).all())

    def test_left_reference_and_denoise_contract(self):
        starts = REFERENCE_STARTS
        left = left_reference_indices(1500, starts)
        self.assertTrue(np.all(starts[left] < 1500))
        self.assertTrue(np.all(starts[left] + 240 <= 1500))
        rng = np.random.default_rng(17)
        refs = rng.normal(size=(6, 9, 16)).astype(np.float32)
        query = rng.normal(size=(2, 9, 16)).astype(np.float32)
        keep, outlier = denoise_reference_patch_mask(refs, drop_fraction=0.1, knn_k=3)
        self.assertEqual(keep.shape, (6, 9))
        self.assertEqual(outlier.shape, (6, 9))
        self.assertEqual(int((~keep).sum()), int(np.ceil(0.1 * refs.shape[0] * refs.shape[1])))
        grid = denoise_k3_grid(query, refs, keep, k=3)
        self.assertEqual(grid.shape, (2, 9))
        self.assertTrue(np.isfinite(grid).all())

    def test_denoise_fully_removes_one_reference_window(self):
        refs = np.zeros((2, 4, 2), dtype=np.float32)
        refs[0, :, 0] = 1.0
        refs[1, :, 1] = 1.0
        keep, outlier = denoise_reference_patch_mask(
            refs, drop_fraction=0.5, knn_k=1
        )
        self.assertEqual(outlier.shape, (2, 4))
        self.assertFalse(keep[0].any())
        self.assertTrue(keep[1].all())

        filtered_refs, filtered_keep, filtered_starts, stats = (
            filter_empty_denoise_references(
                refs, keep, np.asarray([0, 240], dtype=np.int64)
            )
        )
        self.assertEqual(filtered_refs.shape, (1, 4, 2))
        self.assertTrue(filtered_keep.all())
        np.testing.assert_array_equal(filtered_starts, [240])
        self.assertEqual(stats["fully_removed_reference_count"], 1)
        self.assertEqual(stats["fully_removed_reference_starts"], [0])

        grid = denoise_k3_grid(refs[:1], refs, keep, k=3)
        self.assertEqual(grid.shape, (1, 4))
        self.assertTrue(np.isfinite(grid).all())

    def test_material_helpers_are_label_oracle_and_seed_stable(self):
        labels = np.zeros(2000, dtype=np.uint8)
        labels[:100] = 1
        labels[1900:1910] = 1
        self.assertEqual(_clean_interval(labels), 100)
        groups = []
        for family, count in (("A", 7), ("B", 5), ("C", 3)):
            for i in range(count):
                groups.append(
                    {
                        "group_family": family,
                        "group_id": f"{family}{i}",
                        "series_id": f"{family}{i}.csv",
                    }
                )
        import pandas as pd

        frame = pd.DataFrame(groups)
        first, audit = _stratified_group_sample(frame, n=8, seed=20261213)
        second, _ = _stratified_group_sample(frame, n=8, seed=20261213)
        self.assertEqual(first.group_id.tolist(), second.group_id.tolist())
        self.assertEqual(len(first), 8)
        self.assertEqual(sum(audit["family_quotas"].values()), 8)

    def test_pcw_state_guard_requires_one_fixed_state_identifier(self):
        same = pcw_fixed_state_check({"A": "abc", "B": "abc", "D": "abc"})
        changed = pcw_fixed_state_check({"A": "abc", "B": "def"})
        self.assertTrue(same["pass"])
        self.assertFalse(changed["pass"])
        self.assertEqual(_manifest_integer("12.0", "copy_group_index"), 12)
        with self.assertRaises(ValueError):
            _manifest_integer("12.5", "copy_group_index")

    def test_w0_q_target_pixels_and_renderer_clipping_diagnostics(self):
        q0 = np.zeros((240, 240), dtype=np.uint8)
        q1 = q0.copy()
        q1[:, 60] = 255
        self.assertTrue(w1a_target_pixel_check(q0, q1)["pass"])
        q1[:, 120] = 128
        self.assertFalse(w1a_target_pixel_check(q0, q1)["pass"])
        clipped = renderer_clip_check(
            {
                "clean": np.asarray([0.0, 0.5, 1.0]),
                "injected": np.asarray([-0.1, 0.2, 1.2]),
            }
        )
        self.assertEqual(clipped["clean"]["clipped_fraction"], 0.0)
        self.assertAlmostEqual(clipped["injected"]["clipped_fraction"], 2 / 3)
        self.assertTrue(clipped["injected"]["pass"])

    def test_clear_disabled_path_reproduces_full_visual_forward(self):
        try:
            import torch
            from types import SimpleNamespace
        except ImportError:
            self.skipTest("PyTorch is unavailable in the local test environment")

        class EarlierBlock(torch.nn.Module):
            def forward(self, x):
                return x + 0.01

        class LastBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.ln_1 = torch.nn.LayerNorm(8)
                self.attn = torch.nn.MultiheadAttention(8, 2, batch_first=True)
                self.ffn_scale = torch.nn.Parameter(torch.tensor(0.2))

            def forward(self, x):
                normalized = self.ln_1(x)
                attention = self.attn(
                    normalized, normalized, normalized, need_weights=False
                )[0]
                return x + attention + self.ffn_scale * torch.tanh(x)

        class Visual(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(3, 8, kernel_size=16, stride=16)
                self.class_embedding = torch.nn.Parameter(torch.zeros(8))
                self.positional_embedding = torch.nn.Parameter(torch.zeros(226, 8))
                self.ln_pre = torch.nn.LayerNorm(8)
                self.ln_post = torch.nn.LayerNorm(8)
                self.transformer = SimpleNamespace(
                    resblocks=torch.nn.ModuleList([EarlierBlock(), LastBlock()]),
                    batch_first=True,
                )

        visual = Visual().eval()
        images = np.random.default_rng(9).integers(
            0, 256, size=(2, 240, 240), dtype=np.uint8
        )
        with torch.inference_mode():
            regular = clearclip_visual_tokens(
                visual, images, device="cpu", clear_last=False
            )
            clear = clearclip_visual_tokens(
                visual, images, device="cpu", clear_last=True
            )
        self.assertEqual(tuple(regular.shape), (2, 15, 15, 8))
        self.assertFalse(torch.equal(regular, clear))

    def test_clearclip_attention_only_skips_residual_and_ffn(self):
        class Norm:
            def __call__(self, x):
                return x - x.mean(axis=-1, keepdims=True)

        class Attention:
            batch_first = True

            def __call__(self, query, key, value, *, need_weights):
                if not need_weights:
                    # Small deterministic stand-in for the MHA output projection.
                    return (query + 2.0 * key - value, None)
                raise AssertionError("CLEAR-k3 must request no attention weights")

        class Block:
            ln_1 = Norm()
            attn = Attention()

        block = Block()
        x = np.random.default_rng(12).normal(size=(3, 5, 8))
        normalized = block.ln_1(x)
        expected = block.attn(
            normalized, normalized, normalized, need_weights=False
        )[0]
        actual = clearclip_attention_only(block, x)
        self.assertTrue(np.array_equal(actual, expected))
        self.assertEqual(actual.shape, x.shape)

    def test_clearclip_visual_forward_geometry(self):
        try:
            import torch
            from types import SimpleNamespace
        except ImportError:
            self.skipTest("PyTorch is unavailable in the local test environment")

        class EarlierBlock(torch.nn.Module):
            def forward(self, x):
                return x + 0.01

        class LastBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.ln_1 = torch.nn.LayerNorm(8)
                self.attn = torch.nn.MultiheadAttention(8, 2, batch_first=True)

        class Visual(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(3, 8, kernel_size=16, stride=16)
                self.class_embedding = torch.nn.Parameter(torch.zeros(8))
                self.positional_embedding = torch.nn.Parameter(torch.zeros(226, 8))
                self.ln_pre = torch.nn.LayerNorm(8)
                self.ln_post = torch.nn.LayerNorm(8)
                self.transformer = SimpleNamespace(
                    resblocks=torch.nn.ModuleList([EarlierBlock(), LastBlock()]),
                    batch_first=True,
                )

        visual = Visual().eval()
        images = np.zeros((2, 240, 240), dtype=np.uint8)
        with torch.inference_mode():
            reference = _clearclip_visual_tokens_single_batch(
                visual, images, device="cpu"
            )
            tokens = clearclip_visual_tokens(
                visual, images, device="cpu", batch_size=1
            )
        self.assertEqual(tuple(tokens.shape), (2, 15, 15, 8))
        self.assertTrue(torch.isfinite(tokens).all().item())
        self.assertLessEqual(
            float(torch.max(torch.abs(tokens - reference))),
            1e-5,
        )
        self.assertEqual(tokens.device.type, "cpu")

    def test_clearclip_rejects_nonpositive_batch_size(self):
        class Unused:
            pass

        with self.assertRaisesRegex(ValueError, "batch_size"):
            clearclip_visual_tokens(
                Unused(),
                np.zeros((1, 240, 240), dtype=np.uint8),
                device="cpu",
                batch_size=0,
            )

    def test_dino_encoder_returns_patch_tokens_without_class_token(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is unavailable in the local test environment")
        from profile_backbones import _dino_encode

        class DINOWithClassToken:
            def get_intermediate_layers(self, images, *, n):
                if n != 1:
                    raise AssertionError("W0 profile requests one intermediate layer")
                batch = images.shape[0]
                cls = torch.full((batch, 1, 8), -1.0, device=images.device)
                patches = torch.ones((batch, 225, 8), device=images.device)
                return (torch.cat((cls, patches), dim=1),)

        tokens = _dino_encode(
            DINOWithClassToken(),
            np.zeros((2, 240, 240), dtype=np.uint8),
            size=240,
            patch_size=16,
            device="cpu",
        )
        self.assertEqual(tuple(tokens.shape), (2, 225, 8))
        self.assertTrue(torch.all(tokens == 1.0).item())

    def test_profile_estimates_include_both_random_vit_seeds(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch is unavailable in the local test environment")
        from profile_backbones import _estimated_costs

        estimates = _estimated_costs(
            {
                "random_vit_seed20261213": 0.5,
                "random_vit_seed20261214": 0.6,
            }
        )
        self.assertEqual(
            estimates["W3_12000_random_seed_20261213_minutes"], 100.0
        )
        self.assertEqual(
            estimates["W3_12000_random_seed_20261214_minutes"], 120.0
        )


if __name__ == "__main__":
    unittest.main()
