from __future__ import annotations

import unittest

import numpy as np

from s6_scoring import k3_patch_grid, x30_patch_grid
from s6_w1c_scoring import score_w1c_view
from w1_probes import denoise_reference_patch_mask

try:
    import torch

    CUDA_AVAILABLE = torch.cuda.is_available()
except Exception:
    CUDA_AVAILABLE = False


def mean_readout(grid, starts, length, window):
    return np.full(length, float(np.asarray(grid).mean()), dtype=np.float64)


@unittest.skipUnless(CUDA_AVAILABLE, "run on remote host with CUDA")
class S6CudaNumpyParityTests(unittest.TestCase):
    def test_k3_x30_and_keep_masks_match_numpy_with_real_token_shapes(self):
        rng = np.random.default_rng(20261222)
        query = rng.normal(size=(2, 225, 896)).astype(np.float32)
        references = rng.normal(size=(4, 225, 896)).astype(np.float32)
        allowed = np.asarray(
            [[True, True, False, True], [False, True, True, True]],
            dtype=bool,
        )
        keep = rng.random((4, 225)) > 0.12
        self.assertTrue(keep.any(axis=1).all())
        for scorer in (k3_patch_grid, x30_patch_grid):
            with self.subTest(scorer=scorer.__name__):
                numpy_grid = scorer(
                    query,
                    references,
                    allowed_references=allowed,
                    keep_mask=keep,
                    device="cpu",
                )
                cuda_grid = scorer(
                    query,
                    references,
                    allowed_references=allowed,
                    keep_mask=keep,
                    device="cuda",
                )
                self.assertTrue(
                    np.allclose(numpy_grid, cuda_grid, atol=1e-6, rtol=1e-6)
                )
                self.assertLessEqual(
                    float(np.max(np.abs(numpy_grid - cuda_grid))), 1e-6
                )

    def test_k3_and_x30_reject_queries_without_legal_references_on_both_devices(self):
        rng = np.random.default_rng(20261223)
        query = rng.normal(size=(1, 225, 896)).astype(np.float32)
        references = rng.normal(size=(3, 225, 896)).astype(np.float32)
        illegal = np.zeros((1, 3), dtype=bool)
        for scorer in (k3_patch_grid, x30_patch_grid):
            for device in ("cpu", "cuda"):
                with self.subTest(scorer=scorer.__name__, device=device):
                    with self.assertRaises(ValueError):
                        scorer(
                            query,
                            references,
                            allowed_references=illegal,
                            device=device,
                        )

    def test_k3_and_x30_filter_fully_removed_reference_rows(self):
        rng = np.random.default_rng(20261225)
        query = rng.normal(size=(2, 225, 896)).astype(np.float32)
        references = rng.normal(size=(4, 225, 896)).astype(np.float32)
        keep = np.ones((4, 225), dtype=bool)
        keep[1] = False
        allowed = np.asarray(
            [[True, True, False, True], [False, True, True, True]],
            dtype=bool,
        )
        retained = keep.any(axis=1)
        for scorer in (k3_patch_grid, x30_patch_grid):
            with self.subTest(scorer=scorer.__name__):
                expected = scorer(
                    query,
                    references[retained],
                    allowed_references=allowed[:, retained],
                    keep_mask=keep[retained],
                    device="cpu",
                )
                for device in ("cpu", "cuda"):
                    actual = scorer(
                        query,
                        references,
                        allowed_references=allowed,
                        keep_mask=keep,
                        device=device,
                    )
                    self.assertTrue(
                        np.allclose(expected, actual, atol=1e-6, rtol=1e-6)
                    )

    def test_denoise_mask_and_w1c_scores_match_numpy_on_real_grid(self):
        rng = np.random.default_rng(20261224)
        clean = rng.normal(size=(3, 225, 768)).astype(np.float32)
        cpu_keep, cpu_outliers = denoise_reference_patch_mask(clean, device="cpu")
        gpu_keep, gpu_outliers = denoise_reference_patch_mask(clean, device="cuda")
        np.testing.assert_array_equal(cpu_keep, gpu_keep)
        self.assertTrue(
            np.allclose(cpu_outliers, gpu_outliers, atol=1e-6, rtol=1e-6)
        )

        starts = [0, 300, 600]
        tokens = {start: clean[index] for index, start in enumerate(starts)}
        query = rng.normal(size=(225, 768)).astype(np.float32)
        tokens[1500] = query
        for method in ("pcw", "denoise"):
            cpu = score_w1c_view(
                tokens_by_start=tokens,
                clean_reference_tokens=clean,
                query_start=1500,
                event_point=1600,
                candidate_starts=starts,
                readout=mean_readout,
                method=method,
                device="cpu",
            )
            gpu = score_w1c_view(
                tokens_by_start=tokens,
                clean_reference_tokens=clean,
                query_start=1500,
                event_point=1600,
                candidate_starts=starts,
                readout=mean_readout,
                method=method,
                device="cuda",
            )
            self.assertTrue(np.isclose(cpu["score"], gpu["score"], atol=1e-6, rtol=1e-6))
            self.assertEqual(cpu["reference_count"], gpu["reference_count"])


if __name__ == "__main__":
    unittest.main()
