#!/usr/bin/env python3
"""CPU-only checks for new representation/readout helpers (no model forwards)."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch

MODULE_PATH = Path(__file__).with_name("blind_experiment.py")
spec = importlib.util.spec_from_file_location("blind_experiment", MODULE_PATH)
blind = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(blind)


class BlindExperimentHelperTests(unittest.TestCase):
    def test_recurrence_render_is_symmetric_and_keeps_time_geometry(self):
        x = np.sin(np.linspace(0, 12 * np.pi, 420))
        starts, images = blind.render_recurrence(x, lambda values: values)
        self.assertEqual(starts.tolist(), [0, 60, 120, 180])
        self.assertEqual(images.shape, (4, 3, 240, 240))
        np.testing.assert_allclose(images[:, 0], images[:, 0].transpose(0, 2, 1))
        np.testing.assert_array_equal(images[:, 0], images[:, 1])
        self.assertTrue(np.isfinite(images).all())

    def test_recurrence_row_column_readout_maps_to_240_points(self):
        grid = np.zeros((2, 15, 15), dtype=np.float16)
        grid[:, 4, :] = 1
        grid[:, :, 4] = 1
        view = blind.recurrence_readout(grid)
        self.assertEqual(view.shape, (2, 240))
        self.assertTrue(np.isfinite(view).all())
        self.assertGreater(float(view[0, 4 * 16]), 0)

    def test_context_knn_respects_shape_and_returns_finite_distances(self):
        rng = np.random.default_rng(blind.SEED)
        tokens = rng.normal(size=(5, 225, 8)).astype(np.float32)
        starts = np.arange(5, dtype=np.int64) * 60
        refs = np.arange(5, dtype=np.int64)
        distance = blind.context_disjoint_knn(
            tokens, starts, 3, refs, 2, 2, torch, torch.nn.functional, device="cpu"
        )
        self.assertEqual(tuple(distance.shape), (5, 225))
        self.assertTrue(torch.isfinite(distance).all())
        self.assertGreaterEqual(float(distance.min()), 0.0)
        self.assertLessEqual(float(distance.max()), 1.0)


if __name__ == "__main__":
    unittest.main()
