from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

import numpy as np

from run_s6_w3 import _encode_to_memmap, render_view_batch
from s6_w3_scoring import (
    raw_same_time_scores,
    raw_window_features,
    reference_pool_indices,
    score_native_raw_reference,
    score_native_visual_reference,
    score_same_time_visual_head,
    score_w3_feature_banks,
    stitch_window_points,
)


def synthetic_series():
    length = 1740
    starts = np.r_[np.arange(0, 1501, 60, dtype=np.int64)]
    t = np.arange(length, dtype=np.float64)
    series = np.sin(t / 13.0) + 0.2 * np.cos(t / 31.0)
    labels = np.zeros(length, dtype=np.uint8)
    labels[600:630] = 1
    rng = np.random.default_rng(61)
    tokens = rng.normal(size=(len(starts), 225, 10)).astype(np.float32)
    for index, start in enumerate(starts):
        if labels[start : start + 240].any():
            tokens[index, 100:125] += 1.5
    return series, starts, labels, tokens


def mean_readout(grid, starts, length, window):
    return np.full(length, float(np.asarray(grid).mean()), dtype=np.float64)


class S6W3ScoringSyntheticTests(unittest.TestCase):
    def test_w3_runner_renders_and_streams_synthetic_patch_tokens(self):
        normalized = np.linspace(0.0, 1.0, 480, dtype=np.float32)

        def draw(values):
            intensity = np.uint8(np.clip(np.mean(values) * 255, 0, 255))
            return np.full((240, 240), intensity, dtype=np.uint8)

        images = render_view_batch(
            normalized,
            np.asarray([0, 60]),
            draw=draw,
            resample=lambda values: values,
        )
        self.assertEqual(images.shape, (2, 240, 240))
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "ledger.jsonl"
            tokens = _encode_to_memmap(
                group_id="synthetic",
                method="clip",
                normalized=normalized,
                starts=np.asarray([0, 60, 120, 180, 240]),
                output=Path(directory),
                batch_size=2,
                draw=draw,
                resample=lambda values: values,
                encode=lambda batch: np.ones(
                    (len(batch), 225, 8), dtype=np.float32
                ),
                ledger=ledger,
            )
            self.assertEqual(tokens.shape, (5, 225, 8))
            self.assertEqual(tokens.dtype, np.float16)
            self.assertTrue(np.all(tokens == 1))
            self.assertEqual(len(ledger.read_text().splitlines()), 3)

    def test_same_time_visual_and_raw_heads_cover_whole_sequence(self):
        series, starts, labels, tokens = synthetic_series()
        visual = score_same_time_visual_head(
            tokens,
            starts,
            length=len(series),
            readout=mean_readout,
        )
        raw = raw_same_time_scores(
            series, starts, length=len(series)
        )
        self.assertEqual(visual["point_scores"].shape, (len(series),))
        self.assertEqual(raw["point_scores"].shape, (len(series),))
        self.assertTrue(np.isfinite(visual["point_scores"]).all())
        self.assertTrue(np.isfinite(raw["point_scores"]).all())
        self.assertTrue(np.all(visual["coverage_counts"] >= 1))

    def test_native_visual_reference_pcw_left_and_denoise_contracts(self):
        series, starts, labels, tokens = synthetic_series()
        standard = score_native_visual_reference(
            tokens,
            starts,
            length=len(series),
            readout=mean_readout,
        )
        left = score_native_visual_reference(
            tokens,
            starts,
            length=len(series),
            readout=mean_readout,
            left_only=True,
        )
        denoised = score_native_visual_reference(
            tokens,
            starts,
            length=len(series),
            readout=mean_readout,
            denoise=True,
        )
        for result in (standard, left, denoised):
            self.assertEqual(result["point_scores"].shape, (len(series),))
            self.assertTrue(np.isfinite(result["point_scores"]).all())
        self.assertEqual(left["zero_reference_windows"], 4)
        self.assertTrue(left["left_only"])
        self.assertTrue(denoised["denoise"])

    def test_raw_native_features_and_reference_pool_are_fixed(self):
        series, starts, labels, _tokens = synthetic_series()
        features = raw_window_features(series, starts)
        self.assertEqual(features.shape, (len(starts), 248))
        raw = score_native_raw_reference(
            series, starts, length=len(series)
        )
        self.assertEqual(raw["point_scores"].shape, (len(series),))
        self.assertTrue(np.isfinite(raw["point_scores"]).all())
        pool = reference_pool_indices(401)
        self.assertEqual(len(pool), 400)
        self.assertEqual(pool[0], 0)
        self.assertEqual(pool[-1], 400)

    def test_point_stitch_rejects_gaps(self):
        points = np.ones((2, 240), dtype=np.float64)
        with self.assertRaises(ValueError):
            stitch_window_points(points, [0, 500], 1000)

    def test_w3_feature_banks_connect_both_contracts_and_hydra_sensitivity(self):
        series, starts, labels, clip = synthetic_series()
        rng = np.random.default_rng(62)
        tokens = {
            "clip": clip,
            "dino": rng.normal(size=(len(starts), 225, 7)).astype(np.float32),
            "random_vit_seed20261213": rng.normal(
                size=(len(starts), 225, 9)
            ).astype(np.float32),
            "random_vit_seed20261214": rng.normal(
                size=(len(starts), 225, 9)
            ).astype(np.float32),
            "dino_v2": rng.normal(size=(len(starts), 225, 6)).astype(np.float32),
        }
        result = score_w3_feature_banks(
            group_id="synthetic-w3",
            series=series,
            labels=labels,
            starts=starts,
            token_banks=tokens,
            readout=mean_readout,
            vus_pr=lambda score, y: float(
                np.mean(np.asarray(score)[np.asarray(y) == 1])
            ),
            hydra_runner=lambda raw: np.linspace(
                0, 1, len(raw), dtype=np.float64
            ),
        )
        self.assertEqual(result["status"], "SCORED")
        self.assertEqual(result["hydra"]["status"], "CALLED")
        self.assertIn("same_time_support_head", result["contracts"])
        self.assertIn("native_reference_pipeline", result["contracts"])
        self.assertIn(
            "dino_v2",
            result["contracts"]["native_reference_pipeline"],
        )
        self.assertEqual(
            result["contracts"]["same_time_support_head"]["random_vit"][
                "event_count"
            ],
            1,
        )


if __name__ == "__main__":
    unittest.main()
