from __future__ import annotations

import unittest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from run_s6_w3 import (
    _encode_to_memmap,
    _initialize_host_manifest,
    _load_w3_encoder_resume_rows,
    _validate_lab_memory_profile,
    render_view_batch,
)
from s6_w3_scoring import (
    raw_window_features,
    reference_pool_indices,
    score_native_raw_reference,
    score_native_visual_reference,
    score_w3_feature_banks,
    score_zero_shot_raw_reference,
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
    tokens = rng.normal(size=(len(starts), 225, 896)).astype(np.float32)
    for index, start in enumerate(starts):
        if labels[start : start + 240].any():
            tokens[index, 100:125] += 1.5
    return series, starts, labels, tokens


def mean_readout(grid, starts, length, window):
    return np.full(length, float(np.asarray(grid).mean()), dtype=np.float64)


class S6W3ScoringSyntheticTests(unittest.TestCase):
    def test_w3_requires_a_hydra_source_before_any_scoring(self):
        with self.assertRaisesRegex(RuntimeError, "HYDRA is required"):
            score_w3_feature_banks(
                group_id="synthetic",
                series=np.arange(300, dtype=np.float64),
                labels=np.zeros(300, dtype=np.uint8),
                starts=np.asarray([0, 60]),
                token_banks={},
                readout=mean_readout,
                vus_pr=lambda *_: 0.0,
            )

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
                host="kuo",
            )
            self.assertEqual(tokens.shape, (5, 225, 8))
            self.assertEqual(tokens.dtype, np.float16)
            self.assertTrue(np.all(tokens == 1))
            self.assertEqual(len(ledger.read_text().splitlines()), 3)
            self.assertEqual(
                json.loads(ledger.read_text().splitlines()[0])["host"],
                "kuo",
            )
            resume_records = _load_w3_encoder_resume_rows(
                ledger, host="kuo"
            )[("synthetic", "clip")]
            resumed = _encode_to_memmap(
                group_id="synthetic",
                method="clip",
                normalized=normalized,
                starts=np.asarray([0, 60, 120, 180, 240]),
                output=Path(directory),
                batch_size=2,
                draw=draw,
                resample=lambda values: values,
                encode=lambda _batch: self.fail(
                    "completed feature bank should resume without encoding"
                ),
                ledger=ledger,
                host="kuo",
                resume_records=resume_records,
            )
            self.assertTrue(np.all(resumed == 1))
            self.assertEqual(len(ledger.read_text().splitlines()), 3)

    def test_lab_memory_profile_checks_live_headroom_not_fixed_caps(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory) / "profile.json"
            profile.write_text(
                json.dumps(
                    {
                        "status": "PASS_SYNTHETIC_RESOURCE_PROFILE",
                        "sequence_length": 650000,
                        "feature_shape": [10831, 225, 896],
                        "process_peak_rss_gib": 8.0,
                    }
                )
            )
            checked = _validate_lab_memory_profile(
                profile,
                {"host_available_memory_gib": 20.0},
            )
            self.assertTrue(checked["pass"])
            self.assertEqual(checked["required_available_ram_gib"], 12.0)
            with self.assertRaisesRegex(RuntimeError, "run the complete W3"):
                _validate_lab_memory_profile(
                    profile,
                    {"host_available_memory_gib": 11.9},
                )

    def test_w3_host_manifest_rejects_mixed_or_unlabeled_feature_banks(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "tagged"
            manifest = _initialize_host_manifest(output, "lab")
            self.assertEqual(json.loads(manifest.read_text())["host"], "lab")
            with self.assertRaises(RuntimeError):
                _initialize_host_manifest(output, "kuo")

            untagged = Path(directory) / "untagged"
            features = untagged / "features" / "group"
            features.mkdir(parents=True)
            np.save(features / "clip.npy", np.zeros((1,), dtype=np.float32))
            with self.assertRaises(RuntimeError):
                _initialize_host_manifest(untagged, "lab")

    def test_contract1_visual_and_raw_reference_pipelines_cover_real_shapes(self):
        series, starts, labels, tokens = synthetic_series()
        visual = score_native_visual_reference(
            tokens,
            starts,
            length=len(series),
            readout=mean_readout,
            statistic="k3",
        )
        raw_tokens = raw_window_features(series, starts)
        raw = score_zero_shot_raw_reference(
            series,
            starts,
            length=len(series),
            tokens=raw_tokens,
        )
        self.assertEqual(raw_tokens.shape, (26, 15, 24))
        self.assertEqual(visual["point_scores"].shape, (len(series),))
        self.assertEqual(raw["point_scores"].shape, (len(series),))
        self.assertTrue(np.isfinite(visual["point_scores"]).all())
        self.assertTrue(np.isfinite(raw["point_scores"]).all())
        self.assertTrue(np.all(visual["coverage_counts"] >= 1))
        self.assertEqual(visual["statistic"], "k3")
        self.assertEqual(raw["pcw_fit_window_count"], 26)
        self.assertEqual(raw["feature_dim"], 24)
        self.assertTrue(np.all(raw["reference_counts"] > 0))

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

    def test_denoise_drops_empty_references_skips_invalid_queries_and_reports(self):
        length = 1740
        starts = np.arange(0, 1501, 60, dtype=np.int64)
        rng = np.random.default_rng(719)
        tokens = rng.normal(size=(len(starts), 225, 8)).astype(np.float32)
        retained_starts = {600, 840, 900}

        def keep_only_three_reference_windows(references, *, device):
            keep = np.zeros(references.shape[:2], dtype=bool)
            for index, start in enumerate(starts):
                if int(start) in retained_starts:
                    keep[index] = True
            return keep, np.zeros(keep.shape, dtype=np.float32)

        with patch(
            "w1_probes.denoise_reference_patch_mask",
            side_effect=keep_only_three_reference_windows,
        ):
            result = score_native_visual_reference(
                tokens,
                starts,
                length=length,
                readout=mean_readout,
                denoise=True,
            )

        diagnostic = result["denoise_reference_filter"]
        self.assertEqual(diagnostic["fully_removed_reference_count"], 23)
        self.assertEqual(diagnostic["retained_reference_count"], 3)
        self.assertEqual(diagnostic["affected_query_window_count"], len(starts))
        self.assertEqual(diagnostic["invalid_query_window_count"], 2)
        self.assertEqual(
            diagnostic["invalid_query_window_starts"], [720, 780]
        )
        self.assertGreater(diagnostic["reduced_k_query_window_count"], 0)
        self.assertEqual(result["reference_counts"][12:14].tolist(), [0, 0])
        self.assertTrue(np.all(result["coverage_counts"] > 0))
        self.assertTrue(np.isfinite(result["point_scores"]).all())

    def test_raw_native_features_and_reference_pool_are_fixed(self):
        series, starts, labels, _tokens = synthetic_series()
        features = raw_window_features(series, starts)
        self.assertEqual(features.shape, (26, 15, 24))
        raw = score_native_raw_reference(
            series,
            matrix_profile=lambda z, m: np.column_stack(
                (
                    np.linspace(0.0, 1.0, len(z) - m + 1),
                    np.zeros((len(z) - m + 1, 3)),
                )
            ),
        )
        self.assertEqual(raw["point_scores"].shape, (len(series),))
        self.assertTrue(np.isfinite(raw["point_scores"]).all())
        self.assertEqual(raw["matrix_profile_window_size"], 64)
        self.assertEqual(raw["matrix_profile_subsequence_count"], len(series) - 63)
        self.assertTrue(np.all(raw["coverage_counts"] > 0))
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
            "dino": rng.normal(size=(len(starts), 225, 768)).astype(np.float32),
            "random_vit_seed20261213": rng.normal(
                size=(len(starts), 225, 896)
            ).astype(np.float32),
            "random_vit_seed20261214": rng.normal(
                size=(len(starts), 225, 896)
            ).astype(np.float32),
            "dino_v2": rng.normal(size=(len(starts), 225, 768)).astype(np.float32),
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
            matrix_profile=lambda raw, m: np.column_stack(
                (
                    np.linspace(0.0, 1.0, len(raw) - m + 1),
                    np.zeros((len(raw) - m + 1, 3)),
                )
            ),
        )
        self.assertEqual(result["status"], "SCORED")
        self.assertEqual(result["hydra"]["status"], "CALLED")
        self.assertIn("zero_shot_common_pipeline", result["contracts"])
        self.assertIn("native_reference_pipeline", result["contracts"])
        self.assertNotIn(
            "hydra", result["contracts"]["zero_shot_common_pipeline"]
        )
        self.assertIn("hydra", result["contracts"]["native_reference_pipeline"])
        self.assertIn(
            "dino_v2",
            result["contracts"]["native_reference_pipeline"],
        )
        self.assertEqual(
            result["contracts"]["zero_shot_common_pipeline"]["random_vit"][
                "event_count"
            ],
            1,
        )
        self.assertEqual(
            result["scoring_diagnostics"]["zero_shot_common_pipeline"]["clip"][
                "statistic"
            ],
            "PCW-k3",
        )
        self.assertEqual(
            result["scoring_diagnostics"]["native_reference_pipeline"]["clip"][
                "statistic"
            ],
            "PCW-x30",
        )
        for sensitivity in ("left", "denoise"):
            self.assertIn(
                sensitivity, result["contracts"]["zero_shot_common_pipeline"]
            )
            self.assertEqual(
                result["scoring_diagnostics"]["zero_shot_common_pipeline"][
                    sensitivity
                ]["statistic"],
                "PCW-k3",
            )
            self.assertNotIn(
                sensitivity, result["contracts"]["native_reference_pipeline"]
            )


if __name__ == "__main__":
    unittest.main()
