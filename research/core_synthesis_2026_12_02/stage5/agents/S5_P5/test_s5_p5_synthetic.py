from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from p5_nonlearning import synthetic_nonlearning_checks
from p5_pref import select_pref_ucr_groups, synthetic_pref_checks
from p5_data import read_d_a_metadata_pool
from rr_features import (
    PATCH_COUNT,
    RRFoldStandardizer,
    _one_patch_stats,
    compute_rr_features,
    distance_from_cosine,
    feature_names,
    log_distance,
    reference_pool_indices,
    stable_distance_order,
    training_lineage_filter,
)


def synthetic_geometry_tokens(n_windows: int, seed: int = 6):
    rng = np.random.default_rng(seed)
    tokens = rng.normal(size=(n_windows, PATCH_COUNT, 896)).astype(np.float32)
    # Avoid accidental zero vectors and keep both geometry inputs finite.
    return {"RAW": tokens.copy(), "PCW": (tokens * 1.03 + 0.01).astype(np.float32)}


class RRContractTests(unittest.TestCase):
    def test_reference_pool_matches_e21_round_linspace_rule(self):
        self.assertTrue(np.array_equal(reference_pool_indices(400), np.arange(400)))
        actual = reference_pool_indices(997)
        expected = np.unique(np.linspace(0, 996, 400).round().astype(int))
        self.assertTrue(np.array_equal(actual, expected))
        self.assertEqual(len(actual), 400)

    def test_c_zero_is_invalid_and_not_zero_filled(self):
        result = compute_rr_features(
            synthetic_geometry_tokens(3),
            starts=[0, 60, 120],
            sequence_length=360,
        )
        self.assertFalse(result.valid.any())
        self.assertTrue(np.isnan(result.features).all())
        self.assertTrue(np.isnan(result.sequence_context).all())

    def test_c_one_and_c_two_flags_and_finite_features(self):
        one = compute_rr_features(
            synthetic_geometry_tokens(2, 7),
            starts=[0, 240],
            sequence_length=480,
        )
        self.assertTrue(one.valid.all())
        self.assertTrue(np.all(one.reference_counts == 1))
        self.assertTrue(np.isfinite(one.features).all())
        names = {name: i for i, name in enumerate(feature_names())}
        self.assertTrue(np.all(one.features[:, :, names["c_lt3"]] == 1))
        self.assertTrue(np.all(one.features[:, :, names["td_lt3"]] == 1))
        self.assertTrue(np.all(one.features[:, :, names["rm_lt3"]] == 1))

        two = compute_rr_features(
            synthetic_geometry_tokens(3, 8),
            starts=[0, 240, 480],
            sequence_length=720,
        )
        self.assertTrue(two.valid.all())
        self.assertTrue(np.all(two.reference_counts == 2))
        self.assertTrue(np.isfinite(two.features).all())
        self.assertTrue(np.all(two.features[:, :, names["c_lt3"]] == 1))
        self.assertTrue(np.all(two.features[:, :, names["td_lt3"]] == 1))
        self.assertTrue(np.all(two.features[:, :, names["rm_lt3"]] == 1))

    def test_tie_order_is_stable_by_reference_start(self):
        order = stable_distance_order(
            np.asarray([0.1, 0.1, 0.2], dtype=np.float32),
            np.asarray([240, 0, 120], dtype=np.int64),
        )
        self.assertTrue(np.array_equal(order, [1, 0, 2]))
        values, td_lt3, rm_lt3 = _one_patch_stats(
            np.asarray([0.1, 0.1], dtype=np.float32),
            np.asarray([240, 0], dtype=np.int64),
            np.asarray([0, 1], dtype=np.int64),
        )
        self.assertEqual(values.shape, (9,))
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(td_lt3, 1)
        self.assertEqual(rm_lt3, 1)

    def test_zero_distance_and_cosine_roundoff_are_safe(self):
        distances = distance_from_cosine(np.asarray([1.0, 1.0002, -1.5]))
        self.assertTrue(np.array_equal(distances, [0.0, 0.0, 1.0]))
        self.assertTrue(np.isfinite(log_distance(0.0)).all())
        self.assertAlmostEqual(float(log_distance(0.0)), float(np.log(1e-6)), places=5)

    def test_group_equal_fold_standardizer_and_invalid_mask(self):
        a = np.zeros((1, 15, 40), dtype=np.float32)
        b = np.full((3, 15, 40), 10.0, dtype=np.float32)
        a_valid = np.asarray([True])
        b_valid = np.asarray([True, True, True])
        contexts = [
            np.zeros(4, dtype=np.float32),
            np.full(4, 10.0, dtype=np.float32),
        ]
        scaler = RRFoldStandardizer().fit(
            [a, b],
            [a_valid, b_valid],
            ["group-a", "group-b"],
            contexts,
        )
        self.assertTrue(np.allclose(scaler.mean_, 5.0))
        transformed_a, context_a = scaler.transform(a, a_valid, contexts[0])
        self.assertTrue(np.allclose(transformed_a, -1.0))
        self.assertEqual(context_a.shape, (4,))

        invalid = np.full((1, 15, 40), np.nan, dtype=np.float32)
        transformed_invalid, _ = scaler.transform(
            invalid, np.asarray([False]), np.zeros(4, dtype=np.float32)
        )
        self.assertTrue(np.isnan(transformed_invalid).all())

    def test_lineage_exclusion_manifest_is_required_and_applied(self):
        rows = pd.DataFrame(
            {
                "series": ["a", "b", "c"],
                "group_id": ["g1", "g2", "g3"],
                "group_family": ["NAB", "LTDB", "UCR"],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "p5_training_lineage_exclusion_v1.csv"
            pd.DataFrame(
                {"group_family": ["LTDB"], "source_stem": ["LTDB"]}
            ).to_csv(path, index=False)
            filtered, manifest = training_lineage_filter(rows, path)
        self.assertEqual(filtered["series"].tolist(), ["a", "c"])
        self.assertEqual(manifest["excluded_rows"], 1)
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.csv"
            with self.assertRaises(FileNotFoundError):
                training_lineage_filter(rows, missing)

    def test_d_a_metadata_pool_consumes_lineage_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            e21_path = root / "e21.csv"
            index_path = root / "sequence_index.csv"
            exclusion_path = root / "p5_training_lineage_exclusion_v1.csv"
            names = [f"{i:03d}_NAB_id_{i}_tr_240_1st_300" for i in range(523)]
            groups = [f"g{i:03d}" for i in range(523)]
            pd.DataFrame(
                {
                    "name": names,
                    "group": groups,
                    "stratum": ["MULTI"] * 523,
                    "split": ["DEV-A"] * 523,
                    "crop": [False] * 523,
                }
            ).to_csv(e21_path, index=False)
            pd.DataFrame(
                {
                    "series": names,
                    "group": groups,
                    "T": [240] * 523,
                    "n_windows": [1] * 523,
                }
            ).to_csv(index_path, index=False)
            pd.DataFrame(
                {
                    "name": ["hmac-sha256:fixture"],
                    "group": ["g006"],
                    "family": ["NAB"],
                }
            ).to_csv(exclusion_path, index=False)
            pool, audit = read_d_a_metadata_pool(
                e21_csv=e21_path,
                sequence_index_csv=index_path,
                exclusion_csv=exclusion_path,
            )
        self.assertEqual(len(pool), 522)
        self.assertNotIn("g006", set(pool.group_id))
        self.assertEqual(audit["labels_read"], False)
        self.assertEqual(audit["scores_or_metrics_read"], False)

    def test_ucr_pref_selection_uses_only_train_metadata(self):
        rows = []
        prefix = []
        for i in range(17):
            group = f"g{i:02d}"
            rows.append(
                {
                    "name": f"100_UCR_id_{i}_Sensor_tr_2000_1st_2100",
                    "group": group,
                    "split": "DEV-A",
                }
            )
            prefix.append(
                {
                    "series_id": f"100_UCR_id_{i}_Sensor_tr_2000_1st_2100.csv",
                    "train_prefix_length": 2000 + i,
                    # This field must not be used for purity screening here.
                    "prefix_contains_anomaly_label": "UNREAD_FIXTURE",
                }
            )
        selected = select_pref_ucr_groups(
            pd.DataFrame(rows), pd.DataFrame(prefix)
        )
        self.assertEqual(len(selected), 17)
        self.assertTrue((selected.train_prefix_length >= 1830).all())


class PRefAndArmFixtureTests(unittest.TestCase):
    def test_pref_renderer_and_token_space_synthetic_checks(self):
        result = synthetic_pref_checks()
        self.assertEqual(result["status"], "PASS_SYNTHETIC_PREF_RENDER_AND_TOKEN_SHAPES")
        self.assertFalse(result["real_sequences_encoded"])
        self.assertFalse(result["purity_checks_performed"])

    def test_nonlearning_arm_synthetic_shapes(self):
        result = synthetic_nonlearning_checks()
        self.assertEqual(result["status"], "PASS_SYNTHETIC_NONLEARNING_SHAPES")
        self.assertEqual(result["parameter_count"], 0)


if __name__ == "__main__":
    unittest.main()
