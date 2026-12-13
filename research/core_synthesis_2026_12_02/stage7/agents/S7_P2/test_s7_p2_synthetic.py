#!/usr/bin/env python3
"""CPU-only synthetic contracts for S7-P2; no real labels/scores are read."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from unittest import mock
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import encode_s7_p2_tokens as encoder  # noqa: E402
import p2_data as data  # noqa: E402
import p2_eval as ev  # noqa: E402
import s7_p2_render_cache as render_cache  # noqa: E402
import s7_p2_render_cache_pool as render_cache_pool  # noqa: E402

try:
    import torch
    import p2_model as model
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
    model = None
import p2_pipeline as pipeline  # noqa: E402

import s7_p1 as s7  # noqa: E402


class SyntheticPointStore:
    def __init__(self, records):
        self.records = {str(row["id"]): row for row in records}
        self.selected_calls = []

    def b0(self, sid):
        sid = str(sid)
        return np.linspace(0.0, 1.0, int(self.records[sid]["T"]), dtype=np.float32)

    def combination_score(self, sid, selected):
        sid = str(sid)
        normalized = {key: selected.get(key) for key in ("R", "T", "H")}
        self.selected_calls.append((sid, normalized))
        base = self.b0(sid)
        if normalized == {"R": None, "T": None, "H": None}:
            return base
        shift = {"R1a": 13, "R2": 37, "R1b-x30": 51}.get(
            normalized["R"], 23
        )
        return np.roll(base, shift).astype(np.float32)


def synthetic_records():
    records = []
    assigned = set()
    index = 0
    while len(assigned) < 5:
        row = {
            "id": f"synthetic-{index:03d}",
            "group_id": f"group-{index:03d}",
            "stratum": STRATA_BY_INDEX[index % 3],
            "dataset": "UCR-Archive-2021",
            "T": 360,
        }
        fold = next(
            key for key, ids in s7.make_outer_folds([row]).items()
            if row["id"] in ids
        )
        if fold not in assigned:
            records.append(row)
            assigned.add(fold)
        index += 1
    records.sort(key=lambda row: row["id"])
    return records


STRATA_BY_INDEX = ("UCR", "TSB-MULTI", "TSB-SINGLE")


def make_phase1_result(records):
    folds = s7.make_outer_folds(records)
    choice_by_fold = {
        1: {"R": "R1a", "T": None, "H": None},
        2: {"R": None, "T": None, "H": None},
        3: {"R": "R1b-x30", "T": "T7", "H": "H1"},
        4: {"R": None, "T": None, "H": None},
        5: {"R": "R2", "T": None, "H": None},
    }
    oof = []
    audit = []
    for fold in range(1, 6):
        choice = choice_by_fold[fold]
        audit.append({
            "fold": fold,
            "selected": choice,
            "combination": "B0" if choice == {"R": None, "T": None, "H": None} else "synthetic",
        })
        for sid in folds[fold]:
            row = next(item for item in records if item["id"] == sid)
            oof.append({
                "id": sid,
                "group_id": row["group_id"],
                "fold": fold,
                "stratum": row["stratum"],
                "selected_R": choice["R"],
                "selected_T": choice["T"],
                "selected_H": choice["H"],
            })
    return {
        "schema": "s7-a4-phase1-result-v1",
        "cohort": {"n_retained": len(records)},
        "outer": {"oof": oof, "fold_audit": audit},
        "final": {"selected": {"R": "R1a", "T": None, "H": None}},
    }


def make_label_selected_phase1_result(records, labels_by_id):
    """Synthetic outer selector that only examines labels outside each fold."""
    result = make_phase1_result(records)
    folds = s7.make_outer_folds(records)
    audit_by_fold = {
        int(row["fold"]): row for row in result["outer"]["fold_audit"]
    }
    oof_by_id = {row["id"]: row for row in result["outer"]["oof"]}
    for fold in range(1, 6):
        heldout = set(map(str, folds[fold]))
        training_ids = sorted(set(map(str, labels_by_id)) - heldout)
        mean_positive_rate = float(np.mean([
            np.asarray(labels_by_id[sid], dtype=np.float64).mean()
            for sid in training_ids
        ]))
        choice = {
            "R": "R1a" if mean_positive_rate >= 0.08 else "R2",
            "T": None,
            "H": None,
        }
        audit_by_fold[fold]["selected"] = choice
        audit_by_fold[fold]["combination"] = "synthetic"
        for sid in heldout:
            oof_by_id[sid].update({
                "selected_R": choice["R"],
                "selected_T": choice["T"],
                "selected_H": choice["H"],
            })
    return result


def synthetic_token_inputs(records):
    result = {}
    for i, row in enumerate(records):
        tokens = np.full((3, 15, 896), i / 10.0, dtype=np.float16)
        result[row["id"]] = {
            "tokens": tokens,
            "starts": np.asarray([0, 60, 120], dtype=np.int64),
            "length": 360,
            "token_sha256": data.array_sha256(tokens),
        }
    return result


class TokenAndRankContracts(unittest.TestCase):
    def test_render_cache_accepts_verified_s4_alias_status_only(self):
        self.assertIsNone(
            render_cache.require_renderable_manifest_status("alias-id", "ok")
        )
        self.assertIsNone(
            render_cache.require_renderable_manifest_status("alias-id", "aliased")
        )
        with self.assertRaisesRegex(ValueError, "not renderable"):
            render_cache.require_renderable_manifest_status("bad-id", "failed")

    def test_a2_requires_a_validated_arm64_render_cache(self):
        cached = (np.zeros((1, 3, 240, 240), dtype=np.float32), {"id": "series"})
        self.assertIs(
            encoder.require_a2_arm64_render_cache(cached, series_id="series"),
            cached,
        )
        with self.assertRaisesRegex(FileNotFoundError, "local rendering is disabled"):
            encoder.require_a2_arm64_render_cache(None, series_id="series")

    def test_render_cache_process_pool_partitions_ids_without_loss_or_overlap(self):
        ids = [f"id-{index}" for index in range(19)]
        shards = render_cache_pool.partition_ids(ids, 8)
        flattened = [series_id for shard in shards for series_id in shard]
        self.assertEqual(len(shards), 8)
        self.assertEqual(len(flattened), len(ids))
        self.assertEqual(set(flattened), set(ids))
        with self.assertRaisesRegex(ValueError, "duplicates"):
            render_cache_pool.partition_ids(["same", "same"], 2)
        with self.assertRaisesRegex(ValueError, "positive"):
            render_cache_pool.partition_ids(ids, 0)

    def test_complete_token_receipt_binds_all_required_per_id_provenance(self):
        records = synthetic_records()
        ids = [str(row["id"]) for row in records]
        inputs = synthetic_token_inputs(records)
        entries = []
        for sid in ids:
            item = inputs[sid]
            starts = item["starts"]
            png_sha = hashlib.sha256(f"png-{sid}".encode()).hexdigest()
            phase1_starts = {
                "source": "frozen S7-P1 240/60 all-window geometry",
                "view_starts": starts.tolist(),
                "sha256": data.starts_sha256(starts),
            }
            metadata = {
                "token_file_sha256": hashlib.sha256(
                    f"npy-{sid}".encode()
                ).hexdigest(),
                "manifest_sha256": "9" * 64,
                "raw_series_sha256": "a" * 64,
                "normalized_series_sha256": "b" * 64,
                "png_bytes_sha256": hashlib.sha256(
                    (png_sha * len(starts)).encode("ascii")
                ).hexdigest(),
                "n_png_frames": len(starts),
                "decoded_image_sha256": "c" * 64,
                "image_sha256": "c" * 64,
                "renderer_sha256": "d" * 64,
                "renderer_program_sha256": "e" * 64,
                "weights_sha256": "f" * 64,
                "phase1_starts": phase1_starts,
            }
            render_provenance = {
                "mode": "pinned_arm64_render_cache",
                "host": "spark-3994",
                "architecture": "aarch64",
                "renderer_program_sha256": metadata["renderer_program_sha256"],
                "cache_file_sha256": "1" * 64,
                "cache_receipt_sha256": "2" * 64,
            }
            metadata["image_render_provenance"] = render_provenance
            item["metadata"] = metadata
            item["token_file_sha256"] = metadata["token_file_sha256"]
            item["length"] = 360
            item["metadata_file_sha256"] = hashlib.sha256(
                f"meta-{sid}".encode()
            ).hexdigest()
            entries.append({
                "id": sid,
                "token_file_sha256": metadata["token_file_sha256"],
                "token_metadata_file_sha256": item["metadata_file_sha256"],
                "token_sha256": item["token_sha256"],
                "token_dtype": "float16",
                "token_shape": list(item["tokens"].shape),
                "raw_series_sha256": metadata["raw_series_sha256"],
                "normalized_series_sha256": metadata["normalized_series_sha256"],
                "png_bytes_sha256": metadata["png_bytes_sha256"],
                "n_png_frames": len(starts),
                "png_bytes_sha256_by_view": [png_sha] * len(starts),
                "decoded_image_sha256": metadata["decoded_image_sha256"],
                "image_sha256": metadata["image_sha256"],
                "renderer_sha256": metadata["renderer_sha256"],
                "renderer_program_sha256": metadata["renderer_program_sha256"],
                "weights_sha256": metadata["weights_sha256"],
                "image_render_provenance": render_provenance,
                "encoder_version": "synthetic-encoder-v1",
                "series_length": item["length"],
                "phase1_starts": phase1_starts,
                "phase1_starts_sha256": data.starts_sha256(starts),
                "view_starts": starts.tolist(),
                "window_order": "ascending_view_index_then_phase1_start",
                "window_order_sha256": data.window_order_sha256(starts),
            })
        receipt = {
            "schema": data.TOKEN_AGGREGATE_SCHEMA,
            "status": "complete",
            "n_requested": len(ids),
            "n_complete": len(ids),
            "ids_sha256": data.id_list_sha256(ids),
            "weights_sha256": "f" * 64,
            "encoder_version": "synthetic-encoder-v1",
            "renderer_program_sha256": "e" * 64,
            "renderer_sha256": "d" * 64,
            "manifest_sha256": "9" * 64,
            "entries": entries,
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "aggregate_receipt.json"
            path.write_text(json.dumps(receipt))
            validated = data.validate_complete_token_aggregate_receipt(
                path,
                expected_ids=ids,
                token_inputs_by_id=inputs,
                expected_count=len(ids),
            )
            self.assertEqual(validated["n_complete"], len(ids))
            receipt["entries"][0]["token_dtype"] = "float32"
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(data.P2InputError, "does not bind"):
                data.validate_complete_token_aggregate_receipt(
                    path,
                    expected_ids=ids,
                    token_inputs_by_id=inputs,
                    expected_count=len(ids),
                )

    def test_legacy_fp16_tokens_upgrade_only_with_bound_pinned_render_provenance(self):
        sid = "legacy-fp16"
        tokens = np.arange(3 * 15 * 896, dtype=np.float32).reshape(
            3, 15, 896
        ).astype(np.float16)
        starts = np.asarray([0, 60, 120], dtype=np.int64)
        raw_sha, normalized_sha, image_sha, weight_sha = (
            "a" * 64, "b" * 64, "c" * 64, "d" * 64
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            token_path = root / f"{data.id_file_stem(sid)}.npy"
            meta_path = root / f"{data.id_file_stem(sid)}.json"
            with token_path.open("wb") as stream:
                np.save(stream, tokens, allow_pickle=False)
            legacy = {
                "schema": "s7-p2-column-token-v1",
                "id": sid,
                "status": "complete",
                "token_source": "S4_BENCH.layer12.P.column_mean",
                "token_dtype": "float16",
                "token_shape": list(tokens.shape),
                "token_sha256": data.array_sha256(tokens),
                "token_file_sha256": encoder.file_sha256(token_path),
                "series_length": 360,
                "view_starts": starts.tolist(),
                "image_sha256": image_sha,
                "raw_series_sha256": raw_sha,
                "normalized_series_sha256": normalized_sha,
                "manifest_sha256": "e" * 64,
                "weights_sha256": weight_sha,
                "encoder_version": (
                    f"ViT-B-16-plus-240@{render_cache.S4_UPSTREAM_COMMIT}"
                ),
                "upstream_commit": render_cache.S4_UPSTREAM_COMMIT,
                "encoder_program_sha256": "f" * 64,
                "host": "uscc-lab",
                "renderer_sha256": "3" * 64,
                "s4_artifact_file_sha256": "6" * 64,
            }
            meta_path.write_text(json.dumps(legacy))
            encoder.write_aggregate_receipt(
                root,
                [{"id": sid}],
                "e" * 64,
                a2_parity_receipt_sha256="8" * 64,
            )
            partial = json.loads(
                (root / "aggregate_receipt.json").read_text()
            )
            self.assertEqual(partial["status"], "partial")
            self.assertEqual(partial["n_complete"], 0)
            png_sha = "1" * 64
            png_bytes_sha = hashlib.sha256((png_sha * len(starts)).encode()).hexdigest()
            provenance = {
                "mode": "pinned_arm64_render_cache",
                "host": "spark-3994",
                "architecture": "aarch64",
                "renderer_program_sha256": "2" * 64,
                "png_bytes_sha256": png_bytes_sha,
                "n_png_frames": len(starts),
                "cache_file_sha256": "4" * 64,
                "cache_receipt_sha256": "5" * 64,
            }
            upgraded = encoder.upgrade_existing_token_receipt(
                root,
                sid,
                image_sha256=image_sha,
                raw_series_sha256=raw_sha,
                normalized_series_sha256=normalized_sha,
                manifest_sha256="e" * 64,
                weight_sha256=weight_sha,
                s4_artifact_file_sha256="6" * 64,
                starts=starts,
                png_bytes_sha256=png_bytes_sha,
                n_png_frames=len(starts),
                renderer_sha256="3" * 64,
                renderer_program_sha256="2" * 64,
                image_render_provenance=provenance,
            )
            self.assertIsNotNone(upgraded)
            self.assertEqual(upgraded["schema"], data.TOKEN_SCHEMA)
            self.assertEqual(upgraded["token_sha256"], data.array_sha256(tokens))
            loaded = data.load_column_token(root, sid)
            np.testing.assert_array_equal(loaded["tokens"], tokens)
            self.assertEqual(loaded["starts"].tolist(), starts.tolist())
            encoder.write_aggregate_receipt(
                root,
                [{"id": sid}],
                "e" * 64,
                a2_parity_receipt_sha256="8" * 64,
            )
            aggregate = json.loads(
                (root / "aggregate_receipt.json").read_text()
            )
            self.assertEqual(aggregate["schema"], data.TOKEN_AGGREGATE_SCHEMA)
            self.assertEqual(aggregate["status"], "complete")
            self.assertEqual(
                aggregate["entries"][0]["phase1_starts_sha256"],
                data.starts_sha256(starts),
            )

    def test_changed_image_legacy_token_is_preserved_and_marked_superseded(self):
        sid = "legacy-image-changed"
        tokens = np.ones((3, 15, 896), dtype=np.float16)
        starts = np.asarray([0, 60, 120], dtype=np.int64)
        raw_sha, normalized_sha, manifest_sha, weight_sha = (
            "a" * 64, "b" * 64, "e" * 64, "d" * 64
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            token_path = root / f"{data.id_file_stem(sid)}.npy"
            meta_path = root / f"{data.id_file_stem(sid)}.json"
            with token_path.open("wb") as stream:
                np.save(stream, tokens, allow_pickle=False)
            legacy = {
                "schema": "s7-p2-column-token-v1",
                "id": sid,
                "status": "complete",
                "token_source": "S4_BENCH.layer12.P.column_mean",
                "token_dtype": "float16",
                "token_shape": list(tokens.shape),
                "token_sha256": data.array_sha256(tokens),
                "token_file_sha256": encoder.file_sha256(token_path),
                "series_length": 360,
                "view_starts": starts.tolist(),
                "image_sha256": "c" * 64,
                "raw_series_sha256": raw_sha,
                "normalized_series_sha256": normalized_sha,
                "manifest_sha256": manifest_sha,
                "weights_sha256": weight_sha,
                "encoder_version": (
                    f"ViT-B-16-plus-240@{render_cache.S4_UPSTREAM_COMMIT}"
                ),
                "upstream_commit": render_cache.S4_UPSTREAM_COMMIT,
                "s4_artifact_file_sha256": "6" * 64,
            }
            meta_path.write_text(json.dumps(legacy))
            candidate = encoder.validate_legacy_token_for_supersession(
                root,
                sid,
                image_sha256="7" * 64,
                raw_series_sha256=raw_sha,
                normalized_series_sha256=normalized_sha,
                manifest_sha256=manifest_sha,
                weight_sha256=weight_sha,
                s4_artifact_file_sha256="6" * 64,
                upstream_commit=render_cache.S4_UPSTREAM_COMMIT,
                starts=starts,
                expected_shape=tokens.shape,
            )
            self.assertIsNotNone(candidate)
            replacement_sha = "8" * 64
            receipt_path = encoder.archive_superseded_legacy_token(
                root,
                sid,
                candidate,
                replacement_token_sha256=replacement_sha,
                replacement_image_sha256="7" * 64,
            )
            archived = json.loads(receipt_path.read_text())
            self.assertEqual(archived["status"], "superseded_pending")
            np.testing.assert_array_equal(
                np.load(receipt_path.with_suffix(".npy"), allow_pickle=False),
                tokens,
            )
            np.testing.assert_array_equal(
                np.load(token_path, allow_pickle=False), tokens
            )
            encoder.mark_superseded_legacy_token(
                receipt_path,
                replacement_token_sha256=replacement_sha,
                replacement_image_sha256="7" * 64,
            )
            archived = json.loads(receipt_path.read_text())
            self.assertEqual(archived["status"], "superseded")
            self.assertEqual(
                archived["superseded_by_token_sha256"], replacement_sha
            )

    def test_column_average_matches_row_mean_contract(self):
        patch = np.arange(2 * 225 * 896, dtype=np.float32).reshape(2, 225, 896)
        actual = encoder.column_average_layer12(patch)
        expected = patch.reshape(2, 15, 15, 896).mean(axis=1)
        self.assertEqual(actual.shape, (2, 15, 896))
        np.testing.assert_array_equal(actual, expected)

    def test_rank_logits_match_p5_average_tie_formula(self):
        from scipy.stats import rankdata

        starts = np.asarray([0, 60, 120], dtype=np.int64)
        score = np.tile(np.arange(360, dtype=np.float32), 1)
        actual = data.point_scores_to_column_rank_logits(score, starts)
        columns = np.stack([
            score.astype(np.float64)[start:start + 240].reshape(15, 16).max(axis=1)
            for start in starts
        ])
        ranks = np.stack(
            [rankdata(columns[:, col], method="average") - 1
             for col in range(15)],
            axis=1,
        )
        p = (ranks + 0.5) / len(starts)
        expected = np.log(p / (1.0 - p)).astype(np.float32)
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(np.isfinite(actual).all())

    def test_column_score_rejects_incomplete_window(self):
        with self.assertRaises(data.P2InputError):
            data.point_scores_to_column_rank_logits(
                np.zeros(239, dtype=np.float32), np.asarray([0])
            )

    def test_scaler_is_fit_only_from_explicit_training_ids(self):
        context = {
            "train-a": np.arange(6, dtype=np.float32),
            "train-b": np.arange(6, dtype=np.float32) + 2,
            "held-out": np.full(6, 1e6, dtype=np.float32),
        }
        scaler = data.SequenceStatsScaler.fit(["train-a", "train-b"], context)
        np.testing.assert_array_equal(scaler.mean, np.arange(6, dtype=np.float32) + 1)
        self.assertEqual(set(scaler.fit_ids), {"train-a", "train-b"})
        self.assertEqual(scaler.receipt()["fit_scope"], "outer training partition only")

    def test_a1_grid_context_definition_and_receipt_binding(self):
        starts = np.asarray([0, 60, 120], dtype=np.int64)
        first_score = np.linspace(-2.0, 3.0, 360, dtype=np.float32)
        second_score = np.square(np.linspace(-1.0, 1.0, 360)).astype(np.float32)
        first_grid = data.point_scores_to_grid_max(first_score, starts)
        second_grid = data.point_scores_to_grid_max(second_score, starts)
        actual = data.grid_context_stats([first_grid, second_grid])
        expected = []
        for grid in (first_grid, second_grid):
            x = grid.astype(np.float64).reshape(-1)
            mean = x.mean()
            std = x.std(ddof=0)
            skew = np.mean(((x - mean) / std) ** 3) if std > 0 else 0.0
            expected.extend((mean, std, skew))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
        self.assertEqual(actual.shape, (6,))

        scopes = {
            "fold_1": {"a": actual, "b": actual + 1},
            "final": {"a": actual, "b": actual + 2},
        }
        receipt = data.make_context_stats_receipt(
            scopes,
            expected_ids=["a", "b"],
            phase1_result_sha256="phase1-sha",
        )
        self.assertEqual(
            receipt["a1_commit_sha"], data.CONTEXT_A1_COMMIT_SHA
        )
        self.assertEqual(receipt["feature_dim"], 6)
        data.require_context_stats_receipt(
            receipt,
            expected_ids=["a", "b"],
            context_stats_by_scope=scopes,
            expected_phase1_result_sha256="phase1-sha",
        )
        stale = dict(receipt, a1_commit_sha="0" * 40)
        with self.assertRaises(data.ContextStatsSpecificationError):
            data.require_context_stats_receipt(
                stale,
                expected_ids=["a", "b"],
                context_stats_by_scope=scopes,
                expected_phase1_result_sha256="phase1-sha",
            )
        with self.assertRaises(data.P2InputError):
            data.require_context_stats_receipt(
                receipt,
                expected_ids=["a", "b"],
                context_stats_by_scope={
                    **scopes,
                    "fold_1": {"a": actual + 0.01, "b": actual + 1},
                },
                expected_phase1_result_sha256="phase1-sha",
            )
        with self.assertRaises(data.P2InputError):
            data.require_context_stats_receipt(
                receipt,
                expected_ids=["a", "b"],
                context_stats_by_scope=scopes,
                expected_phase1_result_sha256="different-phase1-sha",
            )

    def test_slot_lock_uses_only_6_to_9_and_releases_only_own_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ledger = root / "stage4_ledger.jsonl"
            ledger.write_text("")
            proof = {
                "source": "receipt",
                "status": "complete",
                "n_completed_ids": 589,
                "sha256": "receipt-sha",
                "ids_sha256": "ids-sha",
            }
            with mock.patch.object(
                encoder,
                "active_fraction_report",
                return_value={"allowed": True},
            ):
                lock = encoder.acquire_p2_slot(
                    ledger,
                    6,
                    run_id="synthetic-run",
                    memory_fraction=0.1,
                    max_runtime_seconds=60,
                    phase1_completion_proof=proof,
                )
            self.assertTrue((lock / "owner.json").is_file())
            measured = encoder.update_p2_slot_observed_fraction(
                ledger,
                6,
                run_id="synthetic-run",
                observed_fraction=0.0125,
                memory_cap_fraction=0.1,
            )
            owner = __import__("json").loads((lock / "owner.json").read_text())
            self.assertEqual(measured, 0.0125)
            self.assertEqual(owner["memory_fraction"], 0.0125)
            self.assertEqual(owner["memory_cap_fraction"], 0.1)
            self.assertEqual(
                owner["memory_fraction_source"],
                "max_cuda_reserved_or_nvidia_smi_process_peak_fraction",
            )
            self.assertTrue(encoder.release_p2_slot(lock, run_id="synthetic-run"))
            self.assertFalse(lock.exists())
            with self.assertRaises(ValueError):
                encoder.acquire_p2_slot(
                    ledger,
                    5,
                    run_id="not-allowed",
                    memory_fraction=0.1,
                    max_runtime_seconds=60,
                    phase1_completion_proof=proof,
                )
            foreign = root / "gpu_slot7.lock"
            foreign.mkdir()
            (foreign / "owner.json").write_text(
                '{"agent":"S6_E1","pid":1,"run_id":"other","slot":7}'
            )
            self.assertFalse(
                encoder.release_p2_slot(foreign, run_id="synthetic-run")
            )
            self.assertTrue((foreign / "owner.json").is_file())

    def test_gpu_memory_read_uses_nvidia_smi_process_bytes(self):
        with mock.patch.object(
            encoder.subprocess,
            "check_output",
            return_value="123, 42\n456, 128\n",
        ):
            self.assertEqual(
                encoder.gpu_process_memory_bytes(123), 42 * (1 << 20)
            )
            self.assertIsNone(encoder.gpu_process_memory_bytes(789))

    def test_gpu_fraction_gate_accepts_exact_decimal_limit(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = Path(temp) / "stage4_ledger.jsonl"
            pids = [1001, 1002, 1003, 1004, 1005, 1006]
            fractions = [0.05, 0.25, 0.25, 0.25, 0.05, 0.05]
            for slot, (pid, fraction) in enumerate(zip(pids, fractions)):
                lock = Path(temp) / f"gpu_slot{slot}.lock"
                lock.mkdir()
                (lock / "owner.json").write_text(__import__("json").dumps({
                    "host": encoder.socket.gethostname(),
                    "pid": pid,
                    "slot": slot,
                    "memory_fraction": fraction,
                }))
            with mock.patch.object(encoder, "gpu_pids", return_value=set(pids)), \
                 mock.patch.object(encoder, "_pid_running", return_value=True):
                exact = encoder.active_fraction_report(
                    ledger, requested_fraction=0.05
                )
                over = encoder.active_fraction_report(
                    ledger, requested_fraction=0.05001
                )
        self.assertEqual(exact["existing_fraction_sum"], 0.9)
        self.assertEqual(exact["projected_fraction_sum"], 0.95)
        self.assertTrue(exact["allowed"])
        self.assertFalse(over["allowed"])

    def test_encode_schedule_requires_full_phase1_completion_proof(self):
        self.assertEqual(encoder.DEFAULT_MEMORY_CAP_FRACTION, 0.05)
        with mock.patch.object(encoder, "free_available_gib", return_value=75), \
             mock.patch.object(
                 encoder,
                 "active_fraction_report",
                 return_value={"allowed": True},
             ):
            with self.assertRaisesRegex(RuntimeError, "schedule is closed"):
                encoder.check_runtime_resources(
                    central_ledger=Path("/unused/stage4_ledger.jsonl"),
                    requested_fraction=0.05,
                    starting=True,
                )
            with mock.patch.object(
                encoder, "assert_a2_lab2_host", return_value="uscc-lab"
            ):
                a2_gate = encoder.check_runtime_resources(
                    central_ledger=Path("/unused/stage4_ledger.jsonl"),
                    requested_fraction=0.05,
                    starting=True,
                    a2_lab2_authorized=True,
                )
            proof = {
                "source": "receipt",
                "status": "complete",
                "n_completed_ids": 589,
                "sha256": "receipt-sha",
                "ids_sha256": "ids-sha",
            }
            gate = encoder.check_runtime_resources(
                central_ledger=Path("/unused/stage4_ledger.jsonl"),
                requested_fraction=0.05,
                starting=True,
                phase1_completion_proof=proof,
            )
        self.assertTrue(gate["schedule_ready"])
        self.assertEqual(gate["phase1_completion_proof"], proof)
        self.assertTrue(a2_gate["schedule_ready"])
        self.assertTrue(a2_gate["a2_lab2_authorized"])
        self.assertIsNone(a2_gate["phase1_completion_proof"])
        with mock.patch.object(encoder, "free_available_gib", return_value=75), \
             mock.patch.object(
                 encoder,
                 "active_fraction_report",
                 return_value={"allowed": False, "projected_fraction_sum": 1.0},
             ):
            with self.assertRaisesRegex(RuntimeError, "stop or pause"):
                encoder.check_runtime_resources(
                    central_ledger=Path("/unused/stage4_ledger.jsonl"),
                    requested_fraction=0.01,
                    starting=False,
                )

    def test_workflow_log_requires_all_shards_and_successful_terminal_marker(self):
        ids = [f"id-{index:03d}" for index in range(589)]
        controller_final = {
            "status": "complete",
            "n_eligible_ids": 589,
            "n_completed_shards": 6,
            "completed_shards": [0, 1, 2, 3, 4, 5],
            "pending_shards": [],
            "failures": [],
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            older = root / "full_pool_workflow_old.log"
            latest = root / "full_pool_workflow_latest.log"
            success = (
                "===== START encode 2026-12-11T00:00:00Z =====\n"
                f"controller_final={__import__('json').dumps(controller_final)}\n"
                "===== END encode exit_code=0 result_status=complete =====\n"
            )
            older.write_text(success)
            stopped = dict(controller_final, status="stopped", n_completed_shards=2,
                           completed_shards=[0, 1], pending_shards=[2, 3, 4, 5])
            latest.write_text(
                "===== START encode 2026-12-11T01:00:00Z =====\n"
                f"controller_final={__import__('json').dumps(stopped)}\n"
                "===== END encode exit_code=40 result_status=stopped =====\n"
            )
            self.assertIsNone(
                encoder.find_phase1_complete_workflow_log(root, expected_ids=ids)
            )

            latest.write_text(success)
            proof = encoder.find_phase1_complete_workflow_log(
                root, expected_ids=ids
            )
            self.assertTrue(encoder.is_valid_phase1_completion_proof(proof))
            self.assertEqual(proof["source"], "workflow_log")
            self.assertEqual(proof["n_completed_shards"], 6)

    def test_a2_host_gate_is_restricted_to_lab2(self):
        self.assertEqual(
            encoder.assert_a2_lab2_host("USCC-Lab"),
            "uscc-lab",
        )
        with self.assertRaisesRegex(RuntimeError, "authorized only"):
            encoder.assert_a2_lab2_host("spark-3994")

    def test_a2_full_pool_requires_a_passing_three_id_parity_receipt(self):
        ids = ["eligible-1", "eligible-2", "eligible-3"]
        receipt = {
            "schema": encoder.A2_PARITY_RECEIPT_SCHEMA,
            "status": "pass",
            "host": "USCC-Lab",
            "s4_artifact_manifest_sha256":
                encoder.common.S4_ARTIFACT_MANIFEST_SHA256,
            "n_ids": 3,
            "tolerance_relative_l2": 1e-3,
            "comparisons": [
                {
                    "id": sid,
                    "relative_l2_error": 2e-4,
                    "tolerance": 1e-3,
                    "pass": True,
                }
                for sid in ids
            ],
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "parity.json"
            path.write_text(__import__("json").dumps(receipt), encoding="utf-8")
            with mock.patch.object(
                encoder, "assert_a2_lab2_host", return_value="uscc-lab"
            ):
                result = encoder.validate_a2_parity_receipt(
                    path, expected_ids=ids + ["eligible-4"]
                )
                self.assertEqual(result["ids"], ids)
                self.assertEqual(len(result["sha256"]), 64)
                receipt["comparisons"][0]["pass"] = False
                path.write_text(
                    __import__("json").dumps(receipt), encoding="utf-8"
                )
                with self.assertRaisesRegex(ValueError, "failed"):
                    encoder.validate_a2_parity_receipt(
                        path, expected_ids=ids + ["eligible-4"]
                    )

    def test_source_hashes_are_loaded_from_manifest_sha_columns(self):
        sid = "series-1"
        raw_sha = "a" * 64
        normalized_sha = "b" * 64
        with tempfile.TemporaryDirectory() as temp:
            manifest = Path(temp) / "manifest.csv"
            manifest.write_text(
                "id,sha256,z_sha256,source_file\n"
                f"{sid},{raw_sha},{normalized_sha},series-1.csv\n",
                encoding="utf-8",
            )
            hashes = encoder.load_manifest_series_hashes(
                manifest, expected_ids=[sid]
            )
        row = {
            "_source_series_sha256": hashes[sid]["sha256"],
            "_source_z_sha256": hashes[sid]["z_sha256"],
        }
        record = {
            "sha256": np.asarray(raw_sha),
            "z_sha256": np.asarray(normalized_sha),
        }
        self.assertEqual(
            encoder.validate_input_series_hashes(record, row, series_id=sid),
            (raw_sha, normalized_sha),
        )
        self.assertEqual(hashes[sid]["source_file"], "series-1.csv")
        with self.assertRaisesRegex(ValueError, "raw-series SHA"):
            encoder.validate_input_series_hashes(
                dict(record, sha256=np.asarray("c" * 64)),
                row,
                series_id=sid,
            )

    def test_arm64_png_render_cache_roundtrips_with_bound_provenance(self):
        sid = "series-cache"
        raw_sha = "a" * 64
        normalized_sha = "b" * 64
        code_sha = "c" * 64
        rgb = np.full((2, 240, 240, 3), 255, dtype=np.uint8)
        rgb[:, 30:33, 20:220] = 0
        rgb[1, 70:74, 40:150] = 127
        images = np.moveaxis(
            rgb.astype(np.float32) / np.float32(255.0), -1, 1
        )
        image_sha = render_cache.array_sha256(images)
        provenance = {
            "render_method": "pinned_harness_render_views",
            "renderer_program_sha256": "d" * 64,
        }
        with tempfile.TemporaryDirectory() as temp:
            cache_dir = Path(temp) / "cache"
            with (
                mock.patch.object(
                    render_cache.socket, "gethostname",
                    return_value=render_cache.CACHE_HOST,
                ),
                mock.patch.object(
                    render_cache.platform, "machine",
                    return_value=render_cache.CACHE_ARCH,
                ),
            ):
                metadata = render_cache.write_render_cache(
                    cache_dir,
                    sid,
                    images,
                    expected_image_sha256=image_sha,
                    raw_series_sha256=raw_sha,
                    normalized_series_sha256=normalized_sha,
                    s4_artifact_code_sha256=code_sha,
                    upstream_commit=render_cache.S4_UPSTREAM_COMMIT,
                    provenance=provenance,
                )
            loaded = render_cache.load_render_cache(
                cache_dir,
                sid,
                expected_image_sha256=image_sha,
                raw_series_sha256=raw_sha,
                normalized_series_sha256=normalized_sha,
                s4_artifact_code_sha256=code_sha,
                upstream_commit=render_cache.S4_UPSTREAM_COMMIT,
                n_views=2,
                scratch_dir=Path(temp) / "scratch",
            )
            self.assertIsNotNone(loaded)
            restored, restored_metadata = loaded
            np.testing.assert_array_equal(restored, images)
            self.assertEqual(
                restored_metadata["cache_file_sha256"],
                metadata["cache_file_sha256"],
            )
            self.assertEqual(restored_metadata["decoded_image_sha256"], image_sha)
            archive_path, _ = render_cache.render_cache_paths(cache_dir, sid)
            with zipfile.ZipFile(archive_path) as archive:
                expected_png_hashes = [
                    hashlib.sha256(archive.read(name)).hexdigest()
                    for name in archive.namelist()
                ]
            self.assertEqual(
                restored_metadata["png_bytes_sha256_by_view"],
                expected_png_hashes,
            )
            self.assertEqual(
                restored_metadata["png_bytes_sha256"],
                hashlib.sha256("".join(expected_png_hashes).encode("ascii")).hexdigest(),
            )
            with self.assertRaisesRegex(ValueError, "raw_series_sha256"):
                render_cache.load_render_cache(
                    cache_dir,
                    sid,
                    expected_image_sha256=image_sha,
                    raw_series_sha256="e" * 64,
                    normalized_series_sha256=normalized_sha,
                    s4_artifact_code_sha256=code_sha,
                    upstream_commit=render_cache.S4_UPSTREAM_COMMIT,
                    n_views=2,
                    scratch_dir=Path(temp) / "scratch-bad",
                )

    def test_s4_cached_tokens_are_reduced_to_the_same_column_geometry(self):
        import verify_s7_p2_lab2_parity as parity

        tokens = np.arange(2 * 225 * 896, dtype=np.float32).reshape(
            2, 15, 15, 896
        )
        expected = encoder.column_average_layer12(
            tokens.reshape(2, 225, 896)
        )
        actual = parity._column_mean_from_s4(tokens)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.shape, (2, 15, 896))

    def test_phase1_receipt_must_attest_all_589_ids(self):
        ids = [f"id-{index:03d}" for index in range(589)]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "phase1.json"
            path.write_text(
                __import__("json").dumps({
                    "status": "PASS_ENCODED",
                    "n_ids": 589,
                    "ids_sha256": encoder.data_id_hash(ids),
                })
            )
            receipt = encoder.validate_phase1_complete_receipt(
                path, expected_ids=ids
            )
            self.assertEqual(receipt["n_completed_ids"], 589)
            path.write_text(
                __import__("json").dumps({
                    "status": "PASS_ENCODED",
                    "n_ids": 588,
                    "ids_sha256": encoder.data_id_hash(ids),
                })
            )
            with self.assertRaises(ValueError):
                encoder.validate_phase1_complete_receipt(
                    path, expected_ids=ids
                )


class NestedExpertContracts(unittest.TestCase):
    def setUp(self):
        self.records = synthetic_records()
        self.phase1 = make_phase1_result(self.records)
        self.tokens = synthetic_token_inputs(self.records)
        self.store = SyntheticPointStore(self.records)

    def test_fold_selection_is_the_train_only_p1_choice_for_all_ids(self):
        inputs, p1, b0 = data.build_nested_inputs(
            self.records,
            fold=1,
            phase1_result=self.phase1,
            point_score_store=self.store,
            token_inputs_by_id=self.tokens,
        )
        self.assertEqual(set(inputs), {row["id"] for row in self.records})
        self.assertTrue(all(item.expert_names == ("P1", "B0") for item in inputs.values()))
        self.assertEqual(len(p1), len(b0))
        self.assertTrue(
            all(
                selection == {"R": "R1a", "T": None, "H": None}
                for _, selection in self.store.selected_calls
            )
        )
        for item in inputs.values():
            self.assertFalse(
                np.array_equal(item.sequence_stats[:3], item.sequence_stats[3:])
            )

    def test_b0_selected_fold_keeps_two_identical_fixed_expert_slots(self):
        inputs, p1_scores, b0_scores = data.build_nested_inputs(
            self.records,
            fold=2,
            phase1_result=self.phase1,
            point_score_store=self.store,
            token_inputs_by_id=self.tokens,
        )
        self.assertTrue(all(item.expert_names == ("P1", "B0") for item in inputs.values()))
        self.assertTrue(all(item.expert_logits.shape[-1] == 2 for item in inputs.values()))
        for sid, item in inputs.items():
            np.testing.assert_array_equal(p1_scores[sid], b0_scores[sid])
            np.testing.assert_array_equal(item.expert_logits[..., 0], item.expert_logits[..., 1])
            np.testing.assert_array_equal(item.sequence_stats[:3], item.sequence_stats[3:])

        b0_final = copy.deepcopy(self.phase1)
        b0_final["final"]["selected"] = {"R": None, "T": None, "H": None}
        final_inputs, _, _ = data.build_final_inputs(
            self.records,
            phase1_result=b0_final,
            point_score_store=self.store,
            token_inputs_by_id=self.tokens,
        )
        for item in final_inputs.values():
            self.assertEqual(item.expert_names, ("P1", "B0"))
            np.testing.assert_array_equal(item.expert_logits[..., 0], item.expert_logits[..., 1])
            np.testing.assert_array_equal(item.sequence_stats[:3], item.sequence_stats[3:])

    def test_phase1_wrong_oof_fold_is_rejected(self):
        broken = copy.deepcopy(self.phase1)
        broken["outer"]["oof"][0]["fold"] = 99
        with self.assertRaises(data.P2InputError):
            data.validate_phase1_oof(broken, self.records)

    def test_real_training_entrypoints_require_the_complete_589_token_receipt(self):
        labels = {
            row["id"]: np.tile(np.asarray([0, 0, 1, 0], dtype=np.uint8), 90)
            for row in self.records
        }

        def forbidden_trainer(**_kwargs):
            raise AssertionError("training must not start without the token receipt")

        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "complete 589-ID token receipt"):
                pipeline.run_nested_training(
                    records=self.records,
                    phase1_result=self.phase1,
                    point_score_store=self.store,
                    token_inputs_by_id=self.tokens,
                    labels_by_id=labels,
                    phase1_result_sha256="a" * 64,
                    device="cpu",
                    output_dir=Path(temp) / "nested",
                    train_one=forbidden_trainer,
                )
            with self.assertRaisesRegex(ValueError, "complete 589-ID token receipt"):
                pipeline.train_final_models(
                    records=self.records,
                    phase1_result=self.phase1,
                    point_score_store=self.store,
                    token_inputs_by_id=self.tokens,
                    labels_by_id=labels,
                    phase1_result_sha256="a" * 64,
                    device="cpu",
                    output_dir=Path(temp) / "final",
                    train_one=forbidden_trainer,
                )
            formal_records = [{"id": f"cohort-{index:03d}"} for index in range(589)]
            with self.assertRaisesRegex(ValueError, "bypass is forbidden"):
                pipeline.run_nested_training(
                    records=formal_records,
                    phase1_result={},
                    point_score_store=None,
                    token_inputs_by_id={},
                    labels_by_id={},
                    allow_synthetic_context=True,
                    device="cpu",
                    output_dir=Path(temp) / "synthetic-bypass-nested",
                    train_one=forbidden_trainer,
                )
            with self.assertRaisesRegex(ValueError, "bypass is forbidden"):
                pipeline.train_final_models(
                    records=formal_records,
                    phase1_result={},
                    point_score_store=None,
                    token_inputs_by_id={},
                    labels_by_id={},
                    allow_synthetic_context=True,
                    device="cpu",
                    output_dir=Path(temp) / "synthetic-bypass-final",
                    train_one=forbidden_trainer,
                )


class DecisionContracts(unittest.TestCase):
    def test_decision_thresholds(self):
        strata = {
            "UCR": {
                "delta": -0.01, "ci95_low": -0.04, "ci95_high": 0.02,
                "n_series": 10, "n_groups": 3,
            },
            "TSB-MULTI": {
                "delta": 0.01, "ci95_low": -0.02, "ci95_high": 0.04,
                "n_series": 10, "n_groups": 3,
            },
            "TSB-SINGLE": {
                "delta": 0.00, "ci95_low": -0.03, "ci95_high": 0.03,
                "n_series": 10, "n_groups": 3,
            },
        }
        self.assertEqual(
            ev.classify_p2_effect(
                {
                    "delta": 0.025, "ci95_low": 0.005, "ci95_high": 0.04,
                    "n_series": 30, "n_groups": 7,
                },
                strata,
            ),
            "READOUT_EFFECTIVE",
        )
        self.assertEqual(
            ev.classify_p2_effect(
                {
                    "delta": 0.01, "ci95_low": 0.001, "ci95_high": 0.04,
                    "n_series": 30, "n_groups": 7,
                },
                strata,
            ),
            "READOUT_POSITIVE_SMALL",
        )
        harmful = copy.deepcopy(strata)
        harmful["UCR"].update(
            delta=-0.06, ci95_low=-0.08, ci95_high=-0.051
        )
        self.assertEqual(
            ev.classify_p2_effect(
                {
                    "delta": 0.02, "ci95_low": 0.001, "ci95_high": 0.03,
                    "n_series": 30, "n_groups": 7,
                },
                harmful,
            ),
            "READOUT_HARMFUL",
        )
        harm_first = copy.deepcopy(strata)
        harm_first["UCR"] = {
            "delta": -0.06, "ci95_low": -0.08, "ci95_high": -0.051,
            "n_series": 10, "n_groups": 3,
        }
        self.assertEqual(
            ev.classify_p2_effect(
                {
                    "delta": 0.01, "ci95_low": 0.001, "ci95_high": 0.03,
                    "n_series": 30, "n_groups": 7,
                },
                harm_first,
            ),
            "READOUT_HARMFUL",
        )


class EvaluationContracts(unittest.TestCase):
    class FakeOfficialMetrics:
        @staticmethod
        def evaluate_one(row, label, raw_x, scores):
            rows = []
            prevalence = float(np.mean(label))
            for method, values in scores.items():
                mean = float(np.mean(values))
                for metric, value in (
                    ("VUS-PR", 0.5 + 0.1 * mean + prevalence),
                    ("AUC-PR", 0.4 + 0.1 * mean + prevalence),
                ):
                    rows.append({
                        "id": row.id,
                        "method": method,
                        "metric": metric,
                        "value": value,
                        "scope": "whole_series",
                    })
            return rows

    def test_synthetic_official_eval_summary_and_report(self):
        records = synthetic_records()
        ids = [row["id"] for row in records]
        labels = {}
        raw_x = {}
        for index, sid in enumerate(ids):
            label = np.zeros(360, dtype=np.uint8)
            label[100 + index:140 + index] = 1
            labels[sid] = label
            raw_x[sid] = np.linspace(0.0, 1.0, 360, dtype=np.float64)
        scores = {
            method: {
                sid: np.linspace(
                    0.0,
                    1.0 + (0.2 if method == "P2" else 0.0),
                    360,
                    dtype=np.float32,
                )
                for sid in ids
            }
            for method in ("P2", "APP", "gate-only", "P1", "B0")
        }
        gates = {
            "P2": {
                sid: np.asarray([0.2, 0.3, 0.5], dtype=np.float32)
                for sid in ids
            },
            "gate-only": {
                sid: np.asarray([0.4, 0.6], dtype=np.float32)
                for sid in ids
            },
        }
        expert_names = {sid: ["P1", "B0"] for sid in ids}
        result = ev.summarize_oof(
            scores_by_method=scores,
            labels_by_id=labels,
            raw_x_by_id=raw_x,
            records=records,
            s4_metrics=self.FakeOfficialMetrics,
            gates_by_mode=gates,
            expert_names_by_id=expert_names,
            seed_scores_by_mode={"P2": {20261208: scores["P2"]}},
            identical_expert_slots_by_id={sid: False for sid in ids},
        )
        self.assertEqual(result["schema"], "s7-p2-oof-evaluation-v1")
        self.assertEqual(result["primary_P2_minus_P1"]["overall"]["n_groups"], 5)
        self.assertEqual(
            set(result["required_P2_contrasts"]),
            {"P2_minus_B0", "P2_minus_APP", "P2_minus_gate-only"},
        )
        for contrast in result["required_P2_contrasts"].values():
            self.assertIn("ci95_low", contrast["overall"])
            self.assertIn("ci95_high", contrast["overall"])
        self.assertIn("P2", result["candidate_budget_p1"])
        self.assertIn("APP", result["method_performance"])
        self.assertIn("20261208", result["per_seed_metrics"]["P2"])
        with tempfile.TemporaryDirectory() as temp:
            written = ev.write_evaluation_result(result, Path(temp))
            self.assertTrue(Path(written["json"]).is_file())
            self.assertTrue(Path(written["per_id_csv"]).is_file())

    def test_gate_weights_merge_identical_fixed_expert_slots(self):
        records = [{"id": "one", "group_id": "g1", "stratum": "UCR"}]
        result = ev.summarize_gate_weights(
            {
                "P2": {"one": np.asarray([0.2, 0.3, 0.5])},
                "gate-only": {"one": np.asarray([0.4, 0.6])},
            },
            records,
            {"one": ["P1", "B0"]},
            identical_expert_slots_by_id={"one": True},
        )
        self.assertIn("UCR:P1+B0 (merged identical experts)", result["P2"])
        self.assertAlmostEqual(
            result["P2"]["UCR:P1+B0 (merged identical experts)"]["mean"],
            0.5,
        )
        self.assertAlmostEqual(
            result["P2"]["UCR:APP"]["mean"],
            0.5,
        )
        self.assertAlmostEqual(
            result["gate-only"][
                "UCR:P1+B0 (merged identical experts)"
            ]["mean"],
            1.0,
        )

    def test_formal_evaluation_entry_rejects_invalid_decision_inputs(self):
        records = synthetic_records()
        ids = [row["id"] for row in records]
        labels = {}
        raw_x = {}
        scores = {
            method: {sid: np.linspace(0, 1, 360) for sid in ids}
            for method in ("P2", "APP", "gate-only", "P1", "B0")
        }
        for sid in ids:
            labels[sid] = np.zeros(360, dtype=np.uint8)
            labels[sid][100:140] = 1
            raw_x[sid] = np.linspace(0, 1, 360)

        original = ev.summarize_contrast
        cases = (
            ("nan estimate", lambda row: row["overall"].update(delta=float("nan"))),
            ("inf estimate", lambda row: row["overall"].update(delta=float("inf"))),
            ("nan CI endpoint", lambda row: row["overall"].update(ci95_low=float("nan"))),
            ("inf CI endpoint", lambda row: row["strata"]["UCR"].update(
                ci95_high=float("inf")
            )),
            ("missing stratum", lambda row: row["strata"].pop("TSB-SINGLE")),
            ("empty group", lambda row: row["strata"]["UCR"].update(n_groups=0)),
        )
        for name, corrupt in cases:
            def injected(**kwargs):
                result = original(**kwargs)
                if (
                    kwargs["left_method"] == "P2"
                    and kwargs["right_method"] == "P1"
                    and kwargs["metric"] == "VUS-PR"
                ):
                    corrupt(result)
                return result

            with self.subTest(name=name), mock.patch.object(
                ev, "summarize_contrast", side_effect=injected
            ):
                with self.assertRaises(ev.P2EvaluationError):
                    ev.summarize_oof(
                        scores_by_method=scores,
                        labels_by_id=labels,
                        raw_x_by_id=raw_x,
                        records=records,
                        s4_metrics=self.FakeOfficialMetrics,
                    )


class ModelAndNestedIsolationContracts(unittest.TestCase):
    @unittest.skipIf(torch is None, "PyTorch is unavailable in this environment")
    def test_all_model_modes_have_registered_shapes(self):
        self.assertEqual(model.CONTEXT_STATS_DIM, 6)
        self.assertEqual(model.SEQUENCE_CONTEXT_DIM, 38)
        for mode_name, n_fixed, expected_gate in (
            ("P2", 2, 3),
            ("gate-only", 2, 2),
        ):
            network = model.make_model(mode_name, n_fixed).eval()
            self.assertEqual(network.gate[0].in_features, 128 + 38)
            token = torch.randn(2, 15, 896)
            expert = torch.randn(2, 15, n_fixed)
            stats = torch.randn(2, 6)
            hidden = torch.randn(2, 128)
            logits, gate, _ = network(
                token, expert, stats, hidden, return_gate=True
            )
            self.assertEqual(tuple(logits.shape), (2, 15))
            self.assertEqual(tuple(gate.shape), (2, 15, expected_gate))
            torch.testing.assert_close(
                gate.sum(dim=-1), torch.ones(2, 15), atol=1e-6, rtol=0
            )
        app = model.make_model("APP", 1).eval()
        with torch.no_grad():
            self.assertEqual(tuple(app(torch.randn(2, 15, 896)).shape), (2, 240))

    @unittest.skipIf(torch is None, "PyTorch is unavailable in this environment")
    def test_cpu_synthetic_fit_and_oof_prediction(self):
        recipe = model.TrainingRecipe(
            epochs=1,
            batch_size=2,
            windows_per_group_per_epoch=2,
        )
        train_label = np.zeros(240, dtype=np.uint8)
        train_label[40:90] = 1
        input_by_id = {}
        for sid, offset in (("train", 0.0), ("heldout", 0.25)):
            input_by_id[sid] = data.P2SeriesInput(
                tokens=np.full((1, 15, 896), offset, dtype=np.float16),
                expert_logits=np.zeros((1, 15, 2), dtype=np.float32),
                starts=np.asarray([0], dtype=np.int64),
                length=240,
                sequence_stats=np.zeros(6, dtype=np.float32),
                token_sha256=f"synthetic-{sid}",
                expert_names=("P1", "B0"),
            )
        with mock.patch.object(
            torch.cuda,
            "is_available",
            return_value=False,
        ):
            for mode, gate_dim in (("P2", 3), ("APP", None), ("gate-only", 2)):
                probabilities, gates, receipt = model.train_predict_seed(
                    mode=mode,
                    seed=20261208,
                    train_records=[{"id": "train", "group_id": "g-train"}],
                    test_records=[{"id": "heldout", "group_id": "g-heldout"}],
                    train_labels={"train": train_label},
                    inputs_by_id=input_by_id,
                    transformed_context_by_id={
                        "train": np.zeros(6, dtype=np.float32),
                        "heldout": np.zeros(6, dtype=np.float32),
                    },
                    recipe=recipe,
                    device="cpu",
                )
                self.assertEqual(set(probabilities), {"heldout"})
                self.assertEqual(probabilities["heldout"].shape, (240,))
                self.assertTrue(np.isfinite(probabilities["heldout"]).all())
                self.assertTrue(np.all((probabilities["heldout"] >= 0) & (
                    probabilities["heldout"] <= 1
                )))
                if gate_dim is None:
                    self.assertEqual(gates, {})
                else:
                    self.assertEqual(gates["heldout"].shape, (gate_dim,))
                    np.testing.assert_allclose(
                        gates["heldout"].sum(), 1.0, atol=1e-6
                    )
                self.assertEqual(receipt["status"], "PASS_TRAINED")
                self.assertEqual(receipt["train_ids"], ["train"])
                self.assertEqual(receipt["test_ids"], ["heldout"])

    def test_outer_test_labels_do_not_reach_that_fold_trainer(self):
        records = synthetic_records()
        phase1 = make_phase1_result(records)
        token_inputs = synthetic_token_inputs(records)
        folds = s7.make_outer_folds(records)
        fold1_test = set(folds[1])
        original_labels = {
            row["id"]: np.tile(
                np.asarray([0, 0, 1, 0], dtype=np.uint8), 90
            )
            for row in records
        }
        changed_labels = {sid: value.copy() for sid, value in original_labels.items()}
        for sid in fold1_test:
            changed_labels[sid][:] = 1 - changed_labels[sid]
        observed_training_rows = []

        def fake_train(**kwargs):
            train_ids = [row["id"] for row in kwargs["train_records"]]
            test_ids = [row["id"] for row in kwargs["test_records"]]
            self.assertEqual(set(kwargs["train_labels"]), set(train_ids))
            self.assertFalse(set(test_ids) & set(kwargs["train_labels"]))
            observed_training_rows.append((set(train_ids), set(test_ids)))
            influence = float(np.mean([
                kwargs["train_labels"][sid].mean() for sid in train_ids
            ]))
            mode_offset = {
                "P2": 0.03,
                "APP": 0.02,
                "gate-only": 0.01,
            }[kwargs["mode"]]
            scores = {
                sid: np.full(
                    kwargs["inputs_by_id"][sid].length,
                    0.4 + mode_offset + 0.01 * influence,
                    dtype=np.float32,
                )
                for sid in test_ids
            }
            gates = {
                sid: np.full(
                    kwargs["inputs_by_id"][sid].expert_logits.shape[-1]
                    + (1 if kwargs["mode"] == "P2" else 0),
                    1.0 / (
                        kwargs["inputs_by_id"][sid].expert_logits.shape[-1]
                        + (1 if kwargs["mode"] == "P2" else 0)
                    ),
                    dtype=np.float32,
                )
                for sid in test_ids
            }
            return scores, gates, {
                "status": "PASS_TRAINED",
                "mode": kwargs["mode"],
                "seed": kwargs["seed"],
                "train_ids": train_ids,
                "test_ids": test_ids,
            }

        with tempfile.TemporaryDirectory() as temp:
            first = pipeline.run_nested_training(
                records=records,
                phase1_result=phase1,
                point_score_store=SyntheticPointStore(records),
                token_inputs_by_id=token_inputs,
                labels_by_id=original_labels,
                seeds=(17,),
                modes=("P2", "APP", "gate-only"),
                device="cpu",
                output_dir=Path(temp) / "first",
                train_one=fake_train,
                allow_synthetic_context=True,
            )
            second = pipeline.run_nested_training(
                records=records,
                phase1_result=phase1,
                point_score_store=SyntheticPointStore(records),
                token_inputs_by_id=token_inputs,
                labels_by_id=changed_labels,
                seeds=(17,),
                modes=("P2", "APP", "gate-only"),
                device="cpu",
                output_dir=Path(temp) / "second",
                train_one=fake_train,
                allow_synthetic_context=True,
            )
            score_methods = {
                **first["scores_by_mode"],
                "P1": first["baseline_scores"]["P1"],
                "B0": first["baseline_scores"]["B0"],
            }
            raw_x = {
                row["id"]: np.linspace(0.0, 1.0, row["T"], dtype=np.float64)
                for row in records
            }
            evaluated = ev.summarize_oof(
                scores_by_method=score_methods,
                labels_by_id=original_labels,
                raw_x_by_id=raw_x,
                records=records,
                s4_metrics=EvaluationContracts.FakeOfficialMetrics,
                gates_by_mode=first["gates_by_mode"],
                expert_names_by_id=first["expert_names_by_id"],
                identical_expert_slots_by_id=first[
                    "identical_expert_slots_by_id"
                ],
            )
            evaluation_files = ev.write_evaluation_result(
                evaluated, Path(temp) / "evaluation"
            )
            self.assertEqual(evaluated["cohort_n"], len(records))
            self.assertTrue(Path(evaluation_files["json"]).is_file())
            self.assertEqual(
                first["receipt"]["context_receipt"]["a1_commit_sha"],
                data.CONTEXT_A1_COMMIT_SHA,
            )
            final_receipt = pipeline.train_final_models(
                records=records,
                phase1_result=phase1,
                point_score_store=SyntheticPointStore(records),
                token_inputs_by_id=token_inputs,
                labels_by_id=original_labels,
                phase1_result_sha256="synthetic-phase1-sha",
                seeds=(17,),
                modes=("P2",),
                device="cpu",
                output_dir=Path(temp) / "final",
                train_one=fake_train,
                allow_synthetic_context=True,
            )
            self.assertEqual(
                final_receipt["context_receipt"]["a1_commit_sha"],
                data.CONTEXT_A1_COMMIT_SHA,
            )
            self.assertEqual(
                final_receipt["context_receipt"]["phase1_result_sha256"],
                "synthetic-phase1-sha",
            )
        for sid in fold1_test:
            np.testing.assert_array_equal(
                first["scores_by_mode"]["P2"][sid],
                second["scores_by_mode"]["P2"][sid],
            )
        self.assertEqual(len(observed_training_rows), 31)

    def test_phase1_selection_to_p2_is_invariant_to_outer_fold_label_permutation(self):
        records = synthetic_records()
        folds = s7.make_outer_folds(records)
        target_fold = 4
        target_test_ids = set(map(str, folds[target_fold]))
        labels = {}
        for index, row in enumerate(records):
            label = np.zeros(360, dtype=np.uint8)
            start = 20 + index * 17
            label[start:start + 45] = 1
            labels[str(row["id"])] = label
        permuted = {sid: values.copy() for sid, values in labels.items()}
        for sid in target_test_ids:
            permuted[sid] = np.roll(permuted[sid], 61)

        first_phase1 = make_label_selected_phase1_result(records, labels)
        second_phase1 = make_label_selected_phase1_result(records, permuted)
        first_choice = next(
            row["selected"] for row in first_phase1["outer"]["fold_audit"]
            if row["fold"] == target_fold
        )
        second_choice = next(
            row["selected"] for row in second_phase1["outer"]["fold_audit"]
            if row["fold"] == target_fold
        )
        self.assertEqual(first_choice, second_choice)

        tokens = synthetic_token_inputs(records)
        snapshots = {}
        stores = {}
        nested_results = {}

        def run_once(name, phase1_result, labels_by_id):
            store = SyntheticPointStore(records)
            stores[name] = store
            observed = []

            def fake_train(**kwargs):
                train_ids = sorted(str(row["id"]) for row in kwargs["train_records"])
                test_ids = sorted(str(row["id"]) for row in kwargs["test_records"])
                self.assertEqual(set(kwargs["train_labels"]), set(train_ids))
                self.assertFalse(set(test_ids) & set(kwargs["train_labels"]))
                target_snapshot = None
                if set(test_ids) == target_test_ids:
                    inputs = kwargs["inputs_by_id"]
                    target_snapshot = {
                        "train_ids": train_ids,
                        "test_ids": test_ids,
                        "train_labels": {
                            sid: np.asarray(kwargs["train_labels"][sid]).copy()
                            for sid in train_ids
                        },
                        "transformed_context": {
                            sid: np.asarray(value).copy()
                            for sid, value in kwargs[
                                "transformed_context_by_id"
                            ].items()
                        },
                        "inputs": {
                            sid: {
                                "tokens": np.asarray(item.tokens).copy(),
                                "expert_logits": np.asarray(
                                    item.expert_logits
                                ).copy(),
                                "starts": np.asarray(item.starts).copy(),
                                "sequence_stats": np.asarray(
                                    item.sequence_stats
                                ).copy(),
                            }
                            for sid, item in inputs.items()
                        },
                    }

                fingerprint = hashlib.sha256()
                for sid in train_ids:
                    fingerprint.update(sid.encode())
                    fingerprint.update(
                        np.ascontiguousarray(
                            kwargs["train_labels"][sid]
                        ).view(np.uint8)
                    )
                    item = kwargs["inputs_by_id"][sid]
                    for value in (
                        item.tokens,
                        item.expert_logits,
                        item.starts,
                        item.sequence_stats,
                        kwargs["transformed_context_by_id"][sid],
                    ):
                        fingerprint.update(
                            np.ascontiguousarray(value).view(np.uint8)
                        )
                checkpoint = Path(kwargs["checkpoint_path"])
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                checkpoint.write_bytes(fingerprint.digest())
                train_rate = float(np.mean([
                    np.asarray(kwargs["train_labels"][sid]).mean()
                    for sid in train_ids
                ]))
                probabilities = {
                    sid: (
                        np.linspace(0.0, 1.0, kwargs["inputs_by_id"][sid].length)
                        + train_rate * 0.01
                    ).astype(np.float32)
                    for sid in test_ids
                }
                n_experts = kwargs["inputs_by_id"][test_ids[0]].expert_logits.shape[-1]
                gates = {
                    sid: np.full(n_experts + 1, 1 / (n_experts + 1), np.float32)
                    for sid in test_ids
                }
                if target_snapshot is not None:
                    observed.append((
                        target_snapshot,
                        {
                            "checkpoint": checkpoint.read_bytes(),
                            "predictions": {
                                sid: values.copy()
                                for sid, values in probabilities.items()
                            },
                        },
                    ))
                return probabilities, gates, {
                    "status": "PASS_SYNTHETIC_ONLY",
                    "mode": kwargs["mode"],
                    "seed": kwargs["seed"],
                    "train_ids": train_ids,
                    "test_ids": test_ids,
                }

            result = pipeline.run_nested_training(
                records=records,
                phase1_result=phase1_result,
                point_score_store=store,
                token_inputs_by_id=tokens,
                labels_by_id=labels_by_id,
                seeds=(23,),
                modes=("P2",),
                device="cpu",
                output_dir=Path(temp_dir) / name,
                train_one=fake_train,
                allow_synthetic_context=True,
            )
            snapshots[name] = observed
            nested_results[name] = result

        with tempfile.TemporaryDirectory() as temp_dir:
            run_once("original", first_phase1, labels)
            run_once("permuted", second_phase1, permuted)
            first = nested_results["original"]
            second = nested_results["permuted"]

            # Each complete fold block applies one, and only one, Phase-1 choice
            # to every train and test ID (not the per-ID OOF choices from other folds).
            first_calls = stores["original"].selected_calls[
                (target_fold - 1) * len(records):target_fold * len(records)
            ]
            second_calls = stores["permuted"].selected_calls[
                (target_fold - 1) * len(records):target_fold * len(records)
            ]
            self.assertEqual(len(first_calls), len(records))
            self.assertEqual(len(second_calls), len(records))
            self.assertTrue(all(choice == first_choice for _, choice in first_calls))
            self.assertTrue(all(choice == second_choice for _, choice in second_calls))
            for result in (first, second):
                fold_receipt = next(
                    row for row in result["receipt"]["folds"]
                    if row["fold"] == target_fold
                )
                self.assertEqual(
                    fold_receipt["phase1_selection_applied_to_train_and_test"][
                        "selection"
                    ],
                    first_choice,
                )
                self.assertEqual(
                    fold_receipt["phase1_selection_applied_to_train_and_test"][
                        "input_ids_sha256"
                    ],
                    data.id_list_sha256([row["id"] for row in records]),
                )
            first_observed = snapshots["original"][0]
            second_observed = snapshots["permuted"][0]
            first_snapshot, first_artifacts = first_observed
            second_snapshot, second_artifacts = second_observed
            self.assertEqual(first_snapshot["train_ids"], second_snapshot["train_ids"])
            self.assertEqual(first_snapshot["test_ids"], second_snapshot["test_ids"])
            for sid in first_snapshot["inputs"]:
                for key in first_snapshot["inputs"][sid]:
                    np.testing.assert_array_equal(
                        first_snapshot["inputs"][sid][key],
                        second_snapshot["inputs"][sid][key],
                    )
                np.testing.assert_array_equal(
                    first_snapshot["transformed_context"][sid],
                    second_snapshot["transformed_context"][sid],
                )
            for sid in first_snapshot["train_ids"]:
                np.testing.assert_array_equal(
                    first_snapshot["train_labels"][sid],
                    second_snapshot["train_labels"][sid],
                )
            first_fold_receipt = next(
                row for row in first["receipt"]["folds"]
                if row["fold"] == target_fold
            )
            second_fold_receipt = next(
                row for row in second["receipt"]["folds"]
                if row["fold"] == target_fold
            )
            self.assertEqual(
                first_fold_receipt["context_scaler"],
                second_fold_receipt["context_scaler"],
            )
            self.assertEqual(first_artifacts["checkpoint"], second_artifacts["checkpoint"])
            for sid in target_test_ids:
                np.testing.assert_array_equal(
                    first_artifacts["predictions"][sid],
                    second_artifacts["predictions"][sid],
                )

            sid = sorted(target_test_ids)[0]

            class AlignmentMetrics:
                @staticmethod
                def evaluate_one(row, label, raw_x, scores):
                    active = np.asarray(label, dtype=bool)
                    return [
                        {
                            "id": row.id,
                            "method": method,
                            "metric": metric,
                            "value": float(np.mean(values[active]))
                            + (0.2 if metric == "VUS-PR" else 0.1),
                            "scope": "whole_series",
                        }
                        for method, values in scores.items()
                        for metric in ("VUS-PR", "AUC-PR")
                    ]

            test_record = [next(row for row in records if row["id"] == sid)]
            score_map = {
                "P2": {sid: first["scores_by_mode"]["P2"][sid]},
                "P1": {sid: first["baseline_scores"]["P1"][sid]},
                "B0": {sid: first["baseline_scores"]["B0"][sid]},
            }
            raw = {sid: np.linspace(0.0, 1.0, 360)}
            original_metrics = ev.official_metrics_by_id(
                records=test_record,
                scores_by_method=score_map,
                labels_by_id={sid: labels[sid]},
                raw_x_by_id=raw,
                s4_metrics=AlignmentMetrics,
            )
            permuted_metrics = ev.official_metrics_by_id(
                records=test_record,
                scores_by_method=score_map,
                labels_by_id={sid: permuted[sid]},
                raw_x_by_id=raw,
                s4_metrics=AlignmentMetrics,
            )
            self.assertNotEqual(
                original_metrics["P2"][sid]["VUS-PR"],
                permuted_metrics["P2"][sid]["VUS-PR"],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
