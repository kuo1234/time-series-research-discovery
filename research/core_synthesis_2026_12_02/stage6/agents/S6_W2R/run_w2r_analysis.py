#!/usr/bin/env python3
"""Score frozen W2-R OOF artifacts and apply preregistered R1–R4 analyses."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from w2r_analysis import (
    DEFERRED_ARMS,
    PREF_ARMS,
    PREF_CONDITIONS,
    calculate_pref_z,
    decide_w2r,
    evaluate_r1,
    evaluate_r2,
    evaluate_r3,
    evaluate_r4,
    group_bootstrap,
    nms_event_recall,
)
from w2r_data import (
    DiskBackedW2RStore,
    assert_rss_limit,
    build_selection_interventions,
    current_rss_bytes,
    cyclic_sequence_donors,
)
from w2r_inference import average_seed_probabilities
from w2r_model import CORE_ANALYSIS_ARMS, PRIMARY_TRAINING_ARMS
from w2r_preflight import event_intervals, load_label_array
from w2r_selection import (
    NATURAL_SHUFFLE_SEED,
    cross_sequence_shuffle_selection,
    natural_shuffle_permutation,
    natural_shuffle_selection,
    shuffle_marginal_diagnostics,
    slice_pair_selection,
)
from w2r_training import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    SEEDS,
    WEIGHT_DECAY,
    W2RFoldStandardizer,
    sample_group_epoch,
)
from w2r_resources import (
    MIN_FREE_GIB_TO_LAUNCH,
    free_available_gib,
    pause_if_critical,
    wait_for_launch_memory,
)

NMS_BUDGETS = (0.005, 0.01, 0.02, 0.05, 0.10)
P5_REFERENCE_R1 = {
    "difference": 0.0044,
    "ci_low_2_5": -0.003,
    "ci_high_97_5": 0.011,
    "contrast": "P5 RR - RR-shuffle VUS-PR",
}
MIN_AVAILABLE_GIB = MIN_FREE_GIB_TO_LAUNCH
MAX_RSS_GIB = None


def _available_gib() -> float:
    return float(free_available_gib())


def _sequence_key(name: str) -> str:
    return hashlib.sha256(str(name).encode("utf-8")).hexdigest()[:24]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def _selection_sha256(selection) -> str:
    digest = hashlib.sha256()
    for name in (
        "reference_indices",
        "reference_starts",
        "patch_indices",
        "distances",
        "delta_t",
        "mask",
    ):
        values = np.ascontiguousarray(getattr(selection, name))
        digest.update(name.encode("ascii"))
        digest.update(values.dtype.str.encode("ascii"))
        digest.update(json.dumps(values.shape, separators=(",", ":")).encode("ascii"))
        digest.update(values.view(np.uint8))
    return digest.hexdigest()


def _audit_store_provenance(
    store: DiskBackedW2RStore, pool: pd.DataFrame | None = None
) -> dict:
    index_path = store.root / "index.json"
    receipt_path = store.root.parent / "feature_store_receipt.json"
    if not index_path.is_file() or not receipt_path.is_file():
        raise FileNotFoundError("W2-R active feature-store index/receipt is missing")
    index = json.loads(index_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    if (
        index.get("status") != "PASS_FLOAT16_MEMMAP_STORE"
        or index.get("format") != "S6_W2R_PCW_TOKEN_MEMMAP_F16_V1"
        or index.get("token_dtype") != "float16"
        or receipt.get("status") != index.get("status")
        or receipt.get("token_dtype") != "float16"
        or receipt.get("root") != str(store.root.resolve())
    ):
        raise ValueError("W2-R active store is not the validated float16 variant")

    conversion_path = store.root.parent / "feature_store_fp16_conversion.json"
    if not conversion_path.is_file():
        raise FileNotFoundError("W2-R float16 conversion receipt is missing")
    conversion = json.loads(conversion_path.read_text())
    active_token_path = store.root / str(index.get("token_file", ""))
    source_token_path = store.root / str(index.get("source_float32_token_file", ""))
    source_index_path = store.root / "index.float32.json"
    source_receipt_path = store.root.parent / "feature_store_receipt.float32.json"
    if any(
        not path.is_file()
        for path in (
            active_token_path,
            source_token_path,
            source_index_path,
            source_receipt_path,
        )
    ):
        raise FileNotFoundError("W2-R float32/float16 store provenance chain is incomplete")

    active_index_sha256 = _sha256_file(index_path)
    active_receipt_sha256 = _sha256_file(receipt_path)
    conversion_sha256 = _sha256_file(conversion_path)
    source_index_sha256 = _sha256_file(source_index_path)
    source_receipt_sha256 = _sha256_file(source_receipt_path)
    source_index = json.loads(source_index_path.read_text())
    source_receipt = json.loads(source_receipt_path.read_text())
    active_token_sha256 = str(conversion.get("converted_token_file_sha256", ""))
    source_token_sha256 = str(conversion.get("source_float32_token_sha256", ""))
    if (
        source_index.get("status") != "PASS_FLOAT32_MEMMAP_STORE"
        or source_index.get("format") != "S6_W2R_PCW_TOKEN_MEMMAP_V1"
        or source_index.get("token_dtype") != "float32"
        or source_index.get("token_file", source_token_path.name)
        != source_token_path.name
        or source_receipt.get("status") != source_index.get("status")
        or source_receipt.get("token_dtype", "float32") != "float32"
        or source_receipt.get("root") != str(store.root.resolve())
        or source_receipt.get("token_file", source_token_path.name)
        != source_token_path.name
        or int(source_index.get("sequence_count", -1)) != 511
        or int(source_index.get("total_windows", -1))
        != int(index.get("total_windows", -2))
        or int(source_receipt.get("sequence_count", -1)) != 511
        or int(source_receipt.get("total_windows", -1))
        != int(source_index.get("total_windows", -2))
        or int(index.get("sequence_count", -1)) != 511
        or index.get("token_file") != receipt.get("token_file")
        or index.get("source_float32_token_file")
        != source_token_path.name
        or receipt.get("source_float32_token_file")
        != source_token_path.name
        or index.get("sequences") != source_index.get("sequences")
        or receipt.get("token_hash_receipts")
        != source_receipt.get("token_hash_receipts")
        or receipt.get("sequence_receipts")
        != source_receipt.get("sequence_receipts")
    ):
        raise ValueError("W2-R active store metadata differs from its float32 source")
    if (
        len(active_token_sha256) != 64
        or any(char not in "0123456789abcdef" for char in active_token_sha256)
        or len(source_token_sha256) != 64
        or any(char not in "0123456789abcdef" for char in source_token_sha256)
        or conversion.get("status") != "PASS_FLOAT16_TOKEN_STORE_CONVERSION"
        or conversion.get("active_status") != index.get("status")
        or conversion.get("converted_token_dtype") != "float16"
        or conversion.get("converted_token_file") != str(active_token_path)
        or conversion.get("source_token_file") != str(source_token_path)
        or int(conversion.get("sequence_count", -1)) != 511
        or int(conversion.get("total_windows", -1)) != int(index["total_windows"])
        or int(conversion.get("converted_token_file_bytes", -1))
        != active_token_path.stat().st_size
        or int(conversion.get("source_token_file_bytes", -1))
        != source_token_path.stat().st_size
        or conversion.get("converted_token_file_sha256") != active_token_sha256
        or conversion.get("source_float32_token_sha256") != source_token_sha256
        or conversion.get("index_sha256_before") != source_index_sha256
        or conversion.get("receipt_sha256_before") != source_receipt_sha256
        or index.get("source_float32_index_sha256") != source_index_sha256
        or index.get("source_float32_receipt_sha256") != source_receipt_sha256
        or receipt.get("source_float32_index_sha256") != source_index_sha256
        or receipt.get("source_float32_receipt_sha256") != source_receipt_sha256
        or int(receipt.get("total_windows", -1)) != int(index["total_windows"])
        or int(receipt.get("sequence_count", -1)) != 511
    ):
        raise ValueError("W2-R float32/float16 store hash chain failed closure")

    f32_hashes = index.get("stored_pcw_token_hash_receipts_float32", {})
    receipt_f32_hashes = receipt.get("stored_pcw_token_hash_receipts_float32", {})
    f16_hashes = index.get("stored_pcw_token_hash_receipts_float16", {})
    receipt_f16_hashes = receipt.get("stored_pcw_token_hash_receipts_float16", {})
    indexed_sequences = index.get("sequences", {})
    sequence_receipt_rows = receipt.get("sequence_receipts", [])
    sequence_receipts = {
        str(row.get("sequence")): row
        for row in sequence_receipt_rows
    }
    raw_token_hashes = receipt.get("token_hash_receipts", {})
    def valid_sha256(value: object) -> bool:
        return (
            isinstance(value, str)
            and len(value) == 64
            and all(char in "0123456789abcdef" for char in value)
        )
    if (
        len(f32_hashes) != 511
        or set(f32_hashes) != set(indexed_sequences)
        or f32_hashes != receipt_f32_hashes
        or len(f16_hashes) != 511
        or set(f16_hashes) != set(indexed_sequences)
        or f16_hashes != receipt_f16_hashes
        or len(indexed_sequences) != 511
        or int(index.get("sequence_count", -1)) != 511
        or len(sequence_receipt_rows) != 511
        or set(sequence_receipts) != set(indexed_sequences)
        or set(raw_token_hashes) != set(indexed_sequences)
        or any(not valid_sha256(value) for value in f32_hashes.values())
        or any(not valid_sha256(value) for value in f16_hashes.values())
        or any(not valid_sha256(value) for value in raw_token_hashes.values())
    ):
        raise ValueError("W2-R store per-sequence provenance inventory is incomplete")
    for name, index_row in indexed_sequences.items():
        sequence_receipt = sequence_receipts[name]
        if str(sequence_receipt.get("token_sha256")) != str(raw_token_hashes[name]):
            raise ValueError(f"{name}: raw-token receipt differs from store sequence receipt")
    if pool is not None:
        pool_by_sequence = {
            str(row.series): row for row in pool.itertuples(index=False)
        }
        if set(pool_by_sequence) != set(indexed_sequences):
            raise ValueError("W2-R store sequence inventory differs from frozen P5")
        for name, pool_row in pool_by_sequence.items():
            index_row = indexed_sequences[name]
            sequence_receipt = sequence_receipts[name]
            if (
                str(index_row.get("group")) != str(pool_row.group)
                or int(index_row.get("fold", -1)) != int(pool_row.fold)
                or int(index_row.get("window_count", -1)) != int(pool_row.n_windows)
                or str(sequence_receipt.get("group")) != str(pool_row.group)
                or int(sequence_receipt.get("fold", -1)) != int(pool_row.fold)
                or int(sequence_receipt.get("windows", -1)) != int(pool_row.n_windows)
            ):
                raise ValueError(f"{name}: store sequence provenance differs from P5")
    if (
        active_token_path.stat().st_size
        != int(index["total_windows"]) * 225 * 896 * np.dtype(np.float16).itemsize
        or source_token_path.stat().st_size
        != int(index["total_windows"]) * 225 * 896 * np.dtype(np.float32).itemsize
    ):
        raise ValueError("W2-R token file byte lengths differ from the store contract")

    float32_binding = {
        "token_dtype": "float32",
        "store_index_sha256": source_index_sha256,
        "store_receipt_sha256": source_receipt_sha256,
        "token_file": str(source_token_path.resolve()),
        "token_file_sha256": source_token_sha256,
    }
    float16_binding = {
        "token_dtype": "float16",
        "store_index_sha256": active_index_sha256,
        "store_receipt_sha256": active_receipt_sha256,
        "token_file": str(active_token_path.resolve()),
        "token_file_sha256": active_token_sha256,
        "conversion_receipt_sha256": conversion_sha256,
    }
    return {
        "status": "PASS_W2R_STORE_HASH_CLOSURE",
        "active_token_dtype": "float16",
        "active_index": {
            "path": str(index_path.resolve()),
            "sha256": active_index_sha256,
        },
        "active_receipt": {
            "path": str(receipt_path.resolve()),
            "sha256": active_receipt_sha256,
        },
        "conversion_receipt": {
            "path": str(conversion_path.resolve()),
            "sha256": conversion_sha256,
        },
        "float32_source_index_sha256": source_index_sha256,
        "float32_source_receipt_sha256": source_receipt_sha256,
        "float32_token_file_sha256": source_token_sha256,
        "float16_token_file_sha256": active_token_sha256,
        "float16_per_sequence_token_hash_count": len(f16_hashes),
        "token_file_sha256_source": (
            "independent streaming hashes recorded by the successful conversion"
        ),
        "full_token_files_rehashed_during_analysis": False,
        "full_file_hash_verification_note": (
            "Use the conversion receipt's independent full-file SHA-256 and exact "
            "byte lengths. Avoid rescanning 123 GB of token files while Stage 7 "
            "encode shards may share the storage device."
        ),
        "fit_store_binding_by_dtype": {
            "float32": float32_binding,
            "float16": float16_binding,
        },
        "fit_time_hash_binding_note": (
            "Historical fit receipts record token storage dtype but not store "
            "file hashes; the exact float32-to-float16 conversion chain, preserved "
            "float32 backup hashes, and per-fit dtype receipts close the store "
            "identity without representing a fit-time hash field that was absent."
        ),
    }


def _audit_partition_selections(
    *,
    fold: int,
    partition: str,
    feature_by_sequence: dict,
    sequence_indices: dict[str, int],
    base_hashes_by_sequence: dict[str, set[str]],
    permutation_hashes_by_sequence: dict[str, set[str]],
    within_shuffle_hashes_by_sequence: dict[str, set[str]],
) -> dict:
    names = sorted(feature_by_sequence)
    if not names or not set(names).issubset(sequence_indices):
        raise ValueError(f"fold {fold}/{partition}: sequence-index map is incomplete")
    selections, _banks, receipts = build_selection_interventions(
        feature_by_sequence,
        "C-shuffle",
        sequence_indices=sequence_indices,
    )
    donors = cyclic_sequence_donors(names)
    rows = {}
    for name in names:
        feature = feature_by_sequence[name]
        sequence_index = int(sequence_indices[name])
        base_hash = _selection_sha256(feature.selection)
        permutation, permutation_receipt = natural_shuffle_permutation(
            feature.valid_windows, sequence_index
        )
        expected_seed = NATURAL_SHUFFLE_SEED + sequence_index
        if int(permutation_receipt["seed"]) != expected_seed:
            raise ValueError(f"{name}: natural-shuffle seed is not the frozen global index")
        permutation_hash = _array_sha256(permutation)
        intervention_receipt = receipts[name]
        if intervention_receipt.get("seed", expected_seed) != expected_seed:
            raise ValueError(f"{name}: C-shuffle receipt changed the global sequence seed")
        shuffled_hash = _selection_sha256(selections[name])
        base_hashes_by_sequence.setdefault(name, set()).add(base_hash)
        permutation_hashes_by_sequence.setdefault(name, set()).add(permutation_hash)
        if intervention_receipt.get("status") == "WITHIN_SEQUENCE_DERANGEMENT":
            within_shuffle_hashes_by_sequence.setdefault(name, set()).add(shuffled_hash)
        rows[name] = {
            "sequence_index": sequence_index,
            "natural_shuffle_seed": expected_seed,
            "natural_shuffle_status": permutation_receipt["status"],
            "natural_shuffle_permutation_sha256": permutation_hash,
            "base_selection_sha256": base_hash,
            "c_shuffle_selection_sha256": shuffled_hash,
            "c_shuffle_status": intervention_receipt["status"],
            "donor_sequence": intervention_receipt.get("donor_sequence"),
        }

    sample_names = sorted({names[0], names[len(names) // 2], names[-1]})
    repeated = []
    for name in sample_names:
        feature = feature_by_sequence[name]
        row = rows[name]
        if row["c_shuffle_status"] == "WITHIN_SEQUENCE_DERANGEMENT":
            recomputed, _receipt = natural_shuffle_selection(
                feature.selection,
                feature.starts,
                feature.valid_windows,
                row["sequence_index"],
            )
            if recomputed is None:
                raise AssertionError("within-sequence fingerprint sample unexpectedly fell back")
        else:
            donor = donors[name]
            recomputed, _mapping = cross_sequence_shuffle_selection(
                feature_by_sequence[donor].selection,
                len(feature.starts),
            )
        recomputed_hash = _selection_sha256(recomputed)
        if recomputed_hash != row["c_shuffle_selection_sha256"]:
            raise ValueError(
                f"fold {fold}/{partition}/{name}: repeated C-shuffle fingerprint differs"
            )
        repeated.append(
            {
                "sequence": name,
                "sequence_index": row["sequence_index"],
                "seed": row["natural_shuffle_seed"],
                "selection_sha256": row["c_shuffle_selection_sha256"],
                "recomputed_selection_sha256": recomputed_hash,
                "matches": True,
            }
        )
    return {
        "fold": fold,
        "partition": partition,
        "sequence_count": len(names),
        "partition_selection_sha256": _canonical_sha256(rows),
        "sequences": rows,
        "determinism_spot_checks": repeated,
    }


def _audit_oof_provenance(
    *,
    pool: pd.DataFrame,
    store: DiskBackedW2RStore,
    training_root: Path,
    lineage_audit_path: Path,
) -> dict:
    lineage = json.loads(lineage_audit_path.read_text())
    if (
        lineage.get("status") != "PASS_W1A_GROUP_FOLD_PREFLIGHT"
        or lineage.get("all_lineage_excluded_groups_absent_from_training_pool")
        is not True
        or lineage.get("lineage_excluded_groups_in_training_pool") != []
    ):
        raise ValueError("frozen lineage-exclusion preflight did not pass")
    if not lineage.get("lineage_exclusions_sha256"):
        raise ValueError("lineage preflight lacks its exclusion-manifest hash")

    pool_by_sequence = {
        str(row.series): row
        for row in pool.itertuples(index=False)
    }
    if len(pool_by_sequence) != len(pool):
        raise ValueError("P5 pool contains duplicate sequence names")
    sequence_group = {
        str(row.series): str(row.group)
        for row in pool.itertuples(index=False)
    }
    sequence_indices = {
        str(row.series): int(row.sequence_index)
        for row in pool.itertuples(index=False)
    }
    if (
        set(sequence_indices) != set(pool_by_sequence)
        or any(value < 0 for value in sequence_indices.values())
        or len(set(sequence_indices.values())) != len(sequence_indices)
    ):
        raise ValueError("P5 global sequence indices must be complete and unique")
    store_provenance = _audit_store_provenance(store, pool)
    run_manifest_path = training_root / "W2R_RUN.json"
    if not run_manifest_path.is_file():
        raise FileNotFoundError("W2-R frozen run manifest is missing")
    run_manifest = json.loads(run_manifest_path.read_text())
    if (
        run_manifest.get("protocol") != "W2-R_PREREG_v3_639d44b"
        or run_manifest.get("feature_store") != str(store.root.resolve())
        or run_manifest.get("folds") != [1, 2, 3, 4, 5]
        or run_manifest.get("training_arms") != list(PRIMARY_TRAINING_ARMS)
        or run_manifest.get("execution_scope_amendment") != "W2-A1"
        or run_manifest.get("deferred_arms") != list(DEFERRED_ARMS)
    ):
        raise ValueError("W2-R run manifest differs from the frozen W2-A1 scope")
    group_fold = {}
    for row in pool.itertuples(index=False):
        group = str(row.group)
        fold = int(row.fold)
        if group in group_fold and group_fold[group] != fold:
            raise ValueError(f"{group}: source group crosses the frozen outer folds")
        group_fold[group] = fold

    audit_folds = []
    prediction_bindings = []
    selection_partitions = []
    base_hashes_by_sequence: dict[str, set[str]] = {}
    permutation_hashes_by_sequence: dict[str, set[str]] = {}
    within_shuffle_hashes_by_sequence: dict[str, set[str]] = {}
    selection_contexts_by_sequence: dict[str, list[dict]] = {}
    expected_oof_names: dict[tuple[int, str, int], set[str]] = {}
    for fold in range(1, 6):
        fold_path = store.root / "folds" / f"fold_{fold}.json"
        fold_index = json.loads(fold_path.read_text())
        training_names = [str(value) for value in fold_index["training_sequences"]]
        heldout_names = [str(value) for value in fold_index["heldout_sequences"]]
        expected_train = {
            name for name, row in pool_by_sequence.items() if int(row.fold) != fold
        }
        expected_heldout = {
            name for name, row in pool_by_sequence.items() if int(row.fold) == fold
        }
        if (
            len(training_names) != len(set(training_names))
            or len(heldout_names) != len(set(heldout_names))
            or set(training_names) != expected_train
            or set(heldout_names) != expected_heldout
        ):
            raise ValueError(f"fold {fold}: training/heldout membership differs from P5")
        fold_receipt_path = training_root / f"fold_{fold}" / "fold_receipt.json"
        if not fold_receipt_path.is_file():
            raise FileNotFoundError(f"missing completed fold receipt: {fold_receipt_path}")
        fold_receipt = json.loads(fold_receipt_path.read_text())
        expected_fold_fits = {
            (arm, int(seed))
            for arm in PRIMARY_TRAINING_ARMS
            for seed in SEEDS
        }
        recorded_fold_fits = [
            (str(row.get("arm")), int(row.get("seed", -1)))
            for row in fold_receipt.get("fits", [])
        ]
        if (
            fold_receipt.get("status") != "PASS_FOLD_TRAINING_AND_OOF"
            or int(fold_receipt.get("fold", -1)) != fold
            or fold_receipt.get("executed_arms") != list(PRIMARY_TRAINING_ARMS)
            or fold_receipt.get("deferred_arms") != list(DEFERRED_ARMS)
            or fold_receipt.get("token_storage_dtype")
            != str(store.index["token_dtype"])
            or int(fold_receipt.get("train_sequence_count", -1))
            != len(training_names)
            or int(fold_receipt.get("heldout_sequence_count", -1))
            != len(heldout_names)
            or int(fold_receipt.get("fit_count", -1)) != len(expected_fold_fits)
            or int(fold_receipt.get("arm_count", -1)) != len(PRIMARY_TRAINING_ARMS)
            or int(fold_receipt.get("seed_count", -1)) != len(SEEDS)
            or len(recorded_fold_fits) != len(expected_fold_fits)
            or set(recorded_fold_fits) != expected_fold_fits
        ):
            raise ValueError(f"{fold_receipt_path}: primary fit inventory is not exact")
        training_groups = {sequence_group[name] for name in training_names}
        heldout_groups = {sequence_group[name] for name in heldout_names}
        if training_groups & heldout_groups:
            raise ValueError(f"fold {fold}: a held-out source group enters training")
        if (
            int(fold_receipt.get("train_group_count", -1)) != len(training_groups)
            or int(fold_receipt.get("train_sequence_count", -1))
            != len(training_names)
        ):
            raise ValueError(f"{fold_receipt_path}: training group/sequence counts differ")

        training_features = store.load_fold(
            fold, "training", load_pcw_state=False
        )
        heldout_features = store.load_fold(
            fold, "heldout", load_pcw_state=False
        )
        if set(training_features) != set(training_names):
            raise ValueError(f"fold {fold}: scaler feature set differs from training set")
        if set(heldout_features) != set(heldout_names):
            raise ValueError(f"fold {fold}: heldout feature set differs from P5")
        for partition, features in (
            ("training", training_features),
            ("heldout", heldout_features),
        ):
            selection_partition = _audit_partition_selections(
                fold=fold,
                partition=partition,
                feature_by_sequence=features,
                sequence_indices=sequence_indices,
                base_hashes_by_sequence=base_hashes_by_sequence,
                permutation_hashes_by_sequence=permutation_hashes_by_sequence,
                within_shuffle_hashes_by_sequence=within_shuffle_hashes_by_sequence,
            )
            selection_partitions.append(selection_partition)
            for name, row in selection_partition["sequences"].items():
                selection_contexts_by_sequence.setdefault(name, []).append(
                    {
                        "fold": fold,
                        "partition": partition,
                        "c_shuffle_status": row["c_shuffle_status"],
                        "c_shuffle_selection_sha256": row[
                            "c_shuffle_selection_sha256"
                        ],
                        "donor_sequence": row["donor_sequence"],
                    }
                )
        training_groups_by_sequence = store.group_map(training_names)
        expected_scaler = W2RFoldStandardizer().fit(
            [training_features[name].e_features for name in training_names],
            [training_features[name].valid_windows for name in training_names],
            [training_groups_by_sequence[name] for name in training_names],
        )
        expected_scaler_state = expected_scaler.state_dict()
        scaler_hash = _canonical_sha256(expected_scaler_state)
        samples_by_group: dict[str, list[tuple[str, int]]] = {}
        for name in sorted(training_features):
            feature = training_features[name]
            group = training_groups_by_sequence[name]
            samples_by_group.setdefault(group, []).extend(
                (name, int(index))
                for index in np.flatnonzero(feature.valid_windows)
            )
        if not samples_by_group or any(not rows for rows in samples_by_group.values()):
            raise ValueError(f"fold {fold}: frozen training sampler has an empty group")
        sampling_digests = {}
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            sampling_digest = hashlib.sha256()
            for _epoch in range(EPOCHS):
                sampled, _weights = sample_group_epoch(samples_by_group, rng)
                sampling_digest.update(
                    json.dumps(
                        [(str(name), int(index)) for name, index in sampled],
                        separators=(",", ":"),
                    ).encode("utf-8")
                )
            sampling_digests[seed] = sampling_digest.hexdigest()

        fit_rows = []
        individual_receipts = {}
        for arm in CORE_ANALYSIS_ARMS:
            for seed in SEEDS:
                expected_storage_dtype = (
                    "float32" if arm in ("A", "B") else str(store.index["token_dtype"])
                )
                checkpoint = (
                    training_root
                    / "models"
                    / f"fold_{fold}"
                    / arm
                    / f"seed_{seed}.pt"
                )
                receipt_path = checkpoint.with_suffix(".receipt.json")
                if not checkpoint.is_file() or not receipt_path.is_file():
                    raise FileNotFoundError(f"missing OOF fit provenance: {checkpoint}")
                receipt = json.loads(receipt_path.read_text())
                if (
                    receipt.get("status") != "PASS_TRAINED"
                    or receipt.get("arm") != arm
                    or int(receipt.get("fold", -1)) != fold
                    or int(receipt.get("seed", -1)) != seed
                    or receipt.get(
                        "token_storage_dtype", "float32" if arm in ("A", "B") else None
                    )
                    != expected_storage_dtype
                    or int(receipt.get("epochs", -1)) != EPOCHS
                    or int(receipt.get("batch_size", -1)) != BATCH_SIZE
                    or receipt.get("optimizer") != "AdamW"
                    or float(receipt.get("learning_rate", -1.0)) != LEARNING_RATE
                    or float(receipt.get("weight_decay", -1.0)) != WEIGHT_DECAY
                    or len(receipt.get("epoch_losses", [])) != EPOCHS
                    or not np.isfinite(
                        np.asarray(receipt.get("epoch_losses", []), dtype=np.float64)
                    ).all()
                    or int(receipt.get("train_group_count", -1))
                    != len(samples_by_group)
                    or int(receipt.get("train_sequence_count", -1))
                    != len(training_names)
                    or int(receipt.get("optimizer_steps", -1))
                    != len(samples_by_group) * EPOCHS
                ):
                    raise ValueError(
                        f"{receipt_path}: training recipe/provenance differs from frozen contract"
                    )
                individual_receipts[(arm, seed)] = receipt
                fold_fit = next(
                    row
                    for row in fold_receipt["fits"]
                    if str(row.get("arm")) == arm
                    and int(row.get("seed", -1)) == seed
                ) if arm in PRIMARY_TRAINING_ARMS else None
                if fold_fit is not None:
                    embedded_receipt = dict(fold_fit.get("training_receipt", {}))
                    embedded_receipt.pop("resumed_from_checkpoint", None)
                    if (
                        Path(str(fold_fit.get("checkpoint", ""))).resolve()
                        != checkpoint.resolve()
                        or embedded_receipt != receipt
                    ):
                        raise ValueError(
                            f"{fold_receipt_path}: embedded fit receipt differs from {receipt_path}"
                        )
                checkpoint_payload = torch.load(
                    checkpoint, map_location="cpu", weights_only=True
                )
                if (
                    checkpoint_payload.get("arm") != arm
                    or int(checkpoint_payload.get("fold", -1)) != fold
                    or int(checkpoint_payload.get("seed", -1)) != seed
                    or checkpoint_payload.get("standardizer") is None
                ):
                    raise ValueError(f"{checkpoint}: checkpoint identity/scaler mismatch")
                saved_scaler = checkpoint_payload["standardizer"]
                if (
                    not np.allclose(
                        np.asarray(saved_scaler["mean"], dtype=np.float64),
                        np.asarray(expected_scaler_state["mean"], dtype=np.float64),
                        rtol=1e-6,
                        atol=1e-7,
                    )
                    or not np.allclose(
                        np.asarray(saved_scaler["scale"], dtype=np.float64),
                        np.asarray(expected_scaler_state["scale"], dtype=np.float64),
                        rtol=1e-6,
                        atol=1e-7,
                    )
                    or not np.array_equal(
                        np.asarray(saved_scaler["constant"], dtype=bool),
                        np.asarray(expected_scaler_state["constant"], dtype=bool),
                    )
                ):
                    raise ValueError(
                        f"{checkpoint}: scaler is not the recomputed training-fold scaler"
                    )

                fit_rows.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "checkpoint": str(checkpoint),
                        "checkpoint_sha256": _sha256_file(checkpoint),
                        "training_receipt": str(receipt_path),
                        "training_receipt_sha256": _sha256_file(receipt_path),
                        "stored_token_dtype": expected_storage_dtype,
                        "fit_store_binding": store_provenance[
                            "fit_store_binding_by_dtype"
                        ][expected_storage_dtype],
                        "token_dtype_receipt_field_present": (
                            "token_storage_dtype" in receipt
                        ),
                        "compute_input_dtype": "float32 (float16 memmap cast by frozen batch builder)",
                        "epochs_completed": EPOCHS,
                        "final_epoch_checkpoint": EPOCHS,
                        "epoch_loss_count": len(receipt["epoch_losses"]),
                        "scaler_matches_recomputed_training_partition": True,
                        "reconstructed_sampling_trajectory_sha256": (
                            sampling_digests[seed]
                        ),
                        "actual_in_fit_sample_digest_recorded": False,
                    }
                )
                prediction_hashes = {}
                key = (fold, arm, seed)
                expected_oof_names.setdefault(key, set())
                for name in heldout_names:
                    prediction_path = (
                        training_root
                        / "oof"
                        / f"fold_{fold}"
                        / arm
                        / f"seed_{seed}"
                        / f"{_sequence_key(name)}.npz"
                    )
                    if not prediction_path.is_file():
                        raise FileNotFoundError(
                            f"missing OOF prediction bound to fold {fold}: {prediction_path}"
                        )
                    expected_oof_names[key].add(prediction_path.name)
                    record = store.records[name]
                    begin = int(record["window_offset"])
                    end = begin + int(record["window_count"])
                    expected_starts = np.asarray(
                        store.maps["starts"][begin:end], dtype=np.int32
                    )
                    expected_valid = np.asarray(
                        store.maps["valid"][begin:end], dtype=np.uint8
                    )
                    with np.load(prediction_path, allow_pickle=False) as archive:
                        scores = np.asarray(archive["point_probabilities"])
                        if (
                            str(archive["sequence"].item()) != name
                            or int(archive["fold"].item()) != fold
                            or int(archive["seed"].item()) != seed
                            or not np.array_equal(
                                archive["starts"], expected_starts
                            )
                            or not np.array_equal(
                                archive["valid_windows"], expected_valid
                            )
                            or scores.shape != (int(pool_by_sequence[name].T),)
                            or not np.isfinite(scores).all()
                            or np.any((scores < 0) | (scores > 1))
                        ):
                            raise ValueError(
                                f"{prediction_path}: OOF identity/coverage does not bind to held-out sequence"
                            )
                    prediction_hashes[name] = _sha256_file(prediction_path)
                prediction_bindings.append(
                    {
                        "fold": fold,
                        "arm": arm,
                        "seed": seed,
                        "checkpoint_sha256": fit_rows[-1]["checkpoint_sha256"],
                        "heldout_sequences": heldout_names,
                        "heldout_groups": sorted(heldout_groups),
                        "prediction_root": str(
                            training_root
                            / "oof"
                            / f"fold_{fold}"
                            / arm
                            / f"seed_{seed}"
                        ),
                        "prediction_sha256_by_sequence": prediction_hashes,
                    }
                )
        if len(individual_receipts) != len(CORE_ANALYSIS_ARMS) * len(SEEDS):
            raise ValueError(f"fold {fold}: per-fit receipt inventory is incomplete")
        del training_features, heldout_features
        audit_folds.append(
            {
                "fold": fold,
                "fold_index_sha256": _sha256_file(fold_path),
                "fold_receipt_sha256": _sha256_file(fold_receipt_path),
                "training_sequence_count": len(training_names),
                "training_group_count": len(training_groups),
                "heldout_sequence_count": len(heldout_names),
                "heldout_group_count": len(heldout_groups),
                "train_heldout_group_overlap": [],
                "training_scaler_sha256": scaler_hash,
                "fit_count": len(fit_rows),
                "fits": fit_rows,
            }
        )

    for key, expected_names in expected_oof_names.items():
        fold, arm, seed = key
        prediction_dir = (
            training_root
            / "oof"
            / f"fold_{fold}"
            / arm
            / f"seed_{seed}"
        )
        actual_names = {path.name for path in prediction_dir.glob("*.npz")}
        if actual_names != expected_names:
            raise ValueError(
                f"{prediction_dir}: OOF file inventory differs from the held-out set "
                f"(missing={len(expected_names - actual_names)}, "
                f"unexpected={len(actual_names - expected_names)})"
            )
    expected_prediction_directories = {
        (fold, arm, seed)
        for fold in range(1, 6)
        for arm in CORE_ANALYSIS_ARMS
        for seed in SEEDS
    }
    if (
        set(expected_oof_names) != expected_prediction_directories
        or len(prediction_bindings) != len(expected_prediction_directories)
        or sum(len(names) for names in expected_oof_names.values()) != 511 * 4 * 3
    ):
        raise ValueError("W2-R OOF inventory is not complete for all arms/seeds/folds")
    if (
        set(base_hashes_by_sequence) != set(pool_by_sequence)
        or set(permutation_hashes_by_sequence) != set(pool_by_sequence)
        or set(selection_contexts_by_sequence) != set(pool_by_sequence)
        or any(len(values) != 1 for values in base_hashes_by_sequence.values())
        or any(len(values) != 1 for values in permutation_hashes_by_sequence.values())
        or any(len(values) != 5 for values in selection_contexts_by_sequence.values())
        or any(
            len(values) != 1
            for name, values in within_shuffle_hashes_by_sequence.items()
            if values
        )
    ):
        raise ValueError(
            "cross-fold selection fingerprints or global-index determinism failed"
        )
    index_map_sha256 = _canonical_sha256(
        {name: sequence_indices[name] for name in sorted(sequence_indices)}
    )
    impact_audit_path = training_root / "sequence_index_bug_impact_audit.json"
    impact_audit = None
    if impact_audit_path.is_file():
        impact = json.loads(impact_audit_path.read_text())
        if impact.get("status") != "PASS_NO_COMPLETED_FIT_AFFECTED":
            raise ValueError("prior sequence-index impact audit did not pass")
        impact_audit = {
            "path": str(impact_audit_path.resolve()),
            "sha256": _sha256_file(impact_audit_path),
            "status": impact["status"],
            "sampled_pair_checks": impact.get("sampled_pair_checks"),
            "sampled_shuffle_mapping_checks": impact.get(
                "sampled_shuffle_mapping_checks"
            ),
            "scope_note": (
                "Prior impact audit sampled fold 1 only; the new five-fold "
                "fingerprint audit above independently checks all partitions."
            ),
        }

    return {
        "status": "PASS_W2R_OOF_PROVENANCE_AUDIT",
        "feature_store_hash_closure": store_provenance,
        "run_manifest": {
            "path": str(run_manifest_path.resolve()),
            "sha256": _sha256_file(run_manifest_path),
            "protocol": run_manifest["protocol"],
            "training_arms": run_manifest["training_arms"],
            "deferred_arms": run_manifest["deferred_arms"],
        },
        "lineage_exclusion": {
            "preflight_status": lineage["status"],
            "excluded_group_count": lineage.get("lineage_excluded_group_count"),
            "excluded_groups_in_training_pool": [],
            "manifest_sha256": lineage["lineage_exclusions_sha256"],
        },
        "sequence_index_and_selection_fingerprints": {
            "status": "PASS_CROSS_FOLD_SELECTION_FINGERPRINTS",
            "sequence_count": len(sequence_indices),
            "unique_global_sequence_indices": len(set(sequence_indices.values())),
            "global_sequence_index_map_sha256": index_map_sha256,
            "natural_shuffle_seed_formula": (
                f"{NATURAL_SHUFFLE_SEED} + frozen global P5 sequence_index"
            ),
            "base_selection_sha256_by_sequence": {
                name: next(iter(values))
                for name, values in sorted(base_hashes_by_sequence.items())
            },
            "natural_shuffle_permutation_sha256_by_sequence": {
                name: next(iter(values))
                for name, values in sorted(permutation_hashes_by_sequence.items())
            },
            "within_sequence_c_shuffle_sha256_by_sequence": {
                name: next(iter(values))
                for name, values in sorted(within_shuffle_hashes_by_sequence.items())
            },
            "c_shuffle_contexts_by_sequence": {
                name: rows
                for name, rows in sorted(selection_contexts_by_sequence.items())
            },
            "fold_partition_fingerprints": selection_partitions,
            "prior_sequence_index_impact_audit": impact_audit,
            "source_fix_commit": "e142a3d",
            "source_fix_contract": (
                "Use global P5 sequence_index values unchanged, selecting only "
                "the current fold partition's keys before construction."
            ),
        },
        "outer_fold_membership": audit_folds,
        "oof_prediction_checkpoint_bindings": prediction_bindings,
        "training_source_code_sha256": {
            name: _sha256_file(Path(__file__).with_name(name))
            for name in ("run_w2r_train.py", "w2r_training.py", "w2r_data.py")
        },
        "sampler_verification_note": (
            "Expected sample trajectories were deterministically reconstructed "
            "from the frozen per-seed group sampler and fold membership. The "
            "original fit receipts did not store an in-fit sample digest, so "
            "this is a recipe-and-seed audit, not a bytewise comparison to a "
            "logged batch trace."
        ),
        "precision_verification_note": (
            "Receipts bind each fit to the active stored-token dtype; the frozen "
            "batch builder casts token inputs to float32 for computation."
        ),
        "final_epoch_verification_note": (
            "Each checkpoint is the post-return artifact from the frozen "
            "10-epoch train_one_arm path; receipts contain ten finite epoch losses."
        ),
    }


def _score_path(root: Path, fold: int, arm: str, seed: int, sequence: str) -> Path:
    return (
        root
        / "oof"
        / f"fold_{fold}"
        / arm
        / f"seed_{seed}"
        / f"{_sequence_key(sequence)}.npz"
    )


def _load_metric_lab(path: Path, vendor: Path | None):
    if vendor is not None:
        vendor = vendor.resolve()
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
    spec = importlib.util.spec_from_file_location("s6_w2r_metric_lab", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import frozen lab metric wrapper from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.DEVICE = "cpu"
    if not callable(getattr(module, "vus_pr", None)):
        raise AttributeError("frozen lab module lacks vus_pr")
    return module


def _group_means(values: dict[str, list[float]]) -> dict[str, float]:
    return {
        str(group): float(np.mean(group_values))
        for group, group_values in sorted(values.items())
        if group_values
    }


def _common_group_set_receipt(
    group_maps: dict[str, dict[str, float]],
    *,
    name: str,
    expected_count: int | None = None,
) -> dict:
    if not group_maps:
        raise ValueError(f"{name}: no group maps to compare")
    group_sets = {
        tuple(sorted(str(group) for group in values))
        for values in group_maps.values()
    }
    if len(group_sets) != 1:
        raise ValueError(f"{name}: comparisons do not share a common valid group set")
    groups = next(iter(group_sets))
    if expected_count is not None and len(groups) != expected_count:
        raise ValueError(
            f"{name}: expected {expected_count} common groups, got {len(groups)}"
        )
    return {
        "status": "PASS_COMMON_VALID_GROUP_SET",
        "n_groups": len(groups),
        "group_set_sha256": _canonical_sha256({"groups": list(groups)}),
        "arms_or_conditions": list(group_maps),
    }


def _contrast(left: dict[str, float], right: dict[str, float], label: str) -> dict:
    if set(left) != set(right):
        raise ValueError(f"{label}: group coverage differs")
    delta = {group: float(left[group] - right[group]) for group in sorted(left)}
    return group_bootstrap(delta)


def _read_prediction(
    path: Path,
    *,
    sequence: str,
    fold: int,
    seed: int,
    starts: np.ndarray,
    valid_windows: np.ndarray,
    length: int,
) -> tuple[np.ndarray, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"missing W2-R OOF prediction: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if (
            str(archive["sequence"].item()) != sequence
            or int(archive["fold"].item()) != fold
            or int(archive["seed"].item()) != seed
            or not np.array_equal(archive["starts"], np.asarray(starts, dtype=np.int32))
            or not np.array_equal(
                archive["valid_windows"], np.asarray(valid_windows, dtype=np.uint8)
            )
        ):
            raise ValueError(f"{path}: OOF prediction identity/starts mismatch")
        scores = np.asarray(archive["point_probabilities"], dtype=np.float32)
        if (
            scores.shape != (length,)
            or not np.isfinite(scores).all()
            or np.any(scores < 0)
            or np.any(scores > 1)
        ):
            raise ValueError(f"{path}: OOF points must be fully covered probabilities")
        attention = {
            key: np.asarray(archive[key], dtype=np.float64)
            for key in (
                "attention_rank_mass",
                "attention_entropy_mean",
                "attention_nonzero_fraction",
            )
            if key in archive
        }
    return scores, attention


def _metric(score: np.ndarray, labels: np.ndarray, lab) -> dict:
    if score.shape != labels.shape or not np.isfinite(score).all():
        raise ValueError("natural metric requires complete finite point-score coverage")
    vus = float(lab.vus_pr(score, labels, sw=100))
    ap = (
        float(average_precision_score(labels, score))
        if np.any(labels == 1)
        else None
    )
    if not np.isfinite(vus) or (ap is not None and not np.isfinite(ap)):
        raise FloatingPointError("natural VUS-PR/AP metric is nonfinite")
    return {"vus_pr": vus, "average_precision": ap}


def _read_pcw_x30_score(
    path: Path,
    *,
    starts: np.ndarray,
    valid_windows: np.ndarray,
    length: int,
    lab,
) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"missing frozen PCW_x30 grid: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if "PCW_x30" not in archive:
            raise KeyError(f"{path}: frozen grid lacks PCW_x30")
        grid = np.asarray(archive["PCW_x30"], dtype=np.float32)
    valid = np.asarray(valid_windows, dtype=bool)
    if (
        grid.shape != (len(starts), 225)
        or valid.shape != (len(starts),)
        or not np.isfinite(grid[valid]).all()
    ):
        raise ValueError(f"{path}: PCW_x30 grid shape/finiteness mismatch")
    scores = np.asarray(
        lab.readout(grid, starts, int(length), 240), dtype=np.float64
    )
    if scores.shape != (int(length),) or not np.isfinite(scores).all():
        raise ValueError(f"{path}: PCW_x30 readout is not full finite point coverage")
    return scores


def _event_hits(
    labels: np.ndarray, selected_starts: list[int], *, window: int = 240
) -> list[dict]:
    return [
        {
            "span": [int(begin), int(end)],
            "length": int(end - begin),
            "hit": any(
                max(int(start), begin) < min(int(start) + window, end)
                for start in selected_starts
            ),
        }
        for begin, end in event_intervals(labels)
    ]


def _summarize_event_rows(rows: list[dict], *, value_key: str) -> dict:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["group"]), []).append(float(row[value_key]))
    values = _group_means(grouped)
    if not values:
        return {"status": "NO_APPLICABLE_EVENTS", "n_groups": 0}
    return {
        "status": "PASS",
        **group_bootstrap(values),
        "group_means": values,
    }


def _n1_stratified_summary(event_rows: list[dict]) -> dict:
    """Summarize N1 after averaging events within group, separately by strata."""
    fields = (
        "N1",
        "event_removal_minus_full",
        "random_removal_minus_full_mean",
        "removed_event_reference_fraction_in_union_of_top_K",
        "removed_random_reference_fraction_in_union_of_top_K_mean",
    )
    result = {
        "group_count_note": (
            "Source-family strata are not additive: a source group may span "
            "MULTI and UCR; each subgroup aggregates event values within group."
        )
    }
    for dimension, values in (
        ("source_family", ("UCR", "MULTI", "NONUCR")),
        ("time_position", ("early", "middle", "late")),
    ):
        result[dimension] = {}
        for category in values:
            selected = [
                row for row in event_rows
                if (
                    str(row["stratum"]) == category
                    if dimension == "source_family"
                    else str(row.get("time_position_tercile")) == category
                )
            ]
            group_rows: dict[str, list[dict]] = {}
            for row in selected:
                group_rows.setdefault(str(row["group"]), []).append(row)
            group_means = {}
            for group, rows in sorted(group_rows.items()):
                group_means[group] = {
                    field: float(
                        np.mean(
                            [
                                float(row[field])
                                for row in rows
                                if row.get(field) is not None
                            ]
                        )
                    )
                    for field in fields
                    if any(row.get(field) is not None for row in rows)
                }
            metric_summaries = {}
            for field in fields:
                values_by_group = {
                    group: metrics[field]
                    for group, metrics in group_means.items()
                    if field in metrics
                }
                if not values_by_group:
                    metric_summaries[field] = {
                        "status": "NO_APPLICABLE_EVENTS",
                        "applicable_events": len(selected),
                        "applicable_groups": len(group_rows),
                    }
                elif len(values_by_group) < 8:
                    metric_summaries[field] = {
                        "status": "COUNTS_ONLY_LT_8_GROUPS",
                        "applicable_events": len(selected),
                        "applicable_groups": len(values_by_group),
                        "group_means": values_by_group,
                    }
                else:
                    metric_summaries[field] = {
                        "status": "GROUP_BOOTSTRAP",
                        "applicable_events": len(selected),
                        "applicable_groups": len(values_by_group),
                        **group_bootstrap(values_by_group),
                        "group_means": values_by_group,
                    }
            result[dimension][category] = {
                "applicable_events": len(selected),
                "applicable_groups": len(group_rows),
                "metrics": metric_summaries,
            }
    return result


def _analyze_pref(pref_receipt: dict) -> dict:
    if (
        pref_receipt.get("status") != "PASS_W2R_PREF_CACHE_ONLY_SCORES"
        or pref_receipt.get("encoder_invocations") != 0
        or pref_receipt.get("metric_or_natural_score_reads") != 0
    ):
        raise ValueError("W2-R P-REF scoring receipt failed closed validation")
    condition_scores = {
        int(seed): value
        for seed, value in pref_receipt[
            "query_scores_shape_averaged_per_seed"
        ].items()
    }
    anchors_by_seed = {
        int(seed): value
        for seed, value in pref_receipt["common_anchor_scores_per_seed"].items()
    }
    ensemble_scores = pref_receipt["ensemble_condition_scores"]
    ensemble_anchors = pref_receipt["ensemble_anchor_scores"]
    if set(ensemble_scores) != set(PREF_ARMS) or set(condition_scores) != set(SEEDS):
        raise ValueError("W2-R P-REF arm/seed inventory mismatch")
    z_ensemble = calculate_pref_z(ensemble_scores, ensemble_anchors)
    seed_z = {
        seed: calculate_pref_z(
            condition_scores[seed], anchors_by_seed[seed]
        )
        for seed in SEEDS
    }
    return {
        "ensemble_z": z_ensemble,
        "per_seed_z": {seed: result["primary"] for seed, result in seed_z.items()},
        "per_seed_fixed_B_denominator_z": {
            seed: result["fixed_B_denominator"]
            for seed, result in seed_z.items()
        },
        "R2": evaluate_r2(
            z_ensemble["primary"],
            z_ensemble["fixed_B_denominator"],
            per_seed_primary_z={
                seed: result["primary"] for seed, result in seed_z.items()
            },
        ),
        "exact_copy_scores": pref_receipt.get(
            "ensemble_exact_condition_scores", {}
        ),
        "exact_copy_scores_per_seed": pref_receipt.get(
            "exact_condition_scores_per_seed", {}
        ),
    }


def _pref_raw_seed_contrasts(pref_receipt: dict) -> dict:
    scores_by_seed = pref_receipt["query_scores_shape_averaged_per_seed"]
    results = {}
    for seed in SEEDS:
        arms = scores_by_seed[str(seed)] if str(seed) in scores_by_seed else scores_by_seed[seed]
        results[str(seed)] = {}
        for left, right in (
            ("C", "B"),
            ("C-shuffle", "B"),
            ("C", "C-shuffle"),
        ):
            results[str(seed)][f"{left}_minus_{right}"] = {
                condition: group_bootstrap(
                    {
                        group: float(
                            arms[left][condition][group]
                            - arms[right][condition][group]
                        )
                        for group in arms[left][condition]
                    }
                )
                for condition in PREF_CONDITIONS
            }
    return results


def _pref_seed_fixed_denominator_contrasts(pref: dict) -> dict:
    results = {}
    for seed, z in pref["per_seed_fixed_B_denominator_z"].items():
        contrasts = {}
        for left, right in (
            ("C", "B"),
            ("C-shuffle", "B"),
            ("C", "C-shuffle"),
        ):
            contrasts[f"{left}_minus_{right}_masking"] = group_bootstrap(
                {
                    group: float(
                        (z[left]["A"][group] - z[left]["F5"][group])
                        - (z[right]["A"][group] - z[right]["F5"][group])
                    )
                    for group in z[left]["A"]
                }
            )
        results[str(seed)] = contrasts
    return results


def _pref_seed_masking_contrasts(pref: dict) -> dict:
    result = {}
    for denominator, by_seed in (
        ("primary", pref["per_seed_z"]),
        ("fixed_B_denominator", pref["per_seed_fixed_B_denominator_z"]),
    ):
        result[denominator] = {}
        for seed, z in by_seed.items():
            contrasts = {}
            for left, right in (
                ("C", "B"),
                ("C-shuffle", "B"),
                ("C", "C-shuffle"),
            ):
                contrasts[f"{left}_minus_{right}_masking"] = group_bootstrap(
                    {
                        group: float(
                            (z[left]["A"][group] - z[left]["F5"][group])
                            - (z[right]["A"][group] - z[right]["F5"][group])
                        )
                        for group in z[left]["A"]
                    }
                )
            result[denominator][str(seed)] = contrasts
    return result


def _summarize_pref_effective_support(selection_counts_path: Path) -> dict:
    counts = json.loads(selection_counts_path.read_text())
    if (
        counts.get("status") != "PASS_PREF_SELECTION_COUNTS_CACHE_ONLY"
        or counts.get("encoder_invocations") != 0
        or counts.get("label_or_metric_reads") is not False
    ):
        raise ValueError("P-REF effective-support preflight receipt failed validation")
    perturb = counts.get("perturbed_copy_mode", {})
    exact = counts.get("exact_copy_mode_supplement", {})
    c_shuffle = counts.get("p_ref_c_shuffle", {})
    shuffle_counts = c_shuffle.get("query_selection_counts", {})
    anchor_counts = c_shuffle.get("a_condition_cyclic_anchor_selection_counts", {})
    # The cache-only preflight stores this single A-condition row directly,
    # unlike query_selection_counts, which is condition -> row.
    if isinstance(anchor_counts, dict) and "k_references" in anchor_counts:
        anchor_counts = {"A": anchor_counts}
    if not perturb or not exact or not shuffle_counts:
        raise ValueError("P-REF effective-support inventory is incomplete")

    def require_deduplicated_k8(rows: dict, label: str) -> dict:
        if not rows:
            raise ValueError(f"{label}: K=8 selection-count inventory is empty")
        required = {
            "k_references",
            "available_copy_slot_count",
            "deduplicated_selected_copy_slot_count",
            "deduplicated_selected_copy_slots",
            "deduplicated_copy_slot_support_fraction",
            "mean_deduplicated_copy_slots_per_query",
        }
        for condition, row in rows.items():
            if (
                not required.issubset(row)
                or int(row["k_references"]) != 8
                or int(row["deduplicated_selected_copy_slot_count"])
                != len(row["deduplicated_selected_copy_slots"])
                or int(row["deduplicated_selected_copy_slot_count"])
                > int(row["available_copy_slot_count"])
            ):
                raise ValueError(
                    f"{label}/{condition}: deduplicated K=8 copy support is incomplete"
                )
        return {
            condition: {
                key: row[key]
                for key in sorted(required)
            }
            for condition, row in rows.items()
        }

    return {
        "scope": "16 frozen primary UCR groups; geometry/selection support, not scores",
        "perturbed_copy_mode": perturb,
        "exact_copy_mode_supplement": exact,
        "deduplicated_K8_copy_support": {
            "perturbed_copy_mode": require_deduplicated_k8(
                perturb, "perturbed_copy_mode"
            ),
            "exact_copy_mode_supplement": require_deduplicated_k8(
                exact, "exact_copy_mode_supplement"
            ),
            "c_shuffle_query_selection_counts": require_deduplicated_k8(
                shuffle_counts, "c_shuffle_query_selection_counts"
            ),
            "a_condition_cyclic_anchor_selection_counts": require_deduplicated_k8(
                anchor_counts,
                "a_condition_cyclic_anchor_selection_counts",
            ),
        },
        "c_shuffle_query_selection_counts": shuffle_counts,
        "c_shuffle_group_count": len(
            c_shuffle.get("post_masking_diagnostics_by_group", {})
        ),
        "a_condition_anchor_group_count": len(
            c_shuffle.get("a_condition_anchor_diagnostics_by_group", {})
        ),
        "query_post_masking_diagnostics_by_group": c_shuffle.get(
            "post_masking_diagnostics_by_group", {}
        ),
        "a_condition_anchor_diagnostics_by_group": c_shuffle.get(
            "a_condition_anchor_diagnostics_by_group", {}
        ),
        "copy_support_interpretation": (
            "F5 has a preregistered maximum of two legal copied positions; "
            "C5 permits five. This is not a long-event/many-copy masking test."
        ),
    }


def _natural_shuffle_diagnostic(
    feature, labels: np.ndarray, *, sequence: str, fold: int, stratum: str,
    sequence_index: int,
) -> dict:
    permutation, permutation_receipt = natural_shuffle_permutation(
        feature.valid_windows, sequence_index
    )
    valid_queries = np.flatnonzero(feature.valid_windows)
    starts = np.asarray(feature.starts, dtype=np.int64)
    window_labels = np.asarray(
        [bool(np.asarray(labels[int(start) : int(start) + 240]).any()) for start in starts],
        dtype=np.uint8,
    )
    label_agreement = (
        float(
            np.mean(
                window_labels[valid_queries]
                == window_labels[permutation[valid_queries]]
            )
        )
        if len(valid_queries)
        and permutation_receipt["status"] == "WITHIN_SEQUENCE_DERANGEMENT"
        else None
    )
    base = {
        "sequence": sequence,
        "fold": int(fold),
        "stratum": stratum,
        "valid_window_count": int(len(valid_queries)),
        "permutation_status": permutation_receipt["status"],
        "fallback": permutation_receipt.get("fallback"),
        "attempts": int(permutation_receipt.get("attempts", 0)),
        "window_label_definition": "binary any-anomaly-point in each 240-point window",
        "valid_window_label_agreement": label_agreement,
    }
    if permutation_receipt["status"] == "CROSS_SEQUENCE_FALLBACK":
        return {
            **base,
            "status": "CROSS_SEQUENCE_FALLBACK",
            "fallback_to": "C-xshuffle",
        }

    shuffled, masking = natural_shuffle_selection(
        feature.selection,
        starts,
        feature.valid_windows,
        sequence_index,
    )
    if shuffled is None:
        raise AssertionError("natural-shuffle permutation unexpectedly fell back")
    correct_valid = feature.selection.mask[valid_queries]
    shuffled_valid = shuffled.mask[valid_queries]
    correct_distances = feature.selection.distances[valid_queries][correct_valid]
    shuffled_distances = shuffled.distances[valid_queries][shuffled_valid]
    correct_delta_t = feature.selection.delta_t[valid_queries][correct_valid]
    shuffled_delta_t = shuffled.delta_t[valid_queries][shuffled_valid]
    if not all(
        len(values) and np.isfinite(values).all()
        for values in (
            correct_distances,
            shuffled_distances,
            correct_delta_t,
            shuffled_delta_t,
        )
    ):
        raise ValueError(f"{sequence}: natural shuffle marginal is empty/nonfinite")

    sample_count = min(8, len(valid_queries))
    positions = np.linspace(0, len(valid_queries) - 1, sample_count).round().astype(
        np.int64
    )
    sample_queries = valid_queries[positions]
    correct_sample = slice_pair_selection(feature.selection, sample_queries)
    shuffled_sample = slice_pair_selection(shuffled, sample_queries)
    reference_map = np.asarray(feature.reference_window_indices, dtype=np.int64)
    reference_tokens = np.asarray(feature.query_tokens[reference_map])
    cosine_sample = shuffle_marginal_diagnostics(
        correct_sample,
        shuffled_sample,
        np.asarray(feature.query_tokens[sample_queries]),
        reference_tokens,
    )["marginals"]["cos_q_r"]
    return {
        **base,
        "status": "WITHIN_SEQUENCE_DERANGEMENT",
        "overlap_masking": masking,
        "full_valid_query_marginals": {
            "distance": {
                "n_correct": int(len(correct_distances)),
                "n_shuffled": int(len(shuffled_distances)),
                "mean_correct": float(correct_distances.mean()),
                "mean_shuffled": float(shuffled_distances.mean()),
                "median_correct": float(np.median(correct_distances)),
                "median_shuffled": float(np.median(shuffled_distances)),
            },
            "delta_t_points": {
                "n_correct": int(len(correct_delta_t)),
                "n_shuffled": int(len(shuffled_delta_t)),
                "mean_correct": float(correct_delta_t.mean()),
                "mean_shuffled": float(shuffled_delta_t.mean()),
                "median_correct": float(np.median(correct_delta_t)),
                "median_shuffled": float(np.median(shuffled_delta_t)),
            },
            "mask": {
                "n_query_patch_slots": int(correct_valid.size),
                "valid_fraction_correct": float(correct_valid.mean()),
                "valid_fraction_shuffled": float(shuffled_valid.mean()),
                "masked_fraction_correct": float(1.0 - correct_valid.mean()),
                "masked_fraction_shuffled": float(1.0 - shuffled_valid.mean()),
            },
            "cos_q_r": {
                **cosine_sample,
                "scope": "up to 8 evenly spaced valid queries per sequence",
            },
        },
    }


def _summarize_natural_shuffle_diagnostics(rows: list[dict]) -> dict:
    result = {
        "status": "PASS_NATURAL_C_SHUFFLE_DIAGNOSTICS",
        "sequence_count": len(rows),
        "within_sequence_derangement_count": sum(
            row["status"] == "WITHIN_SEQUENCE_DERANGEMENT" for row in rows
        ),
        "cross_sequence_fallback_count": sum(
            row["status"] == "CROSS_SEQUENCE_FALLBACK" for row in rows
        ),
        "fallback_sequence_ids": [
            row["sequence"]
            for row in rows
            if row["status"] == "CROSS_SEQUENCE_FALLBACK"
        ],
        "valid_window_label_agreement": {},
        "marginals_equal_sequence_weight": {},
        "per_sequence": rows,
        "stratum_group_counts_are_nonadditive": True,
    }
    for stratum in ("UCR", "MULTI", "NONUCR", "ALL"):
        subset = [
            row
            for row in rows
            if stratum == "ALL" or row["stratum"] == stratum
        ]
        within = [
            row
            for row in subset
            if row["status"] == "WITHIN_SEQUENCE_DERANGEMENT"
        ]
        agreements = [
            row["valid_window_label_agreement"]
            for row in within
            if row["valid_window_label_agreement"] is not None
        ]
        result["valid_window_label_agreement"][stratum] = {
            "n_sequences": len(agreements),
            "mean": float(np.mean(agreements)) if agreements else None,
        }
        measures = {}
        for name in ("distance", "delta_t_points", "mask", "cos_q_r"):
            source_rows = [
                row["full_valid_query_marginals"][name]
                for row in within
                if name in row.get("full_valid_query_marginals", {})
            ]
            if not source_rows:
                measures[name] = {"status": "NO_WITHIN_SEQUENCE_DERANGEMENTS"}
                continue
            correct_key = (
                "valid_fraction_correct"
                if name == "mask"
                else "mean_correct"
            )
            shuffled_key = (
                "valid_fraction_shuffled"
                if name == "mask"
                else "mean_shuffled"
            )
            measures[name] = {
                "n_sequences": len(source_rows),
                "mean_correct_equal_sequence_weight": float(
                    np.mean([row[correct_key] for row in source_rows])
                ),
                "mean_shuffled_equal_sequence_weight": float(
                    np.mean([row[shuffled_key] for row in source_rows])
                ),
                "total_n_correct": int(
                    sum(
                        row.get("n_correct", row.get("n_query_patch_slots", 0))
                        for row in source_rows
                    )
                ),
                "total_n_shuffled": int(
                    sum(
                        row.get("n_shuffled", row.get("n_query_patch_slots", 0))
                        for row in source_rows
                    )
                ),
                "scope": (
                    "full valid queries"
                    if name != "cos_q_r"
                    else "up to 8 evenly spaced valid queries per sequence"
                ),
            }
        result["marginals_equal_sequence_weight"][stratum] = measures
    return result


def run_analysis(
    *,
    pool_manifest: Path,
    feature_store: Path,
    training_root: Path,
    pref_scores: Path,
    n1_scores: Path,
    grid_root: Path,
    lab_path: Path,
    vendor: Path | None,
    lineage_audit: Path,
    pref_selection_counts: Path,
    precision_diagnostic: Path,
    output: Path,
) -> dict:
    wait_for_launch_memory()
    assert_rss_limit(MAX_RSS_GIB)
    pool = pd.read_csv(
        pool_manifest, dtype={"series": str, "group": str, "stratum": str}
    )
    required = {
        "series",
        "group",
        "fold",
        "stratum",
        "label_path",
        "T",
        "sequence_index",
    }
    if not required.issubset(pool.columns):
        raise ValueError(f"P5 pool lacks {sorted(required - set(pool.columns))}")
    if (
        len(pool) != 511
        or pool.series.astype(str).nunique() != 511
        or pool.group.astype(str).nunique() != 381
    ):
        raise ValueError("W2-R analysis requires the frozen 511-sequence/381-group pool")
    if set(pool.fold.astype(int)) != {1, 2, 3, 4, 5}:
        raise ValueError("W2-R analysis fold inventory differs from preregistration")
    store = DiskBackedW2RStore(feature_store)
    if (
        store.index.get("sequence_count") != 511
        or store.index.get("token_dtype") not in ("float32", "float16")
    ):
        raise ValueError("analysis feature-store inventory is not the frozen W2-R pool")
    provenance = _audit_oof_provenance(
        pool=pool,
        store=store,
        training_root=training_root,
        lineage_audit_path=lineage_audit,
    )
    precision = json.loads(precision_diagnostic.read_text())
    if (
        precision.get("status") != "PASS_FP16_VS_FLOAT32_SCORE_DIAGNOSTIC"
        or precision.get("checkpoint_token_storage_dtype") != "float16"
        or precision.get("training_recipe_changed") is not False
        or not precision.get("selection_difference")
        or not precision.get("reselected_pair_score_delta")
    ):
        raise ValueError("float16/float32 score-and-selection diagnostic is incomplete")
    store_hashes = provenance["feature_store_hash_closure"]
    if (
        precision.get("conversion_receipt_sha256")
        != store_hashes["conversion_receipt"]["sha256"]
        or precision.get("float32_token_file_sha256_from_conversion_receipt")
        != store_hashes["float32_token_file_sha256"]
        or precision.get("float16_token_file_sha256_from_conversion_receipt")
        != store_hashes["float16_token_file_sha256"]
    ):
        raise ValueError(
            "float16/float32 diagnostic is not bound to the audited store conversion"
        )
    pref_support = _summarize_pref_effective_support(pref_selection_counts)
    lab = _load_metric_lab(lab_path, vendor)
    pref_receipt = json.loads(pref_scores.read_text())
    pref = _analyze_pref(pref_receipt)
    n1_receipt = json.loads(n1_scores.read_text())
    if (
        n1_receipt.get("status") != "PASS_W2R_N1_REPLAY"
        or int(n1_receipt.get("replay_counts", {}).get("events", -1))
        != int(n1_receipt.get("preflight_counts", {}).get("events", -2))
        or int(n1_receipt.get("replay_counts", {}).get("groups", -1))
        != int(n1_receipt.get("preflight_counts", {}).get("groups", -2))
    ):
        raise ValueError("W2-R N1 replay receipt failed frozen count validation")

    group_strata: dict[str, set[str]] = {}
    for row in pool.itertuples(index=False):
        group = str(row.group)
        stratum = str(row.stratum)
        group_strata.setdefault(group, set()).add(stratum)

    vus_ensemble_rows = {arm: {} for arm in CORE_ANALYSIS_ARMS}
    vus_stratum_rows = {
        stratum: {arm: {} for arm in CORE_ANALYSIS_ARMS}
        for stratum in ("UCR", "MULTI", "NONUCR")
    }
    vus_seed_rows = {
        seed: {arm: {} for arm in CORE_ANALYSIS_ARMS} for seed in SEEDS
    }
    ap_ensemble_rows = {arm: {} for arm in CORE_ANALYSIS_ARMS}
    ap_seed_rows = {
        seed: {arm: {} for arm in CORE_ANALYSIS_ARMS} for seed in SEEDS
    }
    nms_group_rows = {
        fraction: {arm: {} for arm in CORE_ANALYSIS_ARMS}
        for fraction in NMS_BUDGETS
    }
    nms_event_rows = {
        fraction: {arm: [] for arm in CORE_ANALYSIS_ARMS}
        for fraction in NMS_BUDGETS
    }
    attention_rows = {arm: [] for arm in CORE_ANALYSIS_ARMS}
    pcw_x30_vus_rows: dict[str, list[float]] = {}
    pcw_x30_ap_rows: dict[str, list[float]] = {}
    pcw_x30_nms_group_rows = {fraction: {} for fraction in NMS_BUDGETS}
    pcw_x30_nms_event_rows = {fraction: [] for fraction in NMS_BUDGETS}
    sequence_receipts = []
    natural_shuffle_rows = []
    event_lengths = []
    started = time.perf_counter()

    for row in pool.sort_values("series", kind="stable").itertuples(index=False):
        sequence = str(row.series)
        group = str(row.group)
        fold = int(row.fold)
        length = int(row.T)
        labels = load_label_array(str(row.label_path))
        if len(labels) != length:
            raise ValueError(f"{sequence}: label length differs from frozen P5 metadata")
        feature = store.load_sequence(sequence, load_pcw_state=False)
        starts = np.asarray(feature.starts, dtype=np.int64)
        if len(starts) != int(row.n_windows):
            raise ValueError(f"{sequence}: W2-R store window count differs from pool")
        natural_shuffle_rows.append(
            _natural_shuffle_diagnostic(
                feature,
                labels,
                sequence=sequence,
                fold=fold,
                stratum=str(row.stratum),
                sequence_index=int(row.sequence_index),
            )
        )
        pcw_x30_score = _read_pcw_x30_score(
            grid_root / f"{sequence}.npz",
            starts=starts,
            valid_windows=feature.valid_windows,
            length=length,
            lab=lab,
        )
        pcw_x30_metrics = _metric(pcw_x30_score, labels, lab)
        pcw_x30_vus_rows.setdefault(group, []).append(
            float(pcw_x30_metrics["vus_pr"])
        )
        if pcw_x30_metrics["average_precision"] is not None:
            pcw_x30_ap_rows.setdefault(group, []).append(
                float(pcw_x30_metrics["average_precision"])
            )
        for fraction in NMS_BUDGETS:
            x30_event_result = nms_event_recall(
                pcw_x30_score,
                labels,
                starts,
                budget_fraction=fraction,
            )
            if x30_event_result["event_recall"] is not None:
                pcw_x30_nms_group_rows[fraction].setdefault(group, []).append(
                    float(x30_event_result["event_recall"])
                )
            for event in _event_hits(labels, x30_event_result["selected_starts"]):
                pcw_x30_nms_event_rows[fraction].append(
                    {
                        "group": group,
                        "length": event["length"],
                        "hit": float(event["hit"]),
                    }
                )
        sequence_scores = {arm: {} for arm in CORE_ANALYSIS_ARMS}
        sequence_attention = {arm: [] for arm in CORE_ANALYSIS_ARMS}
        for arm in CORE_ANALYSIS_ARMS:
            for seed in SEEDS:
                score, attention = _read_prediction(
                    _score_path(training_root, fold, arm, seed, sequence),
                    sequence=sequence,
                    fold=fold,
                    seed=seed,
                    starts=starts,
                    valid_windows=feature.valid_windows,
                    length=length,
                )
                sequence_scores[arm][seed] = score
                if attention:
                    sequence_attention[arm].append(attention)
        intervals = event_intervals(labels)
        event_lengths.extend(end - begin for begin, end in intervals)
        for arm in CORE_ANALYSIS_ARMS:
            per_seed_metrics = {
                seed: _metric(sequence_scores[arm][seed], labels, lab)
                for seed in SEEDS
            }
            ensemble = average_seed_probabilities(
                [
                    {"point_probabilities": sequence_scores[arm][seed]}
                    for seed in SEEDS
                ]
            )["point_probabilities"]
            ensemble_metrics = _metric(ensemble, labels, lab)
            vus_ensemble_rows[arm].setdefault(group, []).append(
                ensemble_metrics["vus_pr"]
            )
            vus_stratum_rows[str(row.stratum)][arm].setdefault(
                group, []
            ).append(ensemble_metrics["vus_pr"])
            if ensemble_metrics["average_precision"] is not None:
                ap_ensemble_rows[arm].setdefault(group, []).append(
                    float(ensemble_metrics["average_precision"])
                )
            for seed in SEEDS:
                vus_seed_rows[seed][arm].setdefault(group, []).append(
                    per_seed_metrics[seed]["vus_pr"]
                )
                if per_seed_metrics[seed]["average_precision"] is not None:
                    ap_seed_rows[seed][arm].setdefault(group, []).append(
                        float(per_seed_metrics[seed]["average_precision"])
                    )
            for fraction in NMS_BUDGETS:
                event_result = nms_event_recall(
                    ensemble,
                    labels,
                    starts,
                    budget_fraction=fraction,
                )
                if event_result["event_recall"] is not None:
                    nms_group_rows[fraction][arm].setdefault(group, []).append(
                        float(event_result["event_recall"])
                    )
                for event in _event_hits(labels, event_result["selected_starts"]):
                    nms_event_rows[fraction][arm].append(
                        {
                            "group": group,
                            "length": event["length"],
                            "hit": float(event["hit"]),
                        }
                    )
            for summary in sequence_attention[arm]:
                if "attention_rank_mass" in summary:
                    attention_rows[arm].append(summary)
        sequence_receipts.append(
            {
                "sequence": sequence,
                "group": group,
                "stratum": str(row.stratum),
                "fold": fold,
                "length": length,
                "window_count": len(starts),
                "event_count": len(intervals),
                "finite_points_per_arm_seed": True,
            }
        )
        pause_if_critical()
        assert_rss_limit(MAX_RSS_GIB)

    vus_ensemble = {
        arm: _group_means(values) for arm, values in vus_ensemble_rows.items()
    }
    vus_by_seed = {
        seed: {
            arm: _group_means(values)
            for arm, values in arms.items()
        }
        for seed, arms in vus_seed_rows.items()
    }
    ap_by_seed = {
        seed: {
            arm: _group_means(values)
            for arm, values in arms.items()
        }
        for seed, arms in ap_seed_rows.items()
    }
    ap_ensemble = {
        arm: _group_means(values) for arm, values in ap_ensemble_rows.items()
    }
    pcw_x30_vus = _group_means(pcw_x30_vus_rows)
    pcw_x30_ap = _group_means(pcw_x30_ap_rows)
    common_valid_group_sets = {
        "natural_vus_pr_ensemble": _common_group_set_receipt(
            vus_ensemble,
            name="natural VUS-PR ensemble",
            expected_count=381,
        ),
        "natural_average_precision_ensemble": _common_group_set_receipt(
            ap_ensemble,
            name="natural AP ensemble",
        ),
        "pcw_x30_vus_pr": _common_group_set_receipt(
            {**vus_ensemble, "PCW_x30": pcw_x30_vus},
            name="PCW_x30 VUS-PR contrasts",
            expected_count=381,
        ),
        "pcw_x30_average_precision": _common_group_set_receipt(
            {**ap_ensemble, "PCW_x30": pcw_x30_ap},
            name="PCW_x30 AP contrasts",
        ),
        "per_seed_vus_pr": {
            str(seed): _common_group_set_receipt(
                vus_by_seed[seed],
                name=f"natural VUS-PR seed {seed}",
                expected_count=381,
            )
            for seed in SEEDS
        },
        "per_seed_average_precision": {
            str(seed): _common_group_set_receipt(
                ap_by_seed[seed],
                name=f"natural AP seed {seed}",
            )
            for seed in SEEDS
        },
        "natural_vus_pr_by_stratum": {
            stratum: _common_group_set_receipt(
                {
                    arm: _group_means(vus_stratum_rows[stratum][arm])
                    for arm in CORE_ANALYSIS_ARMS
                },
                name=f"natural VUS-PR stratum {stratum}",
            )
            for stratum in ("UCR", "MULTI", "NONUCR")
        },
        "nms_event_recall_by_budget": {
            str(fraction): _common_group_set_receipt(
                {
                    **{
                        arm: _group_means(nms_group_rows[fraction][arm])
                        for arm in CORE_ANALYSIS_ARMS
                    },
                    "PCW_x30": _group_means(
                        pcw_x30_nms_group_rows[fraction]
                    ),
                },
                name=f"NMS event recall budget {fraction}",
            )
            for fraction in NMS_BUDGETS
        },
        "p_ref_raw_scores_by_condition": {
            condition: _common_group_set_receipt(
                {
                    arm: {
                        str(group): float(value)
                        for group, value in pref_receipt[
                            "ensemble_condition_scores"
                        ][arm][condition].items()
                    }
                    for arm in PREF_ARMS
                },
                name=f"P-REF condition {condition}",
                expected_count=16,
            )
            for condition in PREF_CONDITIONS
        },
    }
    r1 = evaluate_r1(
        vus_ensemble["C"],
        vus_ensemble["C-shuffle"],
        {seed: vus_by_seed[seed]["C"] for seed in SEEDS},
        {seed: vus_by_seed[seed]["C-shuffle"] for seed in SEEDS},
    )
    primary_z = pref["ensemble_z"]["primary"]
    fixed_z = pref["ensemble_z"]["fixed_B_denominator"]
    r3 = evaluate_r3(
        vus_ensemble["C"],
        vus_ensemble["B"],
        primary_z,
        fixed_z,
    )
    r4 = evaluate_r4(primary_z, fixed_z)
    decision = decide_w2r(r1, pref["R2"], r3, r4)

    natural_contrasts = {}
    for left, right in (
        ("B", "A"),
        ("C", "C-shuffle"),
        ("C-shuffle", "B"),
        ("C", "B"),
    ):
        natural_contrasts[f"{left}_minus_{right}"] = _contrast(
            vus_ensemble[left], vus_ensemble[right], f"VUS {left}-{right}"
        )
    registered_natural_pairs = (
        ("C", "B"),
        ("C-shuffle", "B"),
        ("C", "C-shuffle"),
    )
    natural_per_seed_contrasts = {
        str(seed): {
            f"{left}_minus_{right}": _contrast(
                vus_by_seed[seed][left],
                vus_by_seed[seed][right],
                f"VUS seed {seed} {left}-{right}",
            )
            for left, right in registered_natural_pairs
        }
        for seed in SEEDS
    }
    natural_ap_contrasts = {
        f"{left}_minus_{right}": _contrast(
            ap_ensemble[left], ap_ensemble[right], f"AP {left}-{right}"
        )
        for left, right in registered_natural_pairs
    }
    natural_ap_per_seed_contrasts = {
        str(seed): {
            f"{left}_minus_{right}": _contrast(
                ap_by_seed[seed][left],
                ap_by_seed[seed][right],
                f"AP seed {seed} {left}-{right}",
            )
            for left, right in registered_natural_pairs
        }
        for seed in SEEDS
    }
    pref_raw_seed_contrasts = _pref_raw_seed_contrasts(pref_receipt)
    pref_seed_fixed_b_contrasts = _pref_seed_fixed_denominator_contrasts(pref)
    pref_seed_masking_contrasts = _pref_seed_masking_contrasts(pref)
    n1_stratified = _n1_stratified_summary(n1_receipt.get("event_rows", []))
    strata = {}
    for stratum in ("UCR", "MULTI", "NONUCR"):
        strata[stratum] = {
            arm: {
                "n_groups": len(vus_stratum_rows[stratum][arm]),
                "mean_vus_pr": (
                    float(
                        np.mean(
                            [
                                float(np.mean(values))
                                for _group, values in sorted(
                                    vus_stratum_rows[stratum][arm].items()
                                )
                            ]
                        )
                    )
                    if vus_stratum_rows[stratum][arm]
                    else None
                ),
                "group_values": {
                    group: float(np.mean(values))
                    for group, values in sorted(
                        vus_stratum_rows[stratum][arm].items()
                    )
                },
            }
            for arm in CORE_ANALYSIS_ARMS
        }
    overlapping_stratum_groups = {
        group: sorted(values)
        for group, values in group_strata.items()
        if len(values) > 1
    }
    natural_shuffle_diagnostics = _summarize_natural_shuffle_diagnostics(
        natural_shuffle_rows
    )

    nms_summary = {}
    for fraction in NMS_BUDGETS:
        nms_summary[str(fraction)] = {}
        for arm in CORE_ANALYSIS_ARMS:
            group_recall = _group_means(nms_group_rows[fraction][arm])
            nms_summary[str(fraction)][arm] = {
                "mean_group_event_recall": (
                    float(np.mean(list(group_recall.values())))
                    if group_recall
                    else None
                ),
                "n_groups": len(group_recall),
                "group_event_recall": group_recall,
                "event_group_bootstrap": _summarize_event_rows(
                    nms_event_rows[fraction][arm], value_key="hit"
                ),
                "mean_candidate_budget": float(
                    np.mean(
                        [
                            max(1, int(np.ceil(fraction * int(row["window_count"]))))
                            for row in sequence_receipts
                        ]
                    )
                ),
            }
        x30_group_recall = _group_means(pcw_x30_nms_group_rows[fraction])
        nms_summary[str(fraction)]["PCW_x30"] = {
            "mean_group_event_recall": (
                float(np.mean(list(x30_group_recall.values())))
                if x30_group_recall
                else None
            ),
            "n_groups": len(x30_group_recall),
            "group_event_recall": x30_group_recall,
            "event_group_bootstrap": _summarize_event_rows(
                pcw_x30_nms_event_rows[fraction], value_key="hit"
            ),
            "mean_candidate_budget": float(
                np.mean(
                    [
                        max(1, int(np.ceil(fraction * int(row["window_count"]))))
                        for row in sequence_receipts
                    ]
                )
            ),
        }

    nms_p01_group_means = {
        arm: _group_means(nms_group_rows[0.01][arm])
        for arm in CORE_ANALYSIS_ARMS
    }
    fixed_budget_event_recall_contrasts_p01 = {
        f"{left}_minus_{right}": _contrast(
            nms_p01_group_means[left],
            nms_p01_group_means[right],
            f"p=1% event recall {left}-{right}",
        )
        for left, right in registered_natural_pairs
    }

    long_event_terciles = None
    if event_lengths:
        cut_low, cut_high = np.quantile(
            np.asarray(event_lengths, dtype=np.float64), [1 / 3, 2 / 3]
        )
        long_event_terciles = {
            "length_cutoffs": [float(cut_low), float(cut_high)],
            "bins": {},
        }
        for arm in CORE_ANALYSIS_ARMS:
            rows = nms_event_rows[0.01][arm]
            bin_receipts = {}
            for name, predicate in (
                ("short", lambda length: length <= cut_low),
                ("middle", lambda length: cut_low < length <= cut_high),
                ("long", lambda length: length > cut_high),
            ):
                selected = [
                    row for row in rows if predicate(float(row["length"]))
                ]
                bin_receipts[name] = _summarize_event_rows(
                    selected, value_key="hit"
                )
            long_event_terciles["bins"][arm] = bin_receipts
        x30_bins = {}
        for name, predicate in (
            ("short", lambda length: length <= cut_low),
            ("middle", lambda length: cut_low < length <= cut_high),
            ("long", lambda length: length > cut_high),
        ):
            selected = [
                row
                for row in pcw_x30_nms_event_rows[0.01]
                if predicate(float(row["length"]))
            ]
            x30_bins[name] = _summarize_event_rows(selected, value_key="hit")
        long_event_terciles["bins"]["PCW_x30"] = x30_bins
        long_event_terciles["group_level_contrasts"] = {}
        for left, right in registered_natural_pairs:
            long_event_terciles["group_level_contrasts"][
                f"{left}_minus_{right}"
            ] = {}
            for bin_name in ("short", "middle", "long"):
                left_groups = long_event_terciles["bins"][left][bin_name].get(
                    "group_means", {}
                )
                right_groups = long_event_terciles["bins"][right][bin_name].get(
                    "group_means", {}
                )
                common = sorted(set(left_groups) & set(right_groups))
                if common:
                    long_event_terciles["group_level_contrasts"][
                        f"{left}_minus_{right}"
                    ][bin_name] = {
                        "n_common_groups": len(common),
                        **_contrast(
                            {group: left_groups[group] for group in common},
                            {group: right_groups[group] for group in common},
                            f"{bin_name}-event coverage {left}-{right}",
                        ),
                    }
                else:
                    long_event_terciles["group_level_contrasts"][
                        f"{left}_minus_{right}"
                    ][bin_name] = {
                        "status": "NO_COMMON_EVENT_GROUPS",
                        "n_common_groups": 0,
                    }

    attention_summary = {}
    for arm, rows in attention_rows.items():
        if not rows:
            attention_summary[arm] = {"status": "NOT_APPLICABLE"}
            continue
        rank_mass = np.mean(
            np.stack([row["attention_rank_mass"] for row in rows]), axis=0
        )
        attention_summary[arm] = {
            "status": "PASS",
            "n_sequence_seed_receipts": len(rows),
            "mean_attention_mass_by_rank": rank_mass.tolist(),
            "mean_entropy": float(
                np.mean(
                    [float(row["attention_entropy_mean"]) for row in rows]
                )
            ),
            "mean_nonzero_fraction": float(
                np.mean(
                    [float(row["attention_nonzero_fraction"]) for row in rows]
                )
            ),
        }

    raw_pref = pref_receipt["ensemble_condition_scores"]
    pref_raw_contrasts = {}
    for left, right in (
        ("C", "C-shuffle"),
        ("C", "B"),
        ("C-shuffle", "B"),
    ):
        pref_raw_contrasts[f"{left}_minus_{right}"] = {
            condition: group_bootstrap(
                {
                    group: float(
                        raw_pref[left][condition][group]
                        - raw_pref[right][condition][group]
                    )
                    for group in raw_pref[left][condition]
                }
            )
            for condition in PREF_CONDITIONS
        }
    exact_copy_summary = {}
    exact_scores = pref["exact_copy_scores"]
    for arm in CORE_ANALYSIS_ARMS:
        exact_copy_summary[arm] = {
            condition: group_bootstrap(
                {
                    group: float(
                        exact_scores[arm][condition][group]
                        - raw_pref[arm][condition][group]
                    )
                    for group in exact_scores.get(arm, {}).get(condition, {})
                }
            )
            for condition in exact_scores.get(arm, {})
        }
    pcw_x30_contrasts = {
        "vus_pr": {
            arm: _contrast(
                vus_ensemble[arm],
                pcw_x30_vus,
                f"VUS {arm}-PCW_x30",
            )
            for arm in CORE_ANALYSIS_ARMS
        },
        "average_precision": {},
    }
    for arm in CORE_ANALYSIS_ARMS:
        common_ap_groups = sorted(set(ap_ensemble[arm]) & set(pcw_x30_ap))
        pcw_x30_contrasts["average_precision"][arm] = (
            {
                "n_groups": len(common_ap_groups),
                **_contrast(
                    {
                        group: ap_ensemble[arm][group]
                        for group in common_ap_groups
                    },
                    {
                        group: pcw_x30_ap[group]
                        for group in common_ap_groups
                    },
                    f"AP {arm}-PCW_x30",
                ),
            }
            if common_ap_groups
            else {"status": "NO_COMMON_GROUPS", "n_groups": 0}
        )
    fit_receipts = []
    for fold in range(1, 6):
        path = training_root / f"fold_{fold}" / "fold_receipt.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing completed fold receipt: {path}")
        fold_receipt = json.loads(path.read_text())
        if fold_receipt.get("status") != "PASS_FOLD_TRAINING_AND_OOF":
            raise ValueError(f"{path}: fold training receipt is not successful")
        if (
            int(fold_receipt.get("fit_count", -1))
            != len(PRIMARY_TRAINING_ARMS) * len(SEEDS)
            or int(fold_receipt.get("seed_count", -1)) != len(SEEDS)
            or int(fold_receipt.get("arm_count", -1))
            != len(PRIMARY_TRAINING_ARMS)
        ):
            raise ValueError(f"{path}: fold receipt fit inventory is incomplete")
        fit_receipts.append(fold_receipt)

    peak_rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    result = {
        "status": "PASS_W2R_PREREGISTERED_R1_R4_ANALYSIS",
        "protocol": "PREREG_W2.md v3; frozen commit 639d44b",
        "sonnet_review_gate_deviation": (
            "Formal training proceeded after passing synthetic smoke and CUDA/CPU "
            "parity without waiting for READY_TO_RUN; disclosed per owner instruction."
        ),
        "training_started": True,
        "executed_training_arms": list(PRIMARY_TRAINING_ARMS),
        "scored_arms": list(CORE_ANALYSIS_ARMS),
        "deferred_arms": {
            arm: "未執行（依 W2-A1 延後）" for arm in DEFERRED_ARMS
        },
        "c_scalar_interpretation": (
            "不適用，直到 C-scalar 完成；不得據此判斷向量內容消融。"
        ),
        "pool": {
            "sequences": len(pool),
            "groups": int(pool.group.astype(str).nunique()),
            "folds": sorted(int(value) for value in pool.fold.unique()),
        },
        "R1": r1,
        "R2": pref["R2"],
        "PREF_SHUFFLE_DIAGNOSTIC": {
            "status": (
                "PREF_SHUFFLE_UNRELIABLE"
                if pref["R2"]["shuffle_unreliable"]
                else "PREF_SHUFFLE_RELIABLE"
            ),
            "threshold_z": pref["R2"]["shuffle_unreliable_threshold"],
            "c_shuffle_selection_marginals": pref_receipt.get(
                "c_shuffle_selection_marginals", {}
            ),
            "selection_marginals_include_cos_q_r": True,
        },
        "R3": r3,
        "R4": r4,
        "decision": decision,
        "R11_result_integrity_review": {
            "status": "PASS_R1_R4_CODE_AUDIT_PENDING_SECONDARY_CHECKS",
            "decision_function": "w2r_analysis.decide_w2r",
            "decision_checks": decision["checks"],
            "decision_recomputed_from_R1_R4": (
                decision == decide_w2r(r1, pref["R2"], r3, r4)
            ),
            "R3_R4_are_point_guards_not_noninferiority": True,
            "required_natural_contrasts_present": [
                "C-B",
                "C-shuffle-B",
            ],
            "deferred_descriptive_contrasts": {
                arm: "未執行（依 W2-A1 延後）" for arm in DEFERRED_ARMS
            },
            "seed_specific_natural_vus_and_ap_contrasts": True,
            "p_ref_raw_seed_and_common_B_denominator_results": True,
            "absolute_normal_repeat_increments_and_intervals": True,
            "p_ref_effective_pair_support_and_shuffle_marginals": True,
            "natural_shuffle_mask_distance_delta_t_cosine_fallback_and_label_agreement": True,
            "oof_provenance": provenance["status"],
            "fp16_float32_score_and_reselection_diagnostic": precision["status"],
            "N1_source_family_time_position_and_top_K_removal": True,
            "pending_secondary_checks": [
                "W1a halo ΔQ scoring",
                "W2-R INCART D-B scoring",
                "LEFT-k3 score comparison",
            ],
        },
        "P5_R1_reference": P5_REFERENCE_R1,
        "natural_group_mean_vus_pr": vus_ensemble,
        "natural_group_mean_ap": ap_ensemble,
        "common_valid_group_sets": common_valid_group_sets,
        "natural_per_seed_group_mean_vus_pr": vus_by_seed,
        "natural_secondary_vus_contrasts": natural_contrasts,
        "natural_per_seed_vus_contrasts": natural_per_seed_contrasts,
        "natural_secondary_ap_contrasts": natural_ap_contrasts,
        "natural_per_seed_ap_contrasts": natural_ap_per_seed_contrasts,
        "PCW_x30_baseline": {
            "grid_root": str(grid_root.resolve()),
            "group_mean_vus_pr": pcw_x30_vus,
            "group_mean_average_precision": pcw_x30_ap,
            "arm_minus_pcw_x30": pcw_x30_contrasts,
        },
        "natural_vus_by_stratum": strata,
        "groups_crossing_source_strata": overlapping_stratum_groups,
        "natural_c_shuffle_diagnostics": natural_shuffle_diagnostics,
        "fixed_budget_event_recall_curves": nms_summary,
        "fixed_budget_event_recall_p01_registered_contrasts": (
            fixed_budget_event_recall_contrasts_p01
        ),
        "long_event_recall_by_length_tercile_at_p01": long_event_terciles,
        "attention_weight_descriptions": attention_summary,
        "p_ref_raw_scale_contrasts": pref_raw_contrasts,
        "p_ref_raw_condition_scores": raw_pref,
        "p_ref_per_seed_raw_condition_scores": pref_receipt[
            "query_scores_shape_averaged_per_seed"
        ],
        "p_ref_exact_copy_minus_perturbed": exact_copy_summary,
        "p_ref_exact_copy_scores": exact_scores,
        "p_ref_primary_z": pref["ensemble_z"],
        "p_ref_arm_specific_anchor_iqr_by_group": pref["ensemble_z"][
            "anchor_iqr_by_arm_group"
        ],
        "p_ref_arm_specific_epsilon_m": pref["ensemble_z"]["epsilon_m_by_arm"],
        "p_ref_seed_z": pref["per_seed_z"],
        "p_ref_seed_fixed_B_denominator_z": pref[
            "per_seed_fixed_B_denominator_z"
        ],
        "p_ref_seed_raw_contrasts": pref_raw_seed_contrasts,
        "p_ref_seed_fixed_B_denominator_masking_contrasts": (
            pref_seed_fixed_b_contrasts
        ),
        "p_ref_seed_masking_contrasts_by_denominator": (
            pref_seed_masking_contrasts
        ),
        "p_ref_effective_pair_support": pref_support,
        "oof_provenance_audit": provenance,
        "fp16_vs_float32_score_and_selection_diagnostic": precision,
        "optimizer_and_io_costs": {
            "fold_receipts": fit_receipts,
            "training_wall_seconds_sum": float(
                sum(row["elapsed_wall_seconds"] for row in fit_receipts)
            ),
            "fit_wall_seconds_sum": float(
                sum(
                    float(fit["training_receipt"].get("fit_wall_seconds", 0.0))
                    for row in fit_receipts
                    for fit in row["fits"]
                )
            ),
            "mean_optimizer_step_seconds": float(
                np.mean(
                    [
                        float(
                            fit["training_receipt"].get(
                                "mean_optimizer_step_seconds", 0.0
                            )
                        )
                        for row in fit_receipts
                        for fit in row["fits"]
                    ]
                )
            ),
            "mean_batch_materialization_seconds_per_fit": float(
                np.mean(
                    [
                        float(
                            fit["training_receipt"].get(
                                "batch_materialization_seconds", 0.0
                            )
                        )
                        for row in fit_receipts
                        for fit in row["fits"]
                    ]
                )
            ),
        },
        "sequence_metric_receipts": sequence_receipts,
        "N1": {
            **n1_receipt,
            "stratified_source_family_and_time_position": n1_stratified,
        },
        "secondary_sections_not_included": [
            "W1a halo ΔQ scoring",
            "W2-R INCART D-B scoring",
            "LEFT-k3 score comparison",
        ],
        "analysis_wall_seconds": float(time.perf_counter() - started),
        "analysis_process_peak_rss_bytes": peak_rss_bytes,
        "analysis_process_current_rss_bytes": current_rss_bytes(),
        "minimum_free_gib_to_launch": MIN_AVAILABLE_GIB,
        "pause_running_work_below_free_gib": 4,
        "single_process_rss_limit_gib": None,
        "available_free_gib_at_end": _available_gib(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--feature-store", type=Path, required=True)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--pref-scores", type=Path, required=True)
    parser.add_argument("--n1-scores", type=Path, required=True)
    parser.add_argument("--grid-root", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--metric-vendor", type=Path)
    parser.add_argument(
        "--lineage-audit",
        type=Path,
        default=Path(__file__).with_name("w1a_lineage_preflight.json"),
    )
    parser.add_argument(
        "--pref-selection-counts",
        type=Path,
        default=Path(__file__).with_name("w2r_pref_selection_counts.json"),
    )
    parser.add_argument("--precision-diagnostic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_analysis(
        pool_manifest=args.pool_manifest,
        feature_store=args.feature_store,
        training_root=args.training_root,
        pref_scores=args.pref_scores,
        n1_scores=args.n1_scores,
        grid_root=args.grid_root,
        lab_path=args.lab,
        vendor=args.metric_vendor,
        lineage_audit=args.lineage_audit,
        pref_selection_counts=args.pref_selection_counts,
        precision_diagnostic=args.precision_diagnostic,
        output=args.output,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "R1": result["R1"],
                "R2": result["R2"],
                "R3": result["R3"],
                "R4": result["R4"],
                "decision": result["decision"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
