#!/usr/bin/env python3
"""Label-light readiness checks for the complete S6_ALIGN pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
W2R_DIR = HERE.parent / "S6_W2R"
for path in (HERE, W2R_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from align_contract import (
    ALIGNMENT_ARMS,
    NEW_ALIGNMENT_ARMS,
    W2R_PRIMARY_ARMS,
    W2R_REQUIRED_FIT_ARMS,
    W2R_REUSED_ARM_MAP,
)
from align_binding import (
    build_w2r_reuse_binding,
    fit_receipt_count,
    sha256_json,
)
from align_data import load_raw_signal_column
from align_model import count_parameters, create_alignment_model
from alignment import AlignmentConfig
from run_align_fold import (
    _validate_pool,
    _verify_reused_w2r_fit,
    _verify_reused_w2r_prediction,
    _w2r_prediction_path,
)
from run_w2r_train import _manifest_index, _verify_store
from w2r_data import DiskBackedW2RStore
from w2r_model import create_w2r_model
from w2r_training import (
    SEEDS,
    BATCH_SIZE,
    EPOCHS,
    MICROBATCH_SIZE,
    W2RFoldStandardizer,
)

def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_source_copy_receipt(path: Path, feature_store: Path, store) -> dict:
    receipt = json.loads(path.read_text())
    resolved_store = feature_store.resolve()
    verification_mode = receipt.get(
        "verification_mode", "verified_staged_copy"
    )
    if (
        receipt.get("status") != "PASS_S6_ALIGN_SOURCE_COPY_SHA256"
        or receipt.get("source") != "kuo:~/HDD/S6_W2R_RUN_20261210"
        or receipt.get("source_read_only") is not True
        or receipt.get("staged_root") != str(resolved_store)
        or verification_mode
        not in ("verified_staged_copy", "approved_source_in_place_read_only")
    ):
        raise ValueError("W2-R source-copy SHA receipt failed closed validation")
    if verification_mode == "approved_source_in_place_read_only":
        approved_root = (
            Path.home() / "HDD" / "S6_W2R_RUN_20261210"
        ).resolve(strict=True)
        expected_store = (
            approved_root / str(receipt.get("source_store_relative", ""))
        ).resolve(strict=True)
        if (
            not expected_store.is_relative_to(approved_root)
            or expected_store != resolved_store
            or receipt.get("source_token_dtype") != "float16"
        ):
            raise ValueError(
                "in-place source verification does not identify the approved "
                "read-only feature store"
            )
    token_file = str(
        store.index.get("token_file", "pcw_tokens.float16")
    )
    required = {
        "index.json",
        token_file,
        *(
            filename
            for name, (filename, _dtype, _shape) in store.ARRAY_FILES.items()
            if name != "tokens"
        ),
        *(f"folds/fold_{fold}.json" for fold in range(1, 6)),
    }
    required.update(
        str(row["pcw_state_file"])
        for row in store.records.values()
        if row.get("pcw_state_file") is not None
    )
    entries = receipt.get("files")
    if not isinstance(entries, list):
        raise ValueError("W2-R source-copy receipt lacks per-file SHA rows")
    by_path = {}
    for row in entries:
        relative = str(row.get("relative_path", ""))
        candidate = Path(relative)
        if (
            not relative
            or candidate.is_absolute()
            or ".." in candidate.parts
            or relative in by_path
        ):
            raise ValueError(f"unsafe/duplicate source-copy path: {relative!r}")
        by_path[relative] = row
    if set(by_path) != required:
        raise ValueError("source-copy receipt file inventory differs from required store")
    if int(receipt.get("file_count", -1)) != len(required):
        raise ValueError("source-copy receipt file count is inconsistent")
    for relative in sorted(required):
        row = by_path[relative]
        source_sha = str(row.get("source_sha256", ""))
        staged_sha = str(row.get("staged_sha256", ""))
        if (
            len(source_sha) != 64
            or any(
                character not in "0123456789abcdef" for character in source_sha
            )
            or source_sha != staged_sha
        ):
            raise ValueError(f"{relative}: source/staged SHA-256 receipt mismatch")
        staged_file = (resolved_store / relative).resolve(strict=True)
        if not staged_file.is_relative_to(resolved_store) or not staged_file.is_file():
            raise ValueError(f"{relative}: staged source-copy file is missing/unsafe")
        stat = staged_file.stat()
        if (
            int(stat.st_size) != int(row.get("bytes", -1))
            or int(stat.st_mtime_ns) != int(row.get("staged_mtime_ns", -1))
        ):
            raise ValueError(f"{relative}: staged file changed after SHA verification")
    index_row = by_path["index.json"]
    if index_row["staged_sha256"] != _sha256_file(feature_store / "index.json"):
        raise ValueError("W2-R index changed after source-copy SHA verification")
    return receipt


def _verify_w2r_completion(training_root: Path) -> dict:
    """Fail closed until W2-R's primary C/C-shuffle grid is complete."""
    root = training_root.resolve()
    approved_root = (
        Path.home() / "HDD" / "S6_W2R_RUN_20261210" / "training"
    ).resolve()
    if root != approved_root:
        raise ValueError(
            "ALIGN may read W2-R fits only from the approved Kuo training root: "
            f"{approved_root}"
        )
    supervisor_path = root.parent / "train_supervisor.json"
    if not supervisor_path.is_file():
        raise FileNotFoundError(
            f"missing W2-R primary supervisor receipt: {supervisor_path}"
        )
    supervisor = json.loads(supervisor_path.read_text())
    expected_folds = {"1", "2", "3", "4", "5"}
    if (
        supervisor.get("status") != "PASS_ALL_FIVE_FOLD_SHARDS"
        or set(map(str, supervisor.get("folds", []))) != expected_folds
        or set(map(str, supervisor.get("completed", {}))) != expected_folds
        or supervisor.get("pending_folds")
        or supervisor.get("active")
    ):
        raise ValueError(
            "ALIGN training is blocked until the W2-R primary supervisor "
            "passes all five folds with no active/pending shards"
        )

    verified_fit_counts = {arm: 0 for arm in W2R_REQUIRED_FIT_ARMS}
    fold_receipt_hashes = {}
    for fold in range(1, 6):
        completion = supervisor["completed"][str(fold)]
        fold_receipt_path = root / f"fold_{fold}" / "fold_receipt.json"
        if (
            int(completion.get("return_code", -1)) != 0
            or not fold_receipt_path.is_file()
        ):
            raise ValueError(f"W2-R fold {fold} has no successful final receipt")
        fold_receipt = json.loads(fold_receipt_path.read_text())
        fold_receipt_hashes[str(fold)] = _sha256_file(fold_receipt_path)
        expected_fits = {
            (arm, seed) for arm in W2R_PRIMARY_ARMS for seed in SEEDS
        }
        observed_fits = {
            (str(row.get("arm")), int(row.get("seed", -1)))
            for row in fold_receipt.get("fits", [])
        }
        if (
            fold_receipt.get("status") != "PASS_FOLD_TRAINING_AND_OOF"
            or int(fold_receipt.get("fold", -1)) != fold
            or fold_receipt.get("run_phase") != "primary"
            or fold_receipt.get("executed_arms") != list(W2R_PRIMARY_ARMS)
            or int(fold_receipt.get("fit_count", -1)) != len(expected_fits)
            or observed_fits != expected_fits
            or str(fold_receipt.get("token_storage_dtype")) != "float16"
        ):
            raise ValueError(f"W2-R primary fold {fold} receipt failed validation")

        for arm in W2R_REQUIRED_FIT_ARMS:
            for seed in SEEDS:
                checkpoint = (
                    root
                    / "models"
                    / f"fold_{fold}"
                    / arm
                    / f"seed_{seed}.pt"
                )
                receipt_path = checkpoint.with_suffix(".receipt.json")
                if not checkpoint.is_file() or not receipt_path.is_file():
                    raise FileNotFoundError(
                        f"missing required frozen fit: {checkpoint}"
                    )
                fit_receipt = json.loads(receipt_path.read_text())
                if (
                    fit_receipt.get("status") != "PASS_TRAINED"
                    or fit_receipt.get("arm") != arm
                    or int(fit_receipt.get("seed", -1)) != seed
                    or int(fit_receipt.get("fold", -1)) != fold
                ):
                    raise ValueError(f"invalid W2-R fit receipt: {receipt_path}")
                verified_fit_counts[arm] += 1

    expected_fits_per_arm = fit_receipt_count(range(1, 6), SEEDS)
    if any(
        count != expected_fits_per_arm
        for count in verified_fit_counts.values()
    ):
        raise ValueError(
            f"W2-R reuse grid has wrong per-arm receipt counts: "
            f"{verified_fit_counts}"
        )

    for fold in range(1, 6):
        for align_arm, source_arm in W2R_REUSED_ARM_MAP.items():
            for seed in SEEDS:
                receipt_path = (
                    root
                    / "models"
                    / f"fold_{fold}"
                    / source_arm
                    / f"seed_{seed}.receipt.json"
                )
                receipt = json.loads(receipt_path.read_text())
                if (
                    receipt.get("arm") != source_arm
                    or receipt.get("status") != "PASS_TRAINED"
                ):
                    raise ValueError(
                        f"{align_arm} reuse receipt failed: {receipt_path}"
                    )

    return {
        "status": supervisor["status"],
        "supervisor": str(supervisor_path),
        "supervisor_sha256": _sha256_file(supervisor_path),
        "required_primary_arms": list(W2R_PRIMARY_ARMS),
        "verified_fit_arms": list(W2R_REQUIRED_FIT_ARMS),
        "fits_per_required_arm": expected_fits_per_arm,
        "verified_fit_count_by_arm": verified_fit_counts,
        "primary_fit_count_by_arm": {
            arm: verified_fit_counts[arm] for arm in W2R_PRIMARY_ARMS
        },
        "primary_total_fit_count": sum(
            verified_fit_counts[arm] for arm in W2R_PRIMARY_ARMS
        ),
        "fold_receipt_sha256_by_fold": fold_receipt_hashes,
    }


def run_preflight(
    *,
    pool_manifest: Path,
    feature_store: Path,
    w2r_training_root: Path,
    data_dir: Path,
    copy_receipt: Path,
    metric_lab_path: Path,
    metric_vendor_path: Path,
) -> dict:
    started = time.perf_counter()
    config = AlignmentConfig()
    config.validate()
    pool, metadata = _manifest_index(pool_manifest)
    _validate_pool(pool)
    store = DiskBackedW2RStore(feature_store, max_rss_gib=None)
    _verify_store(store, pool)
    if str(store.index.get("token_dtype")) != "float16":
        raise ValueError(
            "S6_ALIGN requires the staged W2-R fp16 token store; "
            f"found {store.index.get('token_dtype')}"
        )
    copy_receipt_data = _verify_source_copy_receipt(
        copy_receipt, feature_store, store
    )
    w2r_gate = _verify_w2r_completion(w2r_training_root)

    manifest_by_name = {
        str(row.series): row._asdict() for row in pool.itertuples(index=False)
    }
    split_receipts = {}
    heldout_by_fold = {}
    seen_heldout: list[str] = []
    standardizer_state_sha256_by_fold = {}
    verified_reused_fits = {}
    verified_reused_oof = {}
    for fold in (1, 2, 3, 4, 5):
        index_path = feature_store / "folds" / f"fold_{fold}.json"
        fold_index = json.loads(index_path.read_text())
        train_names = [str(value) for value in fold_index["training_sequences"]]
        heldout_names = [str(value) for value in fold_index["heldout_sequences"]]
        if (
            not train_names
            or not heldout_names
            or len(set(train_names)) != len(train_names)
            or len(set(heldout_names)) != len(heldout_names)
            or set(train_names) & set(heldout_names)
        ):
            raise ValueError(f"fold {fold}: malformed train/held-out sequence inventory")
        if (
            any(name not in manifest_by_name for name in train_names + heldout_names)
            or any(int(manifest_by_name[name]["fold"]) == fold for name in train_names)
            or any(int(manifest_by_name[name]["fold"]) != fold for name in heldout_names)
        ):
            raise ValueError(f"fold {fold}: feature index contradicts frozen P5 folds")
        train_groups = {str(manifest_by_name[name]["group"]) for name in train_names}
        heldout_groups = {
            str(manifest_by_name[name]["group"]) for name in heldout_names
        }
        if train_groups & heldout_groups:
            raise ValueError(f"fold {fold}: source group leaks across outer split")
        train_features = store.load_fold(fold, "training", load_pcw_state=False)
        heldout_features = store.load_fold(fold, "heldout", load_pcw_state=False)
        if set(train_features) != set(train_names) or set(heldout_features) != set(
            heldout_names
        ):
            raise ValueError(f"fold {fold}: loaded feature keys differ from fold index")
        for name, feature in {**train_features, **heldout_features}.items():
            row = manifest_by_name[name]
            if (
                int(feature.starts.max()) + 240 > int(row["T"])
                or len(feature.starts) != int(row["n_windows"])
                or str(store.records[name]["group"]) != str(row["group"])
            ):
                raise ValueError(f"{name}: token-store geometry differs from manifest")
        train_groups = store.group_map(train_names)
        fold_standardizer = W2RFoldStandardizer().fit(
            [train_features[name].e_features for name in train_names],
            [train_features[name].valid_windows for name in train_names],
            [train_groups[name] for name in train_names],
        )
        standardizer_state = fold_standardizer.state_dict()
        standardizer_state_sha256_by_fold[fold] = sha256_json(
            standardizer_state
        )
        for _align_arm, source_arm in W2R_REUSED_ARM_MAP.items():
            for seed in SEEDS:
                fit_identity = _verify_reused_w2r_fit(
                    w2r_training_root,
                    source_arm=source_arm,
                    seed=seed,
                    fold=fold,
                    standardizer_state=standardizer_state,
                )
                verified_reused_fits[(source_arm, seed, fold)] = fit_identity
                for name in heldout_names:
                    prediction_identity = _verify_reused_w2r_prediction(
                        _w2r_prediction_path(
                            w2r_training_root, fold, source_arm, seed, name
                        ),
                        sequence=name,
                        fold=fold,
                        seed=seed,
                        starts=heldout_features[name].starts,
                        valid_windows=heldout_features[name].valid_windows,
                        sequence_length=int(metadata[name]["T"]),
                    )
                    verified_reused_oof[(source_arm, seed, fold, name)] = (
                        prediction_identity
                    )
        seen_heldout.extend(heldout_names)
        heldout_by_fold[fold] = heldout_names
        split_receipts[str(fold)] = {
            "training_sequences": len(train_names),
            "training_groups": len(train_groups),
            "heldout_sequences": len(heldout_names),
            "heldout_groups": len(heldout_groups),
            "group_disjoint": True,
        }
        del train_features, heldout_features

    if len(seen_heldout) != 511 or set(seen_heldout) != set(manifest_by_name):
        raise ValueError("outer folds do not hold out each frozen sequence exactly once")

    w2r_reuse_binding = build_w2r_reuse_binding(
        training_root=w2r_training_root,
        feature_store=feature_store,
        copy_receipt_path=copy_receipt,
        pool_manifest=pool_manifest,
        metric_lab_path=metric_lab_path,
        metric_vendor_path=metric_vendor_path,
        align_evaluator_root=HERE,
        folds=(1, 2, 3, 4, 5),
        seeds=SEEDS,
        reused_arm_map=W2R_REUSED_ARM_MAP,
        heldout_by_fold=heldout_by_fold,
        standardizer_state_sha256_by_fold=standardizer_state_sha256_by_fold,
    )
    if (
        w2r_reuse_binding["w2r_supervisor_sha256"]
        != w2r_gate["supervisor_sha256"]
        or {
            str(row["fold"]): row["sha256"]
            for row in w2r_reuse_binding["w2r_fold_receipts"]
        }
        != w2r_gate["fold_receipt_sha256_by_fold"]
    ):
        raise RuntimeError("W2-R supervisor/fold receipts changed during preflight")
    for row in w2r_reuse_binding["reused_fits"]:
        validated = verified_reused_fits[
            (row["source_arm"], int(row["seed"]), int(row["fold"]))
        ]
        if (
            row["checkpoint_sha256"] != validated["checkpoint_sha256"]
            or row["fit_receipt_sha256"] != validated["receipt_sha256"]
            or row["scaler_state_sha256"]
            != validated["standardizer_state_sha256"]
        ):
            raise RuntimeError("W2-R fit/scaler changed during preflight binding")
    for row in w2r_reuse_binding["reused_oof_predictions"]:
        validated = verified_reused_oof[
            (
                row["source_arm"],
                int(row["seed"]),
                int(row["fold"]),
                row["sequence"],
            )
        ]
        if row["sha256"] != validated["sha256"]:
            raise RuntimeError("W2-R OOF changed during preflight binding")

    raw_checks = []
    for index, name in enumerate(sorted(manifest_by_name), start=1):
        row = manifest_by_name[name]
        signal = load_raw_signal_column(data_dir, name)
        feature_row = store.records[name]
        starts = np.asarray(store.maps["starts"][
            int(feature_row["window_offset"]):
            int(feature_row["window_offset"]) + int(feature_row["window_count"])
        ], dtype=np.int64)
        if (
            len(signal) != int(row["T"])
            or not len(starts)
            or int(starts.max()) + 240 > len(signal)
        ):
            raise ValueError(f"{name}: raw Data length/window geometry mismatch")
        raw_checks.append(
            {
                "sequence": name,
                "points": int(len(signal)),
                "finite": True,
            }
        )
        if index % 50 == 0:
            print(
                json.dumps(
                    {
                        "event": "preflight_raw_progress",
                        "checked": index,
                        "total": len(manifest_by_name),
                        "time_unix": time.time(),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    counts = {
        arm: count_parameters(create_alignment_model(arm))
        for arm in ALIGNMENT_ARMS
    }
    w2r_count = count_parameters(create_w2r_model("C"))
    if len(set(counts.values())) != 1 or next(iter(counts.values())) != w2r_count:
        raise ValueError(f"four-arm parameter contract failed: {counts}")
    missing_labels = sorted(
        name
        for name, row in manifest_by_name.items()
        if not Path(str(row["label_path"])).is_file()
    )
    if missing_labels:
        raise FileNotFoundError(
            f"{len(missing_labels)} frozen point-label paths are not staged; "
            f"first missing sequence: {missing_labels[0]}"
        )
    return {
        "status": "PASS_S6_ALIGN_PILOT_PREFLIGHT",
        "preregistration": "PREREG_ALIGN.md v1 + ALIGN-A1/A2",
        "inputs": {
            "pool_manifest": str(pool_manifest.resolve()),
            "pool_manifest_sha256": _sha256_file(pool_manifest),
            "feature_store": str(feature_store.resolve()),
            "w2r_training_root": str(w2r_training_root.resolve()),
            "w2r_supervisor": w2r_gate["supervisor"],
            "w2r_supervisor_sha256": w2r_gate["supervisor_sha256"],
            "data_dir": str(data_dir.resolve()),
            "copy_receipt": str(copy_receipt.resolve()),
            "copy_receipt_sha256": _sha256_file(copy_receipt),
            "metric_lab": str(metric_lab_path.resolve()),
            "metric_vendor": str(metric_vendor_path.resolve()),
        },
        "training_started": False,
        "natural_scores_or_metrics_read": False,
        "heldout_labels_read": False,
        "arms": list(ALIGNMENT_ARMS),
        "newly_trained_arms": ["C-align", "C-misalign"],
        "reused_w2r_arms": W2R_REUSED_ARM_MAP,
        "seeds": list(SEEDS),
        "folds": [1, 2, 3, 4, 5],
        "planned_fit_count": fit_receipt_count(range(1, 6), SEEDS)
        * len(NEW_ALIGNMENT_ARMS),
        "planned_fit_count_by_new_arm": {
            arm: fit_receipt_count(range(1, 6), SEEDS)
            for arm in NEW_ALIGNMENT_ARMS
        },
        "w2r_completion_gate": w2r_gate,
        "w2r_reuse_binding": w2r_reuse_binding,
        "w2r_reuse_binding_sha256": w2r_reuse_binding["binding_sha256"],
        "training_recipe": {
            "epochs": EPOCHS,
            "effective_batch_size": BATCH_SIZE,
            "microbatch_size": MICROBATCH_SIZE,
            "gradient_accumulation_microbatches": BATCH_SIZE // MICROBATCH_SIZE,
            "optimizer": "W2-R/P5 A1-2 AdamW",
        },
        "alignment": {
            "bandwidth": config.bandwidth,
            "temperature": config.temperature,
            "confidence_threshold": config.confidence_threshold,
            "misalign_seed": config.control_seed,
            "raw_signal_column_only": True,
        },
        "pool": {
            "sequences": int(len(pool)),
            "groups": int(pool.group.astype(str).nunique()),
            "windows": int(pool.n_windows.astype(int).sum()),
            "folds": split_receipts,
        },
        "token_store": {
            "root": str(feature_store.resolve()),
            "dtype": str(store.index["token_dtype"]),
            "index_sha256": _sha256_file(feature_store / "index.json"),
            "sequence_count": int(store.index["sequence_count"]),
            "total_windows": int(store.index["total_windows"]),
            "source_store_copy_verified_by": (
                str(copy_receipt.resolve())
            ),
            "copy_source": copy_receipt_data["source"],
            "copy_file_count": int(copy_receipt_data["file_count"]),
        },
        "parameter_count_by_arm": counts,
        "raw_signal_sequences_checked": len(raw_checks),
        "raw_signal_points": int(sum(row["points"] for row in raw_checks)),
        "raw_signal_data_sha256_not_calculated": True,
        "label_paths_exist": True,
        "elapsed_wall_seconds": float(time.perf_counter() - started),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--feature-store", type=Path, required=True)
    parser.add_argument("--w2r-training-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--copy-receipt", type=Path, required=True)
    parser.add_argument("--metric-lab", type=Path, required=True)
    parser.add_argument("--metric-vendor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite preflight receipt {args.output}")
    receipt = run_preflight(
        pool_manifest=args.pool_manifest,
        feature_store=args.feature_store,
        w2r_training_root=args.w2r_training_root,
        data_dir=args.data_dir,
        copy_receipt=args.copy_receipt,
        metric_lab_path=args.metric_lab,
        metric_vendor_path=args.metric_vendor,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
