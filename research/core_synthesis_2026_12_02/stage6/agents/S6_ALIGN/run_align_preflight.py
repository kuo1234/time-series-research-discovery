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

from align_contract import ALIGNMENT_ARMS
from align_data import load_raw_signal_column
from align_model import count_parameters, create_alignment_model
from alignment import AlignmentConfig
from run_align_fold import _validate_pool
from run_w2r_train import _manifest_index, _verify_store
from w2r_data import DiskBackedW2RStore
from w2r_model import create_w2r_model
from w2r_training import SEEDS, BATCH_SIZE, EPOCHS, MICROBATCH_SIZE


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_source_copy_receipt(path: Path, feature_store: Path, store) -> dict:
    receipt = json.loads(path.read_text())
    resolved_store = feature_store.resolve()
    if (
        receipt.get("status") != "PASS_S6_ALIGN_SOURCE_COPY_SHA256"
        or receipt.get("source") != "kuo:~/HDD/S6_W2R_RUN_20261210"
        or receipt.get("source_read_only") is not True
        or receipt.get("staged_root") != str(resolved_store)
    ):
        raise ValueError("W2-R source-copy SHA receipt failed closed validation")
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


def run_preflight(
    *,
    pool_manifest: Path,
    feature_store: Path,
    data_dir: Path,
    copy_receipt: Path,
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

    manifest_by_name = {
        str(row.series): row._asdict() for row in pool.itertuples(index=False)
    }
    split_receipts = {}
    seen_heldout: list[str] = []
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
        seen_heldout.extend(heldout_names)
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
        "preregistration": "PREREG_ALIGN.md v1",
        "inputs": {
            "pool_manifest": str(pool_manifest.resolve()),
            "pool_manifest_sha256": _sha256_file(pool_manifest),
            "feature_store": str(feature_store.resolve()),
            "data_dir": str(data_dir.resolve()),
            "copy_receipt": str(copy_receipt.resolve()),
            "copy_receipt_sha256": _sha256_file(copy_receipt),
        },
        "training_started": False,
        "natural_scores_or_metrics_read": False,
        "heldout_labels_read": False,
        "arms": list(ALIGNMENT_ARMS),
        "seeds": list(SEEDS),
        "folds": [1, 2, 3, 4, 5],
        "planned_fit_count": len(ALIGNMENT_ARMS) * len(SEEDS) * 5,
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
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--copy-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite preflight receipt {args.output}")
    receipt = run_preflight(
        pool_manifest=args.pool_manifest,
        feature_store=args.feature_store,
        data_dir=args.data_dir,
        copy_receipt=args.copy_receipt,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
