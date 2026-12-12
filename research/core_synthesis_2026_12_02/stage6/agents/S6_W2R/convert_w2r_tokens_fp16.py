#!/usr/bin/env python3
"""Create and optionally activate an audited float16 shadow token store.

The original float32 token file and receipts are retained unchanged. Selection
arrays, PCW states, E features, folds, and all training inputs other than the
storage rounding of token vectors are carried over verbatim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

FLOAT32_STATUS = "PASS_FLOAT32_MEMMAP_STORE"
FLOAT16_STATUS = "PASS_FLOAT16_MEMMAP_STORE"
FLOAT16_FORMAT = "S6_W2R_PCW_TOKEN_MEMMAP_F16_V1"
TOKEN_SHAPE = (225, 896)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(values: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(values)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def _available_gib() -> int:
    output = subprocess.check_output(["free", "-g"], text=True)
    for line in output.splitlines():
        fields = line.split()
        if fields and fields[0] == "Mem:":
            return int(fields[6])
    raise RuntimeError("free -g did not report Mem available")


def _wait_for_start_memory(minimum_gib: int = 6) -> int:
    while True:
        available = _available_gib()
        if available >= minimum_gib:
            return available
        print(
            f"PAUSED_LOW_FREE_GIB={available}; waiting for >= {minimum_gib}",
            flush=True,
        )
        time.sleep(30)


def _pause_if_critical(minimum_gib: int = 4) -> None:
    while True:
        available = _available_gib()
        if available >= minimum_gib:
            return
        print(
            f"PAUSED_LOW_FREE_GIB={available}; resume at >= {minimum_gib}",
            flush=True,
        )
        time.sleep(30)


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def _active_w2r_fit_pids() -> list[int]:
    active = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if any(Path(arg.decode(errors="replace")).name == "run_w2r_train.py" for arg in argv):
            active.append(int(entry.name))
    return active


def convert_store(
    feature_store: Path,
    receipt_path: Path,
    conversion_receipt: Path,
    *,
    chunk_windows: int = 16,
    activate: bool = False,
) -> dict:
    """Convert sequence-aligned token rows and emit hash-checked receipts."""
    if chunk_windows < 1:
        raise ValueError("chunk_windows must be positive")
    if activate and _active_w2r_fit_pids():
        raise RuntimeError("refusing to convert/activate while W2-R fits are running")
    available_before = _wait_for_start_memory()
    index_path = feature_store / "index.json"
    source_index_bytes = index_path.read_bytes()
    source_receipt_bytes = receipt_path.read_bytes()
    source_index = json.loads(source_index_bytes)
    source_receipt = json.loads(source_receipt_bytes)
    if (
        source_index.get("status") != FLOAT32_STATUS
        or source_index.get("format") != "S6_W2R_PCW_TOKEN_MEMMAP_V1"
        or source_index.get("token_dtype") != "float32"
        or source_receipt.get("status") != FLOAT32_STATUS
        or source_receipt.get("root") != str(feature_store.resolve())
        or int(source_index.get("sequence_count", -1)) != 511
        or int(source_index.get("total_windows", -1))
        != int(source_receipt.get("total_windows", -2))
    ):
        raise ValueError("source W2-R float32 store receipt failed validation")

    total_windows = int(source_index["total_windows"])
    source_token_file = feature_store / "pcw_tokens.float32"
    output_token_file = feature_store / "pcw_tokens.float16"
    temporary_token_file = feature_store / "pcw_tokens.float16.tmp"
    if output_token_file.exists() or temporary_token_file.exists():
        raise FileExistsError(
            "float16 output already exists; preserve it and inspect before retrying"
        )
    expected_source_bytes = total_windows * int(np.prod(TOKEN_SHAPE)) * 4
    if source_token_file.stat().st_size != expected_source_bytes:
        raise ValueError("float32 token file size differs from the frozen index")

    source_hashes = source_receipt.get("token_hash_receipts", {})
    sequence_receipts = {
        str(row["sequence"]): row
        for row in source_receipt.get("sequence_receipts", [])
    }
    sequences = source_index.get("sequences", {})
    if (
        len(source_hashes) != 511
        or set(source_hashes) != set(sequences)
        or set(sequence_receipts) != set(sequences)
    ):
        raise ValueError("float32 source sequence hash inventory is incomplete")

    source = np.memmap(
        source_token_file,
        dtype=np.float32,
        mode="r",
        shape=(total_windows, *TOKEN_SHAPE),
    )
    started = time.perf_counter()
    source_file_hash = hashlib.sha256()
    output_file_hash = hashlib.sha256()
    stored_float32_hashes: dict[str, str] = {}
    stored_float16_hashes: dict[str, str] = {}
    total_elements = 0
    squared_error_sum = 0.0
    max_abs_error = 0.0
    max_norm_error = 0.0

    try:
        with temporary_token_file.open("xb") as stream:
            stream.truncate(total_windows * int(np.prod(TOKEN_SHAPE)) * 2)
            stream.flush()
            os.fsync(stream.fileno())
        target = np.memmap(
            temporary_token_file,
            dtype=np.float16,
            mode="r+",
            shape=(total_windows, *TOKEN_SHAPE),
        )
        cursor = 0
        chunks_since_memory_gate = 0
        ordered = sorted(
            sequences.items(),
            key=lambda item: int(item[1]["window_offset"]),
        )
        for name, row in ordered:
            _pause_if_critical()
            begin = int(row["window_offset"])
            end = begin + int(row["window_count"])
            if begin != cursor or end > total_windows:
                raise ValueError(f"{name}: source index has a gap or overlap")
            stored_source_hash = hashlib.sha256()
            rounded_hash = hashlib.sha256()
            for chunk_begin in range(begin, end, chunk_windows):
                chunks_since_memory_gate += 1
                if chunks_since_memory_gate >= 64:
                    _pause_if_critical()
                    chunks_since_memory_gate = 0
                chunk_end = min(end, chunk_begin + chunk_windows)
                original = np.asarray(source[chunk_begin:chunk_end])
                if original.dtype != np.float32 or not np.isfinite(original).all():
                    raise FloatingPointError(f"{name}: source token chunk is malformed")
                contiguous_source = np.ascontiguousarray(original)
                source_bytes = contiguous_source.view(np.uint8)
                stored_source_hash.update(source_bytes)
                source_file_hash.update(source_bytes)

                rounded = original.astype(np.float16)
                if not np.isfinite(rounded).all():
                    raise FloatingPointError(f"{name}: float16 conversion overflowed")
                target[chunk_begin:chunk_end] = rounded
                rounded_contiguous = np.ascontiguousarray(rounded)
                rounded_bytes = rounded_contiguous.view(np.uint8)
                rounded_hash.update(rounded_bytes)
                output_file_hash.update(rounded_bytes)

                delta = original.astype(np.float32) - rounded.astype(np.float32)
                max_abs_error = max(max_abs_error, float(np.max(np.abs(delta))))
                squared_error_sum += float(
                    np.square(delta, dtype=np.float64).sum(dtype=np.float64)
                )
                original_norm = np.linalg.norm(original, axis=-1)
                rounded_norm = np.linalg.norm(
                    rounded.astype(np.float32), axis=-1
                )
                max_norm_error = max(
                    max_norm_error,
                    float(np.max(np.abs(original_norm - rounded_norm))),
                )
                total_elements += int(original.size)
            actual_stored_source_hash = stored_source_hash.hexdigest()
            # The frozen token_hash_receipts hash the raw L12 cache input, not
            # the PCW-transformed token rows stored in this memmap.
            if str(sequence_receipts[name].get("token_sha256")) != str(
                source_hashes[name]
            ):
                raise ValueError(f"{name}: raw-L12 source receipt is inconsistent")
            actual_rounded_hash = rounded_hash.hexdigest()
            stored_float32_hashes[name] = actual_stored_source_hash
            stored_float16_hashes[name] = actual_rounded_hash
            cursor = end
            if len(stored_float16_hashes) % 16 == 0:
                print(
                    "CONVERT_PROGRESS "
                    f"sequences={len(stored_float16_hashes)}/511 "
                    f"windows={cursor}/{total_windows} "
                    f"elapsed_seconds={time.perf_counter() - started:.1f} "
                    f"available_gib={_available_gib()}",
                    flush=True,
                )
        if cursor != total_windows:
            raise ValueError("float32 source token inventory is not fully covered")
        target.flush()
        del target
        with temporary_token_file.open("rb") as stream:
            os.fsync(stream.fileno())
        if temporary_token_file.stat().st_size != total_windows * 225 * 896 * 2:
            raise ValueError("float16 token file has an unexpected size")
        os.replace(temporary_token_file, output_token_file)
    finally:
        del source

    elapsed = time.perf_counter() - started
    estimate = dict(source_index["estimated_bytes"])
    estimate.pop("pcw_tokens_float32", None)
    estimate["pcw_tokens_float16"] = total_windows * 225 * 896 * 2
    estimate["total"] = (
        int(source_index["estimated_bytes"]["total"])
        - expected_source_bytes
        + estimate["pcw_tokens_float16"]
    )

    new_index = dict(source_index)
    new_index.update(
        {
            "format": FLOAT16_FORMAT,
            "status": FLOAT16_STATUS,
            "token_dtype": "float16",
            "token_file": output_token_file.name,
            "source_float32_token_file": source_token_file.name,
            "source_float32_index_sha256": hashlib.sha256(
                source_index_bytes
            ).hexdigest(),
            "source_float32_receipt_sha256": hashlib.sha256(
                source_receipt_bytes
            ).hexdigest(),
            "stored_pcw_token_hash_receipts_float32": stored_float32_hashes,
            "stored_pcw_token_hash_receipts_float16": stored_float16_hashes,
            "estimated_bytes": estimate,
        }
    )
    new_receipt = dict(source_receipt)
    new_receipt.update(
        {
            "status": FLOAT16_STATUS,
            "token_dtype": "float16",
            "token_file": output_token_file.name,
            "source_float32_token_file": source_token_file.name,
            "source_float32_index_sha256": new_index[
                "source_float32_index_sha256"
            ],
            "source_float32_receipt_sha256": new_index[
                "source_float32_receipt_sha256"
            ],
            # Preserve the frozen raw-L12 source hashes unchanged. The actual
            # memmap-value hashes are separately named and never conflated.
            "stored_pcw_token_hash_receipts_float32": stored_float32_hashes,
            "stored_pcw_token_hash_receipts_float16": stored_float16_hashes,
            "token_hash_receipts": source_hashes,
            "sequence_receipts": list(sequence_receipts.values()),
            "estimated_bytes": estimate,
            "source_float32_estimated_bytes": source_index["estimated_bytes"],
        }
    )
    audit = {
        "status": "PASS_FLOAT16_TOKEN_STORE_CONVERSION",
        "source_status": FLOAT32_STATUS,
        "active_status": FLOAT16_STATUS if activate else FLOAT32_STATUS,
        "source_token_dtype": "float32",
        "converted_token_dtype": "float16",
        "source_token_file": str(source_token_file),
        "source_token_file_bytes": expected_source_bytes,
        "source_float32_token_sha256": source_file_hash.hexdigest(),
        "converted_token_file": str(output_token_file),
        "converted_token_file_bytes": output_token_file.stat().st_size,
        "converted_token_file_sha256": output_file_hash.hexdigest(),
        "sequence_count": len(stored_float16_hashes),
        "total_windows": total_windows,
        "token_element_count": total_elements,
        "max_abs_rounding_error": max_abs_error,
        "rmse_rounding_error": float(
            np.sqrt(squared_error_sum / max(total_elements, 1))
        ),
        "max_per_patch_l2_norm_error": max_norm_error,
        "logical_store_bytes_before": int(source_index["estimated_bytes"]["total"]),
        "logical_store_bytes_after": int(estimate["total"]),
        "original_float32_file_retained": True,
        "training_compute_dtype": "float32 after reading/casting stored tokens",
        "training_recipe_changed": False,
        "available_gib_before_conversion": available_before,
        "elapsed_wall_seconds": float(elapsed),
        "index_sha256_before": new_index["source_float32_index_sha256"],
        "receipt_sha256_before": new_index["source_float32_receipt_sha256"],
    }

    index_candidate = feature_store / "index.float16.json"
    receipt_candidate = receipt_path.with_name("feature_store_receipt.float16.json")
    _atomic_json(index_candidate, new_index)
    _atomic_json(receipt_candidate, new_receipt)

    if activate:
        if _active_w2r_fit_pids():
            raise RuntimeError("refusing to activate float16 while a W2-R fit is running")
        if hashlib.sha256(index_path.read_bytes()).hexdigest() != audit[
            "index_sha256_before"
        ] or hashlib.sha256(receipt_path.read_bytes()).hexdigest() != audit[
            "receipt_sha256_before"
        ]:
            raise RuntimeError("float32 source index/receipt changed during conversion")
        index_backup = feature_store / "index.float32.json"
        receipt_backup = receipt_path.with_name("feature_store_receipt.float32.json")
        for source_path, backup_path, expected_hash in (
            (index_path, index_backup, audit["index_sha256_before"]),
            (receipt_path, receipt_backup, audit["receipt_sha256_before"]),
        ):
            if backup_path.exists():
                if _sha256_file(backup_path) != expected_hash:
                    raise FileExistsError(f"conflicting provenance backup: {backup_path}")
            else:
                shutil.copy2(source_path, backup_path)
        os.replace(index_candidate, index_path)
        os.replace(receipt_candidate, receipt_path)

    _atomic_json(conversion_receipt, audit)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-store", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--conversion-receipt", type=Path, required=True)
    parser.add_argument("--chunk-windows", type=int, default=16)
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            convert_store(
                args.feature_store,
                args.receipt,
                args.conversion_receipt,
                chunk_windows=args.chunk_windows,
                activate=args.activate,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
