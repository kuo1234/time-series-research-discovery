"""Layer-4/8/12 column-token storage and frozen implementation parity checks."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

LAYERS = (4, 8, 12)
N_COLS = 15
N_ROWS = 15
TOKEN_DIM = 896
STORE_FORMAT = "S6_W2Q_COLUMN_MEAN_TOKENS_V1"
EXPECTED_LINEAGE_SHA256 = (
    "50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142"
)
MAX_ENCODER_PARITY_ABS_DIFF = 2e-3
MAX_PCW_PARITY_ABS_DIFF = 1e-10


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def token_store_lineage_sha256(receipt: dict) -> str | None:
    """Read the frozen lineage hash from either supported receipt location."""
    inputs = receipt.get("inputs")
    values = [
        value
        for value in (
            receipt.get("lineage_sha256"),
            inputs.get("lineage_sha256") if isinstance(inputs, dict) else None,
        )
        if isinstance(value, str) and value
    ]
    if not values or len(set(values)) != 1:
        return None
    return values[0]


def sha256_array(values: np.ndarray, *, dtype: str | None = None) -> str:
    array = np.asarray(values, dtype=dtype) if dtype else np.asarray(values)
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def verify_frozen_pool(pool, frozen_fold_map) -> dict:
    """Fail closed unless the runtime metadata is exactly the P5 511/381 pool."""
    required = {
        "series",
        "group",
        "fold",
        "n_windows",
        "T",
        "crop",
        "starts_path",
        "label_path",
    }
    if not required.issubset(pool.columns):
        raise ValueError(f"P5 pool manifest lacks {sorted(required - set(pool.columns))}")
    frame = pool.copy()
    frame["series"] = frame.series.astype(str)
    frame["group"] = frame.group.astype(str)
    frame["fold"] = frame.fold.astype(int)
    frame["n_windows"] = frame.n_windows.astype(int)
    frame["T"] = frame["T"].astype(int)
    if (
        len(frame) != 511
        or frame.series.nunique() != 511
        or frame.group.nunique() != 381
        or int(frame.n_windows.sum()) != 101_998
        or set(frame.fold) != {1, 2, 3, 4, 5}
        or frame.groupby("group").fold.nunique().max() != 1
    ):
        raise ValueError("runtime pool differs from the frozen P5 511/381/101,998 pool")
    if frame[["n_windows", "T"]].isna().any().any() or (frame.n_windows < 1).any():
        raise ValueError("frozen P5 pool has invalid sequence geometry")

    frozen = frozen_fold_map.copy()
    sequence_column = "series" if "series" in frozen.columns else "sequence"
    if not {"group", "fold", sequence_column}.issubset(frozen.columns):
        raise ValueError("frozen P5 fold map lacks series/group/fold")
    frozen = frozen[[sequence_column, "group", "fold"]].rename(
        columns={sequence_column: "series", "group": "frozen_group", "fold": "frozen_fold"}
    )
    frozen["series"] = frozen.series.astype(str)
    frozen["frozen_group"] = frozen.frozen_group.astype(str)
    frozen["frozen_fold"] = frozen.frozen_fold.astype(int)
    merged = frame[["series", "group", "fold"]].merge(
        frozen, on="series", how="outer", validate="one_to_one", indicator=True
    )
    if (
        not merged._merge.eq("both").all()
        or not merged.group.eq(merged.frozen_group).all()
        or not merged.fold.eq(merged.frozen_fold).all()
    ):
        raise ValueError("runtime P5 pool differs from the frozen sequence/group/fold map")
    return {
        "series": len(frame),
        "groups": int(frame.group.nunique()),
        "windows": int(frame.n_windows.sum()),
        "folds": {
            str(fold): {
                "series": int(frame.fold.eq(fold).sum()),
                "groups": int(frame.loc[frame.fold.eq(fold), "group"].nunique()),
            }
            for fold in range(1, 6)
        },
    }


def column_mean_tokens(
    layer_tokens: Mapping[int, np.ndarray],
    *,
    expected_batch: int | None = None,
) -> np.ndarray:
    """Return layer-ordered float32 [N,3,15,896] means over 15 vertical rows."""
    outputs = []
    batch_size = expected_batch
    for layer in LAYERS:
        if layer not in layer_tokens:
            raise ValueError(f"encoder output is missing layer {layer}")
        tensor = layer_tokens[layer]
        if hasattr(tensor, "detach"):
            tensor = tensor.detach().float().cpu().numpy()
        values = np.asarray(tensor, dtype=np.float32)
        if values.ndim == 4 and values.shape[1:] == (N_ROWS, N_COLS, TOKEN_DIM):
            pass
        elif values.ndim == 3 and values.shape[1:] == (N_ROWS * N_COLS, TOKEN_DIM):
            values = values.reshape(-1, N_ROWS, N_COLS, TOKEN_DIM)
        else:
            raise ValueError(f"layer {layer}: unexpected token shape {values.shape}")
        if batch_size is None:
            batch_size = len(values)
        if len(values) != batch_size or not np.isfinite(values).all():
            raise ValueError(f"layer {layer}: batch size mismatch or nonfinite tokens")
        outputs.append(values.mean(axis=1, dtype=np.float32))
    result = np.stack(outputs, axis=1).astype(np.float32, copy=False)
    if result.shape != (int(batch_size), len(LAYERS), N_COLS, TOKEN_DIM):
        raise AssertionError(f"column-token shape invariant failed: {result.shape}")
    if not np.isfinite(result).all():
        raise FloatingPointError("column-average token output contains nonfinite values")
    return result


def encode_column_batch(encoder, images: np.ndarray) -> np.ndarray:
    image_array = np.asarray(images)
    if (
        image_array.ndim != 3
        or image_array.shape[1:] != (240, 240)
        or not np.issubdtype(image_array.dtype, np.integer)
    ):
        raise ValueError("encoder images must be integer grayscale [B,240,240]")
    contiguous = np.ascontiguousarray(image_array, dtype=np.uint8)
    encoded = encoder.tokens(contiguous, layers=LAYERS)
    return column_mean_tokens(encoded, expected_batch=len(contiguous))


def write_sequence_tokens(
    store_root: str | Path,
    *,
    series: str,
    group: str,
    fold: int,
    starts: Sequence[int],
    tokens: np.ndarray,
) -> dict:
    """Atomically write one sequence's only retained representation."""
    root = Path(store_root)
    series_name = str(series)
    starts_array = np.asarray(starts, dtype=np.int64)
    values = np.asarray(tokens)
    if (
        values.dtype != np.float32
        or values.shape != (len(starts_array), 3, N_COLS, TOKEN_DIM)
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"{series_name}: expected finite float32 [N,3,15,896] tokens")
    if starts_array.ndim != 1 or not len(starts_array) or np.any(np.diff(starts_array) < 0):
        raise ValueError(f"{series_name}: invalid window starts")
    destination = root / "sequences" / f"{series_name}.npy"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing W2-Q token sequence: {destination}")
    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    with temporary.open("wb") as stream:
        np.save(stream, np.ascontiguousarray(values), allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, destination)
    return {
        "series": series_name,
        "group": str(group),
        "fold": int(fold),
        "n_windows": len(starts_array),
        "token_shape": list(values.shape),
        "token_dtype": "float32",
        "token_sha256": sha256_file(destination),
        "starts_sha256": sha256_array(starts_array, dtype="<i8"),
        "path": str(destination),
    }


def finalize_sequence_token_memmap(
    store_root: str | Path,
    *,
    series: str,
    group: str,
    fold: int,
    starts: Sequence[int],
    temporary_path: str | Path,
    validation_chunk_windows: int = 256,
) -> dict:
    """Validate a batch-filled .npy memmap and atomically publish it."""
    root = Path(store_root)
    series_name = str(series)
    starts_array = np.asarray(starts, dtype=np.int64)
    temporary = Path(temporary_path)
    destination = root / "sequences" / f"{series_name}.npy"
    if validation_chunk_windows < 1:
        raise ValueError("validation chunk size must be positive")
    if (
        starts_array.ndim != 1
        or not len(starts_array)
        or np.any(np.diff(starts_array) < 0)
    ):
        raise ValueError(f"{series_name}: invalid window starts")
    if destination.exists():
        raise FileExistsError(
            f"refusing to overwrite existing W2-Q token sequence: {destination}"
        )
    values = np.load(temporary, mmap_mode="r", allow_pickle=False)
    expected = (len(starts_array), 3, N_COLS, TOKEN_DIM)
    if values.shape != expected or values.dtype != np.float32:
        raise ValueError(f"{series_name}: token memmap shape/dtype mismatch")
    for begin in range(0, len(values), validation_chunk_windows):
        if not np.isfinite(values[begin : begin + validation_chunk_windows]).all():
            raise ValueError(f"{series_name}: token memmap contains nonfinite values")
    del values
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, destination)
    return {
        "series": series_name,
        "group": str(group),
        "fold": int(fold),
        "n_windows": len(starts_array),
        "token_shape": [len(starts_array), 3, N_COLS, TOKEN_DIM],
        "token_dtype": "float32",
        "token_sha256": sha256_file(destination),
        "starts_sha256": sha256_array(starts_array, dtype="<i8"),
        "path": str(destination),
    }


def load_sequence_tokens(record: Mapping) -> np.ndarray:
    path = Path(str(record["path"]))
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    expected = (int(record["n_windows"]), 3, N_COLS, TOKEN_DIM)
    if values.shape != expected or values.dtype != np.float32:
        raise ValueError(f"{record['series']}: stored token inventory mismatch")
    return values


def verify_token_records(pool, records: Mapping[str, Mapping]) -> dict:
    """Verify every token file and starts map against the frozen pool inventory."""
    rows = {
        str(row.series): row
        for row in pool.itertuples(index=False)
    }
    if set(rows) != {str(name) for name in records} or len(rows) != 511:
        raise ValueError("W2-Q token receipt does not exactly cover the frozen 511-series pool")
    total_bytes = 0
    for series in sorted(rows):
        row = rows[series]
        record = records[series]
        starts = np.asarray(
            np.load(str(row.starts_path), mmap_mode="r", allow_pickle=False),
            dtype=np.int64,
        )
        path = Path(str(record["path"]))
        if (
            str(record.get("series")) != series
            or str(record.get("group")) != str(row.group)
            or int(record.get("fold", -1)) != int(row.fold)
            or int(record.get("n_windows", -1)) != int(row.n_windows)
            or len(starts) != int(row.n_windows)
            or record.get("starts_sha256")
            != sha256_array(starts, dtype="<i8")
            or not path.is_file()
            or sha256_file(path) != record.get("token_sha256")
        ):
            raise ValueError(f"{series}: token receipt/hash/fold provenance mismatch")
        tokens = load_sequence_tokens(record)
        if len(tokens) != len(starts):
            raise ValueError(f"{series}: token/start window inventory mismatch")
        total_bytes += path.stat().st_size
    return {
        "status": "PASS_W2Q_TOKEN_PROVENANCE",
        "sequences": len(rows),
        "windows": int(sum(int(row.n_windows) for row in rows.values())),
        "token_bytes_hashed": int(total_bytes),
    }


def write_store_receipt(
    store_root: str | Path,
    *,
    records: Sequence[Mapping],
    pool_audit: Mapping,
    code_sha256: str,
    inputs: Mapping,
) -> dict:
    root = Path(store_root)
    ordered = sorted((dict(row) for row in records), key=lambda row: row["series"])
    if (
        len(ordered) != 511
        or len({row["series"] for row in ordered}) != 511
        or sum(int(row["n_windows"]) for row in ordered) != 101_998
    ):
        raise ValueError("W2-Q token-store records do not cover the frozen P5 pool")
    payload = {
        "status": "PASS_W2Q_COLUMN_TOKEN_STORE",
        "format": STORE_FORMAT,
        "pool": dict(pool_audit),
        "layers": list(LAYERS),
        "token_shape_per_window": [3, N_COLS, TOKEN_DIM],
        "token_dtype": "float32",
        "stored_full_patch_grids": False,
        "token_store_bytes": int(sum(Path(row["path"]).stat().st_size for row in ordered)),
        "code_sha256": str(code_sha256),
        "inputs": dict(inputs),
        "sequences": ordered,
    }
    destination = root / "store_receipt.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite W2-Q store receipt: {destination}")
    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, destination)
    return payload


def compare_encoder_and_pcw_parity(
    *,
    actual_layers: Mapping[int, np.ndarray],
    cached_layer12: np.ndarray,
    p5_rr_module,
    s6_scoring_module,
    encoder_tolerance: float = MAX_ENCODER_PARITY_ABS_DIFF,
    pcw_tolerance: float = MAX_PCW_PARITY_ABS_DIFF,
) -> dict:
    """Compare layer-12 cache parity and P5/W0 PCW states on the same patch tokens."""
    actual12 = np.asarray(actual_layers[12], dtype=np.float32)
    cached = np.asarray(cached_layer12, dtype=np.float32)
    if actual12.shape != cached.shape or actual12.ndim != 3:
        raise ValueError("encoder parity requires matching [N,225,896] layer-12 tokens")
    if not np.isfinite(actual12).all() or not np.isfinite(cached).all():
        raise ValueError("encoder parity tokens must be finite")
    # lab.tokens persists its layer cache as float16. Compare against that exact
    # representation, not the unquantized float32 encoder output.
    expected_cache = actual12.astype(np.float16).astype(np.float32)
    token_delta = float(np.max(np.abs(expected_cache - cached)))
    if token_delta > encoder_tolerance:
        raise AssertionError(
            f"layer-12 encoder/cache parity {token_delta:.6g} exceeds {encoder_tolerance}"
        )
    p5_state = p5_rr_module.fit_pcw_transform(cached)
    s6_state = s6_scoring_module.fit_pcw_state(cached)
    state_deltas = [
        float(np.max(np.abs(np.asarray(left) - np.asarray(right))))
        for left, right in zip(p5_state, s6_state)
    ]
    p5_transformed = p5_rr_module.apply_pcw_transform(cached, p5_state)
    s6_transformed = s6_scoring_module.apply_pcw_state(cached, s6_state)
    transformed_delta = float(np.max(np.abs(p5_transformed - s6_transformed)))
    max_pcw_delta = max([*state_deltas, transformed_delta])
    if max_pcw_delta > pcw_tolerance:
        raise AssertionError(
            f"P5/W0 PCW parity {max_pcw_delta:.6g} exceeds {pcw_tolerance}"
        )
    return {
        "status": "PASS_ENCODER_PCW_PARITY",
        "layer12_encoder_cache_max_abs_difference": token_delta,
        "cache_storage_dtype": "float16",
        "comparison": "direct_float32_roundtripped_through_float16_vs_lab_cache",
        "encoder_tolerance": float(encoder_tolerance),
        "pcw_state_max_abs_differences": state_deltas,
        "pcw_transformed_max_abs_difference": transformed_delta,
        "pcw_tolerance": float(pcw_tolerance),
        "compared_windows": int(len(cached)),
        "compared_patches": int(cached.shape[1]),
        "compared_token_dim": int(cached.shape[2]),
    }


__all__ = [
    "EXPECTED_LINEAGE_SHA256",
    "LAYERS",
    "MAX_ENCODER_PARITY_ABS_DIFF",
    "MAX_PCW_PARITY_ABS_DIFF",
    "N_COLS",
    "STORE_FORMAT",
    "TOKEN_DIM",
    "column_mean_tokens",
    "compare_encoder_and_pcw_parity",
    "encode_column_batch",
    "finalize_sequence_token_memmap",
    "load_sequence_tokens",
    "sha256_array",
    "sha256_file",
    "verify_frozen_pool",
    "verify_token_records",
    "write_sequence_tokens",
    "write_store_receipt",
]
