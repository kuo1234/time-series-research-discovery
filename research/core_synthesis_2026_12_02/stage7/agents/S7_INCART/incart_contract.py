"""Shared, label-free constants and helpers for the S7 INCART guard (EDB-A8/A9).

This module is imported by both the modelling side and the custodian side.  It
must never name a label directory, open a label file, or compute a metric.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
AGENTS = HERE.parent

# D-B geometry (P5 D-B / S5-P4 external preparation): first 40,000 points.
CROP_POINTS = 40_000
SAMPLING_RATE_HZ = 257.0
TRAIN_END = 15_420
WINDOW = 240
STRIDE = 60
N_COLS = 15
COL_POINTS = 16
D_TOKEN = 896
N_WINDOWS = (CROP_POINTS - WINDOW) // STRIDE + 1  # 663
N_RECORDS = 75
EXPECTED_ELIGIBLE_SCOPE = (56, 27)  # registered D-B common scope: records, patients

SEEDS = (20261208, 20261209, 20261210)
FIXED_SCORES = ("B0", "R1a", "R1b-x30", "R1b-k3", "R2", "B0__T7_k3")  # P4 order
PT_SCORE = "PT"
INPUT_SCORES = (*FIXED_SCORES, PT_SCORE)

# Systems that may be scored on INCART, and the A9 control of each guard.
GUARDED_SYSTEMS = ("P2", "P3-RANK", "P3-PATH", "P4-ROUTE")
DIAGNOSTIC_SYSTEMS = ("P4-ROUTE+PT",)
REFERENCE_SYSTEMS = ("B0", "P1")
GUARD_CONTROL = {
    "P2": "P1",
    "P3-RANK": "P2",
    "P3-PATH": "P2",
    "P4-ROUTE": "P2",
}
GUARD_THRESHOLD = -0.020
# Only absorbs float rounding of a mean of differences; see README.
GUARD_FLOAT_TOLERANCE = 1e-12

STATUS_MET = "MET"
STATUS_NOT_MET = "NOT_MET"
STATUS_UNAVAILABLE = "NOT_MET_UNAVAILABLE"

BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 202712100504
VUS_SLIDING_WINDOW = 100

INPUT_SCHEMA = "s7-incart-inputs-v1"
FREEZE_SCHEMA = "s7-incart-score-freeze-v1"
GUARD_SCHEMA = "s7-incart-guard-v1"


class IncartContractError(RuntimeError):
    """Raised for any malformed or unverifiable INCART artefact."""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise IncartContractError(message)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    header = f"{array.dtype.str}|{array.shape}|".encode("utf-8")
    return sha256_bytes(header + array.tobytes())


def id_list_sha256(ids: Sequence[str]) -> str:
    return sha256_bytes("\n".join(sorted(map(str, ids))).encode("utf-8"))


def safe_stem(value: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return clean or sha256_bytes(str(value).encode("utf-8"))[:16]


def normalize_patient(value) -> str:
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return str(value).strip()


def registered_starts(length: int = CROP_POINTS) -> np.ndarray:
    return np.arange(0, int(length) - WINDOW + 1, STRIDE, dtype=np.int64)


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value)!r}")


def atomic_json(path: Path, value: Mapping, *, overwrite: bool = False) -> str:
    path = Path(path)
    if path.exists() and not overwrite:
        raise IncartContractError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    staged.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False,
                   default=_json_default) + "\n",
        encoding="utf-8",
    )
    staged.replace(path)
    return file_sha256(path)


def atomic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> str:
    path = Path(path)
    if path.exists():
        raise IncartContractError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(staged, **{str(k): np.asarray(v) for k, v in arrays.items()})
    with np.load(staged, allow_pickle=False) as check:
        require(sorted(check.files) == sorted(map(str, arrays)), f"{path}: round trip keys")
        for key, value in arrays.items():
            require(np.array_equal(check[str(key)], np.asarray(value)), f"{path}/{key}: round trip")
    staged.replace(path)
    return file_sha256(path)


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def freeze_dir(root: Path, name: str) -> Path:
    return Path(root) / safe_stem(name)


def load_verified_freeze(root: Path, name: str) -> tuple[dict, dict[str, np.ndarray]]:
    """Re-verify one frozen score set (receipt, file hash, per-record hashes).

    Used by the custodian before any label is read.  Raises
    ``FileNotFoundError`` when absent and ``IncartContractError`` when invalid.
    """
    folder = freeze_dir(root, name)
    receipt_path = folder / "receipt.json"
    if not receipt_path.is_file():
        raise FileNotFoundError(f"no INCART score freeze for {name}: {receipt_path}")
    receipt = read_json(receipt_path)
    require(receipt.get("schema") == FREEZE_SCHEMA and receipt.get("system") == name,
            f"{name}: freeze receipt schema/system")
    require(receipt.get("labels_read") is False and receipt.get("metrics_computed") is False,
            f"{name}: freeze was not label-free")
    scores_path = folder / "scores.npz"
    require(scores_path.is_file() and file_sha256(scores_path) == receipt.get("scores_file_sha256"),
            f"{name}: score file hash mismatch")
    with np.load(scores_path, allow_pickle=False) as archive:
        scores = {key: np.asarray(archive[key], dtype=np.float64) for key in archive.files}
    ids = sorted(scores)
    require(ids == sorted(receipt.get("per_record_sha256", {}))
            and id_list_sha256(ids) == receipt.get("record_ids_sha256")
            and len(ids) == receipt.get("n_records"), f"{name}: record set differs from receipt")
    for rid in ids:
        value = scores[rid]
        require(value.ndim == 1 and len(value) == receipt["lengths"][rid]
                and np.isfinite(value).all(), f"{name}/{rid}: malformed scores")
        require(array_sha256(value.astype(np.float32)) == receipt["per_record_sha256"][rid],
                f"{name}/{rid}: per-record hash mismatch")
    receipt["receipt_file_sha256"] = file_sha256(receipt_path)
    return receipt, scores
