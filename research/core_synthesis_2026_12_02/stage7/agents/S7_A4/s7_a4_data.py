#!/usr/bin/env python3
"""Executed-module and data-bytes binding for the S7-A4 evaluator (R11-5C / R11-5D).

* ``load_s4_metrics_module`` loads ``s4_metrics`` from exactly one place — the
  ``--metrics-dir`` file whose SHA-256 is already part of the parity fingerprint — by
  hashing the bytes and executing *those bytes*.  The evaluator and every label
  loader use that single module object; nothing else is imported by name.
* A data receipt freezes, per ID, the SHA-256 of the NPZ file and of the canonical
  ``x`` (float64) / ``label`` (uint8) arrays the evaluator actually reads, with
  length and dtype.  ``VerifiedRecordLoader`` re-checks every record against it on
  every load.  The raw-series CSV SHA from the manifest is recorded in a *separate*
  field and is never treated as an array digest.
"""
from __future__ import annotations

import hashlib
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np

sys.dont_write_bytecode = True

RECEIPT_SCHEMA = "s7-a4-data-receipt-v1"
METRICS_FILE = "s4_metrics.py"


class DataBindingError(RuntimeError):
    """The module or data actually used differs from what was fingerprinted."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def id_set_sha256(ids: Iterable[str]) -> str:
    return sha256_bytes("\n".join(sorted({str(i) for i in ids})).encode("utf-8"))


@dataclass(frozen=True)
class LoadedMetrics:
    module: types.ModuleType
    path: Path
    sha256: str


def load_s4_metrics_module(
    metrics_dir: Path, *, expected_sha256: str | None = None,
) -> LoadedMetrics:
    """Execute ``<metrics_dir>/s4_metrics.py`` from the very bytes that were hashed."""
    path = (Path(metrics_dir) / METRICS_FILE).resolve(strict=True)
    source = path.read_bytes()
    digest = sha256_bytes(source)
    if expected_sha256 is not None and digest != expected_sha256:
        raise DataBindingError(
            f"{path}: SHA-256 {digest} differs from the fingerprinted s4_metrics "
            f"{expected_sha256}"
        )
    module = types.ModuleType("s4_metrics_s7a4_verified")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)  # noqa: S102
    if Path(module.__file__).resolve() != path or sha256_file(path) != digest:
        raise DataBindingError(f"{path}: file changed while it was being loaded")
    for name in ("load_record", "evaluate_one"):
        if not callable(getattr(module, name, None)):
            raise DataBindingError(f"{path} lacks {name}()")
    return LoadedMetrics(module=module, path=path, sha256=digest)


def assert_single_metrics_source(metrics_dir: Path, harness_dir: Path) -> None:
    """A second, different ``s4_metrics.py`` next to the harness would be ambiguous."""
    other = Path(harness_dir) / METRICS_FILE
    mine = Path(metrics_dir) / METRICS_FILE
    if other.is_file() and other.resolve() != mine.resolve():
        if sha256_file(other) != sha256_file(mine):
            raise DataBindingError(
                f"{other} differs from the fingerprinted {mine}; refuse to guess "
                "which s4_metrics is meant"
            )


def npz_path(data_dir: Path, sid: str) -> Path:
    """Same resolution as ``s4_metrics.load_record`` (pinned by the module SHA)."""
    key = hashlib.sha256(sid.encode()).hexdigest()[:24]
    path = Path(data_dir) / f"{key}.npz"
    if not path.exists():
        path = Path(data_dir) / key / "series.npz"
    return path


def array_digests(record: Mapping) -> dict:
    x = np.asarray(record["x"])
    label = np.asarray(record["label"])
    x64 = np.ascontiguousarray(x, dtype=np.float64)
    y8 = np.ascontiguousarray(label, dtype=np.uint8)
    return {
        "x_dtype": str(x.dtype), "x_shape": list(x.shape),
        "x_float64_sha256": sha256_bytes(x64.tobytes()),
        "label_dtype": str(label.dtype), "label_shape": list(label.shape),
        "label_uint8_sha256": sha256_bytes(y8.tobytes()),
        "x_len": int(x.shape[0]) if x.ndim else 0,
        "label_len": int(label.shape[0]) if label.ndim else 0,
    }


def entry_for(
    sid: str, data_dir: Path, module: types.ModuleType,
    manifest_source_sha256: str | None,
) -> dict:
    record = module.load_record(Path(data_dir), sid)
    path = npz_path(data_dir, sid)
    if not path.is_file():
        raise DataBindingError(f"{sid}: NPZ not found at {path}")
    entry = {
        "id": sid,
        "npz_file": str(path.relative_to(Path(data_dir))),
        "npz_sha256": sha256_file(path),
        **array_digests(record),
        # distinct meaning: the *source CSV* SHA claimed by the manifest, not an NPZ/array digest
        "manifest_source_csv_sha256_claim": manifest_source_sha256,
    }
    if entry["x_len"] != entry["label_len"]:
        raise DataBindingError(f"{sid}: x/label length mismatch")
    return entry


def build_receipt(
    ids: Iterable[str], data_dir: Path, loaded: LoadedMetrics, *,
    manifest_sha256: str, parity_json_sha256: str, cohort_ids_sha256: str,
    source_sha_by_id: Mapping[str, str | None], created_unix: float,
) -> dict:
    ordered = sorted({str(i) for i in ids})
    entries = {
        sid: entry_for(sid, data_dir, loaded.module, source_sha_by_id.get(sid))
        for sid in ordered
    }
    return {
        "schema": RECEIPT_SCHEMA,
        "created_unix": created_unix,
        "frozen_after_parity": True,
        "s4_metrics_module_sha256": loaded.sha256,
        "data_manifest_sha256": manifest_sha256,
        "parity_json_sha256": parity_json_sha256,
        "cohort_ids_sha256": cohort_ids_sha256,
        "n_ids": len(ordered),
        "receipt_ids_sha256": id_set_sha256(ordered),
        "digest_definition": {
            "x_float64_sha256": "sha256 of C-contiguous float64 bytes of record['x']",
            "label_uint8_sha256": "sha256 of C-contiguous uint8 bytes of record['label']",
            "npz_sha256": "sha256 of the NPZ file bytes",
            "manifest_source_csv_sha256_claim": "raw-series CSV SHA claimed by the manifest; "
                                                "NOT an array or NPZ digest",
        },
        "entries": entries,
    }


def verify_entry(sid: str, record: Mapping, entry: Mapping, *, data_dir: Path | None = None) -> None:
    got = array_digests(record)
    for key in ("x_dtype", "x_shape", "x_len", "x_float64_sha256",
                "label_dtype", "label_shape", "label_len", "label_uint8_sha256"):
        if got[key] != entry.get(key):
            raise DataBindingError(
                f"{sid}: {key} differs from the frozen receipt "
                f"(now {got[key]!r}, receipt {entry.get(key)!r})"
            )
    if data_dir is not None:
        path = Path(data_dir) / str(entry["npz_file"])
        if not path.is_file() or sha256_file(path) != entry.get("npz_sha256"):
            raise DataBindingError(f"{sid}: NPZ file SHA-256 differs from the receipt")


class VerifiedRecordLoader:
    """``load_record`` that refuses any record not matching the frozen receipt."""

    def __init__(self, data_dir: Path, loaded: LoadedMetrics, receipt: Mapping):
        self.data_dir = Path(data_dir)
        self.module = loaded.module
        self.entries = receipt["entries"]
        self.loads = 0

    def __call__(self, sid: str) -> dict:
        sid = str(sid)
        entry = self.entries.get(sid)
        if entry is None:
            raise DataBindingError(f"{sid}: not covered by the data receipt")
        record = self.module.load_record(self.data_dir, sid)
        verify_entry(sid, record, entry)
        self.loads += 1
        return record

    def labels(self, sid: str) -> np.ndarray:
        return np.asarray(self(sid)["label"], dtype=np.uint8)


def verify_receipt(
    receipt: Mapping, *, loaded: LoadedMetrics, data_dir: Path,
    required_ids: Iterable[str], manifest_sha256: str, parity_json_sha256: str,
    cohort_ids_sha256: str, full_check: bool = True,
) -> None:
    """Re-verify a receipt against what is on disk *now*, before any candidate work."""
    if receipt.get("schema") != RECEIPT_SCHEMA or not receipt.get("frozen_after_parity"):
        raise DataBindingError("data receipt has the wrong schema")
    expectations = {
        "s4_metrics_module_sha256": loaded.sha256,
        "data_manifest_sha256": manifest_sha256,
        "parity_json_sha256": parity_json_sha256,
        "cohort_ids_sha256": cohort_ids_sha256,
    }
    for key, value in expectations.items():
        if receipt.get(key) != value:
            raise DataBindingError(f"data receipt {key} differs from the current run")
    entries = receipt.get("entries")
    if not isinstance(entries, dict):
        raise DataBindingError("data receipt lacks entries")
    required = {str(i) for i in required_ids}
    missing = required - set(entries)
    if missing:
        raise DataBindingError(f"data receipt does not cover {len(missing)} required IDs")
    if receipt.get("receipt_ids_sha256") != id_set_sha256(entries) or receipt.get("n_ids") != len(entries):
        raise DataBindingError("data receipt ID-set fingerprint is inconsistent")
    if full_check:
        for sid in sorted(required):
            record = loaded.module.load_record(Path(data_dir), sid)
            verify_entry(sid, record, entries[sid], data_dir=data_dir)
