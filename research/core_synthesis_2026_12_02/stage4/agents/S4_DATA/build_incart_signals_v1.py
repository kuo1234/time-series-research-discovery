#!/usr/bin/env python3
"""Create numeric-only INCART NPZ files; never open sealed annotations."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMBA_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

ROOT = Path.home() / "core2612/S4_DATA/confirm_incart_v1"
sys.path.insert(0, str(ROOT / "vendor"))

import numpy as np
import wfdb


EXPECTED_FS = 257.0
CROP_END = 77_100
TRAIN_END = 15_420


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    raw = ROOT / "raw"
    numeric = ROOT / "numeric_npz"
    if (ROOT / "metadata/numeric_manifest.json").exists() or (
        numeric.exists() and any(numeric.iterdir())
    ):
        raise RuntimeError("numeric outputs already exist; refusing to overwrite")
    numeric.mkdir(parents=True, exist_ok=True)
    with (ROOT / "metadata/patient_map.csv").open(
        "r", encoding="utf-8", newline=""
    ) as stream:
        patient_map = {
            row["record_id"]: int(row["patient_id"])
            for row in csv.DictReader(stream)
        }

    rows: list[dict[str, object]] = []
    reason_counts: dict[str, int] = {}
    for record_id, patient_id in sorted(patient_map.items()):
        reason: str | None = None
        lead_source: str | None = None
        try:
            record = wfdb.rdrecord(str(raw / record_id), physical=True)
            if float(record.fs) != EXPECTED_FS:
                reason = "sampling_rate"
            elif record.p_signal is None:
                reason = "missing_physical_signal"
            else:
                names = [str(name).strip().upper() for name in record.sig_name]
                signals = np.asarray(record.p_signal, dtype=np.float64)
                if signals.ndim != 2 or signals.shape[1] != len(names):
                    reason = "signal_shape"
                elif signals.shape[0] < CROP_END:
                    reason = "record_too_short"
                elif "II" in names:
                    lead_index = names.index("II")
                    x_full = signals[:, lead_index]
                    lead_source = "II"
                elif "I" in names and "III" in names:
                    x_full = signals[:, names.index("I")] + signals[:, names.index("III")]
                    lead_source = "I+III"
                else:
                    reason = "lead_unavailable"

                if reason is None:
                    x = np.asarray(x_full[:CROP_END], dtype="<f8")
                    if not np.isfinite(x).all():
                        reason = "nonfinite_signal"
                    elif float(np.max(x) - np.min(x)) <= 1e-15:
                        reason = "constant_signal"

            if reason is None:
                output = numeric / f"{record_id}.npz"
                np.savez_compressed(
                    output,
                    x=x,
                    record_id=np.asarray(record_id),
                    patient_id=np.asarray(patient_id, dtype=np.int16),
                    fs=np.asarray(EXPECTED_FS, dtype=np.float64),
                    train_end=np.asarray(TRAIN_END, dtype=np.int64),
                )
                rows.append({
                    "record_id": record_id,
                    "patient_id": patient_id,
                    "fs": EXPECTED_FS,
                    "source_samples": int(signals.shape[0]),
                    "crop_samples": int(x.size),
                    "lead_source": lead_source,
                    "x_sha256_le_f64": hashlib.sha256(x.tobytes()).hexdigest(),
                    "npz_sha256": sha256_file(output),
                })
            else:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
        except Exception:
            reason_counts["numeric_read_failure"] = (
                reason_counts.get("numeric_read_failure", 0) + 1
            )

    manifest = {
        "source": "PhysioNet incartdb 1.0.0",
        "candidate_records": len(patient_map),
        "numeric_npz_records": len(rows),
        "numeric_exclusion_reasons": reason_counts,
        "crop_samples": CROP_END,
        "fs": EXPECTED_FS,
        "train_end": TRAIN_END,
        "annotation_files_opened": False,
        "label_fields_in_npz": False,
    }
    (ROOT / "metadata/numeric_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (ROOT / "metadata/numeric_series.jsonl").open(
        "w", encoding="utf-8"
    ) as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
