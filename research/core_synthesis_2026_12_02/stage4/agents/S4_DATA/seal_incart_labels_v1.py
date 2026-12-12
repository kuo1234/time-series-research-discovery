#!/usr/bin/env python3
"""Convert INCART annotations to sealed beat labels without displaying them."""
from __future__ import annotations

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


EXPECTED_PROTOCOL_SHA256 = (
    "9eef3d17773f2c130cbd66f26dc5552a29ffc67c2ef1c65ed234e6e0cc130997"
)
CROP_END = 77_100
TRAIN_END = 15_420

AAMI_CLASS = {
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",
    "B": "N",
    "n": "N",
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",
    "V": "V",
    "E": "V",
    "r": "V",
    "F": "F",
    "/": "Q",
    "f": "Q",
    "Q": "Q",
    "?": "Q",
}
NONBEAT_CODES = {
    "[", "!", "]", "x", "(", ")", "p", "t", "u", "`", "'", "^", "|",
    "~", "+", "s", "T", "*", "D", "=", '"', "@",
}
POSITIVE_CLASSES = {"S", "V", "F", "Q"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def protocol_hash() -> str:
    # The copy in the S4_DATA root is metadata only; never print protocol or label data.
    path = Path.home() / "core2612/S4_DATA/confirm_incart_protocol_v1.md"
    return sha256_file(path)


def convert_record(record_id: str, record_length: int) -> np.ndarray:
    annotation_path = ROOT / f"sealed/annotations/{record_id}"
    ann = wfdb.rdann(str(annotation_path.with_suffix("")), "atr")
    samples = np.asarray(ann.sample, dtype=np.int64)
    symbols = list(ann.symbol)
    if samples.ndim != 1 or len(samples) != len(symbols):
        raise ValueError("annotation structure")

    beats: list[tuple[int, bool]] = []
    for sample, symbol in zip(samples.tolist(), symbols):
        if symbol in NONBEAT_CODES:
            continue
        class_name = AAMI_CLASS.get(symbol)
        if class_name is None:
            raise ValueError("unmapped annotation")
        if 0 <= sample < record_length:
            beats.append((sample, class_name in POSITIVE_CLASSES))
    beats.sort(key=lambda item: item[0])
    if not beats:
        raise ValueError("no mapped beats")

    labels = np.zeros(CROP_END, dtype=np.uint8)
    for index, (sample, is_positive) in enumerate(beats):
        left = 0 if index == 0 else (beats[index - 1][0] + sample) // 2
        right = (
            record_length
            if index + 1 == len(beats)
            else (sample + beats[index + 1][0]) // 2
        )
        if is_positive:
            start = max(0, min(CROP_END, left))
            stop = max(0, min(CROP_END, right))
            if stop > start:
                labels[start:stop] = 1
    return labels


def main() -> None:
    if protocol_hash() != EXPECTED_PROTOCOL_SHA256:
        raise RuntimeError("protocol hash mismatch")

    label_dir = ROOT / "sealed/labels"
    if (
        label_dir.exists() and any(label_dir.iterdir())
    ) or (ROOT / "sealed/label_manifest.json").exists():
        raise RuntimeError("sealed labels already exist; refusing to overwrite")
    label_dir.mkdir(parents=True, exist_ok=True)
    records = sorted((ROOT / "numeric_npz").glob("I*.npz"))
    sealed_entries: list[dict[str, str]] = []
    excluded: list[dict[str, str]] = []
    usable_ids: list[str] = []

    for numeric_path in records:
        record_id = numeric_path.stem
        try:
            header = wfdb.rdheader(str(ROOT / f"raw/{record_id}"))
            labels = convert_record(record_id, int(header.sig_len))
            if bool(labels[:TRAIN_END].any()):
                excluded.append({"record_id": record_id, "reason": "positive_train_prefix"})
                continue
            output = label_dir / f"{record_id}.npy"
            np.save(output, labels, allow_pickle=False)
            sealed_entries.append({
                "record_id": record_id,
                "annotation_sha256": sha256_file(
                    ROOT / f"sealed/annotations/{record_id}.atr"
                ),
                "label_mask_sha256": sha256_file(output),
            })
            usable_ids.append(record_id)
        except Exception:
            excluded.append({"record_id": record_id, "reason": "conversion_fail_closed"})

    (ROOT / "sealed/label_manifest.json").write_text(
        json.dumps(
            {
                "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
                "files": sealed_entries,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (ROOT / "sealed/exclusions.json").write_text(
        json.dumps(excluded, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (ROOT / "sealed/usable_record_ids.txt").write_text(
        "".join(record_id + "\n" for record_id in usable_ids),
        encoding="ascii",
    )
    # Deliberately emit no label-derived counts, IDs, values, or errors.
    print("sealed-label-conversion-complete")


if __name__ == "__main__":
    main()
