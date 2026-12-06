#!/usr/bin/env python3
"""Label-blind numeric integrity and DEV-signal overlap audit for INCART."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMBA_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np

ROOT = Path.home() / "core2612/S4_DATA/confirm_incart_v1"
sys.path.insert(0, str(ROOT.parent))
import acquire_confirm_v1_corrected as dev_loader

WINDOW = 256
STRIDE = 16
MAX_BUCKET_RECORDS = 50
MIN_MATCHING_WINDOWS = 4
MIN_ALIGNED_SPAN = 304
MAX_RMSE = 0.015


def array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    return hashlib.sha256(array.view(np.uint8).tobytes()).hexdigest()


def window_key(window: np.ndarray) -> tuple[bytes, np.ndarray] | None:
    if window.size != WINDOW or not np.isfinite(window).all():
        return None
    standard_deviation = float(window.std())
    if standard_deviation <= 1e-12:
        return None
    normalized = (window - float(window.mean())) / standard_deviation
    quantized = np.rint(normalized * 100).clip(-32767, 32767).astype("<i2")
    key = hashlib.blake2b(quantized.tobytes(), digest_size=16).digest()
    return key, normalized


def index_windows(
    records: list[dict[str, object]],
) -> dict[bytes, list[tuple[int, int]]]:
    buckets: dict[bytes, list[tuple[int, int]]] = defaultdict(list)
    seen: dict[bytes, set[int]] = defaultdict(set)
    for record_index, record in enumerate(records):
        values = np.asarray(record["values"], dtype=np.float64)
        for start in range(0, values.size - WINDOW + 1, STRIDE):
            result = window_key(values[start:start + WINDOW])
            if result is None:
                continue
            key, _ = result
            if record_index not in seen[key]:
                buckets[key].append((record_index, start))
                seen[key].add(record_index)
    return buckets


def find_window_links(
    candidates: list[dict[str, object]],
    development: list[dict[str, object]],
) -> list[dict[str, object]]:
    buckets = index_windows(development)
    matches: dict[tuple[int, int, int], set[tuple[int, int]]] = defaultdict(set)
    for candidate_index, candidate in enumerate(candidates):
        values = np.asarray(candidate["values"], dtype=np.float64)
        seen_query_keys: set[bytes] = set()
        for query_start in range(0, values.size - WINDOW + 1, STRIDE):
            result = window_key(values[query_start:query_start + WINDOW])
            if result is None:
                continue
            key, query_z = result
            if key in seen_query_keys:
                continue
            seen_query_keys.add(key)
            locations = buckets.get(key, [])
            reference_ids = {record_index for record_index, _ in locations}
            if not reference_ids or len(reference_ids) > MAX_BUCKET_RECORDS:
                continue
            for reference_index, reference_start in locations:
                reference = np.asarray(
                    development[reference_index]["values"], dtype=np.float64
                )
                reference_window = reference[
                    reference_start:reference_start + WINDOW
                ]
                standard_deviation = float(reference_window.std())
                if standard_deviation <= 1e-12:
                    continue
                reference_z = (
                    reference_window - float(reference_window.mean())
                ) / standard_deviation
                rmse = float(np.sqrt(np.mean((query_z - reference_z) ** 2)))
                if rmse <= MAX_RMSE:
                    delta = query_start - reference_start
                    matches[(candidate_index, reference_index, delta)].add(
                        (query_start, reference_start)
                    )

    grouped: dict[
        tuple[int, int], list[tuple[int, set[tuple[int, int]]]]
    ] = defaultdict(list)
    for (candidate_index, reference_index, delta), pairs in matches.items():
        grouped[(candidate_index, reference_index)].append((delta, pairs))

    links: list[dict[str, object]] = []
    for (candidate_index, reference_index), offsets in grouped.items():
        qualified = []
        for delta, pairs in offsets:
            if len(pairs) < MIN_MATCHING_WINDOWS:
                continue
            candidate_starts = [pair[0] for pair in pairs]
            reference_starts = [pair[1] for pair in pairs]
            span = min(
                max(candidate_starts) - min(candidate_starts),
                max(reference_starts) - min(reference_starts),
            )
            if span + WINDOW >= MIN_ALIGNED_SPAN:
                qualified.append({
                    "aligned_windows": len(pairs),
                    "aligned_span_points": span + WINDOW,
                    "offset_points": delta,
                })
        if qualified:
            best = max(
                qualified,
                key=lambda item: (
                    int(item["aligned_windows"]),
                    int(item["aligned_span_points"]),
                ),
            )
            links.append({
                "incart_record_id": candidates[candidate_index]["series_id"],
                "dev_series_id": development[reference_index]["series_id"],
                "evidence": best,
            })
    return links


def main() -> None:
    output_path = ROOT / "metadata/overlap_audit.json"
    if output_path.exists():
        raise RuntimeError("numeric overlap audit already exists; refusing to overwrite")
    candidate_rows: list[dict[str, object]] = []
    finite_count = 0
    constant_count = 0
    exact_raw_matches: list[dict[str, str]] = []
    exact_z_matches: list[dict[str, str]] = []

    dev_values, _ = dev_loader.load_development_values()
    dev_raw_index: dict[str, str] = {}
    dev_z_index: dict[str, str] = {}
    for row in dev_values:
        values = np.asarray(row["values"], dtype=np.float64)
        dev_raw_index.setdefault(array_sha256(values), str(row["series_id"]))
        if np.isfinite(values).all():
            dev_z_index.setdefault(
                dev_loader.z_array_sha256(values), str(row["series_id"])
            )

    for numeric_path in sorted((ROOT / "numeric_npz").glob("I*.npz")):
        with np.load(numeric_path, allow_pickle=False) as saved:
            values = np.asarray(saved["x"], dtype=np.float64)
            record_id = str(saved["record_id"].item())
            patient_id = int(saved["patient_id"].item())
            fs = float(saved["fs"].item())
            train_end = int(saved["train_end"].item())
        finite = bool(np.isfinite(values).all())
        finite_count += int(finite)
        is_constant = bool(
            not finite or float(np.max(values) - np.min(values)) <= 1e-15
        )
        constant_count += int(is_constant)
        raw_hash = array_sha256(values)
        if raw_hash in dev_raw_index:
            exact_raw_matches.append({
                "incart_record_id": record_id,
                "dev_series_id": dev_raw_index[raw_hash],
            })
        if finite:
            z_hash = dev_loader.z_array_sha256(values)
            if z_hash in dev_z_index:
                exact_z_matches.append({
                    "incart_record_id": record_id,
                    "dev_series_id": dev_z_index[z_hash],
                })
        candidate_rows.append({
            "series_id": record_id,
            "group_id": f"INCART::patient_{patient_id}",
            "values": values,
            "fs": fs,
            "train_end": train_end,
            "finite": finite,
            "constant": is_constant,
        })

    local_links = find_window_links(candidate_rows, dev_values)
    numeric_manifest = json.loads(
        (ROOT / "metadata/numeric_manifest.json").read_text(encoding="utf-8")
    )
    output = {
        "protocol_sha256": (
            "9eef3d17773f2c130cbd66f26dc5552a29ffc67c2ef1c65ed234e6e0cc130997"
        ),
        "candidate_npz_count": len(candidate_rows),
        "finite_signal_count": finite_count,
        "constant_signal_count": constant_count,
        "all_fs_257": all(row["fs"] == 257.0 for row in candidate_rows),
        "all_crop_lengths_77100": all(
            len(row["values"]) == 77_100 for row in candidate_rows
        ),
        "train_end_values_valid": all(
            row["train_end"] == 15_420 for row in candidate_rows
        ),
        "numeric_manifest_sha256": dev_loader.sha256_file(
            ROOT / "metadata/numeric_manifest.json"
        ),
        "dev_series_count": len(dev_values),
        "dev_manifest_sha256": dev_loader.sha256_file(dev_loader.DEV_MANIFEST),
        "dev_npz_access": "x member only",
        "dev_exact_raw_matches": exact_raw_matches,
        "dev_exact_z_matches": exact_z_matches,
        "dev_local_window_links": local_links,
        "window_match_parameters": {
            "window": WINDOW,
            "stride": STRIDE,
            "z_quantization": 0.01,
            "max_rmse": MAX_RMSE,
            "min_aligned_windows": MIN_MATCHING_WINDOWS,
            "min_aligned_span_points": MIN_ALIGNED_SPAN,
            "common_reference_buckets_over": MAX_BUCKET_RECORDS,
        },
        "annotation_files_opened": False,
        "label_members_accessed": False,
        "numeric_manifest_counts_consistent": (
            len(candidate_rows) == numeric_manifest["numeric_npz_records"]
        ),
    }
    output_path.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "candidate_npz_count": len(candidate_rows),
        "finite_signal_count": finite_count,
        "constant_signal_count": constant_count,
        "dev_series_count": len(dev_values),
        "dev_exact_raw_match_count": len(exact_raw_matches),
        "dev_exact_z_match_count": len(exact_z_matches),
        "dev_local_window_link_count": len(local_links),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
