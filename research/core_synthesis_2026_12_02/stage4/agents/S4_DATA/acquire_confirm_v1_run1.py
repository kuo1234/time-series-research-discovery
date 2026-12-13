#!/usr/bin/env python3
"""Acquire and label-blind audit the pinned MCM + PSM confirmation candidates.

The MCM archive is retained sealed because its source CSVs contain labels in a
third field. Only the first two fields are copied to the value-only outputs;
the third field is never split, decoded, parsed, counted, or logged.

PSM's test labels are downloaded to a sealed path and only SHA-256 hashed.
Development NPZs are opened for the `x` member only; their label members are
never accessed.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import os
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np


SEED = 20261206
CANDIDATE_REPORT_SHA256 = "37eb72a0ada25c440d7487daedccedb1d18f3e306c76a9aa5031640801259aa2"
MCM_COMMIT = "6a07a53c2fac495fb6831811df4c980d6c04bd10"
PSM_COMMIT = "948e61eb579815ff2a6bce721332d8220d59ca47"
MCM_URL = (
    "https://codeload.github.com/microsoft/cloud-monitoring-dataset/zip/"
    + MCM_COMMIT
)
PSM_BASE_URL = (
    "https://raw.githubusercontent.com/eBay/RANSynCoders/"
    + PSM_COMMIT
    + "/data/"
)

REMOTE_ROOT = Path.home() / "core2612/S4_DATA/confirm_v1"
SEALED = REMOTE_ROOT / "sealed"
VALUES = REMOTE_ROOT / "values"
AUDIT = REMOTE_ROOT / "audit"
DEV_MANIFEST = Path.home() / "core2612/S4_BENCH/data/dev_series_v1.csv"
DEV_SERIES_DIR = Path.home() / "core2612/S4_BENCH/data/series"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def array_sha256(values: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    return sha256_bytes(arr.view(np.uint8).tobytes())


def z_array_sha256(values: np.ndarray) -> str:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    z = np.zeros_like(arr) if not math.isfinite(std) or std <= 1e-15 else (arr - mean) / std
    return array_sha256(z)


def download(url: str, destination: Path) -> str:
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing file: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Stage4-label-blind-acquisition/1.0"},
    )
    temp_path = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            with temp_path.open("xb") as out:
                while True:
                    block = response.read(1 << 20)
                    if not block:
                        break
                    out.write(block)
                    digest.update(block)
        os.replace(temp_path, destination)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise
    return digest.hexdigest()


def parse_timestamp(raw: bytes) -> float | None:
    token = raw.decode("utf-8", errors="strict").strip().strip('"')
    if not token:
        return None
    try:
        return float(token)
    except ValueError:
        pass
    try:
        value = dt.datetime.fromisoformat(token.replace("Z", "+00:00"))
    except ValueError:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.timezone.utc)
    return value.timestamp()


def time_summary(timestamps: list[float]) -> dict[str, object]:
    if len(timestamps) < 2:
        return {
            "timestamp_count": len(timestamps),
            "strictly_increasing": None,
            "duplicate_or_nonpositive_intervals": None,
            "median_interval_seconds_or_source_units": None,
            "modal_interval_seconds_or_source_units": None,
            "modal_interval_fraction": None,
        }
    diffs = np.diff(np.asarray(timestamps, dtype=np.float64))
    positive = diffs[diffs > 0]
    rounded = [round(float(d), 6) for d in positive if math.isfinite(float(d))]
    counts = Counter(rounded)
    mode, mode_count = counts.most_common(1)[0] if counts else (None, 0)
    return {
        "timestamp_count": len(timestamps),
        "strictly_increasing": bool(np.all(diffs > 0)),
        "duplicate_or_nonpositive_intervals": int(np.count_nonzero(diffs <= 0)),
        "median_interval_seconds_or_source_units": (
            float(np.median(positive)) if positive.size else None
        ),
        "modal_interval_seconds_or_source_units": mode,
        "modal_interval_fraction": (
            float(mode_count / len(rounded)) if rounded else None
        ),
    }


def series_stats(
    *,
    series_id: str,
    dataset: str,
    group_id: str,
    values: np.ndarray,
    timestamp_stats: dict[str, object],
    source_path: str,
    source_sha256: str,
    values_path: str,
    values_sha256: str,
) -> dict[str, object]:
    finite = np.isfinite(values)
    finite_values = values[finite]
    return {
        "series_id": series_id,
        "dataset": dataset,
        "group_id": group_id,
        "source_path": source_path,
        "source_file_sha256": source_sha256,
        "values_path": values_path,
        "values_file_sha256": values_sha256,
        "length": int(values.size),
        "finite_count": int(finite.sum()),
        "nonfinite_count": int(values.size - finite.sum()),
        "all_finite": bool(finite.all()),
        "constant_or_degenerate": bool(
            finite_values.size == 0
            or float(np.max(finite_values) - np.min(finite_values)) <= 1e-15
        ),
        "w240_length_eligible": bool(values.size >= 240),
        "raw_values_sha256_le_f64": array_sha256(values),
        "z_values_sha256_le_f64": z_array_sha256(values) if finite.all() else None,
        **timestamp_stats,
    }


def mcm_domain(member_name: str) -> str:
    parts = PurePosixPath(member_name).parts
    relative = list(parts[1:])  # Drop pinned archive root.
    if relative and relative[0].lower() in {"data", "dataset", "datasets"}:
        relative = relative[1:]
    return relative[0] if len(relative) > 1 else "ROOT"


def copy_mcm_values(
    archive_path: Path,
    archive_sha256: str,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[str],
]:
    series_rows: list[dict[str, object]] = []
    source_rows: list[dict[str, object]] = []
    loaded_values: list[dict[str, object]] = []
    output_root = VALUES / "mcm"
    output_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path) as archive:
        csv_members = sorted(
            (
                info for info in archive.infolist()
                if not info.is_dir() and info.filename.lower().endswith(".csv")
            ),
            key=lambda info: info.filename,
        )
        metadata_members = [
            info.filename for info in archive.infolist()
            if not info.is_dir() and info.filename.lower().endswith(".json")
        ]
        for info in csv_members:
            domain = mcm_domain(info.filename)
            domain_slug = hashlib.sha256(domain.encode("utf-8")).hexdigest()[:12]
            source_name = PurePosixPath(info.filename).name
            series_key = hashlib.sha256(info.filename.encode("utf-8")).hexdigest()[:16]
            output_path = output_root / domain_slug / f"{series_key}.tsv"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            values: list[float] = []
            timestamps: list[float] = []
            source_hash = hashlib.sha256()
            invalid_value_count = 0
            invalid_timestamp_count = 0
            row_count = 0

            with archive.open(info, "r") as raw, output_path.open("xb") as out:
                header = raw.readline()
                source_hash.update(header)
                first_comma = header.find(b",")
                second_comma = header.find(b",", first_comma + 1)
                if first_comma < 0 or second_comma < 0:
                    raise ValueError(f"malformed MCM header in {info.filename}")
                first_name = header[:first_comma].strip().strip(b'"')
                second_name = header[first_comma + 1:second_comma].strip().strip(b'"')
                if first_name.lower() not in {b"timestamp", b"time"} or second_name.lower() != b"value":
                    raise ValueError(f"unexpected first two MCM columns in {info.filename}")
                out.write(b"Timestamp\tValue\n")

                for line in raw:
                    source_hash.update(line)
                    line = line.rstrip(b"\r\n")
                    comma1 = line.find(b",")
                    comma2 = line.find(b",", comma1 + 1) if comma1 >= 0 else -1
                    if comma1 < 0 or comma2 < 0:
                        invalid_value_count += 1
                        continue
                    timestamp_bytes = line[:comma1].strip()
                    value_bytes = line[comma1 + 1:comma2].strip()
                    out.write(timestamp_bytes + b"\t" + value_bytes + b"\n")
                    row_count += 1
                    timestamp = parse_timestamp(timestamp_bytes)
                    if timestamp is None or not math.isfinite(timestamp):
                        invalid_timestamp_count += 1
                    else:
                        timestamps.append(timestamp)
                    try:
                        value = float(value_bytes)
                    except ValueError:
                        value = float("nan")
                        invalid_value_count += 1
                    values.append(value)

            vals = np.asarray(values, dtype=np.float64)
            file_hash = source_hash.hexdigest()
            values_hash = sha256_file(output_path)
            stats = series_stats(
                series_id=f"MCM::{domain}::{source_name}",
                dataset="Microsoft Cloud Monitoring",
                group_id=f"MCM_DOMAIN::{domain}",
                values=vals,
                timestamp_stats=time_summary(timestamps),
                source_path=info.filename,
                source_sha256=file_hash,
                values_path=str(output_path.relative_to(REMOTE_ROOT)),
                values_sha256=values_hash,
            )
            stats.update({
                "source_archive_sha256": archive_sha256,
                "domain": domain,
                "source_rows": row_count,
                "invalid_value_count": invalid_value_count,
                "invalid_timestamp_count": invalid_timestamp_count,
                "embedded_label_field": "sealed; never parsed or counted",
            })
            series_rows.append(stats)
            source_rows.append({
                "path": info.filename,
                "bytes": info.file_size,
                "raw_file_sha256": file_hash,
                "embedded_labels": "not inspected",
            })
            loaded_values.append({
                "series_id": stats["series_id"],
                "group_id": stats["group_id"],
                "values": vals,
            })
    return series_rows, source_rows, loaded_values, metadata_members


def parse_psm_features(
    source_path: Path,
    split_name: str,
    source_sha256: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    output_path = VALUES / "psm" / f"{split_name}_parsed.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing file: {output_path}")

    values_by_column: list[list[float]] = []
    timestamps: list[float] = []
    with source_path.open("r", encoding="utf-8-sig", newline="") as raw, output_path.open(
        "x", encoding="utf-8", newline=""
    ) as out:
        reader = csv.reader(raw)
        writer = csv.writer(out, lineterminator="\n")
        header = next(reader)
        if not header:
            raise ValueError(f"empty PSM feature file: {source_path}")
        timestamp_index = 0 if header[0].strip().lower() in {
            "timestamp", "time", "date"
        } else None
        value_indices = [
            index for index in range(len(header)) if index != timestamp_index
        ]
        values_by_column = [[] for _ in value_indices]
        writer.writerow(header)
        row_count = 0
        invalid_value_count = 0
        invalid_timestamp_count = 0
        for row in reader:
            if len(row) != len(header):
                invalid_value_count += 1
                continue
            writer.writerow(row)
            row_count += 1
            if timestamp_index is not None:
                timestamp = parse_timestamp(row[timestamp_index].encode("utf-8"))
                if timestamp is None or not math.isfinite(timestamp):
                    invalid_timestamp_count += 1
                else:
                    timestamps.append(timestamp)
            for out_index, input_index in enumerate(value_indices):
                try:
                    value = float(row[input_index])
                except ValueError:
                    value = float("nan")
                    invalid_value_count += 1
                values_by_column[out_index].append(value)

    output_hash = sha256_file(output_path)
    series_rows = []
    loaded_values = []
    value_names = [header[index] for index in value_indices]
    shared_time_summary = time_summary(timestamps)
    for column_name, raw_values in zip(value_names, values_by_column):
        vals = np.asarray(raw_values, dtype=np.float64)
        stats = series_stats(
            series_id=f"PSM::{split_name}::{column_name}",
            dataset="PSM",
            group_id="PSM_SYSTEM::pooled-server-metrics",
            values=vals,
            timestamp_stats=shared_time_summary,
            source_path=f"data/{split_name}.csv",
            source_sha256=source_sha256,
            values_path=str(output_path.relative_to(REMOTE_ROOT)),
            values_sha256=output_hash,
        )
        stats.update({
            "split": split_name,
            "timestamp_field_present": timestamp_index is not None,
            "source_rows": row_count,
            "invalid_value_count": invalid_value_count,
            "invalid_timestamp_count": invalid_timestamp_count,
            "label_semantics": "pooled system-level; channel-specific labels unavailable",
        })
        series_rows.append(stats)
        loaded_values.append({
            "series_id": stats["series_id"],
            "group_id": stats["group_id"],
            "values": vals,
        })
    source_row = {
        "path": f"data/{split_name}.csv",
        "bytes": source_path.stat().st_size,
        "raw_file_sha256": source_sha256,
        "values_file_sha256": output_hash,
        "rows": row_count,
        "dimensions": len(value_indices),
        "timestamp_field": header[timestamp_index] if timestamp_index is not None else None,
        "invalid_value_count": invalid_value_count,
        "invalid_timestamp_count": invalid_timestamp_count,
    }
    return series_rows, [source_row], loaded_values


def window_key(window: np.ndarray) -> tuple[bytes, np.ndarray] | None:
    if window.size != 256 or not np.isfinite(window).all():
        return None
    std = float(window.std())
    if std <= 1e-12:
        return None
    z = (window - float(window.mean())) / std
    q = np.rint(z * 100).clip(-32767, 32767).astype("<i2")
    return hashlib.blake2b(q.tobytes(), digest_size=16).digest(), z


def index_windows(records: list[dict[str, object]]) -> dict[bytes, list[tuple[int, int]]]:
    buckets: dict[bytes, list[tuple[int, int]]] = defaultdict(list)
    seen: dict[bytes, set[int]] = defaultdict(set)
    for record_index, record in enumerate(records):
        values = np.asarray(record["values"], dtype=np.float64)
        if values.size < 256:
            continue
        for start in range(0, values.size - 255, 16):
            result = window_key(values[start:start + 256])
            if result is None:
                continue
            key, _ = result
            if record_index not in seen[key]:
                buckets[key].append((record_index, start))
                seen[key].add(record_index)
    return buckets


def find_window_links(
    query_records: list[dict[str, object]],
    reference_records: list[dict[str, object]],
) -> list[dict[str, object]]:
    buckets = index_windows(reference_records)
    matches: dict[tuple[int, int, int], set[tuple[int, int]]] = defaultdict(set)
    same_collection = query_records is reference_records
    for query_index, query in enumerate(query_records):
        values = np.asarray(query["values"], dtype=np.float64)
        seen_query_keys: set[bytes] = set()
        if values.size < 256:
            continue
        for query_start in range(0, values.size - 255, 16):
            result = window_key(values[query_start:query_start + 256])
            if result is None:
                continue
            key, query_z = result
            if key in seen_query_keys:
                continue
            seen_query_keys.add(key)
            locations = buckets.get(key, [])
            reference_ids = {record_index for record_index, _ in locations}
            if len(reference_ids) < 1 or len(reference_ids) > 50:
                continue
            for reference_index, reference_start in locations:
                if same_collection and query_index >= reference_index:
                    continue
                if query["series_id"] == reference_records[reference_index]["series_id"]:
                    continue
                reference = np.asarray(
                    reference_records[reference_index]["values"], dtype=np.float64
                )
                reference_window = reference[reference_start:reference_start + 256]
                std = float(reference_window.std())
                if std <= 1e-12:
                    continue
                reference_z = (reference_window - float(reference_window.mean())) / std
                rmse = float(np.sqrt(np.mean((query_z - reference_z) ** 2)))
                if rmse <= 0.015:
                    delta = query_start - reference_start
                    matches[(query_index, reference_index, delta)].add(
                        (query_start, reference_start)
                    )

    links: list[dict[str, object]] = []
    grouped: dict[tuple[int, int], list[tuple[int, set[tuple[int, int]]]]] = defaultdict(list)
    for (query_index, reference_index, delta), pairs in matches.items():
        grouped[(query_index, reference_index)].append((delta, pairs))
    for (query_index, reference_index), offsets in grouped.items():
        qualified = []
        for delta, pairs in offsets:
            if len(pairs) < 4:
                continue
            query_starts = [pair[0] for pair in pairs]
            reference_starts = [pair[1] for pair in pairs]
            span = min(
                max(query_starts) - min(query_starts),
                max(reference_starts) - min(reference_starts),
            )
            if span >= 48:
                qualified.append({
                    "offset": delta,
                    "matching_windows": len(pairs),
                    "aligned_span_points": span + 256,
                })
        if qualified:
            links.append({
                "query_series": query_records[query_index]["series_id"],
                "query_group": query_records[query_index]["group_id"],
                "reference_series": reference_records[reference_index]["series_id"],
                "reference_group": reference_records[reference_index]["group_id"],
                "evidence": sorted(qualified, key=lambda item: item["matching_windows"], reverse=True)[0],
            })
    return links


def summarize_distribution(values: list[float | int]) -> dict[str, object]:
    if not values:
        return {"n": 0, "min": None, "median": None, "mean": None, "p90": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p90": float(np.quantile(arr, 0.9)),
        "max": float(np.max(arr)),
    }


def load_development_values() -> tuple[list[dict[str, object]], dict[str, set[str]]]:
    if not DEV_MANIFEST.is_file():
        raise FileNotFoundError(f"development manifest not found: {DEV_MANIFEST}")
    records: list[dict[str, object]] = []
    exact_hashes = {"raw": set(), "z": set()}
    with DEV_MANIFEST.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            series_id = row["id"]
            safe_name = hashlib.sha256(series_id.encode("utf-8")).hexdigest()[:24] + ".npz"
            npz_path = DEV_SERIES_DIR / safe_name
            with np.load(npz_path, allow_pickle=False) as saved:
                values = np.asarray(saved["x"], dtype=np.float64)
            # Deliberately do not access saved["label"] or any other member.
            raw_hash = array_sha256(values)
            exact_hashes["raw"].add(raw_hash)
            if np.isfinite(values).all():
                exact_hashes["z"].add(z_array_sha256(values))
            records.append({
                "series_id": series_id,
                "group_id": f"DEV::{row['dataset']}::{row['family']}",
                "values": values,
            })
    return records, exact_hashes


def write_series_manifest(rows: list[dict[str, object]], destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with destination.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return sha256_file(destination)


def main() -> None:
    for directory in (SEALED, VALUES, AUDIT):
        directory.mkdir(parents=True, exist_ok=True)
    manifest_path = AUDIT / "confirm_data_manifest_v1.json"
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite completed audit: {manifest_path}")

    mcm_archive = SEALED / f"mcm_cloud_monitoring_{MCM_COMMIT}.zip"
    if mcm_archive.exists():
        if mcm_archive.with_suffix(mcm_archive.suffix + ".part").exists():
            raise FileExistsError("incomplete MCM partial file exists; inspect before retrying")
        mcm_archive_hash = sha256_file(mcm_archive)
    else:
        mcm_archive_hash = download(MCM_URL, mcm_archive)
    mcm_rows, mcm_source_rows, mcm_values, mcm_metadata_members = copy_mcm_values(
        mcm_archive, mcm_archive_hash
    )
    if len(mcm_rows) != 60:
        raise ValueError(f"pinned MCM CSV count changed: expected 60, got {len(mcm_rows)}")

    psm_sealed = SEALED / "psm"
    psm_sealed.mkdir(parents=True, exist_ok=True)
    psm_label_path = psm_sealed / "test_label.csv"
    psm_label_hash = download(PSM_BASE_URL + "test_label.csv", psm_label_path)

    psm_source_rows = []
    psm_rows = []
    psm_values = []
    for split_name in ("train", "test"):
        source_path = VALUES / "psm" / "source" / f"{split_name}.csv"
        psm_source_hash = download(PSM_BASE_URL + f"{split_name}.csv", source_path)
        rows, source, loaded = parse_psm_features(
            source_path, split_name, psm_source_hash
        )
        psm_rows.extend(rows)
        psm_source_rows.extend(source)
        psm_values.extend(loaded)

    dev_records, dev_exact_hashes = load_development_values()
    confirm_values = mcm_values + psm_values
    raw_exact_matches = []
    z_exact_matches = []
    for candidate in confirm_values:
        values = np.asarray(candidate["values"], dtype=np.float64)
        raw_hash = array_sha256(values)
        if raw_hash in dev_exact_hashes["raw"]:
            raw_exact_matches.append(candidate["series_id"])
        if np.isfinite(values).all() and z_array_sha256(values) in dev_exact_hashes["z"]:
            z_exact_matches.append(candidate["series_id"])
    dev_window_links = find_window_links(confirm_values, dev_records)
    candidate_window_links = find_window_links(confirm_values, confirm_values)
    candidate_hash_buckets: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in mcm_rows + psm_rows:
        candidate_hash_buckets[str(row["raw_values_sha256_le_f64"])].append(row)
        if row["z_values_sha256_le_f64"] is not None:
            candidate_hash_buckets["z:" + str(row["z_values_sha256_le_f64"])].append(row)
    candidate_exact_links = []
    for hash_key, rows in candidate_hash_buckets.items():
        distinct_groups = {str(row["group_id"]) for row in rows}
        if len(rows) > 1 and len(distinct_groups) > 1:
            for index, left in enumerate(rows):
                for right in rows[index + 1:]:
                    if left["group_id"] != right["group_id"]:
                        candidate_exact_links.append({
                            "left_series": left["series_id"],
                            "left_group": left["group_id"],
                            "right_series": right["series_id"],
                            "right_group": right["group_id"],
                            "hash_kind": "z_normalized" if hash_key.startswith("z:") else "raw",
                            "hash": hash_key.removeprefix("z:"),
                        })
    active_groups = {
        row["group_id"]
        for row in (
            [
                item for item in mcm_rows
                if item["w240_length_eligible"] and item["all_finite"]
                and not item["constant_or_degenerate"]
            ]
            + [
                item for item in psm_rows
                if item.get("split") == "test"
                and item["w240_length_eligible"] and item["all_finite"]
                and not item["constant_or_degenerate"]
            ]
        )
    }
    group_parent = {group: group for group in active_groups}

    def find_group_root(group: str) -> str:
        while group_parent[group] != group:
            group_parent[group] = group_parent[group_parent[group]]
            group = group_parent[group]
        return group

    candidate_links_for_merge = [
        (link["query_group"], link["reference_group"])
        for link in candidate_window_links
    ] + [
        (link["left_group"], link["right_group"])
        for link in candidate_exact_links
    ]
    for left, right in candidate_links_for_merge:
        if left in group_parent and right in group_parent:
            left_root, right_root = find_group_root(left), find_group_root(right)
            if left_root != right_root:
                group_parent[right_root] = left_root
    groups_after_candidate_overlap_merge = len({
        find_group_root(group) for group in group_parent
    })

    all_series_rows = mcm_rows + psm_rows
    eligible_mcm = [
        row for row in mcm_rows
        if row["w240_length_eligible"] and row["all_finite"] and not row["constant_or_degenerate"]
    ]
    eligible_psm_test = [
        row for row in psm_rows
        if row.get("split") == "test"
        and row["w240_length_eligible"]
        and row["all_finite"]
        and not row["constant_or_degenerate"]
    ]
    active_groups = {
        row["group_id"] for row in eligible_mcm + eligible_psm_test
    }
    mcm_domains = sorted({row["group_id"] for row in eligible_mcm})
    psm_active = any(row["group_id"] == "PSM_SYSTEM::pooled-server-metrics" for row in eligible_psm_test)
    group_summary = {
        "mcm_eligible_domains_before_overlap": len(mcm_domains),
        "psm_system_group_eligible": psm_active,
        "active_groups_before_overlap": len(active_groups),
        "active_groups_after_candidate_overlap_merge": groups_after_candidate_overlap_merge,
        "group_policy": (
            "MCM one group per upstream domain; all PSM channels and splits share one pooled-system group"
        ),
    }

    def source_interval_stats(rows: list[dict[str, object]]) -> dict[str, object]:
        medians = [
            row["median_interval_seconds_or_source_units"]
            for row in rows
            if row.get("median_interval_seconds_or_source_units") is not None
        ]
        return summarize_distribution(medians)

    eligible_lengths = [row["length"] for row in eligible_mcm + eligible_psm_test]
    script_hash = sha256_file(Path(__file__))
    series_manifest_path = AUDIT / "confirm_series_label_free_v1.csv"
    series_manifest_hash = write_series_manifest(all_series_rows, series_manifest_path)
    output_files = []
    for path in sorted(VALUES.rglob("*")):
        if path.is_file():
            output_files.append({
                "path": str(path.relative_to(REMOTE_ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })

    manifest = {
        "scope": (
            "Pinned MCM + PSM acquisition; label-free integrity and overlap only. "
            "No detector, scoring, rendering, or label parsing."
        ),
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": SEED,
        "randomness": "none; deterministic parsing, hashing, and matching",
        "candidate_report": {
            "path": "agents/S4_DATA/confirm_candidates_v1.md",
            "sha256": CANDIDATE_REPORT_SHA256,
            "captured_before_acquisition": True,
        },
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "script_sha256": script_hash,
            "cpu_threads_env": {
                key: os.environ.get(key)
                for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            },
            "gpu_used": False,
        },
        "sources": {
            "mcm": {
                "repository": "microsoft/cloud-monitoring-dataset",
                "commit": MCM_COMMIT,
                "url": MCM_URL,
                "sealed_archive_path": str(mcm_archive.relative_to(REMOTE_ROOT)),
                "sealed_archive_bytes": mcm_archive.stat().st_size,
                "sealed_archive_sha256": mcm_archive_hash,
                "csv_count": len(mcm_source_rows),
                "metadata_json_member_count": len(mcm_metadata_members),
                "raw_csvs": mcm_source_rows,
                "label_handling": (
                    "Embedded label field remains only in sealed source archive; "
                    "byte parser copied timestamp/value fields without accessing the suffix field."
                ),
            },
            "psm": {
                "repository": "eBay/RANSynCoders",
                "commit": PSM_COMMIT,
                "base_url": PSM_BASE_URL,
                "feature_files": psm_source_rows,
                "sealed_test_label_path": str(psm_label_path.relative_to(REMOTE_ROOT)),
                "sealed_test_label_bytes": psm_label_path.stat().st_size,
                "sealed_test_label_sha256": psm_label_hash,
                "label_handling": "test_label.csv was saved byte-for-byte and SHA-256 hashed only; never opened or parsed.",
            },
        },
        "label_free_integrity": {
            "mcm_sequence_count": len(mcm_rows),
            "mcm_domains_seen": sorted({str(row["domain"]) for row in mcm_rows}),
            "mcm_length_distribution_all": summarize_distribution([row["length"] for row in mcm_rows]),
            "mcm_length_distribution_eligible": summarize_distribution([row["length"] for row in eligible_mcm]),
            "mcm_sampling_interval_distribution": source_interval_stats(mcm_rows),
            "psm_train_dimensions": len({row["series_id"] for row in psm_rows if row.get("split") == "train"}),
            "psm_test_dimensions": len({row["series_id"] for row in psm_rows if row.get("split") == "test"}),
            "psm_test_rows": psm_source_rows[1]["rows"],
            "psm_sampling_interval_distribution": source_interval_stats(
                [row for row in psm_rows if row.get("split") == "test"]
            ),
            "eligible_univariate_streams": {
                "mcm": len(eligible_mcm),
                "psm_test_channels": len(eligible_psm_test),
                "total": len(eligible_mcm) + len(eligible_psm_test),
                "length_distribution": summarize_distribution(eligible_lengths),
                "eligibility_rule": "T >= 240, all values finite, non-constant; no label access",
            },
            "groups": group_summary,
            "mcm_invalid_values": sum(int(row["invalid_value_count"]) for row in mcm_rows),
            "mcm_invalid_timestamps": sum(int(row["invalid_timestamp_count"]) for row in mcm_rows),
            "psm_invalid_values": sum(int(row["invalid_value_count"]) for row in psm_source_rows),
            "psm_invalid_timestamps": sum(int(row["invalid_timestamp_count"]) for row in psm_source_rows),
        },
        "development_overlap": {
            "development_series_count": len(dev_records),
            "comparison_reads": "only NPZ member x; label member not opened",
            "exact_full_series_raw_hash_matches": raw_exact_matches,
            "exact_full_series_z_normalized_hash_matches": z_exact_matches,
            "verified_shared_256_point_window_links": dev_window_links,
            "window_match_rule": (
                "normalized 256-point windows, stride 16, q=0.01 BLAKE2b-128 candidate hash, "
                "full z-vector RMSE <=0.015, >=4 distinct aligned windows, aligned span >=304 points; "
                "common buckets >50 series ignored"
            ),
        },
        "candidate_internal_overlap": {
            "exact_hash_links": candidate_exact_links,
            "verified_shared_256_point_window_links": candidate_window_links,
            "note": (
                "PSM train/test remain one pooled-system group regardless of matching; "
                "cross-domain/source matches require merging group IDs before any future analysis."
            ),
        },
        "outputs": {
            "series_manifest_path": str(series_manifest_path.relative_to(REMOTE_ROOT)),
            "series_manifest_sha256": series_manifest_hash,
            "value_files": output_files,
        },
        "prohibited_operations": {
            "labels_parsed": False,
            "label_counts_or_event_lengths_computed": False,
            "detector_run": False,
            "rendering_or_plotting": False,
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    manifest_sha256 = sha256_file(manifest_path)
    print(json.dumps({
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "mcm_sequences": len(mcm_rows),
        "eligible_mcm": len(eligible_mcm),
        "psm_test_channels": len(eligible_psm_test),
        "active_groups_before_overlap": len(active_groups),
        "active_groups_after_overlap_merge": groups_after_candidate_overlap_merge,
        "dev_window_overlap_links": len(dev_window_links),
        "candidate_window_overlap_links": len(candidate_window_links),
    }, indent=2))


if __name__ == "__main__":
    main()
