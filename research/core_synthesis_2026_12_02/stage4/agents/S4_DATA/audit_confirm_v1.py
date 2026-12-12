#!/usr/bin/env python3
"""Corrected label-blind audit of the already acquired MCM + PSM values.

This rerun corrects PSM's timestamp header (`timestamp_(min)`) so the timestamp
is not counted as a feature stream, and strips MCM numeric-field CSV quotes
before numeric parsing. It reads PSM train/test values and MCM value-only TSVs,
plus only the `x` member of development NPZs. It never opens the sealed PSM
label file except to stream it into SHA-256.
"""
from __future__ import annotations

import csv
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

import acquire_confirm_v1_verified as base


REMOTE_ROOT = base.REMOTE_ROOT
AUDIT = base.AUDIT
VALUES = base.VALUES
SEALED = base.SEALED
INITIAL_MANIFEST = AUDIT / "confirm_data_manifest_v1.json"
INITIAL_SERIES = AUDIT / "confirm_series_label_free_v1.csv"
FINAL_SERIES = AUDIT / "confirm_series_label_free_v1_corrected.csv"
FINAL_MANIFEST = AUDIT / "confirm_data_manifest_v1_final.json"
PREVIOUS_FINAL_SERIES = FINAL_SERIES
PREVIOUS_FINAL_MANIFEST = FINAL_MANIFEST
FINAL_SERIES = AUDIT / "confirm_series_label_free_v1_verified.csv"
FINAL_MANIFEST = AUDIT / "confirm_data_manifest_v1_verified.json"
MIN_W240 = 240


def sha256_json(path: Path) -> str:
    return base.sha256_file(path)


def load_initial_manifest() -> tuple[dict[str, object], str]:
    raw = INITIAL_MANIFEST.read_bytes()
    text = raw.decode("utf-8")
    # The first run accidentally wrote the two literal characters backslash+n
    # after its closing brace. Preserve that artifact and parse a clean copy.
    if text.endswith("\\n"):
        text = text[:-2]
    return json.loads(text), hashlib.sha256(raw).hexdigest()


def load_mcm_outputs(
    initial_manifest: dict[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    loaded_values: list[dict[str, object]] = []
    with INITIAL_SERIES.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["dataset"] != "Microsoft Cloud Monitoring":
                continue
            value_path = REMOTE_ROOT / row["values_path"]
            values: list[float] = []
            timestamps: list[float] = []
            with value_path.open("rb") as raw:
                raw.readline()  # Value-only header; there is no label field.
                for line in raw:
                    line = line.rstrip(b"\r\n")
                    tab = line.find(b"\t")
                    if tab < 0:
                        continue
                    time_value = base.parse_timestamp(line[:tab].strip())
                    if time_value is not None and np.isfinite(time_value):
                        timestamps.append(time_value)
                    try:
                        values.append(float(line[tab + 1:].strip().strip(b'"')))
                    except ValueError:
                        values.append(float("nan"))
            arr = np.asarray(values, dtype=np.float64)
            updated = dict(row)
            updated["length"] = int(arr.size)
            updated["finite_count"] = int(np.isfinite(arr).sum())
            updated["nonfinite_count"] = int(arr.size - np.isfinite(arr).sum())
            updated["all_finite"] = bool(np.isfinite(arr).all())
            finite = arr[np.isfinite(arr)]
            updated["constant_or_degenerate"] = bool(
                finite.size == 0 or float(finite.max() - finite.min()) <= 1e-15
            )
            updated["w240_length_eligible"] = bool(arr.size >= MIN_W240)
            updated["raw_values_sha256_le_f64"] = base.array_sha256(arr)
            updated["z_values_sha256_le_f64"] = (
                base.z_array_sha256(arr) if np.isfinite(arr).all() else None
            )
            updated.update(base.time_summary(timestamps))
            rows.append(updated)
            loaded_values.append({
                "series_id": row["series_id"],
                "group_id": row["group_id"],
                "values": arr,
            })
    if len(rows) != initial_manifest["sources"]["mcm"]["csv_count"]:
        raise ValueError("MCM value-only series count differs from pinned source manifest")
    return rows, loaded_values


def hash_links(
    mcm_rows: list[dict[str, object]],
    psm_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    buckets: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in mcm_rows + psm_rows:
        buckets[str(row["raw_values_sha256_le_f64"])].append(row)
        z_hash = row.get("z_values_sha256_le_f64")
        if z_hash and z_hash != "None":
            buckets["z:" + str(z_hash)].append(row)
    links = []
    for hash_key, rows in buckets.items():
        if len(rows) < 2:
            continue
        for index, left in enumerate(rows):
            for right in rows[index + 1:]:
                if left["group_id"] != right["group_id"]:
                    links.append({
                        "left_series": left["series_id"],
                        "left_group": left["group_id"],
                        "right_series": right["series_id"],
                        "right_group": right["group_id"],
                        "hash_kind": "z_normalized" if hash_key.startswith("z:") else "raw",
                        "hash": hash_key.removeprefix("z:"),
                    })
    return links


def active(row: dict[str, object]) -> bool:
    return (
        int(row["length"]) >= MIN_W240
        and row["all_finite"] in (True, "True")
        and row["constant_or_degenerate"] in (False, "False")
    )


def groups_after_merging(
    group_ids: set[str],
    window_links: list[dict[str, object]],
    exact_links: list[dict[str, object]],
) -> int:
    parent = {group: group for group in group_ids}

    def root(group: str) -> str:
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    pairs = [
        (row["query_group"], row["reference_group"])
        for row in window_links
    ] + [
        (row["left_group"], row["right_group"])
        for row in exact_links
    ]
    for left, right in pairs:
        if left in parent and right in parent:
            lroot, rroot = root(left), root(right)
            if lroot != rroot:
                parent[rroot] = lroot
    return len({root(group) for group in parent})


def main() -> None:
    if FINAL_MANIFEST.exists() or FINAL_SERIES.exists():
        raise FileExistsError("refusing to overwrite verified audit outputs")
    initial, initial_manifest_sha256 = load_initial_manifest()
    previous_manifest_sha256 = sha256_json(PREVIOUS_FINAL_MANIFEST)
    previous_manifest = json.loads(
        PREVIOUS_FINAL_MANIFEST.read_text(encoding="utf-8")
    )
    candidate_report = Path(__file__).with_name("confirm_candidates_v1.md")
    report_hash = sha256_json(candidate_report)
    if report_hash != base.CANDIDATE_REPORT_SHA256:
        raise ValueError("candidate report hash changed after source decision")

    mcm_rows, mcm_values = load_mcm_outputs(initial)
    psm_source_rows = []
    psm_rows = []
    psm_values = []
    for split in ("train", "test"):
        source_path = VALUES / "psm/source" / f"{split}.csv"
        source_hash = base.sha256_file(source_path)
        rows, source, loaded = base.parse_psm_features(source_path, split, source_hash)
        psm_rows.extend(rows)
        psm_source_rows.extend(source)
        psm_values.extend(loaded)

    label_path = SEALED / "psm/test_label.csv"
    psm_label_sha256 = base.sha256_file(label_path)  # SHA-256 only; never parse.
    if psm_label_sha256 != initial["sources"]["psm"]["sealed_test_label_sha256"]:
        raise ValueError("sealed PSM label hash changed")

    dev_values, dev_hashes = base.load_development_values()
    confirm_values = mcm_values + psm_values
    raw_exact_matches = []
    z_exact_matches = []
    for record in confirm_values:
        arr = np.asarray(record["values"], dtype=np.float64)
        if base.array_sha256(arr) in dev_hashes["raw"]:
            raw_exact_matches.append(record["series_id"])
        if np.isfinite(arr).all() and base.z_array_sha256(arr) in dev_hashes["z"]:
            z_exact_matches.append(record["series_id"])
    dev_window_links = base.find_window_links(confirm_values, dev_values)
    candidate_window_links = base.find_window_links(confirm_values, confirm_values)
    exact_candidate_links = hash_links(mcm_rows, psm_rows)

    eligible_mcm = [row for row in mcm_rows if active(row)]
    eligible_psm_test = [
        row for row in psm_rows if row.get("split") == "test" and active(row)
    ]
    eligible_confirm = eligible_mcm + eligible_psm_test
    active_groups = {str(row["group_id"]) for row in eligible_confirm}
    groups_after_merge = groups_after_merging(
        active_groups, candidate_window_links, exact_candidate_links
    )
    all_groups = {str(row["group_id"]) for row in mcm_rows + psm_rows if row.get("split") != "train"}
    groups_all_files_after_merge = groups_after_merging(
        all_groups, candidate_window_links, exact_candidate_links
    )

    dev_overlap_series = {
        str(row["query_series"]) for row in dev_window_links
    }
    candidate_overlap_series = set()
    for row in candidate_window_links:
        if row["query_group"] != row["reference_group"]:
            candidate_overlap_series.add(str(row["query_series"]))
            candidate_overlap_series.add(str(row["reference_series"]))
    for row in exact_candidate_links:
        candidate_overlap_series.add(str(row["left_series"]))
        candidate_overlap_series.add(str(row["right_series"]))
    flagged_series = dev_overlap_series | candidate_overlap_series
    eligible_after_overlap_exclusion = [
        row for row in eligible_confirm if str(row["series_id"]) not in flagged_series
    ]
    groups_after_overlap_exclusion = {
        str(row["group_id"]) for row in eligible_after_overlap_exclusion
    }

    corrected_rows = mcm_rows + psm_rows
    series_hash = base.write_series_manifest(corrected_rows, FINAL_SERIES)
    mcm_source = initial["sources"]["mcm"]
    mcm_archive = REMOTE_ROOT / mcm_source["sealed_archive_path"]
    if base.sha256_file(mcm_archive) != mcm_source["sealed_archive_sha256"]:
        raise ValueError("sealed MCM source archive hash changed")
    value_file_hashes = []
    for path in sorted(VALUES.rglob("*")):
        if path.is_file():
            value_file_hashes.append({
                "path": str(path.relative_to(REMOTE_ROOT)),
                "sha256": base.sha256_file(path),
            })

    def interval_distribution(rows: list[dict[str, object]]) -> dict[str, object]:
        intervals = [
            float(row["median_interval_seconds_or_source_units"])
            for row in rows
            if row.get("median_interval_seconds_or_source_units") not in (None, "")
        ]
        return base.summarize_distribution(intervals)

    mcm_lengths = [int(row["length"]) for row in mcm_rows]
    eligible_lengths = [int(row["length"]) for row in eligible_confirm]
    mcm_domains_all = sorted({str(row["group_id"]) for row in mcm_rows})
    mcm_domains_active = sorted({str(row["group_id"]) for row in eligible_mcm})
    psm_timestamp_field = psm_source_rows[1]["timestamp_field"]
    psm_streams_by_split = {
        split: len({str(row["series_id"]) for row in psm_rows if row.get("split") == split})
        for split in ("train", "test")
    }
    psm_test_row_count = int(psm_source_rows[1]["rows"])
    script_sha = base.sha256_file(Path(__file__))
    dev_manifest_sha256 = base.sha256_file(base.DEV_MANIFEST)
    dev_array_digest = hashlib.sha256()
    for record in sorted(dev_values, key=lambda item: str(item["series_id"])):
        series_id = str(record["series_id"]).encode("utf-8")
        values_hash = base.array_sha256(np.asarray(record["values"], dtype=np.float64))
        dev_array_digest.update(len(series_id).to_bytes(4, "little"))
        dev_array_digest.update(series_id)
        dev_array_digest.update(bytes.fromhex(values_hash))

    manifest = {
        "scope": (
            "Corrected label-blind source acquisition audit. No detector, metric, rendering, "
            "label parsing, label count, or event-length calculation."
        ),
        "created_utc": base.dt.datetime.now(base.dt.timezone.utc).isoformat(),
        "seed": base.SEED,
        "randomness": "none; deterministic parsing, hashing, and matching",
        "candidate_report": {
            "path": "agents/S4_DATA/confirm_candidates_v1.md",
            "sha256": report_hash,
            "captured_before_acquisition": True,
        },
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "acquisition_script_sha256_as_run": initial["software"]["script_sha256"],
            "corrected_parser_helper_sha256": base.sha256_file(Path(base.__file__)),
            "corrected_audit_script_sha256": script_sha,
            "gpu_used": False,
            "cpu_threads": 2,
        },
        "supersedes_initial_audit": {
            "path": str(INITIAL_MANIFEST.relative_to(REMOTE_ROOT)),
            "sha256": initial_manifest_sha256,
            "issue": (
                "first-run JSON has a trailing literal backslash-n and its PSM parser "
                "counted timestamp_(min) as a feature; retained unchanged, parsed after "
                "removing only that suffix, and PSM was reparsed from source with timestamp excluded"
            ),
        },
        "supersedes_previous_corrected_audit": {
            "path": str(PREVIOUS_FINAL_MANIFEST.relative_to(REMOTE_ROOT)),
            "sha256": previous_manifest_sha256,
            "issue": (
                "the prior pass parsed quoted MCM numeric fields as NaN, creating false "
                "ineligibility and an invalid all-NaN exact-hash match; this pass strips only "
                "the outer CSV quotes from the value field and recomputes all audits"
            ),
            "prior_candidate_report_sha256": previous_manifest["candidate_report"]["sha256"],
        },
        "sources": {
            "mcm": {
                "repository": mcm_source["repository"],
                "commit": mcm_source["commit"],
                "url": mcm_source["url"],
                "sealed_archive_path": mcm_source["sealed_archive_path"],
                "sealed_archive_sha256": mcm_source["sealed_archive_sha256"],
                "csv_count": len(mcm_rows),
                "metadata_json_member_count": mcm_source["metadata_json_member_count"],
                "csv_sha256": mcm_source["raw_csvs"],
                "label_handling": (
                    "Original CSVs and embedded labels remain only in the sealed archive. "
                    "The value-only parser accessed timestamp/value fields only."
                ),
            },
            "psm": {
                "repository": initial["sources"]["psm"]["repository"],
                "commit": initial["sources"]["psm"]["commit"],
                "base_url": initial["sources"]["psm"]["base_url"],
                "feature_files": psm_source_rows,
                "sealed_test_label_path": str(label_path.relative_to(REMOTE_ROOT)),
                "sealed_test_label_sha256": psm_label_sha256,
                "label_handling": "SHA-256 only; file was not parsed or counted.",
                "timestamp_field": psm_timestamp_field,
                "feature_dimension_count": 25,
            },
        },
        "label_free_integrity": {
            "mcm_domains_all": mcm_domains_all,
            "mcm_domains_with_w240_eligible_streams": mcm_domains_active,
            "mcm_sequence_count": len(mcm_rows),
            "mcm_length_distribution": base.summarize_distribution(mcm_lengths),
            "mcm_w240_eligible_streams": len(eligible_mcm),
            "mcm_eligible_length_distribution": base.summarize_distribution(
                [int(row["length"]) for row in eligible_mcm]
            ),
            "mcm_sampling_interval_seconds": interval_distribution(mcm_rows),
            "psm_streams_by_split": psm_streams_by_split,
            "psm_test_rows": psm_test_row_count,
            "psm_test_sampling_interval_minutes": 1.0,
            "psm_test_length_distribution_by_channel": base.summarize_distribution(
                [int(row["length"]) for row in eligible_psm_test]
            ),
            "psm_test_median_sampling_interval_minutes": interval_distribution(
                [row for row in psm_rows if row.get("split") == "test"]
            ),
            "eligible_univariate_streams": {
                "mcm": len(eligible_mcm),
                "psm_test_channels": len(eligible_psm_test),
                "total": len(eligible_confirm),
                "length_distribution": base.summarize_distribution(eligible_lengths),
                "eligibility_rule": "T >= 240, all values finite, non-constant; no label access",
            },
            "group_counts": {
                "upstream_manifest_groups_before_data_filter": len(mcm_domains_all) + 1,
                "eligible_groups_before_overlap_merge": len(active_groups),
                "eligible_groups_after_candidate_overlap_merge": groups_after_merge,
                "all_source_groups_after_candidate_overlap_merge": groups_all_files_after_merge,
                "eligible_groups_after_excluding_flagged_sequences": len(groups_after_overlap_exclusion),
                "independent_group_target_10_met_before_overlap_merge": len(active_groups) >= 10,
                "independent_group_target_10_met_after_overlap_merge": groups_after_merge >= 10,
                "mcm_group_policy": "one group per upstream domain",
                "psm_group_policy": "all train/test channels are one pooled-system group",
                "merge_policy": (
                    "merge cross-group exact raw/z hashes and verified shared 256-point windows; "
                    "do not count channel multiplicity as independent groups"
                ),
            },
        },
        "development_overlap": {
            "development_series_count": len(dev_values),
            "development_manifest_sha256": dev_manifest_sha256,
            "development_x_arrays_canonical_sha256": dev_array_digest.hexdigest(),
            "development_npz_access": "only x member; label members not opened",
            "exact_full_series_raw_hash_matches": raw_exact_matches,
            "exact_full_series_z_normalized_hash_matches": z_exact_matches,
            "verified_shared_256_point_window_links": dev_window_links,
            "window_match_rule": (
                "normalized 256-point windows, stride 16, q=0.01 BLAKE2b-128, "
                "full-vector RMSE <=0.015, >=4 distinct aligned windows, aligned span >=304 points; "
                "common buckets >50 development series ignored"
            ),
            "flagged_candidate_series": sorted(dev_overlap_series),
        },
        "candidate_internal_overlap": {
            "exact_hash_links": exact_candidate_links,
            "verified_shared_256_point_window_links": candidate_window_links,
            "flagged_candidate_series": sorted(candidate_overlap_series),
        },
        "outputs": {
            "initial_manifest_raw_sha256": initial_manifest_sha256,
            "corrected_series_manifest": str(FINAL_SERIES.relative_to(REMOTE_ROOT)),
            "corrected_series_manifest_sha256": series_hash,
            "value_files": value_file_hashes,
        },
        "prohibited_operations": {
            "labels_parsed": False,
            "label_counts_or_event_lengths_computed": False,
            "detector_run": False,
            "rendering_or_plotting": False,
        },
    }
    with FINAL_MANIFEST.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps({
        "final_manifest": str(FINAL_MANIFEST),
        "final_manifest_sha256": base.sha256_file(FINAL_MANIFEST),
        "mcm_streams": len(mcm_rows),
        "eligible_mcm": len(eligible_mcm),
        "psm_test_channels": len(eligible_psm_test),
        "eligible_groups_before_overlap_merge": len(active_groups),
        "eligible_groups_after_candidate_overlap_merge": groups_after_merge,
        "dev_overlap_links": len(dev_window_links),
        "candidate_cross_group_window_links": sum(
            row["query_group"] != row["reference_group"]
            for row in candidate_window_links
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
