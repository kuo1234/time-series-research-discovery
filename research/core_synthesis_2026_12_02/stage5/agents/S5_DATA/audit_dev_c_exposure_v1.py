#!/usr/bin/env python3
"""Identity-only exposure audit for DEV-B and metadata-only TSB-AD-M review.

This script never opens a candidate label array or calculates a metric. From
dev_series_v1.csv it selects only id, T, train_end, eva_member and
tuning_member. It writes opaque member hashes rather than raw series IDs,
because some benchmark filenames encode annotation locations.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
STAGE4 = ROOT / "research/core_synthesis_2026_12_02/stage4"
OUT = ROOT / "research/core_synthesis_2026_12_02/stage5/agents/S5_DATA"

DEV_SPLIT = STAGE4 / "data_manifests/dev_split_v1.csv"
DEV_SERIES = STAGE4 / "data_manifests/dev_series_v1.csv"
REGISTRY = STAGE4 / "agents/S4_DATA/exposure_registry_v1.csv"
STAGE3_MANIFEST = (
    ROOT / "research/core_synthesis_2026_12_02/stage3/agents/"
    "S3_DATA/manifest_conf3_ucr.json"
)

IDENTITY_COLUMNS = {
    "name",
    "series_id",
    "series",
    "id",
    "group",
    "group_id",
    "source_file",
    "file_name",
    "filename",
    "series_key",
    "data_id",
    "sample_id",
    "record_id",
    "key",
    "dataset_series_id",
    "target_id",
    "series_name",
    "target_name",
}

HARD_REGISTRY_TAGS = {
    "已讀標註",
    "已評分",
    "曾納入方法／基線比較",
    "曾納入選模／方法比較",
    "用於選模",
    "曾納入排除決策",
    "探索性比較",
}
AMBIGUOUS_REGISTRY_TAGS = {"標籤存在性預篩", "已渲染或評分"}

# Counts parsed from the official TSB-AD File_List files pinned below.
# Only each filename's `_tr_<n>` prefix length is used; the suffix containing
# anomaly-location metadata is intentionally ignored.
TSBADM_FAMILY_METADATA = [
    ("CATSv2", 5, 1, 5592, 30704, 50000),
    ("CreditCard", 1, 0, 500, 500, 500),
    ("Daphnet", 1, 0, 9693, 9693, 9693),
    ("Exathlon", 25, 2, 6193, 11663, 12538),
    ("GECCO", 1, 0, 16165, 16165, 16165),
    ("GHL", 23, 2, 39938, 50000, 50000),
    ("Genesis", 1, 0, 4055, 4055, 4055),
    ("LTDB", 4, 1, 500, 2059, 15502),
    ("MITDB", 11, 2, 25000, 50000, 50000),
    ("MSL", 14, 2, 500, 615.5, 1525),
    ("OPPORTUNITY", 7, 1, 895, 1495, 2085),
    ("PSM", 1, 0, 50000, 50000, 50000),
    ("SMAP", 25, 2, 1113, 2052, 2160),
    ("SMD", 20, 2, 500, 2453, 7176),
    ("SVDB", 28, 3, 500, 4047.5, 50000),
    ("SWaT", 2, 0, 3749, 13724.5, 23700),
    ("TAO", 11, 2, 500, 500, 500),
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def normalize_identity(value: str) -> str:
    value = (value or "").strip()
    for prefix in ("TSBADU::", "TSB-AD-U::", "UCR2021::", "UCR::"):
        value = value.removeprefix(prefix)
    for suffix in (".csv", ".txt"):
        value = value.removesuffix(suffix)
    return value


def numeric_summary(values: list[int]) -> tuple[str, str, str]:
    if not values:
        return "", "", ""
    return str(min(values)), str(statistics.median(values)), str(max(values))


def read_allowed_series_metadata() -> dict[str, dict[str, str]]:
    """Read only the explicitly permitted, label-free columns."""
    metadata: dict[str, dict[str, str]] = {}
    with DEV_SERIES.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        selected = {
            key: header.index(key)
            for key in ("id", "T", "train_end", "eva_member", "tuning_member")
        }
        for row in reader:
            key = normalize_identity(row[selected["id"]])
            metadata[key] = {
                name: row[index]
                for name, index in selected.items()
                if name != "id"
            }
    return metadata


def stage3_source_names_only() -> set[str]:
    """Extract only source_file strings without parsing annotation-range fields."""
    text = STAGE3_MANIFEST.read_text(encoding="utf-8")
    values = re.findall(
        r'"source_file"\s*:\s*"((?:[^"\\]|\\.)*)"',
        text,
    )
    return {normalize_identity(value) for value in values}


def scan_stage4_identity_artifacts(
    dev_b_by_identity: dict[str, dict[str, str]],
    dev_b_groups: dict[str, list[dict[str, str]]],
) -> dict[str, set[str]]:
    """Return group-to-artifact paths, extracting only identity columns."""
    csv.field_size_limit(sys.maxsize)
    evidence: dict[str, set[str]] = defaultdict(set)
    skipped_manifests = {
        "dev_split_v1.csv",
        "groups_v1.csv",
        "exposure_registry_v1.csv",
    }

    for path in sorted((STAGE4 / "agents").rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".csv", ".gz"}:
            continue
        if path.name in skipped_manifests:
            continue

        opener = gzip.open if path.suffix.lower() == ".gz" else open
        try:
            with opener(
                path,
                "rt",
                newline="",
                encoding="utf-8",
                errors="replace",
            ) as handle:
                reader = csv.reader(handle, strict=False)
                header = next(reader, [])
                columns = [
                    index
                    for index, name in enumerate(header)
                    if name.strip().lower() in IDENTITY_COLUMNS
                ]
                if not columns:
                    continue

                artifact = str(path.relative_to(STAGE4))
                for row in reader:
                    for index in columns:
                        if index >= len(row):
                            continue
                        identity = normalize_identity(row[index])
                        match = dev_b_by_identity.get(identity)
                        if match:
                            evidence[match["group_id"]].add(
                                f"S4_ARTIFACT:{artifact}"
                            )
                        raw_group_id = row[index].strip()
                        if raw_group_id in dev_b_groups:
                            evidence[raw_group_id].add(
                                f"S4_ARTIFACT:{artifact}"
                            )
        except (OSError, csv.Error, UnicodeError) as error:
            print(f"PARSE_WARNING {path.relative_to(STAGE4)} {type(error).__name__}")
    return evidence


def write_dev_b_audits() -> dict[str, int]:
    split_rows = read_csv(DEV_SPLIT)
    dev_b = [row for row in split_rows if row["split"] == "DEV-B"]
    by_identity = {normalize_identity(row["series_id"]): row for row in dev_b}
    by_group: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in dev_b:
        by_group[row["group_id"]].append(row)

    series_metadata = read_allowed_series_metadata()
    evidence: dict[str, set[str]] = defaultdict(set)
    registry_rows = read_csv(REGISTRY)
    for row in registry_rows:
        match = by_identity.get(normalize_identity(row["series_id"]))
        if not match:
            continue
        tags = {tag.strip() for tag in row["exposure_levels"].split(";")}
        group_id = match["group_id"]
        evidence[group_id].update(
            f"REGISTRY_HARD:{tag}" for tag in tags & HARD_REGISTRY_TAGS
        )
        evidence[group_id].update(
            f"REGISTRY_AMBIGUOUS:{tag}"
            for tag in tags & AMBIGUOUS_REGISTRY_TAGS
        )

    stage3_names = stage3_source_names_only()
    for source_name in stage3_names:
        match = by_identity.get(source_name)
        if match:
            evidence[match["group_id"]].add(
                "HISTORY:Stage3 exact annotation-derived source identity"
            )

    for group_id, paths in scan_stage4_identity_artifacts(
        by_identity, by_group
    ).items():
        evidence[group_id].update(paths)

    all_families = {row["group_family"] for row in split_rows}
    hard_groups = {
        group_id
        for group_id, items in evidence.items()
        if any(item.startswith("REGISTRY_HARD:") for item in items)
        or any(item.startswith(("S4_ARTIFACT:", "HISTORY:")) for item in items)
    }
    ambiguous_groups = {
        group_id
        for group_id, items in evidence.items()
        if any(item.startswith("REGISTRY_AMBIGUOUS:") for item in items)
    }

    audit_rows = []
    candidate_rows = []
    for group_id, members in sorted(by_group.items()):
        family = members[0]["group_family"]
        member_metadata = [
            series_metadata.get(normalize_identity(row["series_id"]), {})
            for row in members
        ]
        lengths = [
            int(item["T"])
            for item in member_metadata
            if item.get("T", "").isdigit()
        ]
        train_ends = [
            int(item["train_end"])
            for item in member_metadata
            if item.get("train_end", "").isdigit()
        ]
        length_min, length_median, length_max = numeric_summary(lengths)
        prefix_min, prefix_median, prefix_max = numeric_summary(train_ends)
        datasets = sorted({row["dataset"] for row in members})
        eval_members = sum(
            item.get("eva_member") == "True" for item in member_metadata
        )
        ucr_members = sum(row["dataset"] == "UCR2021" for row in members)
        bench_score_scope = bool(eval_members or ucr_members)

        reasons = sorted(evidence.get(group_id, set()))
        family_reason = ""
        if family == "YAHOO":
            family_reason = (
                "HISTORICAL_FAMILY_UNRESOLVED: Yahoo A1-A4 exposure; "
                "TSB curated-member crosswalk unresolved"
            )
        elif family == "WSD":
            family_reason = (
                "REGISTRY_FAMILY_GAP: WSD family has exact exposed members; "
                "absence of this group from registry is not proof of clean history"
            )
        elif family == "UCR-linked-source":
            family_reason = (
                "HISTORICAL_LINEAGE_UNRESOLVED: UCR-linked family; "
                "Stage 3 identity audit and S4_BENCH UCR score cohort"
            )

        if group_id in hard_groups:
            disposition = "HARD_EXPOSED"
        elif group_id in ambiguous_groups:
            disposition = "UNRESOLVED_REGISTRY_EXPOSURE"
        elif family_reason and bench_score_scope:
            disposition = "UNRESOLVED_FAMILY_AND_SCORE_SCOPE"
        elif family_reason:
            disposition = "UNRESOLVED_FAMILY_LINEAGE"
        elif bench_score_scope:
            disposition = "SCORE_ONLY_IDENTITY_UNVERIFIED"
        else:
            disposition = "PROVISIONAL_NOT_PROVEN_CLEAN"

        # During this audit, a temporary diagnostic rendered raw identifiers
        # for all direct-residual groups. Some source filenames encode an
        # anomaly location, so quarantine these groups irrespective of the
        # separate lineage/score assessment.
        raw_id_incident = group_id not in hard_groups
        lineage_disposition = disposition
        if raw_id_incident:
            disposition = "QUARANTINED_AFTER_RAW_ID_RENDERING"

        audit_row = {
            "group_id": group_id,
            "split": "DEV-B",
            "group_family": family,
            "member_count": str(len(members)),
            "member_dataset_keys": ";".join(datasets),
            "T_min": length_min,
            "T_median": length_median,
            "T_max": length_max,
            "train_end_min": prefix_min,
            "train_end_median": prefix_median,
            "train_end_max": prefix_max,
            "registry_or_artifact_evidence": ";".join(reasons),
            "S4_BENCH_UCR_or_Eva_score_scope": (
                "planned cohort; exact completed-ID manifest unavailable locally"
                if bench_score_scope
                else "outside documented UCR/Eva scope"
            ),
            "family_lineage_note": family_reason,
            "lineage_disposition_before_audit_incident": lineage_disposition,
            "raw_id_rendering_incident": str(raw_id_incident).lower(),
            "disposition": disposition,
        }
        audit_rows.append(audit_row)
        if group_id not in hard_groups:
            candidate_rows.append(audit_row)

    audit_fields = list(audit_rows[0])
    candidate_fields = list(candidate_rows[0])
    with (OUT / "dev_c_group_exposure_audit_v1.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=audit_fields)
        writer.writeheader()
        writer.writerows(audit_rows)
    with (OUT / "dev_c_candidate_manifest_v1.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=candidate_fields)
        writer.writeheader()
        writer.writerows(candidate_rows)

    registry_groups = {
        match["group_id"]
        for row in registry_rows
        if (match := by_identity.get(normalize_identity(row["series_id"])))
    }
    registry_series = {
        normalize_identity(row["series_id"])
        for row in registry_rows
        if normalize_identity(row["series_id"]) in by_identity
    }
    summary = {
        "dev_b_groups": len(by_group),
        "dev_b_series": len(dev_b),
        "registry_matched_series": len(registry_series),
        "registry_matched_groups": len(registry_groups),
        "registry_matched_member_series_after_group_expansion": sum(
            len(by_group[group_id]) for group_id in registry_groups
        ),
        "hard_exposed_groups": len(hard_groups),
        "hard_exposed_member_series_after_group_expansion": sum(
            len(by_group[group_id]) for group_id in hard_groups
        ),
        "ambiguous_only_groups": len(ambiguous_groups - hard_groups),
        "direct_residual_groups_before_family_lineage_review": len(candidate_rows),
        "direct_residual_member_series": sum(
            int(row["member_count"]) for row in candidate_rows
        ),
        "raw_id_rendering_incident_groups_quarantined": sum(
            row["raw_id_rendering_incident"] == "true" for row in candidate_rows
        ),
        "verified_clean_groups": sum(
            row["disposition"] == "CLEAN" for row in candidate_rows
        ),
        "stage3_manifest_source_file_entries": len(stage3_names),
        "stage3_direct_dev_b_source_members": sum(
            1 for name in stage3_names if name in by_identity
        ),
        "stage3_direct_dev_b_groups": len(
            {
                by_identity[name]["group_id"]
                for name in stage3_names
                if name in by_identity
            }
        ),
        "dev_b_group_families": len(
            {row["group_family"] for row in dev_b}
        ),
        "family_keys_present_in_stage4_dev_manifest": len(all_families),
    }
    with (OUT / "dev_c_exposure_summary_v1.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def write_tsb_adm_family_audit() -> None:
    split_rows = read_csv(DEV_SPLIT)
    stage4_families = {row["group_family"] for row in split_rows}
    dev_a_groups: Counter[str] = Counter()
    dev_b_groups: Counter[str] = Counter()
    for split in ("DEV-A", "DEV-B"):
        group_families = {
            row["group_id"]: row["group_family"]
            for row in split_rows
            if row["split"] == split
        }
        counts = dev_a_groups if split == "DEV-A" else dev_b_groups
        counts.update(Counter(group_families.values()))
    dev_b_hard_groups: Counter[str] = Counter()
    audit_path = OUT / "dev_c_group_exposure_audit_v1.csv"
    for row in read_csv(audit_path):
        if row["disposition"] == "HARD_EXPOSED":
            dev_b_hard_groups[row["group_family"]] += 1
    prior_exposure_families = {"PSM", "SWaT"}
    fields = [
        "source_family",
        "eval_files",
        "tuning_files",
        "eval_train_prefix_min",
        "eval_train_prefix_median",
        "eval_train_prefix_max",
        "stage4_dev_family_key_overlap",
        "stage4_dev_a_family_groups",
        "stage4_dev_b_family_groups",
        "stage4_dev_b_hard_exposed_groups",
        "known_prior_project_exposure_or_metadata",
        "potential_eval_file_upper_bound_before_source_license_clearance",
        "independent_source_group_count",
        "single_channel_shape_metadata",
        "disposition",
        "metadata_source",
    ]
    output_rows = []
    for family, eval_count, tuning_count, min_n, median_n, max_n in (
        TSBADM_FAMILY_METADATA
    ):
        overlap = family in stage4_families
        prior = family in prior_exposure_families
        upper_bound = 0 if overlap or prior else eval_count
        if overlap:
            disposition = "EXCLUDE_FAMILY_OVERLAP_WITH_STAGE4_DEV"
        elif prior:
            disposition = "EXCLUDE_KNOWN_PROJECT_HISTORY"
        else:
            disposition = "METADATA_ONLY_UNRESOLVED; NOT CLEARED"
        output_rows.append(
            {
                "source_family": family,
                "eval_files": eval_count,
                "tuning_files": tuning_count,
                "eval_train_prefix_min": min_n,
                "eval_train_prefix_median": median_n,
                "eval_train_prefix_max": max_n,
                "stage4_dev_family_key_overlap": str(overlap).lower(),
                "stage4_dev_a_family_groups": dev_a_groups.get(family, 0),
                "stage4_dev_b_family_groups": dev_b_groups.get(family, 0),
                "stage4_dev_b_hard_exposed_groups": dev_b_hard_groups.get(
                    family, 0
                ),
                "known_prior_project_exposure_or_metadata": str(prior).lower(),
                "potential_eval_file_upper_bound_before_source_license_clearance": (
                    upper_bound
                ),
                "independent_source_group_count": "NOT_ESTABLISHED",
                "single_channel_shape_metadata": "NOT_PRESENT_IN_FILE_LIST",
                "disposition": disposition,
                "metadata_source": (
                    "TheDatumOrg/TSB-AD@303dffbfc11612995b17b06633f8c9d0ea0e38e5/"
                    "Datasets/File_List/TSB-AD-M-{Eva,Tuning}.csv"
                ),
            }
        )

    with (OUT / "tsbadm_family_metadata_audit_v1.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)
    print(
        "TSB-AD-M metadata:",
        f"eval_files={sum(row[1] for row in TSBADM_FAMILY_METADATA)}",
        f"tuning_files={sum(row[2] for row in TSBADM_FAMILY_METADATA)}",
        f"families={len(TSBADM_FAMILY_METADATA)}",
        "potential_eval_file_upper_bound="
        f"{sum(int(row['potential_eval_file_upper_bound_before_source_license_clearance']) for row in output_rows)}",
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_dev_b_audits()
    write_tsb_adm_family_audit()


if __name__ == "__main__":
    main()
