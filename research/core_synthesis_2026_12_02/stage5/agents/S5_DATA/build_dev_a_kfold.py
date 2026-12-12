#!/usr/bin/env python3
"""Build the frozen, source-group-wise DEV-A 5-fold manifest.

The input prefix summary contains only each series' prefix length and a Boolean
whether that prefix intersects an anomaly label. Pointwise labels are never
read by this script or written to the output.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
STAGE4_MANIFESTS = ROOT / "research/core_synthesis_2026_12_02/stage4/data_manifests"
SEED_KEY = "S5_DATA_GROUP_KFOLD|20261208|K5|v1"
N_FOLDS = 5


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def assign_folds(rows: list[dict[str, str]]) -> dict[str, int]:
    """Hash-order groups within family and round-robin across folds.

    Families are hash-ordered too. A running offset prevents singleton and
    small families from repeatedly landing in the same fold.
    """
    by_family: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        by_family[row["group_family"]].add(row["group_id"])

    family_order = sorted(
        by_family,
        key=lambda family: digest(f"{SEED_KEY}|family|{family}"),
    )
    result: dict[str, int] = {}
    offset = 0
    for family in family_order:
        group_order = sorted(
            by_family[family],
            key=lambda group_id: digest(f"{SEED_KEY}|{family}|{group_id}"),
        )
        for index, group_id in enumerate(group_order):
            result[group_id] = (offset + index) % N_FOLDS + 1
        offset += len(group_order)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prefix-summary",
        type=Path,
        default=Path(__file__).with_name("dev_a_prefix_summary_v1.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    split_path = STAGE4_MANIFESTS / "dev_split_v1.csv"
    series_path = STAGE4_MANIFESTS / "dev_series_v1.csv"
    split_rows = [row for row in read_csv(split_path) if row["split"] == "DEV-A"]
    series_rows = read_csv(series_path)
    prefix_rows = read_csv(args.prefix_summary)

    if len(split_rows) != 609:
        raise ValueError(f"expected 609 DEV-A series, found {len(split_rows)}")
    dev_groups = {row["group_id"] for row in split_rows}
    if len(dev_groups) != 379:
        raise ValueError(f"expected 379 DEV-A groups, found {len(dev_groups)}")

    series_by_file = {row["source_file"]: row for row in series_rows}
    prefix_by_series = {row["series_id"]: row for row in prefix_rows}
    if len(prefix_by_series) != len(prefix_rows):
        raise ValueError("prefix summary has duplicate series_id values")
    if set(prefix_by_series) != {row["series_id"] for row in split_rows}:
        raise ValueError("prefix summary series do not exactly match DEV-A")

    folds = assign_folds(split_rows)
    group_family: dict[str, str] = {}
    for row in split_rows:
        prior = group_family.setdefault(row["group_id"], row["group_family"])
        if prior != row["group_family"]:
            raise ValueError(f"group {row['group_id']} has multiple families")

    group_rows = []
    for group_id in sorted(folds):
        family = group_family[group_id]
        family_n = sum(value == family for value in group_family.values())
        group_rows.append(
            {
                "group_id": group_id,
                "group_family": family,
                "fold_id": folds[group_id],
                "family_group_count": family_n,
                "fold_seed_key": SEED_KEY,
                "assignment_rule": "SHA256 family/group order; family-offset round-robin",
            }
        )

    manifest_rows = []
    for row in split_rows:
        series = series_by_file.get(row["series_id"])
        prefix = prefix_by_series[row["series_id"]]
        if series is None:
            raise ValueError(f"missing dev_series row for {row['series_id']}")
        prefix_length = int(prefix["train_prefix_length"])
        train_end = int(series["train_end"])
        if prefix_length != train_end:
            raise ValueError(
                f"prefix length mismatch for {row['series_id']}: "
                f"{prefix_length} != train_end {train_end}"
            )
        has_anomaly = prefix["prefix_contains_anomaly_label"]
        if has_anomaly not in {"0", "1"}:
            raise ValueError(f"non-Boolean prefix label summary for {row['series_id']}")
        manifest_rows.append(
            {
                "series_id": row["series_id"],
                "dataset": row["dataset"],
                "group_id": row["group_id"],
                "group_family": row["group_family"],
                "outer_test_fold": folds[row["group_id"]],
                "train_prefix_length": prefix_length,
                "prefix_contains_anomaly_label": has_anomaly,
                "series_value_sha256": row["hash_sha256"],
                "fold_seed_key": SEED_KEY,
            }
        )

    manifest_rows.sort(key=lambda row: (row["outer_test_fold"], row["group_id"], row["series_id"]))
    fold_groups = Counter(folds.values())
    fold_series = Counter(row["outer_test_fold"] for row in manifest_rows)
    if sorted(fold_groups.values()) != [75, 76, 76, 76, 76]:
        raise AssertionError(f"unexpected group balance: {fold_groups}")
    if set(folds) != dev_groups:
        raise AssertionError("fold assignment does not cover exactly DEV-A groups")
    for group_id in dev_groups:
        assigned = {folds[row["group_id"]] for row in split_rows if row["group_id"] == group_id}
        if len(assigned) != 1:
            raise AssertionError(f"group {group_id} crosses folds")
    if sum(fold_series.values()) != len(split_rows):
        raise AssertionError("series counts do not cover DEV-A")

    sanitized_prefix = [
        {
            "series_id": row["series_id"],
            "train_prefix_length": int(row["train_prefix_length"]),
            "prefix_contains_anomaly_label": row["prefix_contains_anomaly_label"],
        }
        for row in sorted(prefix_rows, key=lambda item: item["series_id"])
    ]
    counts = [
        {
            "fold_id": fold_id,
            "source_group_count": fold_groups[fold_id],
            "series_count": fold_series[fold_id],
            "fold_seed_key": SEED_KEY,
        }
        for fold_id in range(1, N_FOLDS + 1)
    ]

    write_csv(
        args.output_dir / "dev_a_kfold_manifest_v1.csv",
        [
            "series_id",
            "dataset",
            "group_id",
            "group_family",
            "outer_test_fold",
            "train_prefix_length",
            "prefix_contains_anomaly_label",
            "series_value_sha256",
            "fold_seed_key",
        ],
        manifest_rows,
    )
    write_csv(
        args.output_dir / "dev_a_kfold_groups_v1.csv",
        [
            "group_id",
            "group_family",
            "fold_id",
            "family_group_count",
            "fold_seed_key",
            "assignment_rule",
        ],
        group_rows,
    )
    write_csv(
        args.output_dir / "dev_a_fold_counts_v1.csv",
        ["fold_id", "source_group_count", "series_count", "fold_seed_key"],
        counts,
    )
    write_csv(
        args.output_dir / "dev_a_prefix_summary_v1.csv",
        [
            "series_id",
            "train_prefix_length",
            "prefix_contains_anomaly_label",
        ],
        sanitized_prefix,
    )
    print(
        f"wrote 5 folds: groups={dict(sorted(fold_groups.items()))}; "
        f"series={dict(sorted(fold_series.items()))}"
    )


if __name__ == "__main__":
    main()
