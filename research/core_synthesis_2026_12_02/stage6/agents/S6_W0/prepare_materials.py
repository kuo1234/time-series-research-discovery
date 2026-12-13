#!/usr/bin/env python3
"""Build Stage 6 W1 and W3-mini source/interval manifests from DEV metadata."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from w1_probes import PREF_LENGTH, acf_period

SEED_MULTI = 20261213
SEED_W3 = 20261214


def sha256_bytes(values: np.ndarray, dtype: str) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _stem(value: str) -> str:
    return str(value).removesuffix(".csv")


def _clean_interval(labels: np.ndarray, length: int = PREF_LENGTH) -> int | None:
    y = np.asarray(labels)
    if y.ndim != 1 or not np.isin(y, (0, 1)).all():
        raise ValueError("label vector must be binary")
    clean = y == 0
    padded = np.r_[False, clean, False].astype(np.int8)
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    for start, end in zip(starts, ends):
        if end - start >= length:
            return int(start)
    return None


def _read_series(data_dir: Path, series_id: str) -> tuple[np.ndarray, np.ndarray]:
    path = data_dir / f"{_stem(series_id)}.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, usecols=["Data", "Label"])
    data = frame["Data"].to_numpy(dtype=np.float64)
    labels = frame["Label"].to_numpy(dtype=np.int64)
    if data.ndim != 1 or labels.shape != data.shape:
        raise ValueError(f"{series_id}: data/label shape mismatch")
    if not np.isfinite(data).all() or not np.isin(labels, (0, 1)).all():
        raise ValueError(f"{series_id}: invalid data or binary labels")
    return data, labels


def _stable_quota(counts: dict[str, int], total: int) -> dict[str, int]:
    population = sum(counts.values())
    if population < total:
        raise ValueError(f"only {population} eligible groups for {total} requested")
    exact = {family: total * count / population for family, count in counts.items()}
    quota = {family: int(np.floor(value)) for family, value in exact.items()}
    remaining = total - sum(quota.values())
    order = sorted(
        counts,
        key=lambda family: (-(exact[family] - quota[family]), family),
    )
    for family in order[:remaining]:
        quota[family] += 1
    return quota


def _stratified_group_sample(
    groups: pd.DataFrame, *, n: int, seed: int
) -> tuple[pd.DataFrame, dict]:
    counts = groups.groupby("group_family", sort=True)["group_id"].nunique().to_dict()
    quota = _stable_quota({str(k): int(v) for k, v in counts.items()}, n)
    rng = np.random.default_rng(seed)
    picked = []
    for family in sorted(quota):
        candidates = sorted(
            groups.loc[groups.group_family.eq(family), "group_id"].astype(str).unique()
        )
        if quota[family] > len(candidates):
            raise AssertionError("family quota exceeds eligible group count")
        chosen = rng.choice(candidates, size=quota[family], replace=False)
        picked.extend((family, str(group)) for group in chosen)
    selected_pairs = set(picked)
    selected = groups.loc[
        [
            (str(row.group_family), str(row.group_id)) in selected_pairs
            for row in groups.itertuples()
        ]
    ].drop_duplicates("group_id")
    selected = selected.sort_values(
        ["group_family", "group_id"], kind="stable"
    ).reset_index(drop=True)
    if len(selected) != n or selected.group_id.nunique() != n:
        raise AssertionError("stratified sample did not produce requested group count")
    return selected, {
        "seed": int(seed),
        "requested_groups": int(n),
        "eligible_groups": int(len(groups.group_id.unique())),
        "family_eligible_counts": {str(k): int(v) for k, v in counts.items()},
        "family_quotas": quota,
    }


def _series_row(group_rows: pd.DataFrame, *, min_length: int = PREF_LENGTH) -> pd.Series:
    candidates = group_rows.loc[pd.to_numeric(group_rows["length"]) >= min_length].copy()
    if candidates.empty:
        raise ValueError("group has no sequence long enough for the requested material")
    candidates["length"] = pd.to_numeric(candidates["length"], errors="raise")
    return candidates.sort_values(
        ["length", "series_id"], ascending=[False, True], kind="stable"
    ).iloc[0]


def _item(
    *,
    material_class: str,
    row: pd.Series,
    data_dir: Path,
    interval_start: int,
    interval_end: int,
    seed: int,
    clean_verified: bool,
    split: str,
    stratum: str,
    acf: dict | None = None,
    copy_group_index: int | None = None,
) -> dict:
    series_id = str(row["series_id"])
    if clean_verified:
        data, labels = _read_series(data_dir, series_id)
    else:
        path = data_dir / f"{_stem(series_id)}.csv"
        data = pd.read_csv(path, usecols=["Data"])["Data"].to_numpy(dtype=np.float64)
        labels = None
        if not np.isfinite(data).all():
            raise ValueError(f"{series_id}: nonfinite data")
    if interval_start < 0 or interval_end > len(data) or interval_end <= interval_start:
        raise ValueError(f"{series_id}: invalid material interval")
    segment = data[interval_start:interval_end]
    segment_labels = (
        labels[interval_start:interval_end] if labels is not None else None
    )
    if clean_verified and (
        len(segment) != PREF_LENGTH
        or segment_labels is None
        or np.any(segment_labels != 0)
    ):
        raise RuntimeError(f"{series_id}: selected clean interval failed oracle check")
    if acf is None and len(segment) == PREF_LENGTH:
        acf = acf_period(segment)
    acf = acf or {}
    return {
        "material_class": material_class,
        "series_id": series_id,
        "group_id": str(row["group_id"]),
        "family": str(row["group_family"]),
        "split": split,
        "stratum": stratum,
        "interval_start": int(interval_start),
        "interval_end": int(interval_end),
        "interval_length": int(len(segment)),
        "clean_label_verified": int(bool(clean_verified)),
        "segment_sha256_le_f64": sha256_bytes(segment, "<f8"),
        "segment_label_sha256_u8": (
            sha256_bytes(segment_labels, "u1") if segment_labels is not None else ""
        ),
        "source_data_sha256": sha256_bytes(data, "<f8"),
        "source_label_sha256": sha256_bytes(labels, "u1") if labels is not None else "",
        "groups_v1_raw_sha256": str(row.get("raw_sha256", "")),
        "w1b_period": acf.get("period"),
        "w1b_acf_at_period": acf.get("acf_at_period"),
        "w1b_applicable": acf.get("applicable"),
        "seed": int(seed),
        "copy_group_index": copy_group_index,
        "selection_rule": (
            "first lexical DEV member with a contiguous all-normal label interval of 1740 points"
            if clean_verified and material_class == "MULTI"
            else "longest DEV-A UCR train prefix per source group; fixed [0,1740) interval"
            if clean_verified and material_class == "UCR"
            else "group-stratified metadata sample; longest series, lexical tie-break"
        ),
    }


def build_manifests(
    *,
    groups_csv: Path,
    e21_csv: Path,
    p1_index_csv: Path,
    exclusions_csv: Path,
    data_dir: Path,
) -> tuple[list[dict], dict]:
    groups = pd.read_csv(groups_csv, dtype=str, keep_default_na=False)
    e21 = pd.read_csv(e21_csv, dtype=str, keep_default_na=False)
    p1 = pd.read_csv(p1_index_csv, dtype=str, keep_default_na=False)
    exclusions = pd.read_csv(exclusions_csv, dtype=str, keep_default_na=False)
    required_groups = {"series_id", "group_id", "group_family", "length", "raw_sha256"}
    required_e21 = {"name", "group", "split", "stratum"}
    if not required_groups.issubset(groups.columns) or not required_e21.issubset(e21.columns):
        raise ValueError("required groups_v1.csv/e21_list.csv columns are missing")
    if not {"series", "train_end"}.issubset(p1.columns):
        raise ValueError("P1 index must provide series and train_end")
    if "group" not in exclusions.columns or exclusions.empty:
        raise ValueError("lineage exclusion manifest must provide nonempty group keys")

    if groups["series_id"].duplicated().any():
        raise ValueError("groups manifest contains duplicate series IDs")
    group_map = groups.copy()
    group_map["series_key"] = group_map["series_id"].map(_stem)
    e21["series_key"] = e21["name"].map(_stem)
    e21 = e21.merge(
        group_map,
        on="series_key",
        how="left",
        validate="many_to_one",
        suffixes=("", "_manifest"),
    )
    if e21["group_id"].isna().any():
        raise ValueError("E21 series are not fully mapped to groups_v1.csv")
    e21["group_id"] = e21["group_id"].astype(str)
    excluded_groups = set(exclusions["group"].astype(str))
    unknown_exclusions = excluded_groups - set(group_map["group_id"].astype(str))
    if unknown_exclusions:
        raise ValueError(
            f"lineage exclusions contain unknown group IDs: {sorted(unknown_exclusions)[:5]}"
        )

    # P-REF's frozen metadata rule: longest DEV-A UCR train prefix per group.
    p1["series_key"] = p1["series"].map(_stem)
    p1["train_end"] = pd.to_numeric(p1["train_end"], errors="raise")
    ucr = e21.loc[
        e21["split"].eq("DEV-A")
        & e21["stratum"].eq("UCR")
        & e21["name"].astype(str).str.contains("_UCR_", regex=False)
    ].merge(
        p1[["series_key", "train_end"]],
        on="series_key",
        how="left",
        validate="one_to_one",
    )
    if ucr["train_end"].isna().any():
        raise ValueError("P1 train_end metadata does not cover UCR candidates")
    selected_ucr = (
        ucr.sort_values(
            ["group", "train_end", "name"],
            ascending=[True, False, True],
            kind="stable",
        )
        .drop_duplicates("group", keep="first")
        .sort_values("group", kind="stable")
        .reset_index(drop=True)
    )
    if len(selected_ucr) != 17 or selected_ucr["group"].nunique() != 17:
        raise ValueError(f"P-REF requires 17 UCR groups; got {len(selected_ucr)}")
    selected_ucr["copy_group_index"] = np.arange(len(selected_ucr), dtype=np.int64)
    selected_ucr["lineage_excluded"] = selected_ucr.group_id.isin(excluded_groups)
    if int(selected_ucr["lineage_excluded"].sum()) != 1:
        raise ValueError(
            "expected exactly one P-REF UCR group in the frozen lineage exclusion list"
        )
    retained_ucr = selected_ucr.loc[~selected_ucr.lineage_excluded]
    if len(retained_ucr) != 16:
        raise AssertionError("lineage filtering did not leave 16 P-REF UCR groups")

    rows: list[dict] = []
    ucr_rows = []
    for source in retained_ucr.itertuples(index=False):
        series_id = str(source.series_id)
        # `series_id` is taken from groups_v1; E21 `name` is its no-suffix key.
        data, labels = _read_series(data_dir, series_id)
        if len(data) < PREF_LENGTH or int(source.train_end) < 1830:
            raise ValueError(f"{series_id}: UCR P-REF prefix is shorter than contract")
        if np.any(labels[:PREF_LENGTH] != 0):
            raise RuntimeError(f"{series_id}: fixed UCR [0,1740) is not label-clean")
        row = pd.Series(source._asdict())
        ucr_rows.append(
            _item(
                material_class="UCR",
                row=row,
                data_dir=data_dir,
                interval_start=0,
                interval_end=PREF_LENGTH,
                seed=SEED_MULTI,
                clean_verified=True,
                split=str(source.split),
                stratum="UCR",
                copy_group_index=int(source.copy_group_index),
            )
        )
    rows.extend(ucr_rows)

    # Find at least one label-confirmed 1740-point interval for each candidate
    # MULTI group before family-stratified sampling.  The signal is never used
    # for selection; the earliest qualifying label run is fixed in advance.
    multi_candidates = e21.loc[
        e21["stratum"].eq("MULTI") & e21["split"].str.startswith("DEV")
    ].copy()
    multi_candidates = multi_candidates.loc[
        ~multi_candidates.group_id.isin(excluded_groups)
    ]
    eligible_group_rows = []
    clean_segment_by_group: dict[str, tuple[pd.Series, int]] = {}
    for group_id, member_rows in multi_candidates.groupby("group_id", sort=True):
        ordered = member_rows.sort_values("name", kind="stable")
        for _, member in ordered.iterrows():
            if int(member["length"]) < PREF_LENGTH:
                continue
            data, labels = _read_series(data_dir, str(member["series_id"]))
            start = _clean_interval(labels)
            if start is not None:
                eligible_group_rows.append(member)
                clean_segment_by_group[str(group_id)] = (member, start)
                break
    eligible = pd.DataFrame(eligible_group_rows)
    if eligible.empty or eligible["group_id"].nunique() < 24:
        raise ValueError("fewer than 24 lineage-clean MULTI groups have a clean segment")
    selected_multi, multi_audit = _stratified_group_sample(
        eligible, n=24, seed=SEED_MULTI
    )
    selected_multi = selected_multi.sort_values("group_id", kind="stable").reset_index(drop=True)
    for copy_group_index, selected in enumerate(selected_multi.itertuples(index=False)):
        member, start = clean_segment_by_group[str(selected.group_id)]
        rows.append(
            _item(
                material_class="MULTI",
                row=member,
                data_dir=data_dir,
                interval_start=start,
                interval_end=start + PREF_LENGTH,
                seed=SEED_MULTI,
                clean_verified=True,
                split=str(member["split"]),
                stratum="MULTI",
                copy_group_index=copy_group_index,
            )
        )

    # W3-mini's additional 30 groups are disjoint from W1 and lineage exclusions.
    w1_groups = {row["group_id"] for row in rows}
    dev = e21.loc[e21["split"].str.startswith("DEV")].copy()
    dev = dev.loc[~dev.group_id.isin(excluded_groups | w1_groups)]
    dev = dev.loc[pd.to_numeric(dev["length"]) >= PREF_LENGTH]
    w3_group_rows = []
    for group_id, member_rows in dev.groupby("group_id", sort=True):
        # Label-free representative: longest series in each source group.
        candidate = member_rows.sort_values(
            ["length", "name"], ascending=[False, True], kind="stable"
        ).iloc[0]
        w3_group_rows.append(candidate)
    w3_eligible = pd.DataFrame(w3_group_rows)
    selected_w3, w3_audit = _stratified_group_sample(
        w3_eligible, n=30, seed=SEED_W3
    )
    for _, selected in selected_w3.iterrows():
        path = data_dir / f"{_stem(str(selected['series_id']))}.csv"
        data = pd.read_csv(path, usecols=["Data"])["Data"].to_numpy(dtype=np.float64)
        rows.append(
            _item(
                material_class="W3_EXTRA",
                row=selected,
                data_dir=data_dir,
                interval_start=0,
                interval_end=len(data),
                seed=SEED_W3,
                clean_verified=False,
                split=str(selected["split"]),
                stratum=str(selected["stratum"]),
            )
        )

    audit = {
        "status": "PASS_MATERIALS_PREPARED",
        "w1_ucr_groups": len(ucr_rows),
        "p_ref_ucr_candidates": int(len(selected_ucr)),
        "p_ref_ucr_lineage_excluded": int(selected_ucr.lineage_excluded.sum()),
        "w1_multi_groups": int(selected_multi.group_id.nunique()),
        "w1_multi_sampling": multi_audit,
        "w3_extra_groups": int(selected_w3.group_id.nunique()),
        "w3_sampling": w3_audit,
        "lineage_excluded_group_count": int(len(excluded_groups)),
        "w1_clean_intervals_label_verified": int(
            sum(int(row["clean_label_verified"]) for row in rows if row["material_class"] in ("UCR", "MULTI"))
        ),
        "effect_metrics_computed": False,
        "labels_used_only_for_clean_interval_oracle": True,
    }
    classes = pd.DataFrame(rows)
    for material_class, expected_count in (
        ("UCR", 16),
        ("MULTI", 24),
        ("W3_EXTRA", 30),
    ):
        selected = classes.loc[classes.material_class.eq(material_class)]
        if len(selected) != expected_count or selected.group_id.nunique() != expected_count:
            raise AssertionError(
                f"{material_class} must contain {expected_count} distinct groups"
            )
    if classes.group_id.nunique() != 70:
        raise AssertionError("W1 and W3-mini materials must contain 70 distinct groups")
    return rows, audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--e21", type=Path, required=True)
    parser.add_argument("--p1-index", type=Path, required=True)
    parser.add_argument("--exclusions", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, audit = build_manifests(
        groups_csv=args.groups,
        e21_csv=args.e21,
        p1_index_csv=args.p1_index,
        exclusions_csv=args.exclusions,
        data_dir=args.data_dir,
    )
    frame = pd.DataFrame(rows).sort_values(
        ["material_class", "family", "group_id"], kind="stable"
    )
    frame["copy_group_index"] = pd.to_numeric(
        frame["copy_group_index"], errors="raise"
    ).astype("Int64")
    manifest = args.output_dir / "S6_material_manifest_v1.csv"
    frame.to_csv(manifest, index=False, quoting=csv.QUOTE_MINIMAL)
    audit["manifest_path"] = str(manifest)
    audit["manifest_sha256"] = sha256_file(manifest)
    audit["input_sha256"] = {
        "groups_v1.csv": sha256_file(args.groups),
        "e21_list.csv": sha256_file(args.e21),
        "p1_sequence_index.csv": sha256_file(args.p1_index),
        "p5_training_lineage_exclusion_v1.csv": sha256_file(args.exclusions),
    }
    audit_path = args.output_dir / "S6_material_selection_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
