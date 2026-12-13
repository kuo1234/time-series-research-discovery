#!/usr/bin/env python3
"""CPU-only group-level DEV-A analysis for the S4_WHY synthesis.

Only DEV-A rows are parsed from files that contain anomaly-label-derived
metadata or scores. DEV-B split membership is read solely from dev_split_v1.
No raw waveforms, token caches, encoder, or GPU are used.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


STAGE4 = Path(
    "/Users/kuo/Desktop/code/tsrd-core/research/"
    "core_synthesis_2026_12_02/stage4"
)
DEFAULT_OUT = STAGE4 / "agents/S4_WHY"


def stem(value: str) -> str:
    value = str(value).strip()
    if value.startswith("TSBADU::"):
        value = value.split("::", 1)[1]
    for suffix in (".csv", ".txt"):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
    return value


def read_dev_a_split(path: Path) -> pd.DataFrame:
    split = pd.read_csv(path, dtype=str, keep_default_na=False)
    dev_a = split.loc[split["split"].eq("DEV-A")].copy()
    dev_a["series_key"] = dev_a["series_id"].map(stem)
    if dev_a["series_key"].duplicated().any():
        raise ValueError("Duplicate DEV-A series in split manifest")
    return dev_a


def read_dev_a_only(
    path: Path,
    allowed_keys: set[str],
    identifier_columns: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Parse only selected rows; use identifiers to skip all other row values."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        header_line = handle.readline()
        if not header_line:
            raise ValueError(f"Empty CSV: {path}")
        headers = next(csv.reader([header_line]))
        wanted = identifier_columns or (headers[0],)
        missing = set(wanted) - set(headers)
        if missing:
            raise ValueError(f"Missing identifier columns {sorted(missing)} in {path}")
        positions = [headers.index(name) for name in wanted]
        rows: list[list[str]] = []
        for line in handle:
            if not line.strip():
                continue
            # Identifier fields in the Stage 4 manifests contain no commas.
            # Check these fields before handing a row to the CSV parser, so
            # excluded split rows' label-derived cells are never interpreted.
            parts = line.rstrip("\r\n").split(",", max(positions) + 1)
            if len(parts) <= max(positions):
                raise ValueError(f"Malformed CSV row in {path}")
            keys = {stem(parts[position].strip().strip('"')) for position in positions}
            if not (keys & allowed_keys):
                continue
            row = next(csv.reader([line]))
            if len(row) != len(headers):
                raise ValueError(f"Malformed selected row in {path}: {parts[0]}")
            rows.append(row)
    return pd.DataFrame(rows, columns=headers)


def numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for col in columns:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def bootstrap_mean(values: pd.Series, seed: int, draws: int = 10_000) -> tuple[float, float]:
    x = values.dropna().to_numpy(dtype=float)
    if len(x) == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    # Chunk to avoid a large temporary matrix for any future larger cohort.
    means = np.empty(draws, dtype=float)
    chunk = 500
    for start in range(0, draws, chunk):
        stop = min(start + chunk, draws)
        idx = rng.integers(0, len(x), size=(stop - start, len(x)))
        means[start:stop] = x[idx].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]).tolist())


def summarize_effects(
    groups: pd.DataFrame,
    keys: list[str],
    effect_columns: list[str],
    seed_offset: int,
) -> pd.DataFrame:
    rows = []
    for i, key in enumerate(keys):
        frame = groups if key == "ALL" else groups.loc[groups["stratum"] == key]
        for effect in effect_columns:
            values = frame[effect].dropna()
            lo, hi = bootstrap_mean(values, seed=2026120700 + seed_offset + i * 31 + effect_columns.index(effect))
            rows.append(
                {
                    "stratum": key,
                    "n_groups": int(values.size),
                    "n_sequences": int(frame["n_sequences"].sum()) if len(frame) else 0,
                    "effect": effect,
                    "group_mean_delta_vus_pr": float(values.mean()) if len(values) else math.nan,
                    "ci95_low_group_bootstrap": lo,
                    "ci95_high_group_bootstrap": hi,
                    "positive_groups": int((values > 0).sum()),
                    "negative_groups": int((values < 0).sum()),
                    "ties": int((values == 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--draws", type=int, default=10_000)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    split = read_dev_a_split(STAGE4 / "data_manifests/dev_split_v1.csv")
    allowed = set(split["series_key"])

    # Parse only DEV-A records from the manifest that contains event labels/stats.
    manifest_path = STAGE4 / "data_manifests/dev_series_v1.csv"
    manifest = read_dev_a_only(
        manifest_path, allowed, identifier_columns=("id", "source_file")
    )
    manifest["series_key"] = manifest["source_file"].map(stem)
    manifest = numeric(
        manifest,
        [
            "T",
            "train_end",
            "event_count",
            "event_points",
            "event_len_min",
            "event_len_median",
            "event_len_mean",
            "event_len_p90",
            "event_len_max",
        ],
    )
    manifest = manifest.merge(
        split[["series_key", "group_id", "group_family"]],
        on="series_key",
        how="left",
        validate="one_to_one",
    )
    if manifest["group_id"].isna().any():
        raise ValueError("DEV-A series manifest rows failed to join the split manifest")
    if len(manifest) != len(split):
        raise ValueError(
            f"DEV-A manifest coverage mismatch: {len(manifest)} != {len(split)}"
        )
    manifest["event_point_fraction"] = manifest["event_points"] / manifest["T"]
    manifest["log10_T"] = np.log10(manifest["T"].clip(lower=1))

    e20 = read_dev_a_only(STAGE4 / "agents/S4_MAIN/e20_all.csv", allowed)
    e20["series_key"] = e20["series"].map(stem)
    e20 = e20.loc[e20["series_key"].isin(allowed)].copy()
    if e20["series_key"].duplicated().any():
        raise ValueError("Duplicate series in E20 after DEV-A filtering")
    e20 = numeric(
        e20,
        [
            "T",
            "RAW_k3|VUS_PR",
            "RAW_x30|VUS_PR",
            "PCW_k3|VUS_PR",
            "PCW_x30|VUS_PR",
            "PCW_m3|VUS_PR",
            "PCW_o30|VUS_PR",
            "RAW_m3|VUS_PR",
            "RAW_o30|VUS_PR",
        ],
    )
    e20["delta_pcw_k3_raw_k3"] = e20["PCW_k3|VUS_PR"] - e20["RAW_k3|VUS_PR"]
    e20["delta_pcw_x30_raw_x30"] = e20["PCW_x30|VUS_PR"] - e20["RAW_x30|VUS_PR"]
    e20["delta_raw_x30_k3"] = e20["RAW_x30|VUS_PR"] - e20["RAW_k3|VUS_PR"]
    e20["delta_pcw_x30_k3"] = e20["PCW_x30|VUS_PR"] - e20["PCW_k3|VUS_PR"]
    e20["interaction_pcw_minus_raw"] = (
        e20["delta_pcw_x30_k3"] - e20["delta_raw_x30_k3"]
    )
    e20["group_id"] = e20["group"]
    e20 = e20.merge(
        manifest[
            [
                "series_key",
                "event_count",
                "event_points",
                "event_point_fraction",
                "event_len_min",
                "event_len_median",
                "event_len_mean",
                "event_len_p90",
                "event_len_max",
                "train_end",
                "group_family",
                "dataset",
            ]
        ],
        on="series_key",
        how="left",
        validate="one_to_one",
    )
    if e20["event_count"].isna().any():
        raise ValueError("Missing DEV-A label-derived metadata after E20 join")

    feature_columns = [
        "event_count",
        "event_points",
        "event_point_fraction",
        "event_len_min",
        "event_len_median",
        "event_len_mean",
        "event_len_p90",
        "event_len_max",
        "T",
        "train_end",
    ]
    effect_columns = [
        "delta_pcw_k3_raw_k3",
        "delta_pcw_x30_raw_x30",
        "delta_raw_x30_k3",
        "delta_pcw_x30_k3",
        "interaction_pcw_minus_raw",
    ]
    grouped_rows = []
    for group_id, frame in e20.groupby("group_id", sort=True):
        row: dict[str, object] = {
            "group_id": group_id,
            "stratum": "|".join(sorted(frame["stratum"].dropna().unique())),
            "group_family": "|".join(sorted(frame["group_family"].dropna().unique())),
            "n_sequences": int(frame["series_key"].nunique()),
        }
        for col in feature_columns + effect_columns:
            row[col] = float(frame[col].mean())
        for col in [
            "RAW_k3|VUS_PR",
            "RAW_x30|VUS_PR",
            "PCW_k3|VUS_PR",
            "PCW_x30|VUS_PR",
        ]:
            row[col] = float(frame[col].mean())
        grouped_rows.append(row)
    group_effects = pd.DataFrame(grouped_rows)
    group_effects.to_csv(out / "dev_a_group_effects.csv", index=False)

    # Descriptive stratum summaries use group means as the unit; a group that
    # occurs in >1 stratum is intentionally represented in each stratum slice.
    strata = sorted(e20["stratum"].dropna().unique().tolist())
    stratum_rows = []
    for stratum in strata:
        frame = e20.loc[e20["stratum"].eq(stratum)]
        per_group = frame.groupby("group_id", as_index=False)[effect_columns].mean()
        per_group["stratum"] = stratum
        per_group["n_sequences"] = frame.groupby("group_id")["series_key"].nunique().values
        stratum_rows.append(per_group)
    stratum_effects = pd.concat(stratum_rows, ignore_index=True) if stratum_rows else pd.DataFrame()
    summary_frames = [
        group_effects.assign(stratum="ALL"),
        stratum_effects,
    ]
    effect_summary_input = pd.concat(summary_frames, ignore_index=True, sort=False)
    summary_out = []
    for i, key in enumerate(["ALL"] + strata):
        frame = effect_summary_input.loc[effect_summary_input["stratum"].eq(key)]
        for j, effect in enumerate(effect_columns):
            values = frame[effect].dropna()
            rng = np.random.default_rng(2026120707 + i * 100 + j)
            boot = np.empty(args.draws, dtype=float)
            x = values.to_numpy(float)
            if len(x):
                chunk = 500
                for start in range(0, args.draws, chunk):
                    stop = min(start + chunk, args.draws)
                    idx = rng.integers(0, len(x), size=(stop - start, len(x)))
                    boot[start:stop] = x[idx].mean(axis=1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                mean = float(values.mean())
            else:
                lo = hi = mean = math.nan
            summary_out.append(
                {
                    "stratum": key,
                    "effect": effect,
                    "n_groups": int(len(values)),
                    "n_sequences": int(frame["n_sequences"].sum()) if len(frame) else 0,
                    "mean_group_delta_vus_pr": mean,
                    "ci95_low_group_bootstrap": float(lo),
                    "ci95_high_group_bootstrap": float(hi),
                    "positive_groups": int((values > 0).sum()),
                    "negative_groups": int((values < 0).sum()),
                    "ties": int((values == 0).sum()),
                }
            )
    pd.DataFrame(summary_out).to_csv(out / "dev_a_stratum_effects.csv", index=False)

    # Spearman correlations are descriptive associations on equally weighted
    # source groups. No causal interpretation or multiple-testing adjustment.
    assoc_features = [
        "event_count",
        "event_points",
        "event_point_fraction",
        "event_len_median",
        "event_len_p90",
        "T",
        "train_end",
        "n_sequences",
    ]
    assoc_rows = []
    within_stratum = e20.groupby(["group_id", "stratum"], as_index=False)[
        feature_columns + effect_columns
    ].mean()
    within_stratum = within_stratum.merge(
        e20.groupby(["group_id", "stratum"], as_index=False)
        .agg(n_sequences=("series_key", "nunique")),
        on=["group_id", "stratum"],
        how="left",
        validate="one_to_one",
    )
    association_slices = [("ALL", group_effects)] + [
        (stratum, within_stratum.loc[within_stratum["stratum"].eq(stratum)])
        for stratum in strata
    ]
    for association_stratum, association_frame in association_slices:
        for effect in effect_columns:
            for feature in assoc_features:
                valid = association_frame[[feature, effect]].dropna()
                if len(valid) < 3 or valid[feature].nunique() < 2 or valid[effect].nunique() < 2:
                    rho = pvalue = math.nan
                else:
                    result = spearmanr(valid[feature], valid[effect])
                    rho, pvalue = float(result.statistic), float(result.pvalue)
                assoc_rows.append(
                    {
                        "stratum": association_stratum,
                        "effect": effect,
                        "feature": feature,
                        "n_groups": int(len(valid)),
                        "spearman_rho": rho,
                        "nominal_p_value_unadjusted": pvalue,
                        "interpretation": "descriptive association only; no causal claim",
                    }
                )
    pd.DataFrame(assoc_rows).to_csv(out / "dev_a_group_associations.csv", index=False)

    # E19 is an already-computed DEV-A subset. Filter by DEV-A IDs before joining.
    e19_path = STAGE4 / "agents/S4_MAIN/e19_rp_all.csv"
    e19 = read_dev_a_only(e19_path, allowed)
    e19["series_key"] = e19["series"].map(stem)
    e19 = numeric(
        e19,
        [
            "RP_RAW_k3|VUS_PR",
            "RP_RAW_x30|VUS_PR",
            "RP_PCW_k3|VUS_PR",
            "RP_PCW_x30|VUS_PR",
            "LP_RAW_k3|VUS_PR",
            "LP_PCW_k3|VUS_PR",
            "LP_PCW_x30|VUS_PR",
        ],
    )
    e19["group_id"] = e19["group"]
    e19["rp_lp_raw_k3"] = e19["RP_RAW_k3|VUS_PR"] - e19["LP_RAW_k3|VUS_PR"]
    e19["rp_lp_pcw_k3"] = e19["RP_PCW_k3|VUS_PR"] - e19["LP_PCW_k3|VUS_PR"]
    e19["rp_lp_pcw_x30"] = e19["RP_PCW_x30|VUS_PR"] - e19["LP_PCW_x30|VUS_PR"]
    e19["rp_interaction"] = (
        e19["RP_PCW_x30|VUS_PR"]
        - e19["RP_PCW_k3|VUS_PR"]
        - e19["RP_RAW_x30|VUS_PR"]
        + e19["RP_RAW_k3|VUS_PR"]
    )
    src_stratum = {
        "E12_UCR": "UCR",
        "E15_multi": "MULTI",
        "E5_nonUCR": "NONUCR",
    }
    e19["stratum"] = e19["src"].map(src_stratum)
    if e19["stratum"].isna().any():
        raise ValueError("Unknown E19 source stratum")
    e19_effects = [
        "rp_lp_raw_k3",
        "rp_lp_pcw_k3",
        "rp_lp_pcw_x30",
        "rp_interaction",
    ]
    e19_group = e19.groupby(["group_id", "stratum"], as_index=False)[e19_effects].mean()
    e19_group.to_csv(out / "dev_a_e19_group_effects.csv", index=False)
    e19_summary = []
    for (stratum, effect), frame in (
        e19_group.melt(id_vars=["group_id", "stratum"], value_vars=e19_effects, var_name="effect")
        .groupby(["stratum", "effect"])
    ):
        vals = frame["value"].dropna()
        lo, hi = bootstrap_mean(vals, seed=2026120719 + len(e19_summary), draws=args.draws)
        e19_summary.append(
            {
                "stratum": stratum,
                "effect": effect,
                "n_groups": int(len(vals)),
                "mean_group_delta_vus_pr": float(vals.mean()) if len(vals) else math.nan,
                "ci95_low_group_bootstrap": lo,
                "ci95_high_group_bootstrap": hi,
            }
        )
    pd.DataFrame(e19_summary).to_csv(out / "dev_a_e19_summary.csv", index=False)

    # Online results: filter rows by DEV-A identifiers before parsing label-derived
    # metrics. Only the already-scored subset is analysed.
    online_dir = STAGE4 / "agents/S4_ONLINE"
    online_raw = read_dev_a_only(online_dir / "per_series_metrics.csv", allowed)
    online_raw["series_key"] = online_raw["id"].map(stem)
    online_raw = numeric(online_raw, ["VUS_PR_sw100", "AUC_PR"])
    online_methods = ["ON_K1", "ON_M23", "ON_FULL", "OFF_PCW_x30"]
    online = online_raw.loc[online_raw["method"].isin(online_methods)].copy()
    online_pivot = online.pivot_table(
        index=["series_key", "group"],
        columns="method",
        values="VUS_PR_sw100",
        aggfunc="first",
    ).reset_index()
    online_pivot["delta_on_full_on_k1"] = online_pivot["ON_FULL"] - online_pivot["ON_K1"]
    online_pivot["delta_on_m23_on_k1"] = online_pivot["ON_M23"] - online_pivot["ON_K1"]
    online_pivot["delta_off_pcwx30_on_full"] = (
        online_pivot["OFF_PCW_x30"] - online_pivot["ON_FULL"]
    )
    audit = read_dev_a_only(online_dir / "train_prefix_audit.csv", allowed)
    audit["series_key"] = audit["id"].map(stem)
    audit = numeric(
        audit,
        [
            "train_end",
            "n_train_windows",
            "n_train_anomaly_points",
            "n_train_anomaly_events",
            "n_train_windows_overlapping_anomaly",
            "train_window_anomaly_fraction",
        ],
    )
    online_detail = online_pivot.merge(
        audit[
            [
                "series_key",
                "cohort",
                "family",
                "train_end",
                "n_train_windows",
                "n_train_anomaly_points",
                "n_train_anomaly_events",
                "n_train_windows_overlapping_anomaly",
                "train_window_anomaly_fraction",
                "train_prefix_normal",
            ]
        ],
        on="series_key",
        how="left",
        validate="one_to_one",
    ).merge(
        split[["series_key", "group_id", "group_family"]],
        on="series_key",
        how="left",
        validate="one_to_one",
    )
    online_group_cohort = online_detail.groupby(
        ["group_id", "cohort"], as_index=False
    ).agg(
        n_sequences=("series_key", "nunique"),
        train_prefix_normal_rate=("train_prefix_normal", lambda x: (x == "True").mean()),
        train_anomaly_window_fraction=("train_window_anomaly_fraction", "mean"),
        train_anomaly_points=("n_train_anomaly_points", "mean"),
        delta_on_full_on_k1=("delta_on_full_on_k1", "mean"),
        delta_on_m23_on_k1=("delta_on_m23_on_k1", "mean"),
        delta_off_pcwx30_on_full=("delta_off_pcwx30_on_full", "mean"),
    )
    online_group_cohort.to_csv(out / "dev_a_online_group_effects.csv", index=False)
    online_group = online_detail.groupby("group_id", as_index=False).agg(
        n_sequences=("series_key", "nunique"),
        train_prefix_normal_rate=("train_prefix_normal", lambda x: (x == "True").mean()),
        train_anomaly_window_fraction=("train_window_anomaly_fraction", "mean"),
        train_anomaly_points=("n_train_anomaly_points", "mean"),
        delta_on_full_on_k1=("delta_on_full_on_k1", "mean"),
        delta_on_m23_on_k1=("delta_on_m23_on_k1", "mean"),
        delta_off_pcwx30_on_full=("delta_off_pcwx30_on_full", "mean"),
    )
    online_summary_rows = []
    cohort_names = sorted(online_group_cohort["cohort"].dropna().unique().tolist())
    online_summaries = [("ALL", online_group)] + [
        (
            cohort,
            online_group_cohort.loc[online_group_cohort["cohort"].eq(cohort)],
        )
        for cohort in cohort_names
    ]
    for cohort, frame in online_summaries:
        for effect in [
            "delta_on_full_on_k1",
            "delta_on_m23_on_k1",
            "delta_off_pcwx30_on_full",
        ]:
            vals = frame[effect].dropna()
            lo, hi = bootstrap_mean(vals, seed=2026120720 + len(online_summary_rows), draws=args.draws)
            online_summary_rows.append(
                {
                    "cohort": cohort,
                    "effect": effect,
                    "n_groups": int(
                        frame["group_id"].nunique() if cohort != "ALL" else len(vals)
                    ),
                    "mean_group_delta_vus_pr": float(vals.mean()) if len(vals) else math.nan,
                    "ci95_low_group_bootstrap": lo,
                    "ci95_high_group_bootstrap": hi,
                    "train_prefix_normal_rate_group_mean": float(
                        frame["train_prefix_normal_rate"].mean()
                    )
                    if len(frame)
                    else math.nan,
                    "groups_with_any_train_anomaly": int(
                        (frame["train_anomaly_window_fraction"] > 0).sum()
                    ),
                }
            )
    pd.DataFrame(online_summary_rows).to_csv(
        out / "dev_a_online_summary.csv", index=False
    )

    summary = {
        "analysis": "DEV-A-only group-level descriptive associations; no causal claims",
        "split_source": str(STAGE4 / "data_manifests/dev_split_v1.csv"),
        "dev_a_series_count": int(len(split)),
        "dev_a_group_count_split": int(split["group_id"].nunique()),
        "dev_a_manifest_rows_parsed": int(len(manifest)),
        "e20_dev_a_series": int(e20["series_key"].nunique()),
        "e20_dev_a_groups": int(e20["group_id"].nunique()),
        "e19_dev_a_series": int(e19["series_key"].nunique()),
        "e19_dev_a_groups": int(e19["group_id"].nunique()),
        "online_dev_a_scored_series": int(online_detail["series_key"].nunique()),
        "online_dev_a_groups": int(online_group["group_id"].nunique()),
        "dev_b_label_rows_parsed": 0,
        "new_encodes": 0,
        "gpu_used": False,
        "bootstrap_draws": args.draws,
        "outputs": [
            "dev_a_group_effects.csv",
            "dev_a_stratum_effects.csv",
            "dev_a_group_associations.csv",
            "dev_a_e19_group_effects.csv",
            "dev_a_e19_summary.csv",
            "dev_a_online_group_effects.csv",
            "dev_a_online_summary.csv",
        ],
        "notes": [
            "DEV-A was filtered from the split manifest before parsing event-stat rows.",
            "DEV-A result rows were filtered by their first-column series ID before parsing metrics.",
            "Group-level means give every source group equal weight in associations and bootstrap summaries.",
            "Stratum summaries are descriptive; groups spanning strata may appear in more than one stratum.",
            "Spearman p-values are nominal and unadjusted; analyses are exploratory.",
        ],
    }
    (out / "analysis_run.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
