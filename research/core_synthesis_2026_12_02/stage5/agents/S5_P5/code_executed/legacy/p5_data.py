"""Metadata-only P5 D-A pool reader with mandatory S5_DATA lineage exclusions."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from rr_features import training_lineage_filter

HERE = Path(__file__).resolve().parent
HOME = Path.home()
LOCAL_STAGE5 = HERE.parents[1]
S5_P4_REMOTE = HOME / "core2612/S5_P4"
S4_CODE_REMOTE = HOME / "core2612/S4_MAIN/lab_remote/code"
P5_REMOTE = HOME / "core2612/S5_P5"


def default_lineage_exclusion_path() -> Path:
    override = os.environ.get("S5P5_LINEAGE_EXCLUSION")
    if override:
        return Path(override)
    if HERE.name == "code" and HERE.parent.name == "S5_P5":
        return HERE.parent / "inputs/p5_training_lineage_exclusion_v1.csv"
    local_candidate = LOCAL_STAGE5 / "p5_training_lineage_exclusion_v1.csv"
    return local_candidate


def read_d_a_metadata_pool(
    *,
    e21_csv: Path | None = None,
    sequence_index_csv: Path | None = None,
    exclusion_csv: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Read only E21 identity/window metadata and apply the frozen exclusions.

    This function intentionally never reads a signal, label, score, grid, or
    model output.  It refuses to produce a pool if the S5_DATA exclusion file
    is absent or cannot be matched to an explicit pool identity field.
    """
    e21_csv = e21_csv or (S4_CODE_REMOTE / "e21_list.csv")
    sequence_index_csv = sequence_index_csv or (
        S5_P4_REMOTE / "store/sequence_index.csv"
    )
    exclusion_csv = exclusion_csv or default_lineage_exclusion_path()
    e21 = pd.read_csv(
        e21_csv,
        usecols=["name", "group", "stratum", "split", "crop"],
        dtype={"name": str, "group": str, "stratum": str, "split": str},
    )
    index = pd.read_csv(
        sequence_index_csv,
        usecols=["series", "group", "T", "n_windows"],
        dtype={"series": str, "group": str},
    )
    if len(e21) != 523 or e21["name"].nunique() != 523:
        raise RuntimeError("S5-P5 D-A input metadata must be the 523-row E21 list")
    if index["series"].nunique() != len(index):
        raise RuntimeError("P4 sequence index has duplicate series rows")
    pool = e21.merge(
        index,
        left_on=["name", "group"],
        right_on=["series", "group"],
        how="left",
        validate="one_to_one",
    )
    if pool["n_windows"].isna().any() or pool["T"].isna().any():
        raise RuntimeError("P4 sequence metadata does not cover the E21 pool")
    pool = pool.drop(columns=["series"]).rename(
        columns={"name": "series", "group": "group_id"}
    )
    # The source stem is a metadata-derived key for the S5_DATA exclusion file.
    pool["source_stem"] = (
        pool["series"]
        .astype(str)
        .str.replace(r"^\d+_", "", regex=True)
        .str.split("_", n=1)
        .str[0]
    )
    filtered, exclusion_audit = training_lineage_filter(
        pool, exclusion_csv, group_columns=("group_id", "group")
    )
    if filtered.empty:
        raise RuntimeError("Lineage exclusion manifest removed the entire D-A pool")
    filtered = filtered.sort_values("series", kind="stable").reset_index(drop=True)
    filtered["sequence_index"] = range(len(filtered))
    audit = {
        "status": "PASS_METADATA_POOL_LINEAGE_FILTERED",
        "input_series": int(len(pool)),
        "remaining_series": int(len(filtered)),
        "remaining_groups": int(filtered["group_id"].nunique()),
        "lineage_exclusion": exclusion_audit,
        "labels_read": False,
        "signals_read": False,
        "scores_or_metrics_read": False,
    }
    return filtered, audit


__all__ = ["default_lineage_exclusion_path", "read_d_a_metadata_pool"]
