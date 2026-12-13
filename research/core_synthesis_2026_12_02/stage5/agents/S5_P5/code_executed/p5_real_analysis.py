"""Pure helpers for the label-diagnostic P-REAL contamination audit."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

WINDOW = 240
COL_POINTS = 16
K_NEIGHBORS = 10
PROXIES = (
    "PCW_TDR_max",
    "PCW_delta_R3_max",
    "PCW_NR_max",
    "PCW_G3_max",
)


def event_intervals(labels: Sequence[int]) -> list[tuple[int, int]]:
    positive = np.asarray(labels, dtype=bool)
    if positive.ndim != 1:
        raise ValueError("Labels must be a one-dimensional vector")
    changes = np.diff(np.r_[False, positive, False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def patch_neighbor_contamination(
    distances: np.ndarray,
    *,
    query_start: int,
    reference_starts: Sequence[int],
    reference_contaminated: Sequence[bool],
    labels: Sequence[int],
    k: int = K_NEIGHBORS,
) -> list[dict]:
    """Return one record per anomalous time-column/patch-row.

    ``distances`` is [225, n_reference] best-patch cosine distance. References
    overlapping the query are removed before stable KNN ranking. A reference is
    contaminated if its 240-point interval intersects at least one labeled
    anomaly point.
    """
    values = np.asarray(distances, dtype=np.float32)
    starts = np.asarray(reference_starts, dtype=np.int64)
    contaminated = np.asarray(reference_contaminated, dtype=bool)
    query_labels = np.asarray(labels, dtype=np.uint8)
    if values.shape != (225, len(starts)) or contaminated.shape != starts.shape:
        raise ValueError("P-REAL distance/reference dimensions are inconsistent")
    if query_labels.shape != (WINDOW,) or not np.isin(query_labels, (0, 1)).all():
        raise ValueError("P-REAL query labels must be a binary 240-point vector")
    if k < 1:
        raise ValueError("P-REAL K must be positive")
    legal = np.abs(starts - int(query_start)) >= WINDOW
    legal_indices = np.flatnonzero(legal)
    if len(legal_indices) < k:
        raise ValueError(
            f"P-REAL query has {len(legal_indices)} legal references; K={k} required"
        )
    legal_starts = starts[legal_indices]
    legal_contamination = contaminated[legal_indices]
    rows = []
    for column in range(15):
        lo = column * COL_POINTS
        hi = min(WINDOW, lo + COL_POINTS)
        if not query_labels[lo:hi].any():
            continue
        for patch_row in range(15):
            patch_index = patch_row * 15 + column
            patch_distances = values[patch_index, legal_indices]
            if not np.isfinite(patch_distances).all():
                raise ValueError(
                    "P-REAL distances must be finite for every anomalous query patch"
                )
            order = np.lexsort((legal_starts, patch_distances))
            chosen = order[:k]
            rows.append(
                {
                    "query_column": column,
                    "query_patch_row": patch_row,
                    "query_patch_index": patch_index,
                    "query_column_start": int(query_start + lo),
                    "query_column_end_exclusive": int(query_start + hi),
                    "nearest_reference_start": int(legal_starts[chosen[0]]),
                    "nearest_reference_is_contaminated": bool(
                        legal_contamination[chosen[0]]
                    ),
                    "nearest_distance": float(patch_distances[order[0]]),
                    "d3_distance": float(patch_distances[order[min(2, k - 1)]]),
                    "k_neighbors": int(len(chosen)),
                    "contamination_rate_k10": float(
                        legal_contamination[chosen].mean()
                    ),
                }
            )
    return rows


def _series_proxy_table(
    patch_rows: pd.DataFrame,
    *,
    expected_proxy_columns: Sequence[str],
) -> pd.DataFrame:
    if patch_rows.empty:
        raise ValueError("P-REAL has no anomalous query patches")
    required = {
        "group",
        "series",
        "stratum",
        "contamination_rate_k10_PCW",
        "contamination_rate_k10_RAW",
        "event_count",
        "mean_event_length",
        "median_event_length",
        *expected_proxy_columns,
    }
    if not required.issubset(patch_rows.columns):
        raise ValueError(f"P-REAL patch rows lack {required - set(patch_rows.columns)}")
    aggregations = {
        "contamination_rate_k10_PCW": "mean",
        "contamination_rate_k10_RAW": "mean",
        "event_count": "first",
        "mean_event_length": "first",
        "median_event_length": "first",
        **{column: "mean" for column in expected_proxy_columns},
    }
    series_rows = (
        patch_rows.groupby(["group", "stratum", "series"], sort=True)
        .agg(aggregations)
        .reset_index()
    )
    return series_rows


def group_proxy_table(
    patch_rows: pd.DataFrame,
    *,
    expected_proxy_columns: Sequence[str] = PROXIES,
) -> pd.DataFrame:
    """Average series within each source-group/stratum unit."""
    series_rows = _series_proxy_table(
        patch_rows, expected_proxy_columns=expected_proxy_columns
    )
    group_rows = (
        series_rows.groupby(["group", "stratum"], sort=True)
        .mean(numeric_only=True)
        .reset_index()
    )
    return group_rows


def _correlation(x: pd.Series, y: pd.Series) -> dict:
    left = pd.to_numeric(x, errors="coerce").to_numpy(dtype=np.float64)
    right = pd.to_numeric(y, errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(left) & np.isfinite(right)
    left, right = left[valid], right[valid]
    if len(left) < 3 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return {
            "rho": None,
            "p_value_nominal": None,
            "n_groups": int(len(left)),
            "defined": False,
        }
    result = spearmanr(left, right)
    return {
        "rho": float(result.statistic),
        "p_value_nominal": float(result.pvalue),
        "n_groups": int(len(left)),
        "defined": bool(np.isfinite(result.statistic)),
    }


def summarize_p_real(
    patch_rows: pd.DataFrame,
    *,
    expected_proxy_columns: Sequence[str] = PROXIES,
) -> tuple[dict, pd.DataFrame]:
    groups = group_proxy_table(
        patch_rows,
        expected_proxy_columns=expected_proxy_columns,
    )
    series_rows = _series_proxy_table(
        patch_rows, expected_proxy_columns=expected_proxy_columns
    )
    all_groups = (
        series_rows.groupby("group", sort=True)
        .mean(numeric_only=True)
        .reset_index()
    )
    report = {
        "status": "PASS_P_REAL_ANALYSIS",
        "unit": (
            "source group; anomalous query patches averaged within series, then "
            "series averaged within group; stratum analyses use group-by-stratum"
        ),
        "K": K_NEIGHBORS,
        "primary_geometry": "PCW",
        "secondary_geometry": "RAW",
        "correlation_method": "Spearman; nominal p-values descriptive, no multiplicity adjustment",
        "strata": {},
        "overall": {},
    }
    for stratum in ("ALL", "UCR", "MULTI", "NONUCR"):
        subset = all_groups if stratum == "ALL" else groups[groups.stratum.eq(stratum)]
        result = {}
        for proxy in expected_proxy_columns:
            result[f"{proxy}/PCW_contamination"] = _correlation(
                subset[proxy], subset["contamination_rate_k10_PCW"]
            )
            result[f"{proxy}/RAW_contamination"] = _correlation(
                subset[proxy], subset["contamination_rate_k10_RAW"]
            )
            result[f"{proxy}/event_count"] = _correlation(
                subset[proxy], subset["event_count"]
            )
            result[f"{proxy}/mean_event_length"] = _correlation(
                subset[proxy], subset["mean_event_length"]
            )
            result[f"{proxy}/median_event_length"] = _correlation(
                subset[proxy], subset["median_event_length"]
            )
        for geometry in ("PCW", "RAW"):
            contamination = f"contamination_rate_k10_{geometry}"
            result[f"{contamination}/event_count"] = _correlation(
                subset[contamination], subset["event_count"]
            )
            result[f"{contamination}/mean_event_length"] = _correlation(
                subset[contamination], subset["mean_event_length"]
            )
            result[f"{contamination}/median_event_length"] = _correlation(
                subset[contamination], subset["median_event_length"]
            )
        report["strata" if stratum != "ALL" else "overall"][stratum] = {
            "n_groups": int(subset.group.nunique()),
            "correlations": result,
        }
    report["groups"] = int(all_groups.group.nunique())
    report["groups_spanning_multiple_strata"] = int(
        groups.groupby("group", sort=True).stratum.nunique().gt(1).sum()
    )
    report["patch_observations"] = int(len(patch_rows))
    return report, groups


__all__ = [
    "K_NEIGHBORS",
    "PROXIES",
    "event_intervals",
    "group_proxy_table",
    "patch_neighbor_contamination",
    "summarize_p_real",
]
