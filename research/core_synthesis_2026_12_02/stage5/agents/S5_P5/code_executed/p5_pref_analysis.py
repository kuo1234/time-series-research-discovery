"""Pure analysis helpers for the frozen P-REF percentile and E1-F scales."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 202712100503
COMMON_ANCHOR_COUNT = 11
PRIMARY_GROUP_COUNT = 16


def _finite_vector(values: Sequence[float], name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not len(result) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return result


def percentile_midrank(value: float, reference: Sequence[float]) -> float:
    values = _finite_vector(reference, "reference")
    if not np.isfinite(value):
        raise ValueError("value must be finite")
    return float(
        (
            np.count_nonzero(values < value)
            + 0.5 * np.count_nonzero(values == value)
        )
        / len(values)
    )


def _robust_mad(values: np.ndarray) -> float:
    median = float(np.median(values))
    return float(1.4826 * np.median(np.abs(values - median)))


def fixed_a_scales(
    calibration: pd.DataFrame,
    *,
    group_column: str = "group",
    method_column: str = "method",
    anchors_column: str = "a_common_anchor_scores",
    expected_groups: int | None = PRIMARY_GROUP_COUNT,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Calculate per-group A-anchor IQR/MAD and the per-method E1-F floor.

    ``calibration`` has exactly one row per primary group and method; its
    anchors column contains the eleven scores obtained once under A references.
    The floor is the 10th percentile across all registered primary groups.
    """
    required = {group_column, method_column, anchors_column}
    if not required.issubset(calibration.columns):
        raise ValueError(f"Calibration table missing {required - set(calibration.columns)}")
    if calibration.duplicated([group_column, method_column]).any():
        raise ValueError("A-arm calibration must occur once per group and method")
    methods = sorted(calibration[method_column].astype(str).unique())
    result_rows = []
    floors = {}
    for method in methods:
        subset = calibration[calibration[method_column].astype(str).eq(method)]
        groups = subset[group_column].astype(str)
        required_groups = (
            int(expected_groups)
            if expected_groups is not None
            else int(groups.nunique())
        )
        if (
            required_groups < 1
            or groups.nunique() != required_groups
            or len(subset) != required_groups
        ):
            raise ValueError(
                f"{method}: expected {required_groups} unique A-arm calibration groups"
            )
        iqrs = []
        for row in subset.itertuples(index=False):
            values = _finite_vector(
                getattr(row, anchors_column), f"{method}/{getattr(row, group_column)} anchors"
            )
            if len(values) != COMMON_ANCHOR_COUNT:
                raise ValueError(
                    f"{method}/{getattr(row, group_column)}: expected 11 common anchors"
                )
            iqr = float(np.quantile(values, 0.75) - np.quantile(values, 0.25))
            mad = _robust_mad(values)
            iqrs.append(iqr)
            result_rows.append(
                {
                    group_column: str(getattr(row, group_column)),
                    method_column: method,
                    "a_anchor_iqr": iqr,
                    "a_anchor_mad_scaled": mad,
                    anchors_column: values.tolist(),
                }
            )
        floor = float(np.quantile(np.asarray(iqrs, dtype=np.float64), 0.10))
        if not np.isfinite(floor) or floor <= 0:
            raise RuntimeError(
                f"{method}: E1-F epsilon_M is not positive; z scale is undefined"
            )
        floors[method] = floor
        for row in result_rows:
            if row[method_column] == method:
                row["epsilon_m"] = floor
    return pd.DataFrame(result_rows), floors


def apply_fixed_a_scales(
    scores: pd.DataFrame,
    calibration: pd.DataFrame,
    floors: Mapping[str, float],
    *,
    group_column: str = "group",
    method_column: str = "method",
    arm_column: str = "arm",
    score_column: str = "query_zone_mean",
    baseline_arm: str = "A",
) -> pd.DataFrame:
    """Attach E1-F z, MAD sensitivity z, and unmodified percentile outcomes."""
    required = {
        group_column,
        method_column,
        arm_column,
        score_column,
        "pct_arm_anchors_secondary",
        "pct_common_anchors_secondary",
    }
    if not required.issubset(scores.columns):
        raise ValueError(f"P-REF scores missing {required - set(scores.columns)}")
    scale_key = [group_column, method_column]
    if calibration.duplicated(scale_key).any():
        raise ValueError("A-arm scales must be unique per group and method")
    table = calibration.set_index(scale_key)
    frame = scores.copy()
    frame["a_anchor_iqr"] = [
        float(table.loc[(str(row[group_column]), str(row[method_column])), "a_anchor_iqr"])
        for _, row in frame.iterrows()
    ]
    frame["a_anchor_mad_scaled"] = [
        float(table.loc[(str(row[group_column]), str(row[method_column])), "a_anchor_mad_scaled"])
        for _, row in frame.iterrows()
    ]
    frame["epsilon_m"] = [
        float(floors[str(method)]) for method in frame[method_column]
    ]
    frame["a_anchor_iqr_below_floor"] = frame.a_anchor_iqr < frame.epsilon_m
    baseline_keys = [group_column, method_column]
    baseline = frame[frame[arm_column].astype(str).eq(baseline_arm)].copy()
    if baseline.duplicated([*baseline_keys, "shape"]).any():
        raise ValueError("A query score must be unique per group/method/shape")
    lookup = baseline.set_index([*baseline_keys, "shape"])[score_column]
    frame["a_query_zone_mean"] = [
        float(lookup.loc[(str(row[group_column]), str(row[method_column]), row["shape"])])
        for _, row in frame.iterrows()
    ]
    denominator = np.maximum(frame.a_anchor_iqr.to_numpy(), frame.epsilon_m.to_numpy())
    mad_denominator = np.maximum(
        frame.a_anchor_mad_scaled.to_numpy(), frame.epsilon_m.to_numpy()
    )
    delta = frame[score_column].to_numpy(dtype=np.float64) - frame.a_query_zone_mean.to_numpy(
        dtype=np.float64
    )
    frame["z"] = delta / denominator
    frame["z_mad_sensitivity"] = delta / mad_denominator
    if not np.isfinite(frame[["z", "z_mad_sensitivity"]].to_numpy()).all():
        raise RuntimeError("Fixed-A calibration produced nonfinite z values")
    return frame


def group_bootstrap(
    frame: pd.DataFrame,
    *,
    value_column: str,
    group_column: str = "group",
    expected_groups: int | None = None,
    seed: int = BOOTSTRAP_SEED,
    replicates: int = BOOTSTRAPS,
) -> dict:
    """Bootstrap the group-level mean and report leave-one-group-out range."""
    grouped = frame.groupby(group_column, sort=True)[value_column].mean()
    values = grouped.to_numpy(dtype=np.float64)
    required_groups = (
        int(expected_groups) if expected_groups is not None else len(values)
    )
    if (
        required_groups < 1
        or len(values) != required_groups
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"Expected {required_groups} finite primary groups")
    if replicates < 1:
        raise ValueError("replicates must be positive")
    rng = np.random.default_rng(seed)
    draws = values[
        rng.integers(0, len(values), size=(replicates, len(values)))
    ].mean(axis=1)
    loo = (
        np.asarray(
            [np.delete(values, index).mean() for index in range(len(values))],
            dtype=np.float64,
        )
        if len(values) > 1
        else np.asarray([], dtype=np.float64)
    )
    return {
        "n_groups": int(len(values)),
        "difference": float(values.mean()),
        "ci_low_2_5": float(np.percentile(draws, 2.5)),
        "ci_high_97_5": float(np.percentile(draws, 97.5)),
        "leave_one_group_out_min": float(loo.min()) if len(loo) else None,
        "leave_one_group_out_max": float(loo.max()) if len(loo) else None,
        "bootstrap_replicates": int(replicates),
        "bootstrap_seed": int(seed),
        "group_values": grouped.to_dict(),
    }


def contrast_table(
    frame: pd.DataFrame,
    *,
    value_column: str,
    left_arm: str,
    right_arm: str,
    method: str,
    scale: str,
    arm_column: str = "arm",
    group_column: str = "group",
    method_column: str = "method",
    shape_column: str = "shape",
    copy_mode: str = "perturbed",
    group_status_column: str | None = "group_status",
    primary_status: str = "PRIMARY_LINEAGE_CLEAN",
    expected_groups: int | None = None,
) -> dict:
    subset = frame[
        frame[method_column].astype(str).eq(method)
        & frame[arm_column].astype(str).isin([left_arm, right_arm])
    ]
    if "copy_mode" in subset:
        subset = subset[subset.copy_mode.astype(str).eq(copy_mode)]
    if group_status_column and group_status_column in subset:
        subset = subset[subset[group_status_column].astype(str).eq(primary_status)]
    pivot = subset.pivot_table(
        index=[group_column, shape_column],
        columns=arm_column,
        values=value_column,
        aggfunc="first",
    )
    if left_arm not in pivot or right_arm not in pivot:
        raise ValueError(f"Missing contrast arms {left_arm}/{right_arm}/{method}")
    if pivot[[left_arm, right_arm]].isna().any().any():
        raise ValueError(f"Incomplete paired contrast {left_arm}/{right_arm}/{method}")
    differences = (pivot[left_arm] - pivot[right_arm]).rename("difference").reset_index()
    result = group_bootstrap(
        differences,
        value_column="difference",
        group_column=group_column,
        expected_groups=expected_groups,
    )
    result.update(
        {
            "method": method,
            "scale": scale,
            "contrast": f"{left_arm}-{right_arm}",
        }
    )
    return result


def contrast_difference_of_differences(
    frame: pd.DataFrame,
    *,
    value_column: str,
    method: str,
    left_arms: tuple[str, str],
    right_arms: tuple[str, str],
    scale: str,
    copy_mode: str = "perturbed",
    expected_groups: int | None = None,
) -> dict:
    """Bootstrap (left[0]-left[1]) - (right[0]-right[1]) by source group."""
    subset = frame[
        frame.method.astype(str).eq(method)
        & frame.arm.astype(str).isin((*left_arms, *right_arms))
        & frame.copy_mode.astype(str).eq(copy_mode)
    ]
    subset = subset[subset.group_status.astype(str).eq("PRIMARY_LINEAGE_CLEAN")]
    pivot = subset.pivot_table(
        index=["group", "shape"], columns="arm", values=value_column, aggfunc="first"
    )
    arms = tuple(dict.fromkeys((*left_arms, *right_arms)))
    if any(arm not in pivot for arm in arms) or pivot[list(arms)].isna().any().any():
        raise ValueError(f"Incomplete difference-of-differences for {method}: {arms}")
    values = (
        (pivot[left_arms[0]] - pivot[left_arms[1]])
        - (pivot[right_arms[0]] - pivot[right_arms[1]])
    ).rename("difference").reset_index()
    result = group_bootstrap(
        values,
        value_column="difference",
        expected_groups=expected_groups,
    )
    result.update(
        {
            "method": method,
            "scale": scale,
            "contrast": (
                f"({left_arms[0]}-{left_arms[1]})-"
                f"({right_arms[0]}-{right_arms[1]})"
            ),
        }
    )
    return result


def cross_method_difference_of_differences(
    frame: pd.DataFrame,
    *,
    value_column: str,
    left_method: str,
    right_method: str,
    left_arms: tuple[str, str],
    right_arms: tuple[str, str],
    scale: str,
    copy_mode: str = "perturbed",
    expected_groups: int | None = None,
) -> dict:
    """Paired DID where each arm pair comes from a different learned method."""
    subset = frame[
        frame.method.astype(str).isin([left_method, right_method])
        & frame.arm.astype(str).isin((*left_arms, *right_arms))
        & frame.copy_mode.astype(str).eq(copy_mode)
        & frame.group_status.astype(str).eq("PRIMARY_LINEAGE_CLEAN")
    ]
    pivot = subset.pivot_table(
        index=["group", "shape"],
        columns=["method", "arm"],
        values=value_column,
        aggfunc="first",
    )
    required = [
        (left_method, left_arms[0]),
        (left_method, left_arms[1]),
        (right_method, right_arms[0]),
        (right_method, right_arms[1]),
    ]
    if any(key not in pivot.columns for key in required):
        raise ValueError(f"Incomplete cross-method DID: {required}")
    selected = pivot.loc[:, required]
    if selected.isna().any().any():
        raise ValueError("Cross-method DID contains missing paired rows")
    differences = (
        selected[(left_method, left_arms[0])]
        - selected[(left_method, left_arms[1])]
        - selected[(right_method, right_arms[0])]
        + selected[(right_method, right_arms[1])]
    ).rename("difference").reset_index()
    result = group_bootstrap(
        differences,
        value_column="difference",
        expected_groups=expected_groups,
    )
    result.update(
        {
            "left_method": left_method,
            "right_method": right_method,
            "scale": scale,
            "contrast": (
                f"[{left_arms[0]}-{left_arms[1]}]_{left_method}-"
                f"[{right_arms[0]}-{right_arms[1]}]_{right_method}"
            ),
        }
    )
    return result


def summarize_pref_outputs(
    scores: pd.DataFrame,
    raw: pd.DataFrame,
    *,
    common_anchor_slots: Sequence[int],
    feature_names: Sequence[str],
    timing_record: Mapping | None = None,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply E1-F criteria while preserving the original percentile analysis."""
    anchor_count = len(common_anchor_slots)
    if anchor_count != COMMON_ANCHOR_COUNT:
        raise ValueError("P-REF requires the frozen eleven common anchors")
    a_rows = scores[
        scores.arm.astype(str).eq("A")
        & scores.copy_mode.astype(str).eq("perturbed")
    ].drop_duplicates(["group", "method"])
    calibration_rows = []
    for row in a_rows.itertuples(index=False):
        anchors = _finite_vector(row.a_common_anchor_scores, "A common-anchor scores")
        if len(anchors) != anchor_count:
            raise ValueError("A-arm calibration must contain exactly eleven anchors")
        calibration_rows.append(
            {
                "group": str(row.group),
                "group_status": str(row.group_status),
                "method": str(row.method),
                "a_common_anchor_scores": anchors.tolist(),
            }
        )
    calibration = pd.DataFrame(calibration_rows)
    primary_group_count = int(
        calibration.loc[
            calibration.group_status.eq("PRIMARY_LINEAGE_CLEAN"), "group"
        ].nunique()
    )
    if not 1 <= primary_group_count <= PRIMARY_GROUP_COUNT:
        raise RuntimeError(
            "P-REF purity screen must retain between 1 and 16 primary groups"
        )
    primary_calibration, floors = fixed_a_scales(
        calibration[calibration.group_status.eq("PRIMARY_LINEAGE_CLEAN")].drop(
            columns="group_status"
        ),
        expected_groups=primary_group_count,
    )
    scales = primary_calibration.to_dict(orient="records")
    for row in calibration[
        calibration.group_status.eq("SEPARATE_LINEAGE_EXCLUDED")
    ].itertuples(index=False):
        anchors = _finite_vector(row.a_common_anchor_scores, "excluded-group anchors")
        scales.append(
            {
                "group": str(row.group),
                "method": str(row.method),
                "a_anchor_iqr": float(np.quantile(anchors, 0.75) - np.quantile(anchors, 0.25)),
                "a_anchor_mad_scaled": _robust_mad(anchors),
                "epsilon_m": floors[str(row.method)],
                "a_common_anchor_scores": anchors.tolist(),
            }
        )
    scale_table = pd.DataFrame(scales)
    statuses = calibration.drop_duplicates("group").set_index("group").group_status
    scale_table["group_status"] = scale_table.group.map(statuses)
    zframe = apply_fixed_a_scales(scores, scale_table, floors)
    primary_z = zframe[zframe.group_status.eq("PRIMARY_LINEAGE_CLEAN")]

    h5a_e1f = {}
    h5a_percentile_within_arm = {}
    h5a_percentile_common_anchor = {}
    h5a_mad = {}
    for method in ("PCW_k3", "RAW_k3"):
        for left, right, label in (
            ("D5", "C5", "similarity_specific_distributed"),
            ("DF5", "F5", "adjacent_long_event"),
        ):
            zresult = contrast_table(
                primary_z,
                value_column="z",
                left_arm=left,
                right_arm=right,
                method=method,
                scale="E1-F fixed-A z",
            )
            zresult["ci_lower_gt_zero"] = bool(zresult["ci_low_2_5"] > 0)
            h5a_e1f[f"{method}/{label}"] = zresult
            mad_result = contrast_table(
                primary_z,
                value_column="z_mad_sensitivity",
                left_arm=left,
                right_arm=right,
                method=method,
                scale="MAD sensitivity z",
            )
            h5a_mad[f"{method}/{label}"] = mad_result
            pct_arm = contrast_table(
                scores[scores.group_status.eq("PRIMARY_LINEAGE_CLEAN")],
                value_column="pct_arm_anchors_secondary",
                left_arm=left,
                right_arm=right,
                method=method,
                scale="legacy within-arm-anchor percentile",
            )
            pct_arm["ci_lower_gt_zero"] = bool(pct_arm["ci_low_2_5"] > 0)
            h5a_percentile_within_arm[f"{method}/{label}"] = pct_arm
            pct_common = contrast_table(
                scores[scores.group_status.eq("PRIMARY_LINEAGE_CLEAN")],
                value_column="pct_common_anchors_secondary",
                left_arm=left,
                right_arm=right,
                method=method,
                scale="legacy common-anchor percentile",
            )
            pct_common["ci_lower_gt_zero"] = bool(
                pct_common["ci_low_2_5"] > 0
            )
            h5a_percentile_common_anchor[f"{method}/{label}"] = pct_common
        f5_a = contrast_table(
            primary_z,
            value_column="z",
            left_arm="F5",
            right_arm="A",
            method=method,
            scale="E1-F fixed-A z",
        )
        long = h5a_e1f[f"{method}/adjacent_long_event"]
        long["F5_minus_A"] = f5_a
        long["long_event_supported"] = bool(
            long["ci_low_2_5"] > 0 and f5_a["ci_high_97_5"] < 0
        )
        mad_long = h5a_mad[f"{method}/adjacent_long_event"]
        mad_f5_a = contrast_table(
            primary_z,
            value_column="z_mad_sensitivity",
            left_arm="F5",
            right_arm="A",
            method=method,
            scale="MAD sensitivity z",
        )
        mad_long["F5_minus_A"] = mad_f5_a
        mad_long["long_event_supported"] = bool(
            mad_long["ci_low_2_5"] > 0
            and mad_f5_a["ci_high_97_5"] < 0
        )
        x30 = "PCW_x30" if method.startswith("PCW") else "RAW_x30"
        h5a_e1f[f"{x30}/F8_minus_F5"] = contrast_table(
            primary_z,
            value_column="z",
            left_arm="F8",
            right_arm="F5",
            method=x30,
            scale="E1-F fixed-A z; secondary x30",
        )

    proxy_specs = {
        "TDR_PCW": tuple(feature_names).index("PCW_TDR_max"),
        "delta_R3_PCW": tuple(feature_names).index("PCW_delta_R3_max"),
    }
    zone_columns = (90 // 16, 150 // 16)
    proxy_rows = []
    for row in raw.drop_duplicates(
        ["group", "shape", "arm", "copy_mode"]
    ).itertuples(index=False):
        matrix = np.asarray(
            row.rr_query_features_standardized, dtype=np.float64
        )
        if matrix.shape == (15 * 40,):
            matrix = matrix.reshape(15, 40)
        if matrix.shape != (15, 40) or not np.isfinite(matrix).all():
            raise ValueError(
                "fold-standardized RR query features must be finite [15,40]"
            )
        columns = np.arange(zone_columns[0], (150 - 1) // 16 + 1)
        for proxy, feature_index in proxy_specs.items():
            proxy_rows.append(
                {
                    "group": str(row.group),
                    "group_status": str(row.group_status),
                    "shape": str(row.shape),
                    "arm": str(row.arm),
                    "copy_mode": str(row.copy_mode),
                    "proxy": proxy,
                    "value": float(np.max(matrix[columns, feature_index])),
                }
            )
    proxy_frame = pd.DataFrame(proxy_rows)
    h5b = {}
    for proxy in proxy_specs:
        subset = proxy_frame[
            proxy_frame.group_status.eq("PRIMARY_LINEAGE_CLEAN")
            & proxy_frame.copy_mode.eq("perturbed")
            & proxy_frame.proxy.eq(proxy)
        ]
        pivot = subset.pivot_table(
            index=["group", "shape"], columns="arm", values="value", aggfunc="first"
        )
        contrasts = {
            "F5_vs_DF5": np.abs(pivot.F5 - pivot.A) - np.abs(pivot.DF5 - pivot.A),
            "F5_vs_E5_A0": np.abs(pivot.F5 - pivot.A) - np.abs(pivot.E5 - pivot.A0),
            "C5_vs_D5_descriptive": np.abs(pivot.C5 - pivot.A) - np.abs(pivot.D5 - pivot.A),
        }
        for label, values in contrasts.items():
            rows = values.rename("difference").reset_index()
            group_rows = rows.groupby("group", sort=True).difference.mean().reset_index()
            result = group_bootstrap(group_rows, value_column="difference")
            result.update(
                {
                    "proxy": proxy,
                    "contrast_name": label,
                    "scale": "training-fold standardized RR feature units",
                    "ci_lower_gt_zero": bool(result["ci_low_2_5"] > 0),
                }
            )
            h5b[f"{proxy}/{label}"] = result

    h5c_z = {}
    h5c_pct_within_arm = {}
    h5c_pct_common_anchor = {}
    for method in ("EGR-RR", "RR-shuffle"):
        for target, left, right, value, scale, sink in (
            ("F5_masking", "A", "F5", "z", "E1-F fixed-A z", h5c_z),
            ("normal_repetition_increment", "E5", "A0", "z", "E1-F fixed-A z", h5c_z),
            (
                "F5_masking",
                "A",
                "F5",
                "pct_arm_anchors_secondary",
                "legacy within-arm-anchor percentile",
                h5c_pct_within_arm,
            ),
            (
                "normal_repetition_increment",
                "E5",
                "A0",
                "pct_arm_anchors_secondary",
                "legacy within-arm-anchor percentile",
                h5c_pct_within_arm,
            ),
            (
                "F5_masking",
                "A",
                "F5",
                "pct_common_anchors_secondary",
                "legacy common-anchor percentile",
                h5c_pct_common_anchor,
            ),
            (
                "normal_repetition_increment",
                "E5",
                "A0",
                "pct_common_anchors_secondary",
                "legacy common-anchor percentile",
                h5c_pct_common_anchor,
            ),
        ):
            local = zframe if sink is h5c_z else scores
            sink[f"{method}/{target}"] = contrast_table(
                local[local.group_status.eq("PRIMARY_LINEAGE_CLEAN")],
                value_column=value,
                left_arm=left,
                right_arm=right,
                method=method,
                scale=scale,
            )
    repair_z = cross_method_difference_of_differences(
        zframe,
        value_column="z",
        left_method="EGR-RR",
        right_method="RR-shuffle",
        left_arms=("A", "F5"),
        right_arms=("A", "F5"),
        scale="E1-F fixed-A z",
    )
    repair_z["supported_ci_upper_lt_zero"] = bool(
        repair_z["ci_high_97_5"] < 0
    )
    h5c_z["RR_masking_minus_shuffle_masking"] = repair_z
    h5c_mad = {}
    repair_mad = cross_method_difference_of_differences(
        zframe,
        value_column="z_mad_sensitivity",
        left_method="EGR-RR",
        right_method="RR-shuffle",
        left_arms=("A", "F5"),
        right_arms=("A", "F5"),
        scale="MAD sensitivity z",
    )
    repair_mad["supported_ci_upper_lt_zero"] = bool(
        repair_mad["ci_high_97_5"] < 0
    )
    h5c_mad["RR_masking_minus_shuffle_masking"] = repair_mad
    normal_z = cross_method_difference_of_differences(
        zframe,
        value_column="z",
        left_method="EGR-RR",
        right_method="RR-shuffle",
        left_arms=("E5", "A0"),
        right_arms=("E5", "A0"),
        scale="E1-F fixed-A z",
    )
    normal_z["passed_point_guard_le_0_25"] = bool(normal_z["difference"] <= 0.25)
    h5c_z["RR_minus_shuffle_normal_repetition_increment"] = normal_z
    h5c_z["C5_descriptive_masking"] = {
        method: contrast_table(
            primary_z,
            value_column="z",
            left_arm="A",
            right_arm="C5",
            method=method,
            scale="E1-F fixed-A z; descriptive C5",
        )
        for method in ("EGR-RR", "RR-shuffle")
    }
    h5c_pct_within_arm["C5_descriptive_masking"] = {
        method: contrast_table(
            scores[scores.group_status.eq("PRIMARY_LINEAGE_CLEAN")],
            value_column="pct_arm_anchors_secondary",
            left_arm="A",
            right_arm="C5",
            method=method,
            scale="legacy within-arm-anchor percentile; descriptive C5",
        )
        for method in ("EGR-RR", "RR-shuffle")
    }
    repair_pct = cross_method_difference_of_differences(
        scores,
        value_column="pct_arm_anchors_secondary",
        left_method="RR-shuffle",
        right_method="EGR-RR",
        left_arms=("A", "F5"),
        right_arms=("A", "F5"),
        scale="legacy within-arm-anchor percentile",
    )
    repair_pct["supported_ci_lower_gt_zero"] = bool(
        repair_pct["ci_low_2_5"] > 0
    )
    h5c_pct_within_arm["shuffle_masking_minus_RR_masking"] = repair_pct
    repair_common_pct = cross_method_difference_of_differences(
        scores,
        value_column="pct_common_anchors_secondary",
        left_method="RR-shuffle",
        right_method="EGR-RR",
        left_arms=("A", "F5"),
        right_arms=("A", "F5"),
        scale="legacy common-anchor percentile",
    )
    repair_common_pct["supported_ci_lower_gt_zero"] = bool(
        repair_common_pct["ci_low_2_5"] > 0
    )
    h5c_pct_common_anchor["shuffle_masking_minus_RR_masking"] = (
        repair_common_pct
    )
    normal_pct = cross_method_difference_of_differences(
        scores,
        value_column="pct_arm_anchors_secondary",
        left_method="EGR-RR",
        right_method="RR-shuffle",
        left_arms=("E5", "A0"),
        right_arms=("E5", "A0"),
        scale="legacy within-arm-anchor percentile",
    )
    normal_pct["passed_point_guard_le_0_05"] = bool(normal_pct["difference"] <= 0.05)
    h5c_pct_within_arm["RR_minus_shuffle_normal_repetition_increment"] = normal_pct
    normal_common_pct = cross_method_difference_of_differences(
        scores,
        value_column="pct_common_anchors_secondary",
        left_method="EGR-RR",
        right_method="RR-shuffle",
        left_arms=("E5", "A0"),
        right_arms=("E5", "A0"),
        scale="legacy common-anchor percentile",
    )
    normal_common_pct["passed_point_guard_le_0_05"] = bool(
        normal_common_pct["difference"] <= 0.05
    )
    h5c_pct_common_anchor[
        "RR_minus_shuffle_normal_repetition_increment"
    ] = normal_common_pct

    epsilon_report = {}
    for method, floor in floors.items():
        subset = primary_calibration[
            primary_calibration.method.astype(str).eq(method)
        ]
        epsilon_report[method] = {
            "epsilon_m": float(floor),
            "groups_below_floor": int((subset.a_anchor_iqr < floor).sum()),
            "groups": int(len(subset)),
            "mad_sensitivity_anchor_scales": dict(
                zip(subset.group.astype(str), subset.a_anchor_mad_scaled.astype(float))
            ),
        }
    raw_contrasts = {}
    raw_score_contrasts = {}
    for method in sorted(scores.method.astype(str).unique()):
        for left, right, label in (
            ("D5", "C5", "D5_minus_C5"),
            ("DF5", "F5", "DF5_minus_F5"),
            ("F5", "A", "F5_minus_A"),
            ("F8", "F5", "F8_minus_F5"),
        ):
            source = scores[
                scores.group_status.eq("PRIMARY_LINEAGE_CLEAN")
                & scores.method.astype(str).eq(method)
                & scores.copy_mode.astype(str).eq("perturbed")
                & scores.arm.astype(str).isin([left, right])
            ]
            pivot = source.pivot_table(
                index=["group", "shape"],
                columns="arm",
                values="query_zone_mean",
                aggfunc="first",
            )
            differences = (
                pivot[left] - pivot[right]
            ).rename("difference").reset_index()
            group_rows = (
                differences.groupby("group", sort=True)
                .difference.mean()
                .reset_index()
            )
            raw_score_contrasts[f"{method}/{label}"] = group_bootstrap(
                group_rows, value_column="difference"
            )

    for left, right, label in (
        ("D5", "C5", "D5_minus_C5"),
        ("DF5", "F5", "DF5_minus_F5"),
        ("F5", "A", "F5_minus_A"),
        ("F8", "F5", "F8_minus_F5"),
    ):
        for value in (
            "raw_d3_mean",
            "raw_x30_mean",
            "pcw_d3_mean",
            "pcw_x30_mean",
        ):
            source = raw[raw.group_status.eq("PRIMARY_LINEAGE_CLEAN")].drop_duplicates(
                    ["group", "shape", "arm", "copy_mode"]
                )
            source = source[
                source.copy_mode.astype(str).eq("perturbed")
                & source.arm.astype(str).isin([left, right])
            ]
            pivot = source.pivot_table(
                index=["group", "shape"], columns="arm", values=value, aggfunc="first"
            )
            differences = (pivot[left] - pivot[right]).rename("difference").reset_index()
            group_rows = differences.groupby("group", sort=True).difference.mean().reset_index()
            raw_contrasts[f"{label}/{value}"] = group_bootstrap(
                group_rows, value_column="difference"
            )

    long_masking = any(
        result.get("long_event_supported", False)
        for result in h5a_e1f.values()
    )
    masking_any = any(
        result.get("ci_lower_gt_zero", False)
        for result in h5a_e1f.values()
        if result["contrast"].startswith(("D5-C5", "DF5-F5"))
    )
    selective_repair = repair_z["supported_ci_upper_lt_zero"]
    normal_guard_passed = normal_z["passed_point_guard_le_0_25"]
    if not normal_guard_passed:
        conclusion = 4
        conclusion_text = (
            "Registered category 4: RR harms normal repetition by exceeding "
            "the E1-F guard relative to RR-shuffle."
        )
    elif long_masking and selective_repair:
        conclusion = 1
        conclusion_text = (
            "Registered category 1: masking is present and selective RR repair "
            "is supported for the long-event contrast."
        )
    elif masking_any:
        conclusion = 2
        conclusion_text = (
            "Registered category 2: masking is present, but selective RR repair "
            "is not established."
        )
    else:
        conclusion = 3
        conclusion_text = (
            "Registered category 3 (non-specific/other pattern): no selective "
            "registered masking-and-repair pattern is established. This is a "
            "descriptive residual classification, not a formal demonstration "
            "that RR improves every contamination type equally."
        )

    report = {
        "status": "PASS_P_REF_A_REAL",
        "primary_group_count": primary_group_count,
        "lineage_excluded_group_descriptive_only": True,
        "primary_scale": "E1-F fixed-A z with method-specific epsilon_M",
        "epsilon_m_by_method": epsilon_report,
        "fixed_a_anchor_calibration": primary_calibration.to_dict(orient="records"),
        "H5a_E1F": h5a_e1f,
        "H5a_legacy_percentile": {
            "within_arm_anchors": h5a_percentile_within_arm,
            "common_anchors": h5a_percentile_common_anchor,
        },
        "H5a_MAD_sensitivity": h5a_mad,
        "H5b_standardized_proxies": h5b,
        "H5c_E1F": h5c_z,
        "H5c_legacy_percentile": {
            "within_arm_anchors": h5c_pct_within_arm,
            "common_anchors": h5c_pct_common_anchor,
        },
        "H5c_MAD_sensitivity": h5c_mad,
        "raw_score_contrasts": raw_score_contrasts,
        "raw_distance_contrasts": raw_contrasts,
        "lineage_excluded_descriptive": {
            "groups": sorted(
                zframe.loc[
                    zframe.group_status.eq("SEPARATE_LINEAGE_EXCLUDED"),
                    "group",
                ].astype(str).unique()
            ),
            "score_rows": int(
                zframe.group_status.eq("SEPARATE_LINEAGE_EXCLUDED").sum()
            ),
            "note": "excluded from all primary calibration, bootstrap, and decisions",
        },
        "four_conclusion": {
            "number": conclusion,
            "registered_label": {
                1: "遮蔽存在且 RR 選擇性修復",
                2: "遮蔽存在但 RR 無法修復",
                3: "RR 對各種污染一樣提升（特定機制不明）",
                4: "RR 傷害正常重複（代理特異性不足）",
            }[conclusion],
            "text": conclusion_text,
            "category_3_interpretation_caveat": (
                (
                    "Category 3 is used as the preregistered non-specific residual "
                    "when categories 1, 2, and 4 are unsupported; it is not an "
                    "equivalence test."
                )
                if conclusion == 3
                else None
            ),
            "long_event_masking_supported": long_masking,
            "any_registered_masking_contrast_supported": masking_any,
            "selective_rr_repair_supported": selective_repair,
            "normal_repetition_guard_passed": normal_guard_passed,
        },
        "bootstrap": {
            "unit": "source group; average shapes within group first",
            "replicates": BOOTSTRAPS,
            "seed": BOOTSTRAP_SEED,
            "primary_groups": primary_group_count,
        },
        "timing_record": dict(timing_record or {}),
    }
    return report, scale_table, zframe, proxy_frame


__all__ = [
    "apply_fixed_a_scales",
    "contrast_difference_of_differences",
    "contrast_table",
    "cross_method_difference_of_differences",
    "fixed_a_scales",
    "group_bootstrap",
    "percentile_midrank",
    "summarize_pref_outputs",
]
