"""Stage 6 E1 descriptive analysis (new file).

S6-A6 item 3: "不設成功門檻，也不改分流" - nothing here routes, thresholds or tests a
hypothesis.  Every estimate is a 10,000-replicate group bootstrap mean with a two-sided
95% percentile CI (``s6_analysis.bootstrap_mean`` with direction='two-sided'); the
p-value fields it carries are not used.  Estimands are computed from raw scores and
reported on three scales: ``raw``, ``z`` (own variant/contract scale = S6-A2) and
``z_std`` (the standard-CLIP scale of the same contract, one ruler for all variants).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

W0_DIR = Path(__file__).resolve().parents[1] / "S6_W0"
if str(W0_DIR) not in sys.path:
    sys.path.insert(0, str(W0_DIR))

from s6_analysis import (  # noqa: E402
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    analyze_w1a,
    analyze_w1b,
    bootstrap_mean,
)

W1A_ESTIMANDS = (
    "normal_dq",  # C - A on T-normal
    "normal_dr",  # B - A on T-normal  (normal repeat control)
    "normal_i",  # D - C - B + A on T-normal
    "weak_dq",
    "weak_dr",  # B - A on T-weak (masking)
    "weak_i",
    "weak_df_minus_r1",  # DF_Q0 - B on T-weak
)
W1BP_ESTIMANDS = ("c_ctx", "c_ctx_mask", "c_ctx_minus_mask")
SCALES = ("raw", "z", "z_std")


def scale_of(calibration: Mapping, group_id: str) -> float:
    return float(
        max(
            calibration["groups"][str(group_id)]["iqr"],
            calibration["epsilon_m"],
        )
    )


def w1a_estimand_rows(records: Sequence[Mapping]) -> dict[str, dict[str, float]]:
    """``group -> {estimand: raw value}`` from W1a score records."""
    rows: dict[str, dict[str, float]] = {}
    for record in records:
        s = record["scores"]
        prefix = record["target"]
        row = rows.setdefault(str(record["group_id"]), {})
        row[f"{prefix}_dq"] = float(s["C"] - s["A"])
        row[f"{prefix}_dr"] = float(s["B"] - s["A"])
        row[f"{prefix}_i"] = float(s["D"] - s["C"] - s["B"] + s["A"])
        if prefix == "weak":
            row["weak_df_minus_r1"] = float(s["DF_Q0"] - s["B"])
    return rows


def w1bp_estimand_rows(
    records: Sequence[Mapping], *, primary_only: bool
) -> dict[str, dict[str, float]]:
    """``group -> raw C_ctx', C_mask', difference`` (balanced contrast of raw cells)."""

    def contrast(cells: Mapping[str, float]) -> float:
        return float((cells["u0_c1"] - cells["u0_c0"] + cells["u1_c0"] - cells["u1_c1"]) / 2.0)

    rows = {}
    for record in records:
        render_ok = all(v <= 0.50 for v in record["render_clipping_fractions"].values())
        if primary_only and not (record["quality_pass"] and render_ok):
            continue
        c = contrast(record["raw_cells"])
        m = contrast(record["raw_masked_cells"])
        rows[str(record["group_id"])] = {
            "c_ctx": c,
            "c_ctx_mask": m,
            "c_ctx_minus_mask": c - m,
        }
    return rows


def _summarize(values: Sequence[float], seed: int, replicates: int) -> dict:
    summary = bootstrap_mean(values, direction="two-sided", seed=seed, replicates=replicates)
    return {
        "estimate": summary.estimate,
        "ci": [summary.ci_low, summary.ci_high],
        "n_groups": summary.n_groups,
        "n_positive": int(np.sum(np.asarray(values) > 0)),
        "n_negative": int(np.sum(np.asarray(values) < 0)),
    }


def _scaled(
    rows: Mapping[str, Mapping[str, float]],
    own_calibration: Mapping,
    std_calibration: Mapping | None,
    estimand: str,
    scale: str,
    groups: Sequence[str],
) -> list[float]:
    out = []
    for group in groups:
        value = rows[group][estimand]
        if scale == "raw":
            out.append(value)
        elif scale == "z":
            out.append(value / scale_of(own_calibration, group))
        elif scale == "z_std":
            if std_calibration is None:
                raise ValueError("z_std requires the standard-CLIP calibration")
            out.append(value / scale_of(std_calibration, group))
        else:
            raise ValueError(scale)
    return out


def summarize_rows(
    rows: Mapping[str, Mapping[str, float]],
    estimands: Sequence[str],
    own_calibration: Mapping,
    std_calibration: Mapping | None,
    *,
    seed: int = BOOTSTRAP_SEED + 3000,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> dict:
    """Bootstrap summaries of every estimand on raw / z / z_std scales."""
    groups = sorted(
        g for g, row in rows.items() if all(e in row for e in estimands)
    )
    out: dict = {"n_groups": len(groups), "group_ids": groups}
    if not groups:
        return out
    for e_index, estimand in enumerate(estimands):
        out[estimand] = {}
        for s_index, scale in enumerate(SCALES):
            if scale == "z_std" and std_calibration is None:
                continue
            values = _scaled(rows, own_calibration, std_calibration, estimand, scale, groups)
            out[estimand][scale] = _summarize(
                values, seed + 10 * e_index + s_index, replicates
            )
    return out


def analyze_variant(
    *,
    w1a_records: Sequence[Mapping],
    w1bp_records: Sequence[Mapping],
    calibration: Mapping,
    std_calibration: Mapping | None,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> dict:
    """Per-(variant,contract) E1 report: canonical W1a / W1b' analyzer output plus the
    flat E1 field table on raw / z / z_std scales."""
    w1a = analyze_w1a(w1a_records, replicates=replicates)
    result = {
        "w1a": w1a,
        "summary_w1a": summarize_rows(
            w1a_estimand_rows(w1a_records),
            W1A_ESTIMANDS,
            calibration,
            std_calibration,
            replicates=replicates,
        ),
        "epsilon_m": float(calibration["epsilon_m"]),
        "low_iqr_group_count": int(calibration["low_iqr_group_count"]),
    }
    if w1bp_records:
        w1bp = analyze_w1b(list(w1bp_records), replicates=replicates)
        w1bp["contract"].update(
            {
                "probe": "W1b' (S6-A6 item 2)",
                "target_zone": [104, 136],
                "primary_subset": (
                    "period contract and W0 pixel check (columns 6-8, all rows) and seam "
                    "quality and all four unmasked cell clipping fractions <=0.50"
                ),
                "sensitivity_subset": "period contract and pixel check only",
            }
        )
        result["w1bp"] = w1bp
        result["summary_w1bp"] = {
            "primary": summarize_rows(
                w1bp_estimand_rows(w1bp_records, primary_only=True),
                W1BP_ESTIMANDS,
                calibration,
                std_calibration,
                replicates=replicates,
            ),
            "all_applicable": summarize_rows(
                w1bp_estimand_rows(w1bp_records, primary_only=False),
                W1BP_ESTIMANDS,
                calibration,
                std_calibration,
                replicates=replicates,
            ),
        }
        result["seam_covariate"] = seam_covariate_description(w1bp_records, calibration)
    else:
        result["w1bp"] = None
        result["summary_w1bp"] = None
    return result


# --------------------------------------------------------------------------- paired variant contrasts
def _paired(
    left_rows: Mapping[str, Mapping[str, float]],
    right_rows: Mapping[str, Mapping[str, float]],
    estimands: Sequence[str],
    calibration: Mapping,
    std_calibration: Mapping | None,
    *,
    seed: int,
    replicates: int,
    sign: float = 1.0,
) -> dict:
    """Group-paired difference ``left - right`` (own scale = ``calibration``, i.e. the
    scale of the first variant named in the contrast)."""
    common = sorted(set(left_rows) & set(right_rows))
    rows = {
        g: {e: sign * (left_rows[g][e] - right_rows[g][e]) for e in estimands}
        for g in common
        if all(e in left_rows[g] and e in right_rows[g] for e in estimands)
    }
    return summarize_rows(
        rows, estimands, calibration, std_calibration, seed=seed, replicates=replicates
    )


def paired_variant_contrasts(
    rows_by_variant: Mapping[str, Mapping[str, Mapping[str, float]]],
    calibrations: Mapping[str, Mapping],
    std_calibration: Mapping,
    estimands: Sequence[str],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED + 5000,
) -> dict:
    """Single-factor and factorial contrasts of S6-A6 item 3.

    Pairs: b-a, c-a, d-a, e-a, e-d (attention affinity given residual+FFN removed),
    plus the 2x2 (a,b,c,d) effects: residual-removal main effect
    ((b-a)+(d-c))/2, FFN-removal main effect ((c-a)+(d-b))/2 and their interaction
    (d-c)-(b-a).  'own scale' for a contrast is the scale of the *minuend* variant, so
    raw and z_std are the comparable columns across variants.
    """
    out: dict = {}
    pairs = [("b", "a"), ("c", "a"), ("d", "a"), ("e", "a"), ("e", "d")]
    for index, (x, y) in enumerate(pairs):
        if x in rows_by_variant and y in rows_by_variant:
            out[f"{x}-{y}"] = _paired(
                rows_by_variant[x],
                rows_by_variant[y],
                estimands,
                calibrations[x],
                std_calibration,
                seed=seed + 100 * index,
                replicates=replicates,
            )
    if all(v in rows_by_variant for v in "abcd"):
        common = sorted(set.intersection(*(set(rows_by_variant[v]) for v in "abcd")))
        residual, ffn, inter = {}, {}, {}
        for g in common:
            if not all(e in rows_by_variant[v][g] for v in "abcd" for e in estimands):
                continue
            r = {v: rows_by_variant[v][g] for v in "abcd"}
            residual[g] = {
                e: ((r["b"][e] - r["a"][e]) + (r["d"][e] - r["c"][e])) / 2.0 for e in estimands
            }
            ffn[g] = {
                e: ((r["c"][e] - r["a"][e]) + (r["d"][e] - r["b"][e])) / 2.0 for e in estimands
            }
            inter[g] = {
                e: (r["d"][e] - r["c"][e]) - (r["b"][e] - r["a"][e]) for e in estimands
            }
        for offset, (name, rows) in enumerate(
            (
                ("residual_main_effect", residual),
                ("ffn_main_effect", ffn),
                ("residual_x_ffn_interaction", inter),
            )
        ):
            out[name] = summarize_rows(
                rows,
                estimands,
                calibrations["a"],
                std_calibration,
                seed=seed + 1000 + 100 * offset,
                replicates=replicates,
            )
    return out


# --------------------------------------------------------------------------- seam covariate
def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        ranks[order[start : end + 1]] = 0.5 * (start + end) + 1.0
        start = end + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    ra, rb = _rank(a), _rank(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def seam_covariate_description(
    w1bp_records: Sequence[Mapping], calibration: Mapping
) -> dict:
    """Describe how C_ctx' (own z scale) relates to the balanced seam-jump / seam-detector
    contrasts across groups.  Descriptive only (Spearman, n reported); no test."""
    def contrast(values: Mapping[str, float]) -> float:
        return (values["u0_c1"] - values["u0_c0"] + values["u1_c0"] - values["u1_c1"]) / 2.0

    out = {}
    for subset, only_primary in (("primary", True), ("all_applicable", False)):
        c_ctx, jump, knn_left, knn_right, amp_left, amp_right = [], [], [], [], [], []
        for record in sorted(w1bp_records, key=lambda r: str(r["group_id"])):
            render_ok = all(v <= 0.50 for v in record["render_clipping_fractions"].values())
            if only_primary and not (record["quality_pass"] and render_ok):
                continue
            scale = scale_of(calibration, record["group_id"])
            c_ctx.append(contrast(record["raw_cells"]) / scale)
            jump.append(
                contrast({k: v["total_jump"] for k, v in record["seam_jumps"].items()})
            )
            knn_left.append(contrast(record["local_cells"]["seam_left_raw_patch_knn"]))
            knn_right.append(contrast(record["local_cells"]["seam_right_raw_patch_knn"]))
            amp_left.append(contrast(record["local_cells"]["seam_left_amplitude"]))
            amp_right.append(contrast(record["local_cells"]["seam_right_amplitude"]))
        out[subset] = {
            "n_groups": len(c_ctx),
            "spearman_c_ctx_vs_balanced_total_jump": spearman(c_ctx, jump),
            "spearman_c_ctx_vs_seam_left_knn_contrast": spearman(c_ctx, knn_left),
            "spearman_c_ctx_vs_seam_right_knn_contrast": spearman(c_ctx, knn_right),
            "spearman_c_ctx_vs_seam_left_amplitude_contrast": spearman(c_ctx, amp_left),
            "spearman_c_ctx_vs_seam_right_amplitude_contrast": spearman(c_ctx, amp_right),
            "note": "descriptive rank correlations across groups; no inference",
        }
    return out


# --------------------------------------------------------------------------- key-block
def reduction_fractions(
    none_rows: Mapping[str, Mapping[str, float]],
    spike_rows: Mapping[str, Mapping[str, float]],
    control_rows: Mapping[str, Mapping[str, float]],
    *,
    estimands: Sequence[str] = ("normal_dq", "weak_dq", "weak_dr"),
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED + 9000,
) -> dict:
    """Reduction of the group-mean estimand by blocking, ``1 - mean(blocked)/mean(none)``
    (S6-A7 reading: ~1 for spike keys and ~0 for matched controls would mean the effect
    travels through attention to the blocked positions).  Raw-score scale (ratio is
    scale free); groups resampled jointly; descriptive percentile CI.  ``None`` when the
    unblocked mean is 0 in a resample."""
    groups = sorted(set(none_rows) & set(spike_rows) & set(control_rows))
    out: dict = {"n_groups": len(groups)}
    if not groups:
        return out
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(groups), size=(replicates, len(groups)))
    for estimand in estimands:
        if not all(estimand in rows[g] for rows in (none_rows, spike_rows, control_rows) for g in groups):
            continue
        base = np.asarray([none_rows[g][estimand] for g in groups])
        entry = {}
        for name, rows in (("spike", spike_rows), ("control", control_rows)):
            blocked = np.asarray([rows[g][estimand] for g in groups])
            point = 1.0 - blocked.mean() / base.mean() if base.mean() != 0 else None
            denominators = base[index].mean(axis=1)
            valid = denominators != 0
            samples = 1.0 - blocked[index].mean(axis=1)[valid] / denominators[valid]
            entry[name] = {
                "reduction_fraction": None if point is None else float(point),
                "ci": (
                    [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]
                    if valid.mean() > 0.9
                    else None
                ),
                "mean_none": float(base.mean()),
                "mean_blocked": float(blocked.mean()),
            }
        out[estimand] = entry
    return out


def key_block_comparison(
    none_rows: Mapping[str, Mapping[str, float]],
    spike_rows: Mapping[str, Mapping[str, float]],
    control_rows: Mapping[str, Mapping[str, float]],
    calibration: Mapping,
    *,
    estimands: Sequence[str] = W1A_ESTIMANDS,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED + 8000,
) -> dict:
    """Per condition: own estimates under no mask / spike-key block / matched-control
    block, and the paired contrasts spike-none, control-none, spike-control (variant a,
    z = standard scale throughout)."""
    out = {}
    for name, rows in (("none", none_rows), ("spike", spike_rows), ("control", control_rows)):
        out[name] = summarize_rows(
            rows, estimands, calibration, calibration, seed=seed, replicates=replicates
        )
    for offset, (name, left, right) in enumerate(
        (
            ("spike-none", spike_rows, none_rows),
            ("control-none", control_rows, none_rows),
            ("spike-control", spike_rows, control_rows),
        )
    ):
        out[name] = _paired(
            left,
            right,
            estimands,
            calibration,
            calibration,
            seed=seed + 100 * (offset + 1),
            replicates=replicates,
        )
    out["reduction_fractions"] = reduction_fractions(
        none_rows, spike_rows, control_rows, replicates=replicates, seed=seed + 5000
    )
    return out


__all__ = [
    "SCALES",
    "W1A_ESTIMANDS",
    "W1BP_ESTIMANDS",
    "analyze_variant",
    "key_block_comparison",
    "paired_variant_contrasts",
    "reduction_fractions",
    "scale_of",
    "seam_covariate_description",
    "spearman",
    "summarize_rows",
    "w1a_estimand_rows",
    "w1bp_estimand_rows",
]
