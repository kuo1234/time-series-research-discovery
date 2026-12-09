"""Fixed, result-independent Stage 6 estimators and statistical routing.

The module accepts score records only.  It never loads data, model outputs, or
P5 artifacts, so its synthetic tests can exercise the complete analysis
contract without running real scoring.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

ANCHOR_COUNT = 11
EXPECTED_W1_GROUPS = 40
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20261216
CONFIDENCE_LEVEL = 0.95
EFFECT_THRESHOLD = 0.25
W1_COMMON_ANCHOR_SLOTS = (0, 2, 3, 4, 6, 15, 16, 18, 19, 20, 21)
W1A_TARGET_ZONE = (105, 135)
W1B_TARGET_ZONE = (108, 132)


def _finite_vector(values, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not len(result) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return result


def _iqr(values: np.ndarray) -> float:
    return float(np.quantile(values, 0.75) - np.quantile(values, 0.25))


def _loo_mean_range(values: Sequence[float]) -> list[float]:
    array = _finite_vector(values, "group effects")
    if len(array) < 2:
        return [float(array.mean()), float(array.mean())]
    means = (array.sum() - array) / (len(array) - 1)
    return [float(means.min()), float(means.max())]


def _effect_summary(
    values: Sequence[float],
    *,
    direction: str,
    seed: int,
    replicates: int,
    raw_values: Sequence[float] | None = None,
    mad_values: Sequence[float] | None = None,
) -> dict:
    array = _finite_vector(values, "group effects")
    result = bootstrap_mean(
        array, direction=direction, seed=seed, replicates=replicates
    ).to_dict()
    result["leave_one_group_out_mean_range"] = _loo_mean_range(array)
    if raw_values is not None:
        result["raw_mean_difference"] = float(
            _finite_vector(raw_values, "raw group differences").mean()
        )
    if mad_values is not None:
        result["mad_sensitivity"] = bootstrap_mean(
            mad_values,
            direction=direction,
            seed=seed + 500,
            replicates=replicates,
        ).to_dict()
    return result


def _pairwise_auc(positive: Sequence[float], negative: Sequence[float]) -> float:
    pos = _finite_vector(positive, "positive detector values")
    neg = _finite_vector(negative, "negative detector values")
    comparisons = pos[:, None] - neg[None, :]
    return float(
        (np.count_nonzero(comparisons > 0) + 0.5 * np.count_nonzero(comparisons == 0))
        / comparisons.size
    )


def robust_mad(values: Sequence[float]) -> float:
    array = _finite_vector(values, "values")
    median = float(np.median(array))
    return float(1.4826 * np.median(np.abs(array - median)))


def fit_method_scale_floor(
    anchor_scores_by_group: Mapping[str, Sequence[float]],
    *,
    method: str,
    expected_groups: int | None = EXPECTED_W1_GROUPS,
) -> dict:
    """Fit ε_M from this method's A-arm anchors on all 40 W1 groups.

    The input is deliberately the raw A-arm anchor scores; no P5-derived
    values or intervention arms are accepted by this interface.
    """
    if expected_groups is not None and len(anchor_scores_by_group) != expected_groups:
        raise ValueError(
            f"{method}: expected {expected_groups} W1 groups, got "
            f"{len(anchor_scores_by_group)}"
        )
    if not anchor_scores_by_group:
        raise ValueError("at least one W1 group is required to fit epsilon_M")
    per_group = {}
    iqrs = []
    score_map = {str(key): value for key, value in anchor_scores_by_group.items()}
    if len(score_map) != len(anchor_scores_by_group):
        raise ValueError("group IDs must be unique after string normalization")
    for group_id in sorted(score_map):
        values = _finite_vector(
            score_map[group_id], f"{method}/{group_id} anchors"
        )
        if len(values) != ANCHOR_COUNT:
            raise ValueError(
                f"{method}/{group_id}: expected {ANCHOR_COUNT} clean A anchors"
            )
        iqr = _iqr(values)
        if not np.isfinite(iqr) or iqr < 0:
            raise ValueError(f"{method}/{group_id}: invalid anchor IQR")
        mad = robust_mad(values)
        iqrs.append(iqr)
        per_group[group_id] = {
            "anchor_count": ANCHOR_COUNT,
            "anchor_scores": values.tolist(),
            "iqr": iqr,
            "mad_scaled": mad,
        }
    epsilon = float(np.quantile(np.asarray(iqrs), 0.10, method="linear"))
    if not np.isfinite(epsilon) or epsilon < 0:
        raise FloatingPointError("method floor is invalid")
    for index, row in enumerate(per_group.values()):
        loo_floor = (
            float(
                np.quantile(
                    np.delete(np.asarray(iqrs, dtype=np.float64), index),
                    0.10,
                    method="linear",
                )
            )
            if len(iqrs) > 1
            else epsilon
        )
        row["denominator"] = max(row["iqr"], epsilon)
        row["below_epsilon"] = bool(row["iqr"] < epsilon)
        row["loo_epsilon_m"] = loo_floor
    return {
        "method": str(method),
        "epsilon_m": epsilon,
        "quantile": 0.10,
        "quantile_method": "linear",
        "groups": per_group,
        "group_count": len(per_group),
        "anchor_count_per_group": ANCHOR_COUNT,
        "low_iqr_group_count": int(sum(row["below_epsilon"] for row in per_group.values())),
    }


def z_score(score: float, a_score: float, iqr_a: float, epsilon_m: float) -> float:
    values = np.asarray([score, a_score, iqr_a, epsilon_m], dtype=np.float64)
    if not np.isfinite(values).all() or iqr_a < 0 or epsilon_m < 0:
        raise ValueError("scores and scales must be finite with nonnegative scales")
    denominator = max(float(iqr_a), float(epsilon_m))
    if denominator <= 0:
        raise ValueError("A-arm scale and epsilon_M cannot both be zero")
    return float((score - a_score) / denominator)


@dataclass(frozen=True)
class BootstrapSummary:
    estimate: float
    ci_low: float
    ci_high: float
    p_one_sided: float
    direction: str
    n_groups: int

    def to_dict(self) -> dict:
        return {
            "estimate": self.estimate,
            "ci": [self.ci_low, self.ci_high],
            "confidence_level": CONFIDENCE_LEVEL,
            "p_value": self.p_one_sided,
            "p_value_type": (
                "one-sided bootstrap tail"
                if self.direction in ("greater", "less")
                else "two-sided doubled smaller bootstrap tail"
            ),
            "p_one_sided": (
                self.p_one_sided
                if self.direction in ("greater", "less")
                else None
            ),
            "direction": self.direction,
            "n_groups": self.n_groups,
        }


def bootstrap_mean(
    group_effects: Sequence[float],
    *,
    direction: str,
    seed: int = BOOTSTRAP_SEED,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> BootstrapSummary:
    """Paired group bootstrap, two-sided percentile CI and directional tail p."""
    values = _finite_vector(group_effects, "group_effects")
    if direction not in ("greater", "less", "two-sided"):
        raise ValueError("direction must be greater, less, or two-sided")
    if replicates < 1:
        raise ValueError("replicates must be positive")
    estimate = float(values.mean())
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(replicates, len(values)))
    samples = values[indices].mean(axis=1)
    tail = (1.0 - CONFIDENCE_LEVEL) / 2.0
    ci_low, ci_high = np.quantile(samples, [tail, 1.0 - tail], method="linear")
    if direction == "greater":
        tail_count = int(np.count_nonzero(samples <= 0.0))
    elif direction == "less":
        tail_count = int(np.count_nonzero(samples >= 0.0))
    else:
        lower = int(np.count_nonzero(samples <= 0.0))
        upper = int(np.count_nonzero(samples >= 0.0))
        p_value = min(
            1.0,
            2.0 * (min(lower, upper) + 1.0) / (replicates + 1.0),
        )
        return BootstrapSummary(
            estimate=estimate,
            ci_low=float(ci_low),
            ci_high=float(ci_high),
            p_one_sided=p_value,
            direction=direction,
            n_groups=len(values),
        )
    p_value = min(1.0, (tail_count + 1.0) / (replicates + 1.0))
    return BootstrapSummary(
        estimate=estimate,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        p_one_sided=p_value,
        direction=direction,
        n_groups=len(values),
    )


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values, retaining the caller's keys."""
    if not p_values:
        return {}
    names = list(p_values)
    values = np.asarray([p_values[name] for name in names], dtype=np.float64)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("p-values must be finite and in [0,1]")
    order = np.argsort(values, kind="stable")
    adjusted = np.empty(len(values), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * float(values[index]))
        adjusted[index] = min(1.0, running)
    return {name: float(adjusted[index]) for index, name in enumerate(names)}


def _component_pass(summary: BootstrapSummary, direction: str) -> bool:
    if direction == "greater":
        correct_ci = summary.ci_low > 0
    elif direction == "less":
        correct_ci = summary.ci_high < 0
    else:
        raise ValueError("routing components require a one-sided direction")
    return bool(
        correct_ci
        and abs(summary.estimate) >= EFFECT_THRESHOLD
    )


def _intersection(
    components: Mapping[str, BootstrapSummary],
    directions: Mapping[str, str],
    *,
    adjusted_p: float | None = None,
) -> dict:
    component_p = {
        name: float(components[name].p_one_sided)
        for name in components
    }
    raw_intersection_p = max(component_p.values()) if component_p else 1.0
    passed_components = {
        name: _component_pass(components[name], directions[name])
        for name in components
    }
    passed = (
        bool(components)
        and all(passed_components.values())
        and (adjusted_p is None or adjusted_p < 0.05)
    )
    return {
        "components": {key: value.to_dict() for key, value in components.items()},
        "component_pass": passed_components,
        "intersection_p_unadjusted": float(raw_intersection_p),
        "intersection_p_holm": (
            float(adjusted_p) if adjusted_p is not None else None
        ),
        "established": bool(passed),
    }


def analyze_w1a(records: Sequence[Mapping], *, replicates: int = BOOTSTRAP_REPLICATES) -> dict:
    """Analyze paired W1a score records with fixed group-level estimands.

    Each record contains ``group_id``, ``target``, ``a_score``, ``iqr_a``,
    ``epsilon_m``, and raw ``scores`` by arm.  DELETE remains sensitivity-only.
    """
    by_target: dict[str, list[dict]] = {"normal": [], "weak": []}
    seen: set[tuple[str, str]] = set()
    for record in records:
        target = str(record["target"])
        group_id = str(record["group_id"])
        if target not in by_target or (group_id, target) in seen:
            raise ValueError("W1a records need unique normal/weak group entries")
        seen.add((group_id, target))
        scores = record["scores"]
        required = {"A", "B", "C", "D", "A_X30", "DELETE"}
        if target == "weak":
            required |= {"DF_Q0", "DF_Q1"}
        if not required.issubset(scores):
            raise ValueError(f"{group_id}/{target}: missing W1a arms")
        a = float(record["a_score"])
        iqr_a = float(record["iqr_a"])
        mad_a = float(record.get("mad_a", iqr_a))
        epsilon = float(record["epsilon_m"])
        scale = max(iqr_a, epsilon)
        mad_scale = max(mad_a, epsilon)
        if (
            not np.isfinite([a, scale, mad_scale, *[scores[k] for k in required]]).all()
            or scale <= 0
            or mad_scale <= 0
        ):
            raise ValueError(f"{group_id}/{target}: invalid W1a score or scale")
        z = {key: (float(value) - a) / scale for key, value in scores.items()}
        z_mad = {
            key: (float(value) - a) / mad_scale for key, value in scores.items()
        }
        row = {
            "group_id": group_id,
            "z": z,
            "z_mad": z_mad,
            "raw_scores": {str(k): float(v) for k, v in scores.items()},
            "delta_q": z["C"] - z["A"],
            "delta_r": z["B"] - z["A"],
            "interaction": z["D"] - z["C"] - z["B"] + z["A"],
            "delta_q_mad": z_mad["C"] - z_mad["A"],
            "delta_r_mad": z_mad["B"] - z_mad["A"],
            "interaction_mad": (
                z_mad["D"] - z_mad["C"] - z_mad["B"] + z_mad["A"]
            ),
            "delta_q_raw": float(scores["C"]) - float(scores["A"]),
            "delta_r_raw": float(scores["B"]) - float(scores["A"]),
            "interaction_raw": (
                float(scores["D"])
                - float(scores["C"])
                - float(scores["B"])
                + float(scores["A"])
            ),
            "df_minus_r1": (
                z["DF_Q0"] - z["B"] if target == "weak" else None
            ),
            "df_minus_r1_mad": (
                z_mad["DF_Q0"] - z_mad["B"] if target == "weak" else None
            ),
            "df_minus_r1_raw": (
                float(scores["DF_Q0"]) - float(scores["B"])
                if target == "weak"
                else None
            ),
            "delete_x30_raw": (
                float(scores["DELETE"]) - float(scores["A_X30"])
            ),
            "q1_spike_clipped_fraction": (
                float(record["q1_spike_clipped_fraction"])
                if record.get("q1_spike_clipped_fraction") is not None
                else None
            ),
            "q1_spike_truncated": (
                bool(record["q1_spike_clipped_fraction"] > 0.0)
                if record.get("q1_spike_clipped_fraction") is not None
                else None
            ),
        }
        clipped_fraction = row["q1_spike_clipped_fraction"]
        if clipped_fraction is not None and (
            not np.isfinite(clipped_fraction) or not 0.0 <= clipped_fraction <= 1.0
        ):
            raise ValueError(f"{group_id}/{target}: invalid Q1 renderer clipping")
        by_target[target].append(row)

    if not by_target["normal"] or not by_target["weak"]:
        raise ValueError("W1a requires both T-normal and T-weak records")
    if {r["group_id"] for r in by_target["normal"]} != {
        r["group_id"] for r in by_target["weak"]
    }:
        raise ValueError("T-normal and T-weak must contain the same paired groups")
    summaries = {}
    for target, rows in by_target.items():
        clipping_rows = [
            row for row in rows
            if row["q1_spike_clipped_fraction"] is not None
        ]
        untruncated = [
            row for row in clipping_rows
            if row["q1_spike_clipped_fraction"] == 0.0
        ]
        summaries[target] = {
            "n_groups": len(rows),
            "groups": rows,
            "delta_q": _effect_summary(
                [r["delta_q"] for r in rows],
                direction="greater",
                seed=BOOTSTRAP_SEED + (0 if target == "normal" else 10),
                replicates=replicates,
                raw_values=[r["delta_q_raw"] for r in rows],
                mad_values=[r["delta_q_mad"] for r in rows],
            ),
            "delta_r": _effect_summary(
                [r["delta_r"] for r in rows],
                direction="less",
                seed=BOOTSTRAP_SEED + (1 if target == "normal" else 11),
                replicates=replicates,
                raw_values=[r["delta_r_raw"] for r in rows],
                mad_values=[r["delta_r_mad"] for r in rows],
            ),
            "interaction": _effect_summary(
                [r["interaction"] for r in rows],
                direction="two-sided",
                seed=BOOTSTRAP_SEED + (2 if target == "normal" else 12),
                replicates=replicates,
                raw_values=[r["interaction_raw"] for r in rows],
                mad_values=[r["interaction_mad"] for r in rows],
            ),
            "delete_x30_sensitivity": _effect_summary(
                [r["delete_x30_raw"] for r in rows],
                direction="two-sided",
                seed=BOOTSTRAP_SEED + (3 if target == "normal" else 14),
                replicates=replicates,
                raw_values=[r["delete_x30_raw"] for r in rows],
            ),
            "df_minus_r1": (
                _effect_summary(
                    [r["df_minus_r1"] for r in rows],
                    direction="greater",
                    seed=BOOTSTRAP_SEED + 13,
                    replicates=replicates,
                    raw_values=[r["df_minus_r1_raw"] for r in rows],
                    mad_values=[r["df_minus_r1_mad"] for r in rows],
                )
                if target == "weak"
                else None
            ),
            "q1_spike_truncation": {
                "group_target_count": len(clipping_rows),
                "truncated_group_target_count": sum(
                    row["q1_spike_clipped_fraction"] > 0.0
                    for row in clipping_rows
                ),
                "truncated_group_target_fraction": (
                    float(
                        sum(
                            row["q1_spike_clipped_fraction"] > 0.0
                            for row in clipping_rows
                        ) / len(clipping_rows)
                    )
                    if clipping_rows
                    else None
                ),
                "mean_clipped_point_fraction": (
                    float(np.mean([
                        row["q1_spike_clipped_fraction"]
                        for row in clipping_rows
                    ]))
                    if clipping_rows
                    else None
                ),
                "untruncated_group_count": len(untruncated),
                "untruncated_delta_q_sensitivity": (
                    _effect_summary(
                        [row["delta_q"] for row in untruncated],
                        direction="greater",
                        seed=BOOTSTRAP_SEED + (1000 if target == "normal" else 1010),
                        replicates=replicates,
                        raw_values=[row["delta_q_raw"] for row in untruncated],
                        mad_values=[row["delta_q_mad"] for row in untruncated],
                    )
                    if untruncated
                    else None
                ),
            },
        }
    return {
        "contract": {
            "target_zone": list(W1A_TARGET_ZONE),
            "scale": "(score_arm-score_A)/max(IQR_A,epsilon_M)",
            "bootstrap_unit": "source group",
            "bootstrap_replicates": int(replicates),
            "confidence_level": CONFIDENCE_LEVEL,
            "delete_arm_role": "sensitivity only; excluded from routing",
        },
        "targets": summaries,
    }


def analyze_w1b(
    records: Sequence[Mapping], *, replicates: int = BOOTSTRAP_REPLICATES
) -> dict:
    """Analyze W1b balancing contrasts on the label-free A-anchor scale."""
    expected = {"u0_c0", "u0_c1", "u1_c0", "u1_c1"}
    rows = []
    for record in records:
        cells = record["z_cells"]
        if not expected.issubset(cells):
            raise ValueError("W1b requires all four balanced 2x2 cells")
        cell = {name: float(cells[name]) for name in expected}
        masked_values = record["z_masked_cells"]
        if not expected.issubset(masked_values):
            raise ValueError("W1b requires all four context-mask cells")
        masked = {name: float(masked_values[name]) for name in expected}
        if not np.isfinite([*cell.values(), *masked.values()]).all():
            raise ValueError("W1b cells must be finite")
        clipping_fractions = record.get("render_clipping_fractions")
        if not isinstance(clipping_fractions, Mapping) or set(
            clipping_fractions
        ) != expected:
            raise ValueError(
                "W1b requires renderer clipping fractions for all four unmasked cells"
            )
        clipping = {
            str(name): float(clipping_fractions[name])
            for name in expected
        }
        if not np.isfinite(list(clipping.values())).all() or any(
            value < 0.0 or value > 1.0 for value in clipping.values()
        ):
            raise ValueError("W1b renderer clipping fractions must be in [0,1]")
        render_pass = all(value <= 0.50 for value in clipping.values())

        def contrast(values):
            return (
                values["u0_c1"]
                - values["u0_c0"]
                + values["u1_c0"]
                - values["u1_c1"]
            ) / 2.0

        c_ctx = contrast(cell)
        c_mask = contrast(masked)
        raw_cell_data = record.get("raw_cells")
        raw_c_ctx = (
            contrast({name: float(raw_cell_data[name]) for name in expected})
            if raw_cell_data is not None
            else None
        )
        raw_mask_data = record.get("raw_masked_cells")
        raw_c_mask = (
            contrast({name: float(raw_mask_data[name]) for name in expected})
            if raw_mask_data is not None
            else None
        )
        mad_cell_data = record.get("mad_cells")
        mad_c_ctx = (
            contrast({name: float(mad_cell_data[name]) for name in expected})
            if mad_cell_data is not None
            else None
        )
        mad_mask_data = record.get("mad_masked_cells")
        mad_c_mask = (
            contrast({name: float(mad_mask_data[name]) for name in expected})
            if mad_mask_data is not None
            else None
        )
        local_cells = record.get("local_cells")
        local: dict[str, float] | None = None
        local_cell_scores: dict[str, dict[str, float]] | None = None
        if local_cells is not None:
            local = {}
            local_cell_scores = {}
            if expected.issubset(local_cells):
                local_cell_scores["raw_patch"] = {
                    name: float(local_cells[name]) for name in expected
                }
                local["raw_patch"] = contrast(
                    local_cell_scores["raw_patch"]
                )
            else:
                for feature, feature_cells in local_cells.items():
                    if not expected.issubset(feature_cells):
                        raise ValueError(
                            f"local detector {feature} must provide all four cells"
                        )
                    local_cell_scores[str(feature)] = {
                        name: float(feature_cells[name]) for name in expected
                    }
                    local[str(feature)] = contrast(local_cell_scores[str(feature)])
            if not np.isfinite(list(local.values())).all():
                raise ValueError("local detector contrasts must be finite")
        rows.append(
            {
                "group_id": str(record["group_id"]),
                "c_ctx": c_ctx,
                "c_ctx_mask": c_mask,
                "c_ctx_minus_mask": c_ctx - c_mask,
                "c_ctx_raw": raw_c_ctx,
                "c_ctx_mask_raw": raw_c_mask,
                "c_ctx_minus_mask_raw": (
                    raw_c_ctx - raw_c_mask
                    if raw_c_ctx is not None and raw_c_mask is not None
                    else None
                ),
                "c_ctx_mad": mad_c_ctx,
                "c_ctx_mask_mad": mad_c_mask,
                "c_ctx_minus_mask_mad": (
                    mad_c_ctx - mad_c_mask
                    if mad_c_ctx is not None and mad_c_mask is not None
                    else None
                ),
                "c_local": local,
                "local_cell_scores": local_cell_scores,
                "cells": cell,
                "masked_cells": masked,
                "period": int(record["period"]),
                "quality_pass": bool(record["quality_pass"]),
                "render_clipping_fractions": clipping,
                "rendering_quality_pass": bool(render_pass),
                "primary_quality_pass": bool(
                    record["quality_pass"] and render_pass
                ),
                "nearest_reference_offsets": record.get(
                    "nearest_reference_offsets", {}
                ),
            }
        )
    if not rows:
        raise ValueError("W1b requires at least one applicable group")

    def summaries(selected: list[dict], tag: int) -> dict:
        result = {}
        for index, name in enumerate(("c_ctx", "c_ctx_mask", "c_ctx_minus_mask")):
            if not selected:
                result[name] = None
                continue
            result[name] = _effect_summary(
                [row[name] for row in selected],
                direction=(
                    "two-sided" if name == "c_ctx_mask" else "greater"
                ),
                seed=BOOTSTRAP_SEED + tag + index,
                replicates=replicates,
                raw_values=(
                    [row[f"{name}_raw"] for row in selected]
                    if all(row[f"{name}_raw"] is not None for row in selected)
                    else None
                ),
                mad_values=(
                    [row[f"{name}_mad"] for row in selected]
                    if all(row[f"{name}_mad"] is not None for row in selected)
                    else None
                ),
            )
        feature_names = sorted(
            {
                feature
                for row in selected
                for feature in (row["c_local"] or {})
            }
        )
        local_summaries = {}
        for feature_index, feature in enumerate(feature_names):
            feature_rows = [
                row for row in selected
                if row["c_local"] is not None and feature in row["c_local"]
            ]
            contrast_values = [
                row["c_local"][feature] for row in feature_rows
            ]
            compatible = []
            incompatible = []
            for row in feature_rows:
                cells = row["local_cell_scores"][feature]
                compatible.extend((cells["u0_c0"], cells["u1_c1"]))
                incompatible.extend((cells["u0_c1"], cells["u1_c0"]))
            local_summaries[feature] = {
                "c_local": _effect_summary(
                    contrast_values,
                    direction="two-sided",
                    seed=BOOTSTRAP_SEED + tag + 50 + feature_index,
                    replicates=replicates,
                ),
                "incompatible_vs_compatible_auc": (
                    _pairwise_auc(incompatible, compatible)
                    if incompatible and compatible
                    else None
                ),
                "auc_direction": "higher local feature score predicts incompatible",
            }
        result["local_detectors"] = local_summaries
        return result

    quality = [row for row in rows if row["primary_quality_pass"]]
    seam_quality = [row for row in rows if row["quality_pass"]]
    rendering_quality = [row for row in rows if row["rendering_quality_pass"]]
    return {
        "contract": {
            "target_zone": list(W1B_TARGET_ZONE),
            "bootstrap_unit": "source group",
            "bootstrap_replicates": int(replicates),
            "confidence_level": CONFIDENCE_LEVEL,
            "primary_subset": (
                "ACF applicable and both seam quality and all four unmasked "
                "cell renderer clipping fractions <=0.50"
            ),
            "sensitivity_subset": "all ACF-applicable groups",
            "render_clipping_threshold": 0.50,
            "render_clipping_cells": "four unmasked balanced 2x2 cells",
        },
        "primary": {
            "n_groups": len(quality),
            "estimates": summaries(quality, 100),
            "groups": quality,
        },
        "all_applicable": {
            "n_groups": len(rows),
            "estimates": summaries(rows, 200),
            "groups": rows,
        },
        "quality_pass_groups": len(seam_quality),
        "seam_quality_pass_groups": len(seam_quality),
        "rendering_quality_pass_groups": len(rendering_quality),
        "primary_quality_pass_groups": len(quality),
        "rendering_excluded_from_primary_groups": int(
            sum(row["quality_pass"] and not row["rendering_quality_pass"] for row in rows)
        ),
    }


def apply_holm_to_paths(q_path: dict, r_path: dict) -> dict:
    """Apply Holm across the two already-formed intersection-test p-values."""
    raw = {
        "Q": float(q_path["intersection_p_unadjusted"]),
        "R": float(r_path["intersection_p_unadjusted"]),
    }
    adjusted = holm_adjust(raw)
    q_path["intersection_p_holm"] = adjusted["Q"]
    r_path["intersection_p_holm"] = adjusted["R"]
    q_path["established"] = bool(q_path["established"] and adjusted["Q"] < 0.05)
    r_path["established"] = bool(r_path["established"] and adjusted["R"] < 0.05)
    return {"unadjusted": raw, "holm_adjusted": adjusted, "alpha": 0.05}


def _summary_from_dict(summary: Mapping) -> BootstrapSummary:
    ci = summary["ci"]
    return BootstrapSummary(
        estimate=float(summary["estimate"]),
        ci_low=float(ci[0]),
        ci_high=float(ci[1]),
        p_one_sided=float(summary["p_one_sided"]),
        direction=str(summary["direction"]),
        n_groups=int(summary["n_groups"]),
    )


def _route_component_set(
    component_summaries: Mapping[str, Mapping],
    directions: Mapping[str, str],
) -> dict:
    parsed = {
        name: _summary_from_dict(summary)
        for name, summary in component_summaries.items()
    }
    return _intersection(parsed, directions)


def route_from_analyses(w1a: Mapping, w1b: Mapping) -> dict:
    """Build the preregistered Q/R intersections and completed route table."""
    normal = w1a["targets"]["normal"]
    weak = w1a["targets"]["weak"]
    b_primary = w1b["primary"]
    q_components = {
        "q1": normal["delta_q"],
        "q2": b_primary["estimates"]["c_ctx"],
        "q3": b_primary["estimates"]["c_ctx_minus_mask"],
    }
    r_components = {
        "r1": weak["delta_r"],
        "r2": weak["df_minus_r1"],
    }
    q_path = _route_component_set(
        q_components, {"q1": "greater", "q2": "greater", "q3": "greater"}
    )
    r_path = _route_component_set(
        r_components, {"r1": "less", "r2": "greater"}
    )
    apply_holm_to_paths(q_path, r_path)
    q2_ci = q_components["q2"]["ci"]
    q_path["w1b_evidence_insufficient"] = bool(
        b_primary["n_groups"] < 8
        or (q2_ci[0] <= -EFFECT_THRESHOLD and q2_ci[1] >= EFFECT_THRESHOLD)
    )
    q_path["w1b_effect_small"] = bool(
        q2_ci[0] > -EFFECT_THRESHOLD and q2_ci[1] < EFFECT_THRESHOLD
    )
    return {
        "tests": {"Q": q_path, "R": r_path},
        "holm": {
            "family": ["Q", "R"],
            "alpha": 0.05,
            "method": "Holm step-down on maximum one-sided component p-values",
        },
        "routing": route_stage6(q_path, r_path),
    }


def route_stage6(q_path: Mapping, r_path: Mapping) -> dict:
    """Return the completed S6-A2 Q/R routing decision without model selection."""
    q_components = q_path.get("component_pass", {})
    r_components = r_path.get("component_pass", {})
    q1 = bool(
        q_path["q1"]["established"]
        if "q1" in q_path
        else q_components.get("q1", False)
    )
    q2 = bool(
        q_path["q2"]["established"]
        if "q2" in q_path
        else q_components.get("q2", False)
    )
    q3 = bool(
        q_path["q3"]["established"]
        if "q3" in q_path
        else q_components.get("q3", False)
    )
    if not q1:
        q_decision = "NO_W2_Q"
    elif (
        q2
        and q3
        and bool(q_path.get("established", True))
        and not bool(q_path.get("w1b_evidence_insufficient", False))
    ):
        q_decision = "FULL_W2_Q"
    elif q2 and not q3:
        q_decision = "NARROW_ANTI_HALO_W2_Q_W1B_NOT_SUPPORTED"
    elif bool(q_path.get("w1b_evidence_insufficient", False)):
        q_decision = "NARROW_ANTI_HALO_W2_Q_EVIDENCE_INSUFFICIENT"
    elif bool(q_path.get("w1b_effect_small", False)):
        q_decision = "NARROW_ANTI_HALO_W2_Q_EFFECT_SMALL"
    else:
        q_decision = "NARROW_ANTI_HALO_W2_Q"
    return {
        "Q": {
            "decision": q_decision,
            "q1_established": q1,
            "q2_established": q2,
            "q3_established": q3,
        },
        "R": {
            "decision": "W2_R" if bool(r_path["established"]) else "NO_W2_R",
            "r1_established": bool(
                r_path["r1"]["established"]
                if "r1" in r_path
                else r_components.get("r1", False)
            ),
            "r2_established": bool(
                r_path["r2"]["established"]
                if "r2" in r_path
                else r_components.get("r2", False)
            ),
        },
    }


def average_precision(scores: Sequence[float], labels: Sequence[int]) -> float:
    score = _finite_vector(scores, "scores")
    label = np.asarray(labels)
    if label.ndim != 1 or label.shape != score.shape or not np.isin(label, (0, 1)).all():
        raise ValueError("labels must be a matching binary vector")
    positives = int(label.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    sorted_score = score[order]
    sorted_label = label[order].astype(bool)
    group_ends = np.r_[
        np.flatnonzero(sorted_score[1:] != sorted_score[:-1]) + 1,
        len(sorted_score),
    ]
    cumulative_positives = np.cumsum(sorted_label)[group_ends - 1]
    precision_at_threshold = cumulative_positives / group_ends
    recall_increment = np.diff(np.r_[0, cumulative_positives]) / positives
    return float(np.sum(precision_at_threshold * recall_increment))


def fixed_candidate_budget(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    window: int = 240,
    stride: int = 60,
    fractions: Sequence[float] = (0.5, 1, 2, 5, 10),
    primary_fraction: float = 1.0,
    nms_distance: int = 120,
) -> dict:
    """Fixed-budget window ranking with greedy start-distance NMS."""
    score = _finite_vector(scores, "scores")
    label = np.asarray(labels)
    if label.shape != score.shape or not np.isin(label, (0, 1)).all():
        raise ValueError("candidate metrics need matching binary point labels")
    if len(score) < window or window < 1 or stride < 1:
        raise ValueError("series must contain at least one complete candidate window")
    starts = np.arange(0, len(score) - window + 1, stride, dtype=np.int64)
    terminal = len(score) - window
    if not len(starts) or starts[-1] != terminal:
        starts = np.r_[starts, terminal]
    window_scores = np.asarray(
        [score[start : start + window].mean() for start in starts], dtype=np.float64
    )
    event_spans = _label_spans(label.astype(bool))
    if not event_spans:
        return {
            "status": "NO_POSITIVES",
            "event_count": 0,
            "window_count": len(starts),
            "fractions": {},
        }
    results = {}
    for fraction in fractions:
        p = float(fraction) / 100.0
        if not 0 < p <= 1:
            raise ValueError("candidate fractions are percentages in (0,100]")
        budget = max(1, int(np.ceil(p * len(starts))))
        order = np.lexsort((starts, -window_scores))
        selected: list[int] = []
        for index in order:
            start = int(starts[index])
            if all(abs(start - previous) >= nms_distance for previous in selected):
                selected.append(start)
                if len(selected) >= budget:
                    break
        hit = [
            any(start < end and start + window > begin for start in selected)
            for begin, end in event_spans
        ]
        covered = np.zeros(len(label), dtype=bool)
        for start in selected:
            covered[start : start + window] = True
        key = f"{fraction:g}%"
        results[key] = {
            "budget": budget,
            "selected_starts": selected,
            "event_recall": float(np.mean(hit)),
            "unique_point_coverage": int(np.count_nonzero(covered)),
            "unique_point_coverage_fraction": float(
                np.count_nonzero(covered) / len(label)
            ),
            "event_recall_by_length_tertile": _recall_by_length_tertile(
                event_spans, hit
            ),
        }
    primary_key = f"{float(primary_fraction):g}%"
    return {
        "status": "OK",
        "window_count": len(starts),
        "event_count": len(event_spans),
        "primary_fraction": primary_key,
        "fractions": results,
    }


def _label_spans(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.r_[False, mask, False].astype(np.int8)
    edges = np.diff(padded)
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _recall_by_length_tertile(events, hits) -> dict[str, float]:
    lengths = np.asarray([end - begin for begin, end in events], dtype=np.int64)
    bins = np.quantile(lengths, [1 / 3, 2 / 3], method="linear")
    names = ("short", "medium", "long")
    result = {}
    for i, name in enumerate(names):
        if i == 0:
            selected = lengths <= bins[0]
        elif i == 1:
            selected = (lengths > bins[0]) & (lengths <= bins[1])
        else:
            selected = lengths > bins[1]
        result[name] = (
            float(np.mean(np.asarray(hits)[selected]))
            if selected.any()
            else None
        )
    return result


def _group_metric_rows(
    rows: Sequence[Mapping], metric: str, *, average_repeats: bool = False
) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        group_id = str(row["group_id"])
        if group_id in grouped and not average_repeats:
            raise ValueError(f"duplicate W3 group {group_id}")
        value = float(row[metric])
        if np.isfinite(value):
            grouped.setdefault(group_id, []).append(value)
    return {
        group_id: float(np.mean(values))
        for group_id, values in grouped.items()
    }


def paired_w3_comparisons(
    rows_by_contract: Mapping[str, Mapping[str, Sequence[Mapping]]],
    *,
    metrics: Sequence[str] = ("vus_pr", "average_precision", "candidate_recall_1pct"),
    replicates: int = BOOTSTRAP_REPLICATES,
) -> dict:
    """Compare CLIP with DINO, within-group-mean random ViT, and raw features.

    Rows are group-level metrics and are paired by group ID.  Random seeds are
    averaged within each group before entering this estimator.
    """
    output = {}
    for contract, methods in rows_by_contract.items():
        if "clip" not in methods:
            raise ValueError(f"{contract}: missing CLIP rows")
        output[contract] = {}
        for comparator in ("dino", "random_vit", "raw"):
            if comparator not in methods:
                continue
            output[contract][comparator] = {}
            for metric in metrics:
                clip_values = _group_metric_rows(methods["clip"], metric)
                other_values = _group_metric_rows(
                    methods[comparator],
                    metric,
                    average_repeats=comparator == "random_vit",
                )
                common = sorted(set(clip_values) & set(other_values))
                if not common:
                    raise ValueError(f"{contract}/{comparator}: no paired groups")
                differences = [clip_values[group] - other_values[group] for group in common]
                output[contract][comparator][metric] = {
                    **bootstrap_mean(
                        differences,
                        direction="two-sided",
                        seed=BOOTSTRAP_SEED + len(output[contract][comparator]),
                        replicates=replicates,
                    ).to_dict(),
                    "group_ids": common,
                    "contrast": "CLIP minus comparator",
                }
    return output


__all__ = [
    "ANCHOR_COUNT",
    "BOOTSTRAP_REPLICATES",
    "BOOTSTRAP_SEED",
    "EFFECT_THRESHOLD",
    "EXPECTED_W1_GROUPS",
    "W1A_TARGET_ZONE",
    "W1B_TARGET_ZONE",
    "analyze_w1a",
    "analyze_w1b",
    "average_precision",
    "apply_holm_to_paths",
    "bootstrap_mean",
    "fit_method_scale_floor",
    "fixed_candidate_budget",
    "holm_adjust",
    "paired_w3_comparisons",
    "robust_mad",
    "route_from_analyses",
    "route_stage6",
    "z_score",
]
