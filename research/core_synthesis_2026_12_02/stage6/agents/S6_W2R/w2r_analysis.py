"""Fail-closed W2-R endpoints, P-REF calibration, and descriptive metrics."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 202712100601
NATURAL_GROUP_COUNT = 381
PREF_GROUP_COUNT = 16
PREF_ARMS = ("A", "B", "C", "C-shuffle")
DEFERRED_ARMS = ("C-xshuffle", "C-scalar")
PREF_CONDITIONS = ("A", "B1", "C5", "D5", "F5", "DF5", "F8", "E5", "A0")


def _finite_group_map(values: Mapping[str, float], name: str) -> dict[str, float]:
    if not values:
        raise ValueError(f"{name} is empty")
    out = {str(group): float(value) for group, value in values.items()}
    if not np.isfinite(np.asarray(list(out.values()), dtype=np.float64)).all():
        raise ValueError(f"{name} contains NaN/inf")
    return out


def group_bootstrap(
    differences: Mapping[str, float],
    *,
    seed: int = BOOTSTRAP_SEED,
    replicates: int = BOOTSTRAPS,
    one_sided: bool = False,
) -> dict:
    values_map = _finite_group_map(differences, "group bootstrap input")
    groups = sorted(values_map)
    if not groups or replicates < 1:
        raise ValueError("group bootstrap requires nonempty groups and replicates")
    values = np.asarray([values_map[group] for group in groups], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(replicates, len(values)))].mean(
        axis=1
    )
    return {
        "n_groups": int(len(groups)),
        "difference": float(values.mean()),
        "ci_low_2_5": (
            None if one_sided else float(np.percentile(draws, 2.5))
        ),
        "ci_high_97_5": float(np.percentile(draws, 97.5)),
        "one_sided_95_upper": float(np.percentile(draws, 95.0)),
        "bootstrap_replicates": int(replicates),
        "bootstrap_seed": int(seed),
        "group_differences": values_map,
    }


def _paired_difference(
    left: Mapping[str, float],
    right: Mapping[str, float],
    name: str,
) -> dict[str, float]:
    a = _finite_group_map(left, f"{name} left")
    b = _finite_group_map(right, f"{name} right")
    if set(a) != set(b):
        raise ValueError(f"{name}: arms must have identical group sets")
    return {group: a[group] - b[group] for group in sorted(a)}


def calculate_pref_z(
    condition_scores: Mapping[str, Mapping[str, Mapping[str, float]]],
    anchor_scores_a: Mapping[str, Mapping[str, Sequence[float]]],
) -> dict:
    """Calculate both preregistered z denominators from group/arm P-REF scores.

    `condition_scores[arm][condition][group]` is s: mean probability over the
    fixed 60-point injected region, after averaging seeds. `anchor_scores_a`
    contains each arm's 11 common-anchor s values in the A condition.
    """
    arms = tuple(condition_scores)
    if set(arms) != set(PREF_ARMS):
        raise ValueError("P-REF scored-arm inventory differs from W2-A1 scope")
    if set(anchor_scores_a) != set(PREF_ARMS):
        raise ValueError("P-REF anchor calibration differs from W2-A1 scope")
    groups_by_arm = {}
    anchor_iqrs: dict[str, dict[str, float]] = {}
    for arm in arms:
        if set(condition_scores[arm]) != set(PREF_CONDITIONS):
            raise ValueError(f"{arm}: P-REF condition inventory mismatch")
        if set(anchor_scores_a[arm]) == set():
            raise ValueError(f"{arm}: empty A-condition anchor calibration")
        group_set = set()
        for condition in PREF_CONDITIONS:
            group_set |= set(condition_scores[arm][condition])
        if len(group_set) != 16:
            raise ValueError(f"{arm}: P-REF requires exactly 16 groups")
        if any(set(condition_scores[arm][condition]) != group_set for condition in PREF_CONDITIONS):
            raise ValueError(f"{arm}: condition group coverage differs")
        if set(anchor_scores_a[arm]) != group_set:
            raise ValueError(f"{arm}: anchor and query group sets differ")
        groups_by_arm[arm] = group_set
        anchor_iqrs[arm] = {}
        for group in sorted(group_set):
            anchors = np.asarray(anchor_scores_a[arm][group], dtype=np.float64)
            if anchors.shape != (11,) or not np.isfinite(anchors).all():
                raise ValueError(f"{arm}/{group}: exactly 11 finite common anchors required")
            anchor_iqrs[arm][group] = float(
                np.percentile(anchors, 75) - np.percentile(anchors, 25)
            )
    if len({frozenset(value) for value in groups_by_arm.values()}) != 1:
        raise ValueError("all P-REF arms must use identical group sets")

    epsilons = {
        arm: float(np.percentile(list(anchor_iqrs[arm].values()), 10))
        for arm in arms
    }
    if not np.isfinite(list(epsilons.values())).all():
        raise ValueError("P-REF epsilon calibration is nonfinite")
    for arm in arms:
        if epsilons[arm] <= 0:
            raise ValueError(f"{arm}: epsilon_M must be positive")
    fixed_epsilon = epsilons["B"]
    fixed_iqrs = anchor_iqrs["B"]
    primary: dict[str, dict[str, dict[str, float]]] = {}
    fixed: dict[str, dict[str, dict[str, float]]] = {}
    for arm in arms:
        primary[arm] = {}
        fixed[arm] = {}
        for condition in PREF_CONDITIONS:
            primary[arm][condition] = {}
            fixed[arm][condition] = {}
            for group, score in condition_scores[arm][condition].items():
                score = float(score)
                a_score = float(condition_scores[arm]["A"][group])
                if not np.isfinite(score) or not np.isfinite(a_score):
                    raise ValueError(f"{arm}/{condition}/{group}: nonfinite s")
                primary_denominator = max(anchor_iqrs[arm][group], epsilons[arm])
                fixed_denominator = max(fixed_iqrs[group], fixed_epsilon)
                primary[arm][condition][group] = (score - a_score) / primary_denominator
                fixed[arm][condition][group] = (score - a_score) / fixed_denominator
    return {
        "primary": primary,
        "fixed_B_denominator": fixed,
        "anchor_iqr_by_arm_group": anchor_iqrs,
        "epsilon_m_by_arm": epsilons,
        "fixed_B_epsilon_m": fixed_epsilon,
        "anchor_count": 11,
        "seed_average_before_s": True,
        "s_definition": "mean probability over the 60-point target zone",
    }


def evaluate_r1(
    ensemble_c: Mapping[str, float],
    ensemble_shuffle: Mapping[str, float],
    per_seed_c: Mapping[int, Mapping[str, float]],
    per_seed_shuffle: Mapping[int, Mapping[str, float]],
) -> dict:
    difference = _paired_difference(ensemble_c, ensemble_shuffle, "R1 C-C-shuffle")
    if len(difference) != NATURAL_GROUP_COUNT:
        raise ValueError("R1 requires the full frozen 381-group P5 pool")
    if set(per_seed_c) != {20261208, 20261209, 20261210} or set(
        per_seed_shuffle
    ) != set(per_seed_c):
        raise ValueError("R1 requires the three preregistered seed estimates")
    seeds = {}
    for seed in sorted(per_seed_c):
        current = _paired_difference(
            per_seed_c[seed], per_seed_shuffle[seed], f"R1 seed {seed}"
        )
        if len(current) != NATURAL_GROUP_COUNT or set(current) != set(difference):
            raise ValueError(f"R1 seed {seed} is missing frozen P5 groups")
        seeds[str(seed)] = {
            "difference": float(np.mean(list(current.values()))),
            "group_differences": current,
        }
    ci = group_bootstrap(difference)
    passed = ci["ci_low_2_5"] > 0 and all(
        row["difference"] > 0 for row in seeds.values()
    )
    return {
        **ci,
        "seed_estimates": seeds,
        "passed": bool(passed),
        "criterion": "ensemble group-bootstrap lower 95% CI > 0; all three seed means > 0",
    }


def _masking_contrast(
    z_by_arm: Mapping[str, Mapping[str, Mapping[str, float]]],
    arm_left: str,
    arm_right: str,
) -> dict[str, float]:
    groups = set(z_by_arm[arm_left]["A"])
    if set(z_by_arm[arm_left]["F5"]) != groups or set(
        z_by_arm[arm_right]["A"]
    ) != groups or set(z_by_arm[arm_right]["F5"]) != groups:
        raise ValueError("P-REF masking conditions must share identical group coverage")
    return {
        group: (
            float(z_by_arm[arm_left]["A"][group])
            - float(z_by_arm[arm_left]["F5"][group])
        )
        - (
            float(z_by_arm[arm_right]["A"][group])
            - float(z_by_arm[arm_right]["F5"][group])
        )
        for group in groups
    }


def evaluate_r2(
    primary_z: Mapping[str, Mapping[str, Mapping[str, float]]],
    fixed_z: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    per_seed_primary_z: Mapping[int, Mapping[str, Mapping[str, Mapping[str, float]]]],
    shuffle_unreliable_threshold: float = 0.25,
) -> dict:
    primary_difference = _masking_contrast(primary_z, "C", "C-shuffle")
    fixed_difference = _masking_contrast(fixed_z, "C", "C-shuffle")
    if (
        len(primary_difference) != PREF_GROUP_COUNT
        or set(primary_difference) != set(fixed_difference)
    ):
        raise ValueError("R2 requires the same 16 P-REF groups under both z scales")
    primary_ci = group_bootstrap(primary_difference)
    fixed_point = float(np.mean(list(fixed_difference.values())))
    if set(per_seed_primary_z) != {20261208, 20261209, 20261210}:
        raise ValueError("R2 requires three seed-specific P-REF z tables")
    seed_estimates = {}
    for seed, z in per_seed_primary_z.items():
        delta = _masking_contrast(z, "C", "C-shuffle")
        if set(delta) != set(primary_difference):
            raise ValueError(f"R2 seed {seed} P-REF groups differ from ensemble")
        seed_estimates[str(seed)] = float(np.mean(list(delta.values())))
    shuffle_vs_b = _masking_contrast(primary_z, "C-shuffle", "B")
    # C-shuffle and B masking amounts are compared by (z(A)-z(F5)).
    shuffle_vs_b_mean = float(np.mean(list(shuffle_vs_b.values())))
    unreliable = abs(shuffle_vs_b_mean) > shuffle_unreliable_threshold
    c_vs_b_ci = None
    if unreliable:
        c_vs_b_ci = group_bootstrap(_masking_contrast(primary_z, "C", "B"))
    passed = (
        primary_ci["ci_high_97_5"] < 0
        and (fixed_point < 0) == (primary_ci["difference"] < 0)
        and all(value < 0 for value in seed_estimates.values())
        and (
            not unreliable
            or c_vs_b_ci["ci_high_97_5"] < 0
        )
    )
    return {
        "primary": primary_ci,
        "fixed_B_denominator_point": fixed_point,
        "fixed_B_denominator_same_sign": bool(
            (fixed_point < 0) == (primary_ci["difference"] < 0)
        ),
        "seed_point_estimates": seed_estimates,
        "shuffle_masking_minus_B_masking": shuffle_vs_b_mean,
        "shuffle_unreliable": bool(unreliable),
        "shuffle_unreliable_threshold": shuffle_unreliable_threshold,
        "required_C_minus_B_masking_if_unreliable": c_vs_b_ci,
        "passed": bool(passed),
    }


def evaluate_r3(
    natural_vus_c: Mapping[str, float],
    natural_vus_b: Mapping[str, float],
    primary_z: Mapping[str, Mapping[str, Mapping[str, float]]],
    fixed_z: Mapping[str, Mapping[str, Mapping[str, float]]],
) -> dict:
    natural = _paired_difference(natural_vus_c, natural_vus_b, "R3 natural C-B")
    primary = _masking_contrast(primary_z, "C", "B")
    fixed = _masking_contrast(fixed_z, "C", "B")
    if (
        len(natural) != NATURAL_GROUP_COUNT
        or len(primary) != PREF_GROUP_COUNT
        or set(primary) != set(fixed)
    ):
        raise ValueError("R3 requires full natural and identical 16-group P-REF coverage")
    means = {
        "natural_vus_pr_C_minus_B": float(np.mean(list(natural.values()))),
        "primary_masking_C_minus_B": float(np.mean(list(primary.values()))),
        "fixed_B_denominator_masking_C_minus_B": float(np.mean(list(fixed.values()))),
    }
    intervals = {
        "natural_vus_pr_C_minus_B": group_bootstrap(natural),
        "primary_masking_C_minus_B": group_bootstrap(primary),
        "fixed_B_denominator_masking_C_minus_B": group_bootstrap(fixed),
    }
    passed = (
        means["natural_vus_pr_C_minus_B"] >= 0
        and means["primary_masking_C_minus_B"] <= 0
        and means["fixed_B_denominator_masking_C_minus_B"] <= 0
    )
    return {
        "means": means,
        "descriptive_group_bootstrap_intervals": intervals,
        "passed": bool(passed),
        "criterion": (
            "point estimates only: natural VUS C-B >= 0 and both P-REF "
            "masking C-B estimates <= 0"
        ),
    }


def evaluate_r4(
    primary_z: Mapping[str, Mapping[str, Mapping[str, float]]],
    fixed_z: Mapping[str, Mapping[str, Mapping[str, float]]],
) -> dict:
    expected_groups = set(primary_z["C"]["E5"])
    if len(expected_groups) != PREF_GROUP_COUNT:
        raise ValueError("R4 requires all 16 P-REF groups")
    for table in (primary_z, fixed_z):
        if any(
            set(table[arm]["E5"]) != expected_groups
            or set(table[arm]["A0"]) != expected_groups
            for arm in ("C", "C-shuffle", "B")
        ):
            raise ValueError("R4 denominator/arm coverage must use identical P-REF groups")
    results = {}
    passes = []
    for name, values in (("primary", primary_z), ("fixed_B_denominator", fixed_z)):
        increments = {
            arm: {
                group: float(values[arm]["E5"][group]) - float(values[arm]["A0"][group])
                for group in values[arm]["E5"]
            }
            for arm in ("C", "C-shuffle", "B")
        }
        current = {}
        for comparator in ("C-shuffle", "B"):
            difference = _paired_difference(
                increments["C"], increments[comparator], f"R4 C-{comparator}/{name}"
            )
            if len(difference) != PREF_GROUP_COUNT:
                raise ValueError("R4 requires all 16 P-REF groups")
            summary = group_bootstrap(difference, one_sided=True)
            current[f"C_minus_{comparator}"] = summary
            passes.append(summary["difference"] <= 0.25)
        results[name] = {
            "absolute_normal_repeat_increment": {
                arm: float(np.mean(list(increments[arm].values())))
                for arm in increments
            },
            "absolute_normal_repeat_increment_group_bootstrap": {
                arm: group_bootstrap(increments[arm])
                for arm in increments
            },
            "contrasts": current,
        }
    return {
        "by_denominator": results,
        "passed": bool(all(passes)),
        "point_estimate_guard": "each contrast <= 0.25 z in both denominator versions",
    }


def decide_w2r(r1: dict, r2: dict, r3: dict, r4: dict) -> dict:
    """Apply the mutually exclusive §6 outcome table; missing/NaN is a failure."""
    checks = {}
    for name, result in (("R1", r1), ("R2", r2), ("R3", r3), ("R4", r4)):
        if "passed" not in result or not isinstance(result["passed"], (bool, np.bool_)):
            raise ValueError(f"{name} result lacks an explicit finite boolean pass")
        checks[name] = bool(result["passed"])
    if all(checks.values()):
        outcome = "W2R_CONTENT_SUPPORTED"
    elif checks["R1"] and checks["R3"] and checks["R4"]:
        outcome = "W2R_TASK_ONLY"
    elif checks["R2"] and checks["R3"] and checks["R4"]:
        outcome = "W2R_PROBE_ONLY"
    elif (checks["R1"] or checks["R2"]) and not checks["R3"]:
        outcome = "W2R_SHUFFLE_ONLY"
    else:
        outcome = "W2R_NOT_SUPPORTED"
    return {"outcome": outcome, "checks": checks}


def nms_event_recall(
    point_scores: Sequence[float],
    labels: Sequence[int],
    starts: Sequence[int],
    *,
    budget_fraction: float = 0.01,
    window: int = 240,
    nms_distance: int = 120,
) -> dict:
    """Stage 6 fixed-budget event recall with greedy score/start-tie NMS."""
    scores = np.asarray(point_scores, dtype=np.float64)
    y = np.asarray(labels)
    start_array = np.asarray(starts, dtype=np.int64)
    if (
        scores.shape != y.shape
        or y.ndim != 1
        or not len(y)
        or not np.isin(y, (0, 1)).all()
        or not np.isfinite(scores).all()
        or start_array.ndim != 1
        or not len(start_array)
    ):
        raise ValueError("NMS recall inputs must be nonempty, shape-matched, finite")
    if not 0 < budget_fraction <= 1:
        raise ValueError("budget_fraction must be in (0,1]")
    intervals = []
    changes = np.diff(np.r_[False, y.astype(bool), False].astype(np.int8))
    event_starts = np.flatnonzero(changes == 1)
    event_ends = np.flatnonzero(changes == -1)
    intervals = list(zip(event_starts.tolist(), event_ends.tolist()))
    window_scores = []
    for start in start_array:
        stop = min(len(scores), int(start) + window)
        if int(start) < 0 or stop <= int(start):
            raise ValueError("invalid candidate window start")
        window_scores.append(float(scores[int(start) : stop].mean()))
    n_candidates = min(
        len(start_array), max(1, int(np.ceil(budget_fraction * len(start_array))))
    )
    order = np.lexsort((start_array, -np.asarray(window_scores)))
    selected = []
    for index in order:
        start = int(start_array[index])
        if all(abs(start - prior) >= nms_distance for prior in selected):
            selected.append(start)
            if len(selected) >= n_candidates:
                break
    hits = 0
    for begin, end in intervals:
        if any(max(start, begin) < min(start + window, end) for start in selected):
            hits += 1
    return {
        "event_recall": None if not intervals else hits / len(intervals),
        "events": len(intervals),
        "hits": hits,
        "candidate_budget": n_candidates,
        "nms_distance": nms_distance,
        "selected_starts": selected,
    }


__all__ = [
    "BOOTSTRAP_SEED",
    "calculate_pref_z",
    "decide_w2r",
    "evaluate_r1",
    "evaluate_r2",
    "evaluate_r3",
    "evaluate_r4",
    "group_bootstrap",
    "nms_event_recall",
]
