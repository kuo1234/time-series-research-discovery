#!/usr/bin/env python3
"""Fail-closed, preregistered selector for the single S7 EDB test system."""
from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping


SCHEMA = "S7_EDB_SYSTEM_SELECTION_V1"
PHASE1_SCHEMA = "s7-a4-phase1-result-v1"
PHASE2_SCHEMA = "s7-p2-oof-evaluation-v1"
PHASE3_SCHEMA = "s7-p3-oof-evaluation-v1"
STRATA = ("UCR", "TSB-MULTI", "TSB-SINGLE")
P3_ARMS = ("P3-RANK", "P3-PATH")


class SystemSelectionError(ValueError):
    """A required result is missing, malformed, or cannot be verified."""


def _sha(value: object, where: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise SystemSelectionError(f"{where} must be a lowercase SHA-256")
    return value


def _finite(value: object, where: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise SystemSelectionError(f"{where} must be finite")
    return float(value)


def _contrast(value: object, where: str) -> tuple[float, float, float]:
    if not isinstance(value, Mapping):
        raise SystemSelectionError(f"{where} summary is missing")
    point = _finite(value.get("delta"), f"{where}.delta")
    low = _finite(value.get("ci95_low"), f"{where}.ci95_low")
    high = _finite(value.get("ci95_high"), f"{where}.ci95_high")
    if low > high:
        raise SystemSelectionError(f"{where} confidence interval is reversed")
    return point, low, high


def _validate_phase1(
    result: Mapping[str, Any], first_complete_dev_run: Mapping[str, Any]
) -> tuple[str, str]:
    if result.get("schema") != PHASE1_SCHEMA:
        raise SystemSelectionError("Phase 1 result schema is missing or unsupported")
    outer = result.get("outer")
    summary = outer.get("summary") if isinstance(outer, Mapping) else None
    oof = outer.get("oof") if isinstance(outer, Mapping) else None
    decision = summary.get("decision") if isinstance(summary, Mapping) else None
    if decision not in {
        "COMBINATION_EFFECTIVE",
        "POSITIVE_SMALL",
        "NO_ZERO_SHOT_GAIN",
        "HARMFUL",
    }:
        raise SystemSelectionError("Phase 1 DEV decision is missing or invalid")
    if (
        not isinstance(oof, list)
        or not oof
        or not isinstance(first_complete_dev_run, Mapping)
        or first_complete_dev_run.get("complete") is not True
        or first_complete_dev_run.get("run_ordinal") != 1
        or first_complete_dev_run.get("all_expected_folds_complete") is not True
        or first_complete_dev_run.get("classification") != decision
        or not isinstance(first_complete_dev_run.get("run_id"), str)
        or not first_complete_dev_run["run_id"]
    ):
        raise SystemSelectionError("first complete Phase 1 DEV run is not bound to the result")

    ids: set[str] = set()
    groups: set[str] = set()
    for index, row in enumerate(oof):
        if not isinstance(row, Mapping):
            raise SystemSelectionError(f"Phase 1 OOF row {index} is malformed")
        record_id = row.get("id")
        group_id = row.get("group_id")
        if (
            not isinstance(record_id, str)
            or not record_id
            or record_id in ids
            or not isinstance(group_id, str)
            or not group_id
        ):
            raise SystemSelectionError(f"Phase 1 OOF row {index} has invalid identity")
        ids.add(record_id)
        groups.add(group_id)
        base = _finite(row.get("B0_VUS-PR"), f"Phase 1 OOF {record_id} B0")
        combo = _finite(row.get("combo_VUS-PR"), f"Phase 1 OOF {record_id} combination")
        delta = _finite(row.get("delta_VUS-PR"), f"Phase 1 OOF {record_id} delta")
        if not math.isclose(delta, combo - base, rel_tol=1e-12, abs_tol=1e-12):
            raise SystemSelectionError(f"Phase 1 OOF delta is inconsistent for {record_id}")

    final = result.get("final")
    combination = final.get("combination") if isinstance(final, Mapping) else None
    if not isinstance(combination, str) or not combination:
        raise SystemSelectionError("Phase 1 final combination is missing")
    return decision, combination


def _validate_phase2(
    result: Mapping[str, Any], phase1_result: Mapping[str, Any]
) -> tuple[bool, dict[str, Any]]:
    if result.get("schema") != PHASE2_SCHEMA:
        raise SystemSelectionError("Phase 2 result schema is missing or unsupported")
    phase1_oof = phase1_result["outer"]["oof"]
    ids = {row["id"] for row in phase1_oof}
    if result.get("cohort_n") != len(ids):
        raise SystemSelectionError("Phase 2 cohort size differs from Phase 1 OOF")

    p1_contrast = result.get("primary_P2_minus_P1")
    if not isinstance(p1_contrast, Mapping):
        raise SystemSelectionError("Phase 2 P2−P1 decision is missing")
    p1_point, p1_low, p1_high = _contrast(
        p1_contrast.get("overall"), "Phase 2 P2−P1 overall"
    )
    p1_decision = p1_contrast.get("decision")
    if p1_decision not in {
        "READOUT_EFFECTIVE",
        "READOUT_POSITIVE_SMALL",
        "READOUT_NO_GAIN",
        "READOUT_HARMFUL",
    }:
        raise SystemSelectionError("Phase 2 READOUT decision is missing or invalid")
    if not isinstance(p1_contrast.get("strata"), Mapping) or set(
        p1_contrast["strata"]
    ) != set(STRATA):
        raise SystemSelectionError("Phase 2 P2−P1 strata are incomplete")
    for stratum in STRATA:
        _contrast(p1_contrast["strata"][stratum], f"Phase 2 P2−P1 {stratum}")
    p1_strata = {
        name: _contrast(p1_contrast["strata"][name], f"Phase 2 P2−P1 {name}")
        for name in STRATA
    }
    effective_readout = (
        p1_point >= 0.02
        and p1_low > 0.0
        and p1_strata["UCR"][0] >= -0.02
        and p1_strata["UCR"][1] > -0.05
        and all(p1_strata[name][0] >= -0.03 for name in ("TSB-MULTI", "TSB-SINGLE"))
    )
    if p1_high < 0.0 or p1_strata["UCR"][2] < -0.05:
        calculated_readout_decision = "READOUT_HARMFUL"
    elif effective_readout:
        calculated_readout_decision = "READOUT_EFFECTIVE"
    elif p1_low > 0.0:
        calculated_readout_decision = "READOUT_POSITIVE_SMALL"
    elif p1_low <= 0.0 <= p1_high:
        calculated_readout_decision = "READOUT_NO_GAIN"
    else:
        raise SystemSelectionError("Phase 2 finite contrast does not match a registered decision")
    if p1_decision != calculated_readout_decision:
        raise SystemSelectionError("Phase 2 READOUT decision differs from registered thresholds")

    p2_b0 = result.get("secondary_P2_minus_B0")
    if not isinstance(p2_b0, Mapping) or p2_b0.get("left") != "P2" or p2_b0.get(
        "right"
    ) != "B0":
        raise SystemSelectionError("Phase 2 P2−B0 contrast is missing or mislabeled")
    b0_point, b0_low, b0_high = _contrast(
        p2_b0.get("overall"), "Phase 2 P2−B0 overall"
    )
    strata = p2_b0.get("strata")
    if not isinstance(strata, Mapping) or set(strata) != set(STRATA):
        raise SystemSelectionError("Phase 2 P2−B0 strata are incomplete")
    stratum_values = {
        name: _contrast(strata[name], f"Phase 2 P2−B0 {name}") for name in STRATA
    }

    incart_point, _, _ = _transfer(result.get("incart_transfer"), "P2")

    per_id = result.get("per_id_metrics")
    expected_methods = {"P2", "APP", "gate-only", "P1", "B0"}
    if not isinstance(per_id, Mapping) or set(per_id) != expected_methods:
        raise SystemSelectionError("Phase 2 per-ID metrics are incomplete")
    for method in sorted(expected_methods):
        method_metrics = per_id.get(method)
        if not isinstance(method_metrics, Mapping) or set(method_metrics) != ids:
            raise SystemSelectionError(f"Phase 2 {method} per-ID cohort differs")
        for record_id, metrics in method_metrics.items():
            if not isinstance(metrics, Mapping):
                raise SystemSelectionError(f"Phase 2 {method}/{record_id} metrics are malformed")
            _finite(metrics.get("VUS-PR"), f"Phase 2 {method}/{record_id} VUS-PR")

    effective = (
        calculated_readout_decision == "READOUT_EFFECTIVE"
        and b0_point >= 0.02
        and b0_low > 0.0
        and all(stratum_values[name][0] >= -0.03 for name in STRATA)
        and stratum_values["UCR"][0] >= -0.02
        and stratum_values["UCR"][1] > -0.05
        and _passes(incart_point)
    )
    evidence = {
        "phase2_decision": p1_decision,
        "p2_minus_p1": {"delta": p1_point, "ci95_low": p1_low, "ci95_high": p1_high},
        "p2_minus_b0": {"delta": b0_point, "ci95_low": b0_low, "ci95_high": b0_high},
        "p2_minus_b0_strata": {
            name: {"delta": value[0], "ci95_low": value[1], "ci95_high": value[2]}
            for name, value in stratum_values.items()
        },
        "incart_p2_minus_p1_point_estimate": incart_point,
        "incart_status": _status(incart_point),
    }
    return effective, evidence


def _p3_summary(
    value: object, where: str
) -> tuple[float, float, float]:
    if not isinstance(value, Mapping):
        raise SystemSelectionError(f"{where} summary is missing")
    point, low, high = _contrast(value, where)
    if low > high:
        raise SystemSelectionError(f"{where} confidence interval is reversed")
    for key in ("n_series", "n_groups"):
        count = value.get(key)
        if (
            not isinstance(count, int)
            or isinstance(count, bool)
            or count < 1
        ):
            raise SystemSelectionError(f"{where}.{key} must be a positive integer")
    return point, low, high


def _validate_phase3(
    result: Mapping[str, Any],
    incart_result: Mapping[str, Any],
    phase1_result: Mapping[str, Any],
    phase2_result: Mapping[str, Any],
) -> tuple[str | None, dict[str, Any]]:
    """Validate the P3 evaluation and D-B artifacts against the A7 guards."""
    if result.get("schema") != PHASE3_SCHEMA:
        raise SystemSelectionError("Phase 3 result schema is missing or unsupported")
    phase1_rows = phase1_result["outer"]["oof"]
    expected_ids = {row["id"] for row in phase1_rows}
    if result.get("cohort_n") != len(expected_ids):
        raise SystemSelectionError("Phase 3 cohort size differs from Phase 1 OOF")
    per_id = result.get("per_id_metrics")
    p2_per_id = phase2_result.get("per_id_metrics")
    required_methods = {"P1", "B0", "P2", *P3_ARMS}
    if (
        not isinstance(per_id, Mapping)
        or not required_methods.issubset(per_id)
        or not isinstance(p2_per_id, Mapping)
        or "P2" not in p2_per_id
    ):
        raise SystemSelectionError("Phase 3 per-ID metric inventory is incomplete")
    p1_rows = {row["id"]: row for row in phase1_rows}
    for method in required_methods:
        method_rows = per_id.get(method)
        if not isinstance(method_rows, Mapping) or set(method_rows) != expected_ids:
            raise SystemSelectionError(
                f"Phase 3 {method} per-ID cohort differs from Phase 1 OOF"
            )
        for record_id, metric_row in method_rows.items():
            if not isinstance(metric_row, Mapping):
                raise SystemSelectionError(
                    f"Phase 3 {method}/{record_id} metric row is malformed"
                )
            value = _finite(
                metric_row.get("VUS-PR"),
                f"Phase 3 {method}/{record_id} VUS-PR",
            )
            if method == "B0" and not math.isclose(
                value,
                float(p1_rows[record_id]["B0_VUS-PR"]),
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise SystemSelectionError(
                    f"Phase 3 B0 per-ID value differs from Phase 1 for {record_id}"
                )
            if method == "P1" and not math.isclose(
                value,
                float(p1_rows[record_id]["combo_VUS-PR"]),
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise SystemSelectionError(
                    f"Phase 3 P1 per-ID value differs from Phase 1 for {record_id}"
                )
            if method == "P2":
                try:
                    expected_p2 = _finite(
                        p2_per_id["P2"][record_id]["VUS-PR"],
                        f"Phase 2 P2/{record_id} VUS-PR",
                    )
                except (KeyError, TypeError) as exc:
                    raise SystemSelectionError(
                        f"Phase 2 P2 per-ID metric is incomplete for {record_id}"
                    ) from exc
                if not math.isclose(
                    value, expected_p2, rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise SystemSelectionError(
                        f"Phase 3 P2 baseline differs from Phase 2 for {record_id}"
                    )
    primary = result.get("primary_arm_minus_P2")
    secondary = result.get("secondary")
    family = result.get("holm_family")
    if (
        not isinstance(primary, Mapping)
        or set(primary) != set(P3_ARMS)
        or not isinstance(secondary, Mapping)
        or set(secondary) != set(P3_ARMS)
        or not isinstance(family, Mapping)
        or family.get("arms_in_fixed_order") != list(P3_ARMS)
        or family.get("alpha") != 0.05
    ):
        raise SystemSelectionError("Phase 3 primary/Holm/secondary results are incomplete")
    adjusted = family.get("adjusted_p_values")
    if not isinstance(adjusted, Mapping) or set(adjusted) != set(P3_ARMS):
        raise SystemSelectionError("Phase 3 Holm-adjusted family is incomplete")

    raw_p_values: dict[str, float] = {}
    normalized_primary: dict[str, dict[str, Any]] = {}
    for arm in P3_ARMS:
        row = primary[arm]
        if not isinstance(row, Mapping):
            raise SystemSelectionError(f"Phase 3 {arm} primary result is malformed")
        if row.get("left") != arm or row.get("metric") != "VUS-PR":
            raise SystemSelectionError(f"Phase 3 {arm} primary contrast is mislabeled")
        overall = _p3_summary(row.get("overall"), f"{arm}−P2 overall")
        strata = row.get("strata")
        if not isinstance(strata, Mapping) or set(strata) != set(STRATA):
            raise SystemSelectionError(f"{arm}−P2 result lacks a registered stratum")
        stratum_values = {
            stratum: _p3_summary(strata[stratum], f"{arm}−P2 {stratum}")
            for stratum in STRATA
        }
        raw_p = _finite(
            row.get("raw_p_centered_group_bootstrap"),
            f"{arm} raw centered-bootstrap p-value",
        )
        if not 0.0 <= raw_p <= 1.0:
            raise SystemSelectionError(f"{arm} raw p-value is outside [0,1]")
        raw_p_values[arm] = raw_p
        normalized_primary[arm] = {
            "row": row,
            "overall": overall,
            "strata": stratum_values,
            "raw_p": raw_p,
        }

    # Independently rederive Holm step-down values in the preregistered tie
    # order; do not trust a single serialized pass/fail boolean.
    ordered = sorted(P3_ARMS, key=lambda arm: (raw_p_values[arm], P3_ARMS.index(arm)))
    holm_values: dict[str, dict[str, Any]] = {}
    running = 0.0
    for rank, arm in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * raw_p_values[arm]))
        holm_values[arm] = {
            "raw_p": raw_p_values[arm],
            "holm_adjusted_p": running,
            "holm_reject_alpha_0_05": running <= 0.05,
            "holm_rank": rank + 1,
            "holm_family_size": len(ordered),
        }
    for arm in P3_ARMS:
        row = normalized_primary[arm]["row"]
        holm_row = row.get("holm")
        if (
            not isinstance(holm_row, Mapping)
            or not isinstance(adjusted[arm], Mapping)
            or dict(holm_row) != dict(adjusted[arm])
        ):
            raise SystemSelectionError(f"{arm} Holm result is missing or inconsistent")
        expected_holm = holm_values[arm]
        for key, value in expected_holm.items():
            actual = holm_row.get(key)
            if isinstance(value, float):
                if not isinstance(actual, (int, float)) or isinstance(actual, bool) \
                        or not math.isfinite(float(actual)) \
                        or not math.isclose(float(actual), value, rel_tol=0, abs_tol=1e-12):
                    raise SystemSelectionError(f"{arm} Holm {key} is inconsistent")
            elif actual != value:
                raise SystemSelectionError(f"{arm} Holm {key} is inconsistent")

    if not isinstance(incart_result, Mapping) or not set(incart_result).issubset(P3_ARMS):
        raise SystemSelectionError("Phase 3 INCART transfer results are incomplete")

    checks: dict[str, Any] = {}
    for arm in P3_ARMS:
        row = normalized_primary[arm]["row"]
        overall = normalized_primary[arm]["overall"]
        strata = normalized_primary[arm]["strata"]
        ucr = strata["UCR"]
        holm_pass = holm_values[arm]["holm_reject_alpha_0_05"]
        harmful = overall[2] < 0.0 or ucr[2] < -0.05
        effective = (
            overall[0] >= 0.02
            and overall[1] > 0.0
            and holm_pass
            and ucr[0] >= -0.02
            and ucr[1] > -0.05
            and strata["TSB-MULTI"][0] >= -0.03
            and strata["TSB-SINGLE"][0] >= -0.03
        )
        if harmful:
            derived_decision = "P3_HARMFUL"
        elif effective:
            derived_decision = "P3_EFFECTIVE"
        elif overall[1] > 0.0 and holm_pass:
            derived_decision = "P3_POSITIVE_SMALL"
        else:
            derived_decision = "P3_NO_GAIN"
        if row.get("decision") != derived_decision:
            raise SystemSelectionError(
                f"{arm} P3 decision differs from its finite estimates and Holm result"
            )

        arm_secondary = secondary[arm]
        b0 = arm_secondary.get("minus_B0") if isinstance(arm_secondary, Mapping) else None
        if (
            not isinstance(b0, Mapping)
            or b0.get("left") != arm
            or b0.get("metric") != "VUS-PR"
        ):
            raise SystemSelectionError(f"{arm} P3−B0 result is missing or mislabeled")
        b0_overall = _p3_summary(b0.get("overall"), f"{arm}−B0 overall")
        b0_strata = b0.get("strata")
        if not isinstance(b0_strata, Mapping) or set(b0_strata) != set(STRATA):
            raise SystemSelectionError(f"{arm} P3−B0 strata are incomplete")
        b0_stratum_values = {
            stratum: _p3_summary(b0_strata[stratum], f"{arm}−B0 {stratum}")
            for stratum in STRATA
        }

        incart_delta, incart_low, incart_high = _transfer(incart_result.get(arm), arm)
        conditions = {
            "P3_EFFECTIVE_with_Holm": (
                derived_decision == "P3_EFFECTIVE" and holm_pass
            ),
            "COMBINATION_EFFECTIVE_vs_B0": (
                b0_overall[0] >= 0.02
                and b0_overall[1] > 0.0
                and all(
                    b0_stratum_values[name][0] >= -0.03 for name in STRATA
                )
            ),
            "UCR_vs_B0_guard": (
                b0_stratum_values["UCR"][0] >= -0.02
                and b0_stratum_values["UCR"][1] > -0.05
            ),
            "INCART_P3_minus_P2_guard": _passes(incart_delta),
        }
        checks[arm] = {
            **conditions,
            "p3_decision": derived_decision,
            "holm_adjusted_p": holm_values[arm]["holm_adjusted_p"],
            "p3_minus_b0": {
                "overall": {
                    "delta": b0_overall[0],
                    "ci95_low": b0_overall[1],
                    "ci95_high": b0_overall[2],
                },
                "strata": {
                    name: {
                        "delta": values[0],
                        "ci95_low": values[1],
                        "ci95_high": values[2],
                    }
                    for name, values in b0_stratum_values.items()
                },
            },
            "incart_point_estimate": incart_delta,
            "incart_status": _status(incart_delta),
            "incart_ci95": [incart_low, incart_high],
            "eligible": all(conditions.values()),
        }
    selected_arm = next(
        (arm for arm in P3_ARMS if checks[arm]["eligible"]), None
    )
    return selected_arm, checks


PHASE4_SCHEMA = "s7-p4-oof-evaluation-v1"
P4_ARM = "P4-ROUTE"
CUSTODY_OWNER = "S7 INCART-only adaptation of frozen S5-P5 D-B evaluator"
GUARD_FLOAT_TOLERANCE = 1e-12


def _passes(delta):
    return delta is not None and delta >= -0.020 - GUARD_FLOAT_TOLERANCE


def _status(delta):
    if delta is None:
        return "NOT_MET_UNAVAILABLE"
    return "MET" if _passes(delta) else "NOT_MET"


def _transfer(block, arm):
    """A9: absent guard disqualifies only this route; malformed evidence stops selection."""
    if block is None or block == "NOT_MET_UNAVAILABLE":
        return None, None, None
    control = "P1" if arm == "P2" else "P2"
    if not isinstance(block, Mapping):
        raise SystemSelectionError(f"{arm} invalid INCART input")
    if (block.get("schema") != f"s7-{arm[:2].lower()}-incart-transfer-v1"
            or block.get("contrast") != f"{arm} - {control}"
            or block.get("unit") != "patient" or block.get("custody_owner") != CUSTODY_OWNER):
        raise SystemSelectionError(f"{arm} INCART transfer result is invalid")
    boot = block.get("p5_db_bootstrap")
    if not isinstance(boot, Mapping):
        raise SystemSelectionError(f"{arm} missing INCART bootstrap")
    for key, expected in (("scope", "INCART"), ("left", arm), ("right", control)):
        if boot.get(key, expected if arm == "P2" else None) != expected:
            raise SystemSelectionError(f"{arm} INCART {key} mismatch")
    n = boot.get("n_units", 1 if arm == "P2" else None)
    if type(n) is not int or n < 1:
        raise SystemSelectionError(f"{arm} INCART patient count invalid")
    delta = _finite(boot.get("difference", boot.get("point_estimate")), f"{arm} INCART difference")
    if "point_estimate" in boot and _finite(boot["point_estimate"], arm) != delta:
        raise SystemSelectionError(f"{arm} INCART difference and point_estimate disagree")
    low = _finite(boot.get("ci_low_2_5"), arm)
    high = _finite(boot.get("ci_high_97_5"), arm)
    if low > high:
        raise SystemSelectionError(f"{arm} INCART confidence interval is reversed")
    return delta, low, high


def _validate_phase4(result, transfer, phase1, phase2):
    rows = {r["id"]: r for r in phase1["outer"]["oof"]}
    if (not isinstance(result, Mapping) or result.get("schema") != PHASE4_SCHEMA
            or result.get("arm") != P4_ARM or result.get("cohort_n") != len(rows)):
        raise SystemSelectionError("P4-ROUTE schema, arm or cohort mismatch")
    metrics = result.get("per_id_metrics")
    for method in (P4_ARM, "P2", "B0"):
        values = metrics.get(method) if isinstance(metrics, Mapping) else None
        if not isinstance(values, Mapping) or values.keys() != rows.keys():
            raise SystemSelectionError(f"P4 {method} cohort mismatch")
        for sid, item in values.items():
            value = _finite(item.get("VUS-PR") if isinstance(item, Mapping) else None, sid)
            if method == P4_ARM:
                continue
            ref = (rows[sid]["B0_VUS-PR"] if method == "B0" else
                   phase2["per_id_metrics"]["P2"][sid]["VUS-PR"])
            if not math.isclose(value, ref, abs_tol=1e-12, rel_tol=1e-12):
                raise SystemSelectionError(f"P4 {method} baseline mismatch: {sid}")

    def contrast(key, right):
        row = result.get(key)
        if (not isinstance(row, Mapping) or row.get("left") != P4_ARM
                or row.get("right") != right or row.get("metric") != "VUS-PR"
                or not isinstance(row.get("strata"), Mapping) or set(row["strata"]) != set(STRATA)):
            raise SystemSelectionError(f"invalid P4 comparison: {key}")
        overall = _p3_summary(row.get("overall"), key)
        if row["overall"]["n_series"] != len(rows):
            raise SystemSelectionError(f"P4 {key} count mismatch")
        return overall, {k: _p3_summary(v, key + k) for k, v in row["strata"].items()}

    (delta, low, high), strata = contrast("primary_P4_minus_P2", "P2")
    base, by_group = contrast("secondary_P4_minus_B0", "B0")
    ucr = strata["UCR"]
    if high < 0 or ucr[2] < -0.05:
        decision = "P4_HARMFUL"
    elif (delta >= .02 and low > 0 and ucr[0] >= -.02 and ucr[1] > -.05
          and all(strata[k][0] >= -.03 for k in ("TSB-MULTI", "TSB-SINGLE"))):
        decision = "P4_EFFECTIVE"
    else:
        decision = "P4_POSITIVE_SMALL" if low > 0 else "P4_NO_GAIN"
    if result["primary_P4_minus_P2"].get("decision") != decision:
        raise SystemSelectionError("P4 decision inconsistent with registered thresholds")
    point, lo, hi = _transfer(transfer, P4_ARM)
    checks = {
        "P4_EFFECTIVE": decision == "P4_EFFECTIVE",
        "COMBINATION_EFFECTIVE_vs_B0": (base[0] >= .02 and base[1] > 0
                                        and all(v[0] >= -.03 for v in by_group.values())),
        "UCR_vs_B0_guard": by_group["UCR"][0] >= -.02 and by_group["UCR"][1] > -.05,
        "INCART_P4_minus_P2_guard": _passes(point),
    }
    return {**checks, "eligible": all(checks.values()), "p4_decision": decision,
            "incart_status": _status(point), "incart_point_estimate": point,
            "incart_ci95": [lo, hi]}


ROUTE_STRATEGIES = (
    "phase1_plus_phase3_readout",
    "phase1_plus_phase4_readout",
    "phase1_plus_phase2_readout",
    "phase1_eligible",
    "blocked",
)


def select_system(
    *,
    phase1_result: Mapping[str, Any],
    phase1_result_sha256: str,
    phase2_result: Mapping[str, Any],
    phase2_result_sha256: str,
    phase3_result: Mapping[str, Any],
    phase3_result_sha256: str,
    phase3_incart_transfer: Mapping[str, Any],
    phase3_incart_transfer_sha256: str,
    first_complete_dev_run: Mapping[str, Any],
    phase4_result: Mapping[str, Any] | None = None,
    phase4_result_sha256: str | None = None,
    phase4_incart_transfer: Mapping[str, Any] | None = None,
    phase4_incart_transfer_sha256: str | None = None,
) -> dict[str, Any]:
    """Select exactly one EDB system; absent or invalid inputs raise, never fall back."""
    phase1_sha = _sha(phase1_result_sha256, "Phase 1 result SHA")
    phase2_sha = _sha(phase2_result_sha256, "Phase 2 result SHA")
    phase3_sha = _sha(phase3_result_sha256, "Phase 3 result SHA")
    phase3_incart_sha = _sha(
        phase3_incart_transfer_sha256, "Phase 3 INCART transfer result SHA"
    )
    p1_decision, p1_combination = _validate_phase1(
        phase1_result, first_complete_dev_run
    )
    p2_effective, p2_evidence = _validate_phase2(phase2_result, phase1_result)
    p3_arm, p3_checks = _validate_phase3(
        phase3_result, phase3_incart_transfer, phase1_result, phase2_result
    )
    # A7 callers may carry P4 inside the SHA-bound Phase 3 envelope.
    if "phase4_result" in phase3_result:
        if phase4_result is not None or phase4_result_sha256 is not None:
            raise SystemSelectionError("duplicate P4 DEV sources")
        phase4_result = phase3_result["phase4_result"]
        phase4_result_sha256 = phase3_sha
    if phase4_result is None:
        raise SystemSelectionError("missing P4 DEV result")
    _sha(phase4_result_sha256, "P4 DEV SHA")
    if phase4_incart_transfer is not None or phase4_incart_transfer_sha256 is not None:
        _sha(phase4_incart_transfer_sha256, "P4 INCART SHA")
        if phase4_incart_transfer is None:
            raise SystemSelectionError("missing bound P4 INCART transfer")
    if isinstance(phase4_result, Mapping) and "incart_transfer" in phase4_result:
        if phase4_incart_transfer is not None:
            raise SystemSelectionError("duplicate P4 INCART sources")
        phase4_incart_transfer = phase4_result["incart_transfer"]
        phase4_incart_transfer_sha256 = phase4_result_sha256
    p4 = _validate_phase4(phase4_result, phase4_incart_transfer, phase1_result, phase2_result)
    p1_eligible = (
        first_complete_dev_run.get("classification")
        in {"POSITIVE_SMALL", "COMBINATION_EFFECTIVE"}
        and p1_combination != "B0"
    )

    route_results = {
        "phase1_plus_phase3_readout": (
            p3_arm is not None,
            "PHASE1_PLUS_P3_READOUT" if p3_arm is not None else None,
            f"{p3_arm}_FINAL" if p3_arm is not None else None,
        ),
        "phase1_plus_phase4_readout": (p4["eligible"], "PHASE1_PLUS_P4_READOUT", "P4-ROUTE_FINAL"),
        "phase1_plus_phase2_readout": (
            p2_effective,
            "PHASE1_PLUS_P2_READOUT",
            "P2_FINAL",
        ),
        "phase1_eligible": (p1_eligible, "PHASE1_FINAL", p1_combination),
        "blocked": (True, None, None),
    }
    for route in ROUTE_STRATEGIES:
        if route not in route_results:
            raise SystemSelectionError(f"registered route has no strategy: {route}")
        eligible, candidate_system, candidate_arm = route_results[route]
        if eligible:
            system = candidate_system
            phase1_component = p1_combination
            contrast_arm = candidate_arm
            status = "BLOCKED" if route == "blocked" else "SELECTED"
            break
    else:
        raise SystemSelectionError("no matching registered selection route")

    return {
        "schema_version": SCHEMA,
        "status": status,
        "route": route,
        "system_id": system,
        "contrast_arm": contrast_arm,
        "phase1_combination": phase1_component,
        "phase1_decision": p1_decision,
        "phase1_result_sha256": phase1_sha,
        "phase2_result_sha256": phase2_sha,
        "phase3_result_sha256": phase3_sha,
        "phase3_incart_transfer_sha256": phase3_incart_sha,
        "selected_p3_arm": p3_arm if route == "phase1_plus_phase3_readout" else None,
        "phase4_result_sha256": phase4_result_sha256,
        "phase4_incart_transfer_sha256": phase4_incart_transfer_sha256,
        "p4_route_guards": p4,
        "p3_route_guards": p3_checks,
        "p2_route_guards": p2_evidence,
        "p1_eligibility": {
            "first_complete_classification": first_complete_dev_run["classification"],
            "final_combination_not_b0": p1_combination != "B0",
            "eligible": p1_eligible,
        },
    }


def select_from_bytes(
    *,
    phase1_result: Mapping[str, Any],
    phase1_bytes: bytes,
    phase2_result: Mapping[str, Any],
    phase2_bytes: bytes,
    phase3_result: Mapping[str, Any],
    phase3_bytes: bytes,
    phase3_incart_transfer: Mapping[str, Any],
    phase3_incart_transfer_bytes: bytes,
    first_complete_dev_run: Mapping[str, Any],
    phase4_result: Mapping[str, Any] | None = None,
    phase4_bytes: bytes | None = None,
    phase4_incart_transfer: Mapping[str, Any] | None = None,
    phase4_incart_transfer_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Convenience wrapper binding exact source bytes to a selection receipt."""
    return select_system(
        phase1_result=phase1_result,
        phase1_result_sha256=hashlib.sha256(phase1_bytes).hexdigest(),
        phase2_result=phase2_result,
        phase2_result_sha256=hashlib.sha256(phase2_bytes).hexdigest(),
        phase3_result=phase3_result,
        phase3_result_sha256=hashlib.sha256(phase3_bytes).hexdigest(),
        phase3_incart_transfer=phase3_incart_transfer,
        phase3_incart_transfer_sha256=hashlib.sha256(
            phase3_incart_transfer_bytes
        ).hexdigest(),
        phase4_result=phase4_result,
        phase4_result_sha256=hashlib.sha256(phase4_bytes).hexdigest() if phase4_bytes is not None else None,
        phase4_incart_transfer=phase4_incart_transfer,
        phase4_incart_transfer_sha256=(hashlib.sha256(phase4_incart_transfer_bytes).hexdigest()
                                       if phase4_incart_transfer_bytes is not None else None),
        first_complete_dev_run=first_complete_dev_run,
    )
