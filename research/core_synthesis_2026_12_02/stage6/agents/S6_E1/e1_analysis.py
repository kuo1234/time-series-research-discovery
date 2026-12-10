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
    route_from_analyses,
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


W1BP_SUBSETS = ("primary", "seam_sensitivity", "all_applicable")


def render_ok(record: Mapping) -> bool:
    return all(v <= 0.50 for v in record["render_clipping_fractions"].values())


def in_subset(record: Mapping, subset: str) -> bool:
    """S6-A8 item 1: primary = render condition (period + pixel check hold for every
    scored record); seam_sensitivity = primary AND seam quality; all_applicable = all."""
    if subset == "all_applicable":
        return True
    if subset == "primary":
        return render_ok(record)
    if subset == "seam_sensitivity":
        return bool(render_ok(record) and record["quality_pass"])
    raise ValueError(subset)


def w1bp_estimand_rows(
    records: Sequence[Mapping], *, subset: str = "primary"
) -> dict[str, dict[str, float]]:
    """``group -> raw C_ctx', C_mask', difference`` (balanced contrast of raw cells)."""

    def contrast(cells: Mapping[str, float]) -> float:
        return float((cells["u0_c1"] - cells["u0_c0"] + cells["u1_c0"] - cells["u1_c1"]) / 2.0)

    rows = {}
    for record in records:
        if not in_subset(record, subset):
            continue
        c = contrast(record["raw_cells"])
        m = contrast(record["raw_masked_cells"])
        rows[str(record["group_id"])] = {
            "c_ctx": c,
            "c_ctx_mask": m,
            "c_ctx_minus_mask": c - m,
        }
    return rows


def _as_primary_view(records: Sequence[Mapping]) -> list[dict]:
    """Records for ``analyze_w1b`` with seam quality neutralised (so that its "primary"
    subset is exactly the S6-A8 primary: render condition only)."""
    return [{**dict(r), "quality_pass": True} for r in records]


def analyze_w1bp(
    records: Sequence[Mapping], *, replicates: int = BOOTSTRAP_REPLICATES
) -> dict:
    """W1b' analysis under S6-A8 item 1.

    ``primary``       period + pixel + render condition (13 groups in the frozen material);
    ``all_applicable``everything scored (sensitivity);
    ``seam_sensitivity`` primary AND seam quality (7 groups; pre-registered sensitivity);
    ``seam_sign_check`` whether the 7-group point estimates of C_ctx' and
    C_ctx' - C_ctx'_mask have the same sign as the 13-group ones.
    """
    base = analyze_w1b(_as_primary_view(records), replicates=replicates)
    seam_flag = {str(r["group_id"]): bool(r["quality_pass"]) for r in records}
    for subset in ("primary", "all_applicable"):
        for row in base[subset]["groups"]:
            row["seam_quality_pass"] = seam_flag[row["group_id"]]
            row["quality_pass"] = seam_flag[row["group_id"]]
    seam_records = [r for r in records if in_subset(r, "seam_sensitivity")]
    seam = (
        analyze_w1b(_as_primary_view(seam_records), replicates=replicates)
        if seam_records
        else None
    )
    base["contract"].update(
        {
            "probe": "W1b' (S6-A6 item 2, S6-A8 item 1)",
            "target_zone": [104, 136],
            "primary_subset": "period contract + W0 pixel check (columns 6-8, all rows) + "
            "render condition (all four unmasked cells <=50% outside ylim)",
            "seam_quality": "covariate (jump <= 2 x q95 |first difference|); its pass subset "
            "is the pre-registered sensitivity analysis",
            "sensitivity_subset": "all scored (period contract + pixel check) groups",
        }
    )
    base["seam_quality_pass_groups"] = int(sum(seam_flag.values()))
    base["quality_pass_groups"] = base["seam_quality_pass_groups"]
    base["primary_quality_pass_groups"] = base["primary"]["n_groups"]
    base["rendering_excluded_from_primary_groups"] = int(
        sum(1 for r in records if not render_ok(r))
    )
    base["seam_sensitivity"] = seam
    checks = {}
    for name in ("c_ctx", "c_ctx_minus_mask"):
        e13 = base["primary"]["estimates"][name]["estimate"] if base["primary"]["n_groups"] else None
        e7 = seam["primary"]["estimates"][name]["estimate"] if seam else None
        checks[name] = {
            "estimate_primary": e13,
            "estimate_seam_subset": e7,
            "same_sign": (
                None
                if e13 is None or e7 is None
                else bool(e13 != 0 and e7 != 0 and np.sign(e13) == np.sign(e7))
            ),
        }
    base["seam_sign_check"] = {
        "n_primary": base["primary"]["n_groups"],
        "n_seam_subset": 0 if seam is None else seam["primary"]["n_groups"],
        "estimates": checks,
        "all_same_sign": bool(all(c["same_sign"] is True for c in checks.values())),
    }
    return base


def route_w1bp(w1a: Mapping, w1bp: Mapping) -> dict:
    """Q route with the S6-A8 item 1 condition for the complete W2-Q.

    ``route_from_analyses`` applies the original rule (Holm-before intersection test on
    q1, q2', q3' with the 13-group primary).  S6-A8 adds: the 7-group seam-quality
    subset's two point estimates must have the same sign as the 13-group ones, else a
    FULL_W2_Q outcome is downgraded to a narrow anti-halo pilot.
    """
    if w1bp["primary"]["n_groups"] == 0:
        return {"status": "W1BP_NOT_ESTIMABLE"}
    route = route_from_analyses(w1a, w1bp)
    q = route["routing"]["Q"]
    full_original = q["decision"] == "FULL_W2_Q"
    agrees = w1bp["seam_sign_check"]["all_same_sign"]
    q["decision_original_rule"] = q["decision"]
    if full_original and not agrees:
        q["decision"] = (
            "NARROW_ANTI_HALO_W2_Q_SEAM_SENSITIVITY_SIGN_DISAGREES"
            if w1bp["seam_sensitivity"] is not None
            else "NARROW_ANTI_HALO_W2_Q_SEAM_SENSITIVITY_NOT_ESTIMABLE"
        )
    q["s6_a8_seam_sign_check_passed"] = bool(agrees)
    q["s6_a8_full_w2q_conditions"] = {
        "q1_q2prime_q3prime_intersection_established_original_rule": bool(full_original),
        "seam_subset_same_sign": bool(agrees),
    }
    return route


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
    calibration_w1bp: Mapping,
    std_calibration: Mapping | None,
    std_calibration_w1bp: Mapping | None,
    preregistered_route: bool = False,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> dict:
    """Per-(variant,contract) E1 report.

    W1a z uses ``calibration`` (anchors read out on [105,135)); W1b' z uses
    ``calibration_w1bp`` (anchors on [104,136), S6-A8 item 6).  ``z_std`` divides by the
    standard-CLIP scale of the same contract and zone."""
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
        "epsilon_m_w1bp": float(calibration_w1bp["epsilon_m"]),
        "low_iqr_group_count_w1bp": int(calibration_w1bp["low_iqr_group_count"]),
    }
    if w1bp_records:
        w1bp = analyze_w1bp(w1bp_records, replicates=replicates)
        result["w1bp"] = w1bp
        result["summary_w1bp"] = {
            subset: summarize_rows(
                w1bp_estimand_rows(w1bp_records, subset=subset),
                W1BP_ESTIMANDS,
                calibration_w1bp,
                std_calibration_w1bp,
                replicates=replicates,
            )
            for subset in W1BP_SUBSETS
        }
        result["seam_covariate"] = seam_covariate_description(w1bp_records, calibration_w1bp)
        route = route_w1bp(w1a, w1bp)
        route["preregistered_route"] = bool(preregistered_route)
        route["note"] = (
            "S6-A8 routing: preregistered for variant a / pipeline contract only; "
            "other cells are descriptive"
        )
        result["routing"] = route
    else:
        result["w1bp"] = None
        result["summary_w1bp"] = None
        result["routing"] = {"status": "W1BP_NOT_ESTIMABLE"}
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
    pairs = [("b", "a"), ("c", "a"), ("d", "a"), ("e", "a"), ("f", "a"), ("e", "d")]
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
    if all(v in rows_by_variant for v in "adef"):
        # affinity effect given residual+FFN kept (f-a) vs removed (e-d), and their difference
        common = sorted(set.intersection(*(set(rows_by_variant[v]) for v in "adef")))
        inter = {
            g: {
                e: (rows_by_variant["e"][g][e] - rows_by_variant["d"][g][e])
                - (rows_by_variant["f"][g][e] - rows_by_variant["a"][g][e])
                for e in estimands
            }
            for g in common
            if all(e in rows_by_variant[v][g] for v in "adef" for e in estimands)
        }
        out["affinity_x_removal_interaction"] = summarize_rows(
            inter,
            estimands,
            calibrations["a"],
            std_calibration,
            seed=seed + 2000,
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
    """S6-A8 item 1: seam quality as a covariate.  Per subset: rank correlations of
    C_ctx' (own z scale) with the balanced seam-jump / seam-detector contrasts, and the
    mean C_ctx' of groups that pass vs fail the seam contract.  Descriptive only."""
    def contrast(values: Mapping[str, float]) -> float:
        return (values["u0_c1"] - values["u0_c0"] + values["u1_c0"] - values["u1_c1"]) / 2.0

    out = {}
    for subset in ("primary", "all_applicable"):
        c_ctx, jump, knn_left, knn_right, amp_left, amp_right, seam_pass = (
            [], [], [], [], [], [], [],
        )
        for record in sorted(w1bp_records, key=lambda r: str(r["group_id"])):
            if not in_subset(record, subset):
                continue
            scale = scale_of(calibration, record["group_id"])
            c_ctx.append(contrast(record["raw_cells"]) / scale)
            seam_pass.append(bool(record["quality_pass"]))
            jump.append(contrast({k: v["total_jump"] for k, v in record["seam_jumps"].items()}))
            knn_left.append(contrast(record["local_cells"]["seam_left_raw_patch_knn"]))
            knn_right.append(contrast(record["local_cells"]["seam_right_raw_patch_knn"]))
            amp_left.append(contrast(record["local_cells"]["seam_left_amplitude"]))
            amp_right.append(contrast(record["local_cells"]["seam_right_amplitude"]))
        arr = np.asarray(c_ctx, dtype=np.float64)
        flag = np.asarray(seam_pass, dtype=bool)
        out[subset] = {
            "n_groups": len(c_ctx),
            "n_seam_pass": int(flag.sum()),
            "mean_c_ctx_seam_pass": float(arr[flag].mean()) if flag.any() else None,
            "mean_c_ctx_seam_fail": float(arr[~flag].mean()) if (~flag).any() else None,
            "spearman_c_ctx_vs_balanced_total_jump": spearman(c_ctx, jump),
            "spearman_c_ctx_vs_seam_left_knn_contrast": spearman(c_ctx, knn_left),
            "spearman_c_ctx_vs_seam_right_knn_contrast": spearman(c_ctx, knn_right),
            "spearman_c_ctx_vs_seam_left_amplitude_contrast": spearman(c_ctx, amp_left),
            "spearman_c_ctx_vs_seam_right_amplitude_contrast": spearman(c_ctx, amp_right),
            "note": "descriptive; no inference",
        }
    return out


# --------------------------------------------------------------------------- key-block
KB_ESTIMANDS = ("normal_dq", "weak_dq", "normal_dr", "weak_dr", "weak_df_minus_r1")


def mean_rows(
    rows_list: Sequence[Mapping[str, Mapping[str, float]]]
) -> dict[str, dict[str, float]]:
    """Per-group mean of the estimands over several row tables (control-set average)."""
    groups = sorted(set.intersection(*(set(rows) for rows in rows_list)))
    return {
        g: {
            e: float(np.mean([rows[g][e] for rows in rows_list]))
            for e in rows_list[0][groups[0]]
        }
        for g in groups
    }


def specific_reduction(
    none_rows: Mapping[str, Mapping[str, float]],
    spike_rows: Mapping[str, Mapping[str, float]],
    control_rows: Sequence[Mapping[str, Mapping[str, float]]],
    *,
    estimands: Sequence[str] = KB_ESTIMANDS,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED + 9000,
) -> dict:
    """S6-A8 item 2/3 readings, raw-score scale (a ratio, so scale free).

    reduction(x)   = 1 - mean_g(blocked_x) / mean_g(none)
    specific       = reduction(spike keys) - mean_k reduction(control set k)
    Groups are resampled jointly (percentile 95% CI, descriptive).  Also reported:
    the K control-set point reductions, their min / max / mean / sd, and the raw means.
    Estimands whose unblocked mean is ~0 (normal_dr) give unstable ratios; the raw means
    are always reported next to them.
    """
    groups = sorted(set(none_rows) & set(spike_rows) & set.intersection(*(set(c) for c in control_rows)))
    out: dict = {"n_groups": len(groups), "n_control_sets": len(control_rows)}
    if not groups:
        return out
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(groups), size=(replicates, len(groups)))
    for estimand in estimands:
        if not all(estimand in rows[g] for rows in (none_rows, spike_rows, *control_rows) for g in groups):
            continue
        base = np.asarray([none_rows[g][estimand] for g in groups])
        spike = np.asarray([spike_rows[g][estimand] for g in groups])
        controls = np.stack(
            [np.asarray([rows[g][estimand] for g in groups]) for rows in control_rows]
        )  # [K,G]
        point_spike = None if base.mean() == 0 else 1.0 - spike.mean() / base.mean()
        point_controls = (
            None if base.mean() == 0 else (1.0 - controls.mean(axis=1) / base.mean())
        )
        den = base[index].mean(axis=1)
        valid = den != 0
        ci = lambda samples: (  # noqa: E731
            [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]
            if valid.mean() > 0.9
            else None
        )
        spike_red = 1.0 - spike[index].mean(axis=1)[valid] / den[valid]
        ctrl_red = np.stack(
            [1.0 - c[index].mean(axis=1)[valid] / den[valid] for c in controls]
        ).mean(axis=0)
        specific = spike_red - ctrl_red
        # raw (scale-free-of-ratio) differences, always reported (S6-A8 item 7)
        raw_spike_change = spike[index].mean(axis=1) - base[index].mean(axis=1)
        raw_ctrl_change = np.stack([c[index].mean(axis=1) for c in controls]).mean(axis=0) - base[
            index
        ].mean(axis=1)
        raw_specific = raw_ctrl_change - raw_spike_change  # >0: blocking F lowers the estimand more than controls
        qci = lambda samples: [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]  # noqa: E731
        out[estimand] = {
            "raw_difference": {
                "spike_minus_none": {
                    "point": float(spike.mean() - base.mean()),
                    "ci": qci(raw_spike_change),
                },
                "control_mean_minus_none": {
                    "point": float(controls.mean() - base.mean()),
                    "ci": qci(raw_ctrl_change),
                },
                "specific_raw_difference_control_minus_spike": {
                    "point": float(controls.mean() - spike.mean()),
                    "ci": qci(raw_specific),
                },
                "control_set_means_minus_none": [
                    float(x) for x in controls.mean(axis=1) - base.mean()
                ],
            },
            "mean_none": float(base.mean()),
            "mean_spike_blocked": float(spike.mean()),
            "mean_control_blocked_by_set": [float(x) for x in controls.mean(axis=1)],
            "reduction_spike": {
                "point": None if point_spike is None else float(point_spike),
                "ci": ci(spike_red),
            },
            "reduction_control_mean": {
                "point": None if point_controls is None else float(np.mean(point_controls)),
                "ci": ci(ctrl_red),
            },
            "specific_reduction": {
                "point": (
                    None
                    if point_spike is None
                    else float(point_spike - np.mean(point_controls))
                ),
                "ci": ci(specific),
            },
            "control_set_reductions": (
                None if point_controls is None else [float(x) for x in point_controls]
            ),
            "control_set_distribution": (
                None
                if point_controls is None
                else {
                    "min": float(np.min(point_controls)),
                    "max": float(np.max(point_controls)),
                    "mean": float(np.mean(point_controls)),
                    "sd": float(np.std(point_controls, ddof=1)) if len(point_controls) > 1 else None,
                }
            ),
        }
    return out


def key_block_version_report(
    none_rows: Mapping[str, Mapping[str, float]],
    spike_rows: Mapping[str, Mapping[str, float]],
    control_rows: Sequence[Mapping[str, Mapping[str, float]]],
    calibration: Mapping,
    *,
    estimands: Sequence[str] = KB_ESTIMANDS,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED + 8000,
) -> dict:
    """One (condition, query-only | symmetric) report: summaries under no block / spike
    block / control-set mean, their paired contrasts, and the specific reduction."""
    control_mean = mean_rows(control_rows) if control_rows else None
    out = {
        "summary": {
            "none": summarize_rows(none_rows, estimands, calibration, None, seed=seed, replicates=replicates),
            "spike": summarize_rows(spike_rows, estimands, calibration, None, seed=seed + 10, replicates=replicates),
        },
        "paired": {
            "spike-none": _paired(spike_rows, none_rows, estimands, calibration, None, seed=seed + 100, replicates=replicates),
        },
    }
    if control_mean is not None:
        out["summary"]["control_mean"] = summarize_rows(
            control_mean, estimands, calibration, None, seed=seed + 20, replicates=replicates
        )
        out["paired"]["control_mean-none"] = _paired(
            control_mean, none_rows, estimands, calibration, None, seed=seed + 200, replicates=replicates
        )
        out["paired"]["spike-control_mean"] = _paired(
            spike_rows, control_mean, estimands, calibration, None, seed=seed + 300, replicates=replicates
        )
        sr = specific_reduction(
            none_rows, spike_rows, control_rows, estimands=estimands,
            replicates=replicates, seed=seed + 5000,
        )
        apply_ratio_gate(sr, out["summary"]["none"])
        out["specific_reduction"] = sr
    return out


GATED_DQ = ("normal_dq", "weak_dq")


def apply_ratio_gate(specific: dict, none_summary: Mapping) -> dict:
    """S6-A8 item 7: interpret a reduction ratio only if the UNBLOCKED Delta_Q of this
    backbone and target type has a group-level bootstrap CI whose lower bound is > 0
    (raw scale, 10,000 replicates, the ``summary.none`` estimate).  Otherwise the ratio is
    marked ``not_interpreted`` and only the raw differences are to be read.
    Estimands other than Delta_Q (Delta_R, DF-R1) are not named by S6-A8.7; for them the
    same logic is applied with 'CI excludes 0' (either sign) and labelled as an extension.
    """
    for estimand, entry in specific.items():
        if not isinstance(entry, dict) or "reduction_spike" not in entry:
            continue
        ci = none_summary[estimand]["raw"]["ci"]
        if estimand in GATED_DQ:
            passed = bool(ci[0] > 0)
            rule = "A8.7: unblocked Delta_Q raw 95% CI lower bound > 0"
        else:
            passed = bool(ci[0] > 0 or ci[1] < 0)
            rule = "extension (not in A8.7): unblocked raw 95% CI excludes 0"
        entry["ratio_interpretation"] = {
            "status": "interpreted" if passed else "not_interpreted",
            "rule": rule,
            "unblocked_raw_ci": [float(ci[0]), float(ci[1])],
        }
    return specific


__all__ = [
    "SCALES",
    "W1A_ESTIMANDS",
    "W1BP_ESTIMANDS",
    "analyze_variant",
    "KB_ESTIMANDS",
    "W1BP_SUBSETS",
    "analyze_w1bp",
    "apply_ratio_gate",
    "in_subset",
    "key_block_version_report",
    "mean_rows",
    "render_ok",
    "route_w1bp",
    "specific_reduction",
    "paired_variant_contrasts",
    "scale_of",
    "seam_covariate_description",
    "spearman",
    "summarize_rows",
    "w1a_estimand_rows",
    "w1bp_estimand_rows",
]
