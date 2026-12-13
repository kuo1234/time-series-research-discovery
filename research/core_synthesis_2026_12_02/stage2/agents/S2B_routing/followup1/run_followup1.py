#!/usr/bin/env python3
"""Zero-encode follow-up: oracle scale decomposition and frozen score rules."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
import s2_harness as h  # noqa: E402

OUT = HERE
BASES = h.BASES
BOOT_N = h.BOOT_N
BOOT_SEED = h.BOOT_SEED
RULES = ("SEGPRESERVE", "SCALE_SAFE_VIEWEX", "OR_VIEWEX")
MASKS = ("DET_TRIM", "CP_SEGMENT")
BRANCHES = ("TILE", "NUM")
NEW_METHODS = tuple(
    f"{rule}_{mask}_{branch}"
    for rule in RULES for mask in MASKS for branch in BRANCHES
)
CONTROL_METHODS = (
    "BASE_LMP", "BASE_P", "TILE_P", "JOINT_P", "NUM_knn1_m4",
    "ZFUSE", "ZFUSE_NUM", "VIEW_EXCLUDE_DET_TRIM_NUM",
    "VIEW_EXCLUDE_CP_SEGMENT_NUM", "VIEW_EXCLUDE_RAW0_DET_TRIM_NUM",
    "VIEW_EXCLUDE_RAW0_CP_SEGMENT_PM32_NUM",
)
ORACLE_METHODS = (
    "ORACLE_CT_OLDCONTRACT", "ORACLE_CT_OLDCONTRACT_NUM",
    "ORACLE_GOLD", "ORACLE_GOLD_NUM",
    "ORACLE_CT_CP_SEGPRESERVE_TILE", "ORACLE_CT_CP_SEGPRESERVE_NUM",
    "ORACLE_GOLD_SEGPRESERVE_TILE", "ORACLE_GOLD_SEGPRESERVE_NUM",
    "ORACLE_REPAIR_SAME_MASK_SAFE_DET_NUM",
    "ORACLE_REPAIR_GOLD_MASK_SAFE_NUM",
)
METHODS = CONTROL_METHODS + NEW_METHODS + ORACLE_METHODS
WS_MATCH_METRICS = (
    "weak_recall_1pct", "strong_coverage_1pct",
    "shift128_inner64_coverage_1pct",
)


def sha_file(path: Path) -> str:
    dig = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            dig.update(block)
    return dig.hexdigest()


def scale_stats(x: np.ndarray) -> tuple[float, float]:
    med = float(np.median(x))
    mad = float(1.4826 * np.median(np.abs(x - med)))
    scale = mad if mad > 1e-12 else float(np.std(x) + 1e-12)
    return med, scale


def rz_with_stats(x: np.ndarray, med: float, scale: float) -> np.ndarray:
    return (np.asarray(x, dtype=float) - med) / scale


def route_candidate(
    inputs: dict, rule: str, mask_rule: str, branch: str
) -> tuple[np.ndarray, dict]:
    """Frozen, label-free candidate; inputs are the parent's strict whitelist."""
    local_key = branch.lower()
    local_score = inputs[local_key]
    mask, details = h.make_mask(mask_rule, inputs, local_key)
    expanded = h.local.expand_points(mask, 16)
    reachable = h.context_reachable(expanded)
    view_lmp = h.view_excluded_lmp(inputs, mask, local_score)
    zlocal = h.h.robust_z(local_score)
    if rule == "SEGPRESERVE":
        score = h.zfuse(view_lmp, local_score)
        score[mask] = np.maximum(
            score[mask], h.h.robust_z(inputs["lmp"])[mask]
        )
        scale_diag = {}
    elif rule == "SCALE_SAFE_VIEWEX":
        safe = ~(mask | reachable)
        fallback = not bool(safe.sum() >= 240)
        if fallback:
            med, scale = scale_stats(view_lmp)
        else:
            med, scale = scale_stats(inputs["lmp"][safe])
        if not np.isfinite(scale) or scale <= 1e-12:
            med, scale = scale_stats(view_lmp)
            fallback = True
        zlmp = rz_with_stats(view_lmp, med, scale)
        score = 0.5 * (zlmp + zlocal)
        scale_diag = {
            "safe_points": int(safe.sum()),
            "safe_scale_fallback": fallback,
            "safe_lmp_median": med,
            "safe_lmp_scaled_mad": scale,
        }
    elif rule == "OR_VIEWEX":
        score = np.maximum(h.h.robust_z(view_lmp), zlocal)
        scale_diag = {}
    else:
        raise ValueError(rule)
    diag = {
        "mask": mask.copy(),
        "triggered": bool(mask.any()),
        "gate_triggered": bool(details.get("gate_triggered", False)),
        "need_forward_views": h.views_for_mask(mask, 16),
        "routed_points": int((~mask & reachable).sum()),
        "context_points": int(reachable.sum()),
        "mask_rule": mask_rule,
        "fusion_rule": rule,
        "local_branch": branch,
        **details,
        **scale_diag,
    }
    return score, diag


def cond_inputs(item: dict, threshold: dict) -> dict:
    # Same whitelist as Stage 2; no condition identity/type, labels, or c-tilde.
    return {
        "lmp_views": item["lmp_views"], "lmp": item["lmp"],
        "tile": item["tile"], "num": item["num"], "raw": item["raw"],
        "thresholds": threshold,
    }


def zfuse(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return 0.5 * (h.h.robust_z(left) + h.h.robust_z(right))


def make_scores(items: dict, labels: dict, thresholds: dict):
    scores = {}
    diagnostics = {}
    bound = {
        (mask_rule, branch): h.make_candidate(mask_rule, branch, "VIEW")
        for mask_rule in MASKS for branch in BRANCHES
    }
    # Construct each new function once and apply identically to all conditions.
    for rule in RULES:
        for mask_rule in MASKS:
            for branch in BRANCHES:
                name = f"{rule}_{mask_rule}_{branch}"
                bound[(rule, mask_rule, branch)] = (
                    lambda x, r=rule, m=mask_rule, b=branch:
                    route_candidate(x, r, m, b)
                )

    for (base, cond), item in items.items():
        inp = cond_inputs(item, thresholds[base])
        lmp, tile, num = item["lmp"], item["tile"], item["num"]
        branch_scores = {
            "BASE_LMP": lmp,
            "BASE_P": item["basep"],
            "TILE_P": tile,
            "JOINT_P": item["joint"],
            "NUM_knn1_m4": num,
            "ZFUSE": zfuse(lmp, tile),
            "ZFUSE_NUM": zfuse(lmp, num),
        }
        for method, y in branch_scores.items():
            scores[(base, cond, method)] = np.asarray(y, dtype=float).copy()

        for mask_rule, branch in ((m, b) for m in MASKS for b in BRANCHES):
            y, d = bound[(mask_rule, branch)](inp)
            name = f"VIEW_EXCLUDE_{mask_rule}_{branch}"
            scores[(base, cond, name)] = y
            if name in ("VIEW_EXCLUDE_DET_TRIM_NUM", "VIEW_EXCLUDE_CP_SEGMENT_NUM"):
                diagnostics[(base, cond, name)] = d

        raw0_det, raw0_det_diag = h.make_candidate(
            "DET_TRIM", "NUM", "VIEW_RAW0"
        )(inp)
        scores[(base, cond, "VIEW_EXCLUDE_RAW0_DET_TRIM_NUM")] = raw0_det
        diagnostics[(base, cond, "VIEW_EXCLUDE_RAW0_DET_TRIM_NUM")] = raw0_det_diag
        raw0_cp, raw0_cp_diag = h.make_candidate(
            "CP_SEGMENT_PM32", "NUM", "VIEW_RAW0"
        )(inp)
        scores[(base, cond, "VIEW_EXCLUDE_RAW0_CP_SEGMENT_PM32_NUM")] = raw0_cp
        diagnostics[(base, cond, "VIEW_EXCLUDE_RAW0_CP_SEGMENT_PM32_NUM")] = raw0_cp_diag

        for rule in RULES:
            for mask_rule in MASKS:
                for branch in BRANCHES:
                    name = f"{rule}_{mask_rule}_{branch}"
                    y, d = bound[(rule, mask_rule, branch)](inp)
                    scores[(base, cond, name)] = y
                    diagnostics[(base, cond, name)] = d

        # ORACLE_CT_OLDCONTRACT exactly reproduces H3's NUM DET_TRIM repair
        # branch on S/WS; no-c-tilde conditions remain the unmodified fusion.
        if cond.startswith(("S|", "WS|")):
            lb = labels[(base, cond)]
            strong = h.h.span(lb, "strong")
            assert strong is not None and item["ctilde_lmp"] is not None
            gold_mask = h.event_zone(strong, 8)
            det_mask, _det_details = h.make_mask("DET_TRIM", inp, "num")
            trim_mask, trim_diag = h.make_mask("DET_TRIM", inp, "num")
            ct_lmp = lmp.copy()
            if trim_diag["gate_triggered"]:
                ct_lmp[~trim_mask] = item["ctilde_lmp"][~trim_mask]
            scores[(base, cond, "ORACLE_CT_OLDCONTRACT")] = zfuse(
                ct_lmp, tile
            )
            scores[(base, cond, "ORACLE_CT_OLDCONTRACT_NUM")] = zfuse(
                ct_lmp, num
            )
            gold_lmp = lmp.copy()
            gold_lmp[~gold_mask] = item["ctilde_lmp"][~gold_mask]
            scores[(base, cond, "ORACLE_GOLD")] = zfuse(gold_lmp, tile)
            scores[(base, cond, "ORACLE_GOLD_NUM")] = zfuse(gold_lmp, num)

            # Matched counterfactual for the selected zero-encode candidate:
            # keep its scale-safe VIEW_EXCLUDE fusion and freeze the scale
            # estimated by that candidate, then substitute c-tilde only
            # outside the same detector mask (or outside a gold mask).
            # The second counterfactual isolates mask-recall headroom.
            det_expanded = h.local.expand_points(det_mask, 16)
            det_reachable = h.context_reachable(det_expanded)
            det_safe = ~(det_mask | det_reachable)
            det_view_lmp = h.view_excluded_lmp(inp, det_mask, num)
            if det_safe.sum() >= 240:
                repair_med, repair_scale = scale_stats(lmp[det_safe])
            else:
                repair_med, repair_scale = scale_stats(det_view_lmp)
            if repair_scale <= 1e-12 or not np.isfinite(repair_scale):
                repair_med, repair_scale = scale_stats(det_view_lmp)
            for mask_name, repair_mask, method in (
                ("DET_TRIM", det_mask, "ORACLE_REPAIR_SAME_MASK_SAFE_DET_NUM"),
                ("GOLD", gold_mask, "ORACLE_REPAIR_GOLD_MASK_SAFE_NUM"),
            ):
                repaired = lmp.copy()
                repaired[~repair_mask] = item["ctilde_lmp"][~repair_mask]
                repaired_lmp_z = rz_with_stats(repaired, repair_med, repair_scale)
                scores[(base, cond, method)] = 0.5 * (
                    repaired_lmp_z + h.h.robust_z(num)
                )

            cp_mask, cp_diag = h.make_mask("CP_SEGMENT", inp, "num")
            cp_ct = lmp.copy()
            if cp_diag["gate_triggered"]:
                cp_ct[~cp_mask] = item["ctilde_lmp"][~cp_mask]
            # Same-mask oracle keeps the same CP mask and SEGPRESERVE score
            # rule, changing only the score outside the mask to c-tilde.
            for branch in BRANCHES:
                local_score = item[branch.lower()]
                cp_branch = cp_ct.copy()
                cp_branch[cp_mask] = lmp[cp_mask]
                cp_view = cp_branch.copy()
                y_cp = zfuse(cp_view, local_score)
                y_cp[cp_mask] = np.maximum(
                    y_cp[cp_mask], h.h.robust_z(lmp)[cp_mask]
                )
                scores[(
                    base, cond, f"ORACLE_CT_CP_SEGPRESERVE_{branch}"
                )] = y_cp

            # Gold-mask counterpart with the same SEGPRESERVE fusion.
            for branch in BRANCHES:
                local_score = item[branch.lower()]
                gold_branch = lmp.copy()
                gold_branch[~gold_mask] = item["ctilde_lmp"][~gold_mask]
                y_gold = zfuse(gold_branch, local_score)
                y_gold[gold_mask] = np.maximum(
                    y_gold[gold_mask], h.h.robust_z(lmp)[gold_mask]
                )
                scores[(
                    base, cond, f"ORACLE_GOLD_SEGPRESERVE_{branch}"
                )] = y_gold
        else:
            for name in (
                "ORACLE_CT_OLDCONTRACT", "ORACLE_CT_OLDCONTRACT_NUM",
                "ORACLE_GOLD", "ORACLE_GOLD_NUM",
                "ORACLE_CT_CP_SEGPRESERVE_TILE",
                "ORACLE_CT_CP_SEGPRESERVE_NUM",
                "ORACLE_GOLD_SEGPRESERVE_TILE",
                "ORACLE_GOLD_SEGPRESERVE_NUM",
                "ORACLE_REPAIR_SAME_MASK_SAFE_DET_NUM",
                "ORACLE_REPAIR_GOLD_MASK_SAFE_NUM",
            ):
                base_method = "ZFUSE_NUM" if name.endswith("_NUM") else "ZFUSE"
                scores[(base, cond, name)] = scores[(base, cond, base_method)].copy()
    return scores, diagnostics


def frozen_2x2_scores(items: dict, labels: dict) -> tuple[dict, dict]:
    """Oracle-only factors: preserve inside gold mask × freeze/recompute MAD."""
    scores = {}
    details = {}
    cells = (
        ("PRESERVE", "FROZEN"), ("PRESERVE", "RECOMPUTED"),
        ("NO_PRESERVE", "FROZEN"), ("NO_PRESERVE", "RECOMPUTED"),
    )
    for (base, cond), item in items.items():
        is_event = cond.startswith(("S|", "WS|"))
        if is_event:
            ctilde = item["ctilde_lmp"]
            strong = h.h.span(labels[(base, cond)], "strong")
            assert ctilde is not None and strong is not None
            mask = h.event_zone(strong, 8)
        for branch in BRANCHES:
            local_score = item[branch.lower()]
            for preserve, scale_mode in cells:
                name = f"ORACLE_2X2_{preserve}_{scale_mode}_{branch}"
                if not is_event:
                    score = zfuse(item["lmp"], local_score)
                    stats = scale_stats(item["lmp"])
                else:
                    patched = item["lmp"].copy()
                    if preserve == "PRESERVE":
                        patched[~mask] = ctilde[~mask]
                    else:
                        patched[:] = ctilde
                    if scale_mode == "FROZEN":
                        med, scale = scale_stats(item["lmp"])
                        zlmp = rz_with_stats(patched, med, scale)
                    else:
                        med, scale = scale_stats(patched)
                        zlmp = rz_with_stats(patched, med, scale)
                    score = 0.5 * (zlmp + h.h.robust_z(local_score))
                    stats = (med, scale)
                scores[(base, cond, name)] = score
                if is_event:
                    details[(base, cond, name)] = {
                        "base": base, "cond": cond, "group": h.group_for(cond),
                        "position": h.position_for(cond), "branch": branch,
                        "preserve": preserve, "scale_mode": scale_mode,
                        "lmp_median_used": float(stats[0]),
                        "lmp_scaled_mad_used": float(stats[1]),
                        "mask_points": int(mask.sum()),
                    }
    return scores, details


def mad_ratios(items: dict, labels: dict) -> pd.DataFrame:
    rows = []
    for (base, cond), item in items.items():
        if not cond.startswith(("S|", "WS|")):
            continue
        strong = h.h.span(labels[(base, cond)], "strong")
        assert strong is not None and item["ctilde_lmp"] is not None
        gold = h.event_zone(strong, 8)
        patched = item["lmp"].copy()
        patched[~gold] = item["ctilde_lmp"][~gold]
        med_c, mad_c = scale_stats(item["lmp"])
        med_ct, mad_ct = scale_stats(patched)
        rows.append({
            "base": base, "cond": cond, "group": h.group_for(cond),
            "position": h.position_for(cond),
            "mad_original_lmp": mad_c, "mad_gold_patched_lmp": mad_ct,
            "mad_ratio_original_over_patched": mad_c / max(mad_ct, 1e-12),
            "median_original_lmp": med_c, "median_gold_patched_lmp": med_ct,
        })
    return pd.DataFrame(rows)


def bootstrap_ci(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(BOOT_SEED)
    ix = rng.integers(0, len(x), size=(BOOT_N, len(x)))
    v = x[ix].mean(axis=1)
    return float(np.quantile(v, .025)), float(np.quantile(v, .975))


def paired_table(metrics: pd.DataFrame, controls: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    targets = tuple(NEW_METHODS) + tuple(ORACLE_METHODS) + (
        "VIEW_EXCLUDE_DET_TRIM_NUM", "VIEW_EXCLUDE_CP_SEGMENT_NUM",
    )
    for group, sub in h.group_masks(metrics):
        for method in targets:
            for control in controls:
                for metric in sorted(sub.metric.unique()):
                    a = sub[(sub.method == method) & (sub.metric == metric)]
                    b = sub[(sub.method == control) & (sub.metric == metric)]
                    if a.empty or b.empty:
                        continue
                    av = a.groupby("base").value.mean()
                    bv = b.groupby("base").value.mean()
                    pair = pd.concat([av.rename("a"), bv.rename("b")], axis=1).dropna()
                    if len(pair) < 2:
                        continue
                    d = (pair.a - pair.b).to_numpy()
                    lo, hi = bootstrap_ci(d)
                    rows.append({
                        "group": group, "method": method, "control": control,
                        "metric": metric, "mean_diff": float(d.mean()),
                        "ci95_lo": lo, "ci95_hi": hi,
                        "n_pos": int((d > 0).sum()),
                        "n_neg": int((d < 0).sum()), "n_base": len(d),
                    })
    return pd.DataFrame(rows)


def factor_decomposition(
    cond_metrics: pd.DataFrame, branch: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    methods = {
        ("PRESERVE", "FROZEN"): f"ORACLE_2X2_PRESERVE_FROZEN_{branch}",
        ("PRESERVE", "RECOMPUTED"): f"ORACLE_2X2_PRESERVE_RECOMPUTED_{branch}",
        ("NO_PRESERVE", "FROZEN"): f"ORACLE_2X2_NO_PRESERVE_FROZEN_{branch}",
        ("NO_PRESERVE", "RECOMPUTED"): f"ORACLE_2X2_NO_PRESERVE_RECOMPUTED_{branch}",
    }
    for group in ("S", "WS"):
        for metric in (
            "strong_coverage_1pct", "shift128_inner64_coverage_1pct",
            "far_point_1pct", "vus_pr", "weak_local_ap",
        ):
            values = {}
            base_matrices = {}
            for cell, method in methods.items():
                sub = cond_metrics[
                    (cond_metrics.group == group)
                    & (cond_metrics.method == method)
                    & (cond_metrics.metric == metric)
                ]
                if sub.empty:
                    continue
                bmean = sub.groupby("base").value.mean()
                values[cell] = float(bmean.mean())
                base_matrices[cell] = bmean
            if len(values) != 4:
                continue
            y00 = values[("NO_PRESERVE", "FROZEN")]
            y10 = values[("PRESERVE", "FROZEN")]
            y01 = values[("NO_PRESERVE", "RECOMPUTED")]
            y11 = values[("PRESERVE", "RECOMPUTED")]
            preserve_main = 0.5 * ((y10 - y00) + (y11 - y01))
            scale_main = 0.5 * ((y01 - y00) + (y11 - y10))
            interaction = y11 - y10 - y01 + y00
            total = y11 - y00
            # Bootstrap paired base-level Shapley contributions.
            bases = sorted(set.intersection(*[
                set(v.index) for v in base_matrices.values()
            ]))
            pa, pb = [], []
            for base in bases:
                b00 = base_matrices[("NO_PRESERVE", "FROZEN")].loc[base]
                b10 = base_matrices[("PRESERVE", "FROZEN")].loc[base]
                b01 = base_matrices[("NO_PRESERVE", "RECOMPUTED")].loc[base]
                b11 = base_matrices[("PRESERVE", "RECOMPUTED")].loc[base]
                pa.append(.5 * ((b10 - b00) + (b11 - b01)))
                pb.append(.5 * ((b01 - b00) + (b11 - b10)))
            pa, pb = np.asarray(pa), np.asarray(pb)
            pa_lo, pa_hi = bootstrap_ci(pa)
            pb_lo, pb_hi = bootstrap_ci(pb)
            rows.append({
                "group": group, "branch": branch, "metric": metric,
                "no_preserve_frozen": y00, "preserve_frozen": y10,
                "no_preserve_recomputed": y01, "preserve_recomputed": y11,
                "preserve_factor_shapley": preserve_main,
                "preserve_factor_ci95_lo": pa_lo,
                "preserve_factor_ci95_hi": pa_hi,
                "scale_recompute_factor_shapley": scale_main,
                "scale_factor_ci95_lo": pb_lo,
                "scale_factor_ci95_hi": pb_hi,
                "interaction": interaction, "total_y11_minus_y00": total,
                "preserve_fraction_of_total": (
                    preserve_main / total if abs(total) > 1e-12 else np.nan
                ),
                "scale_fraction_of_total": (
                    scale_main / total if abs(total) > 1e-12 else np.nan
                ),
                "n_base": len(bases),
            })
    absolute_rows = []
    for (group, method), sub in cond_metrics[
        cond_metrics.method.isin(methods.values())
    ].groupby(["group", "method"], sort=True):
        for metric, ms in sub.groupby("metric", sort=True):
            v = ms.groupby("base").value.mean().to_numpy(float)
            lo, hi = bootstrap_ci(v)
            absolute_rows.append({
                "group": group, "branch": branch, "method": method,
                "metric": metric, "mean": float(v.mean()),
                "ci95_lo": lo, "ci95_hi": hi, "n_base": len(v),
            })
    return pd.DataFrame(rows), pd.DataFrame(absolute_rows)


def matched_fp(
    scores: dict, labels: dict, legal_taus: dict, methods: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tune each held-base threshold on WS labelled exterior points to ZFUSE_NUM FAR."""
    target_rows = []
    condition_rows = []
    for held in BASES:
        ws_keys = [
            (base, cond) for (base, cond) in labels
            if base == held and cond.startswith("WS|")
        ]
        ref_alarm = ref_n = 0
        exterior_by_key = {}
        for key in ws_keys:
            lb = labels[key]
            tol = np.zeros(h.T, dtype=bool)
            for event in lb.get("events", []):
                tol[max(0, int(event["start"]) - 8):
                    min(h.T, int(event["end"]) + 8)] = True
            ext = ~tol
            exterior_by_key[key] = ext
            ref_alarm += int((scores[(*key, "ZFUSE_NUM")] >
                              legal_taus[(held, "ZFUSE_NUM")])[ext].sum())
            ref_n += int(ext.sum())
        target = ref_alarm / max(ref_n, 1)
        target_rows.append({
            "held_base": held, "target_method": "ZFUSE_NUM",
            "target_event_exterior_far": target,
            "reference_alarm_points": ref_alarm,
            "reference_exterior_points": ref_n,
        })
        for method in methods:
            samples = [
                scores[(*key, method)][exterior_by_key[key]]
                for key in ws_keys
            ]
            tau = h.h.threshold_from(samples, target)
            actual_alarm = actual_n = 0
            for key in ws_keys:
                base, cond = key
                ext = exterior_by_key[key]
                actual_alarm += int((scores[(base, cond, method)] > tau)[ext].sum())
                actual_n += int(ext.sum())
                vals = h.h.metric_values(
                    scores[(base, cond, method)], labels[key], tau, norm_iqr=1.0
                )
                for metric in WS_MATCH_METRICS:
                    if metric in vals and np.isfinite(vals[metric]):
                        condition_rows.append({
                            "base": base, "cond": cond, "method": method,
                            "metric": metric, "value": float(vals[metric]),
                            "tau_matched_fp": tau,
                            "reference_target_far": target,
                        })
            target_rows[-1][f"{method}_actual_far"] = (
                actual_alarm / max(actual_n, 1)
            )
    raw = pd.DataFrame(condition_rows)
    summary_rows = []
    for method, metric in raw.groupby(["method", "metric"], sort=True).groups:
        sub = raw[(raw.method == method) & (raw.metric == metric)]
        basevals = sub.groupby("base").value.mean().to_numpy(float)
        lo, hi = bootstrap_ci(basevals)
        summary_rows.append({
            "method": method, "metric": metric,
            "mean": float(basevals.mean()), "ci95_lo": lo, "ci95_hi": hi,
            "n_base": len(basevals),
            "threshold_type": "label-aware WS event-exterior matched-FP; diagnostic only",
        })
    return raw, pd.DataFrame(summary_rows), pd.DataFrame(target_rows)


def paired_oracle_gaps(
    summary: pd.DataFrame, scores: dict, labels: dict, legal_taus: dict,
) -> pd.DataFrame:
    """Fixed-operating-point c-tilde diagnostic, split by repair/mask factors."""
    rows = []
    candidate = "SCALE_SAFE_VIEWEX_DET_TRIM_NUM"
    same = "ORACLE_REPAIR_SAME_MASK_SAFE_DET_NUM"
    goldmask = "ORACLE_REPAIR_GOLD_MASK_SAFE_NUM"
    gold_reference = "ORACLE_GOLD_NUM"
    directions = {
        "weak_local_ap": 1, "weak_recall_1pct": 1,
        "strong_coverage_1pct": 1,
        "shift128_inner64_coverage_1pct": 1,
        "far_point_1pct": -1, "fa_ep_per_1k_1pct": -1, "vus_pr": 1,
    }
    for group in ("S", "WS"):
        for metric in (
            "weak_local_ap", "weak_recall_1pct", "strong_coverage_1pct",
            "shift128_inner64_coverage_1pct", "far_point_1pct",
            "fa_ep_per_1k_1pct", "vus_pr",
        ):
            by_method = {name: {} for name in (candidate, same, goldmask)}
            for (base, cond), lb in labels.items():
                if h.group_for(cond) != group:
                    continue
                for name in (candidate, same, goldmask):
                    vals = h.h.metric_values(
                        scores[(base, cond, name)], lb,
                        legal_taus[(base, name)], norm_iqr=1.0,
                    )
                    if metric in vals and np.isfinite(vals[metric]):
                        by_method[name].setdefault(base, []).append(
                            float(vals[metric])
                        )
            means = {
                name: float(np.mean([
                    np.mean(v) for v in by_method[name].values()
                ])) if by_method[name] else np.nan
                for name in by_method
            }
            c, s, g = means[candidate], means[same], means[goldmask]
            ref = summary[
                (summary.group == group)
                & (summary.method == gold_reference)
                & (summary.metric == metric)
            ]
            gref = float(ref.iloc[0]["mean"]) if not ref.empty else np.nan
            if not np.isfinite(c) or not np.isfinite(s) or not np.isfinite(g):
                continue
            direction = directions[metric]
            rows.append({
                "group": group, "mask_rule": "DET_TRIM", "branch": "NUM",
                "metric": metric, "best_zero_encode_candidate": candidate,
                "operating_threshold": "candidate's legal outer-LOBO tau fixed for all three",
                "candidate_mean_at_fixed_tau": c,
                "same_mask_ctilde_mean_at_fixed_tau": s,
                "gold_mask_ctilde_same_rule_mean_at_fixed_tau": g,
                "oracle_gold_num_independent_lobo_mean": gref,
                "raw_repair_error_delta_same_minus_candidate": s - c,
                "raw_mask_zone_delta_gold_minus_same": g - s,
                "raw_total_goldmask_delta_minus_candidate": g - c,
                "direction_adjusted_repair_gain": direction * (s - c),
                "direction_adjusted_mask_zone_gain": direction * (g - s),
                "direction_adjusted_total_gain": direction * (g - c),
                "oracle_gold_independent_tau_delta": gref - c,
                "metric_direction": "higher_is_better" if direction == 1 else "lower_is_better",
                "note": (
                    "same fusion, robust-z scale, and candidate tau; c-tilde "
                    "is an oracle reference, not guaranteed perfect repair"
                ),
            })
    return pd.DataFrame(rows)


def run_followup_lobo(items: dict, labels: dict):
    """Score each outer fold with a single shared frozen gate."""
    gate_by_held = h.normal_calibrations(items)
    eval_scores, eval_diagnostics, final_taus = {}, {}, {}
    oracle_details = {}
    for held in BASES:
        shared_gate = {base: gate_by_held[held] for base in BASES}
        fold_scores, fold_diagnostics = make_scores(items, labels, shared_gate)
        fold_2x2, details = frozen_2x2_scores(items, labels)
        fold_scores.update(fold_2x2)
        if not oracle_details:
            oracle_details = details
        methods = tuple(sorted({key[2] for key in fold_scores}))
        for method in methods:
            cal_scores = [
                fold_scores[(base, cond, method)]
                for base in BASES if base != held
                for cond in ("N0", "N1")
            ]
            final_taus[(held, method)] = h.h.threshold_from(
                cal_scores, h.EVAL_FAR
            )
        for (base, cond, method), score in fold_scores.items():
            if base == held:
                eval_scores[(base, cond, method)] = score
        for (base, cond, method), diag in fold_diagnostics.items():
            if base == held:
                eval_diagnostics[(base, cond, method)] = diag
    return eval_scores, eval_diagnostics, final_taus, gate_by_held, oracle_details


def main():
    items, labels, _cond_meta, _meta = h.build_data()
    scores, diagnostics, legal_taus, detector_taus, oracle_details = (
        run_followup_lobo(items, labels)
    )
    method_names = tuple(sorted(set(method for _b, _c, method in scores)))
    condition_metrics = h.metric_table(scores, labels, legal_taus)
    summaries = h.summarize(condition_metrics)
    paired = paired_table(condition_metrics, (
        "ZFUSE", "ZFUSE_NUM", "VIEW_EXCLUDE_DET_TRIM_NUM",
        "VIEW_EXCLUDE_CP_SEGMENT_NUM", "VIEW_EXCLUDE_RAW0_DET_TRIM_NUM",
        "VIEW_EXCLUDE_RAW0_CP_SEGMENT_PM32_NUM",
    ))
    mechanism, mechanism_abs = factor_decomposition(
        condition_metrics, "TILE"
    )
    mechanism_num, mechanism_abs_num = factor_decomposition(
        condition_metrics, "NUM"
    )
    mechanism = pd.concat([mechanism, mechanism_num], ignore_index=True)
    mechanism_abs = pd.concat([mechanism_abs, mechanism_abs_num], ignore_index=True)
    mad_df = mad_ratios(items, labels)
    match_methods = tuple(sorted(method_names))
    matched_rows, matched_summary, matched_targets = matched_fp(
        scores, labels, legal_taus, match_methods
    )
    maskdiag_df = pd.DataFrame([
        {
            "base": b, "cond": c, "method": m,
            "mask_points": int(d["mask"].sum()),
            "triggered": bool(d["triggered"]),
            "need_forward_views": len(d["need_forward_views"]),
            "forward_view_ids": ";".join(map(str, d["need_forward_views"])),
            "safe_points": d.get("safe_points", np.nan),
            "safe_scale_fallback": d.get("safe_scale_fallback", np.nan),
            "safe_lmp_scaled_mad": d.get("safe_lmp_scaled_mad", np.nan),
        }
        for (b, c, m), d in diagnostics.items()
    ])
    # Mask recall is an evaluation diagnostic, never part of the candidates.
    recall_rows = []
    for (b, c, m), d in diagnostics.items():
        strong = h.h.span(labels[(b, c)], "strong")
        if strong is None:
            continue
        target = h.event_zone(strong, 8)
        mask = d["mask"]
        tp = int((mask & target).sum())
        recall_rows.append({
            "base": b, "cond": c, "group": h.group_for(c),
            "position": h.position_for(c), "method": m,
            "strong_pm8_target_zone_in_mask_fraction": (
                tp / max(int(target.sum()), 1)
            ),
            "strong_pm8_target_zone_outside_mask_fraction": (
                1.0 - tp / max(int(target.sum()), 1)
            ),
            "strong_event_body_outside_mask_fraction": float(
                1.0 - d["mask"][strong[0]:strong[1]].mean()
            ),
            "mask_precision": tp / max(int(mask.sum()), 1),
            "mask_points": int(mask.sum()),
        })
    mask_recall = pd.DataFrame(recall_rows)
    mad_summary = mad_df.groupby("group", sort=True).agg(
        n_condition=("cond", "count"),
        ratio_mean=("mad_ratio_original_over_patched", "mean"),
        ratio_median=("mad_ratio_original_over_patched", "median"),
        ratio_p10=("mad_ratio_original_over_patched",
                   lambda x: float(np.quantile(x, .10))),
        ratio_p90=("mad_ratio_original_over_patched",
                   lambda x: float(np.quantile(x, .90))),
        scaled_mad_original_mean=("mad_original_lmp", "mean"),
        scaled_mad_patched_mean=("mad_gold_patched_lmp", "mean"),
    ).reset_index()

    # Same-mask/gold oracle potential for the VIEW_EXCLUDE + SEGPRESERVE family.
    oracle_gap = paired_oracle_gaps(
        summaries, scores, labels, legal_taus
    )

    # Candidate/oracle score hashes and reproducibility record.
    score_hash_rows = [
        {"base": b, "cond": c, "method": m, "score_sha256": h.sha_array(y)}
        for (b, c, m), y in sorted(scores.items())
    ]
    output_frames = {
        "condition_metrics.csv": condition_metrics,
        "metric_summary.csv": summaries,
        "paired_deltas.csv": paired,
        "oracle_2x2_conditions.csv": pd.DataFrame(list(oracle_details.values())),
        "oracle_2x2_factor_decomposition.csv": mechanism,
        "oracle_2x2_metric_summary.csv": mechanism_abs,
        "mad_ratio_conditions.csv": mad_df,
        "mad_ratio_summary.csv": mad_summary,
        "mask_diagnostics.csv": maskdiag_df,
        "strong_pm8_mask_diagnostics.csv": mask_recall,
        "matched_fp_conditions.csv": matched_rows,
        "matched_fp_summary.csv": matched_summary,
        "matched_fp_targets.csv": matched_targets,
        "oracle_same_mask_headroom.csv": oracle_gap,
        "score_hashes.csv": pd.DataFrame(score_hash_rows),
    }
    for fname, frame in output_frames.items():
        frame.to_csv(OUT / fname, index=False)

    manifest = {
        "analysis": "S2B follow-up 1, zero-encode",
        "n_bases": len(BASES), "n_conditions": len(items),
        "new_rules": list(RULES), "mask_rules": list(MASKS),
        "branches": list(BRANCHES), "candidate_methods": list(NEW_METHODS),
        "no_encode": True, "no_training": True, "confirm_accessed": False,
        "bootstrap_draws": BOOT_N, "bootstrap_seed": BOOT_SEED,
        "preregistration_sha256": sha_file(OUT / "PREREG_FOLLOWUP1.md"),
        "preregistration_r1_addendum_sha256": sha_file(
            OUT / "PREREG_FOLLOWUP1_R1_ADDENDUM.md"
        ),
        "code_sha256": sha_file(Path(__file__)),
        "parent_harness_sha256": sha_file(PARENT / "s2_harness.py"),
        "outer_fold_protocol": (
            "For each held H, calibrate one gate on other-five N0/N1, apply "
            "that gate to calibration normals and all H conditions, then "
            "calibrate each arm tau only from the five calibration bases."
        ),
        "input_hashes": {
            "h3_analyze_fusion": sha_file(h.H3 / "analyze_fusion.py"),
            "h3_analyze_local_boundary": sha_file(h.H3 / "analyze_local_boundary.py"),
            "h3_analyze_headroom": sha_file(h.H3 / "analyze_headroom.py"),
            "phase_archives": {
                b: sha_file(h.I102 / f"results/factorial/{b}.npz") for b in BASES
            },
            "i1_archives": {
                b: sha_file(h.I102 / f"results/i1/factorial/{b}.npz") for b in BASES
            },
        },
        "numpy": np.__version__, "pandas": pd.__version__,
        "outputs_sha256": {
            fname: sha_file(OUT / fname) for fname in output_frames
        },
        "score_hash_rows": len(score_hash_rows),
        "metric_rows": len(condition_metrics),
    }
    (OUT / "followup1_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps({
        "conditions": len(items), "new_arms": len(NEW_METHODS),
        "max_metric_rows": len(condition_metrics),
        "prereg_sha256": manifest["preregistration_sha256"],
        "r1_addendum_sha256": manifest["preregistration_r1_addendum_sha256"],
        "output_files": list(output_frames),
    }, indent=2))


if __name__ == "__main__":
    main()
