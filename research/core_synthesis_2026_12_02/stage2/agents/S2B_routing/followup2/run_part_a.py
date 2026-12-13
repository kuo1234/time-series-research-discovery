#!/usr/bin/env python3
"""Follow-up 2 Part A: 6-base 2x2x2 stitched/view/scale decomposition."""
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
FACTOR_METHODS = tuple(
    f"VIEWEX_{int(viewex)}_SCALESAFE_{int(scale_safe)}_PRESERVE_{int(preserve)}"
    for viewex in (False, True)
    for scale_safe in (False, True)
    for preserve in (False, True)
)
CONTROL_METHODS = ("SCALE_SAFE_ONLY", "ZFUSE_NUM")
METHODS = FACTOR_METHODS + CONTROL_METHODS
BOOT_N = h.BOOT_N
BOOT_SEED = h.BOOT_SEED


def sha_file(path: Path) -> str:
    dig = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            dig.update(block)
    return dig.hexdigest()


def scale_stats(x: np.ndarray) -> tuple[float, float]:
    med = float(np.median(x))
    scale = float(1.4826 * np.median(np.abs(x - med)))
    if scale <= 1e-12:
        scale = float(np.std(x) + 1e-12)
    return med, scale


def factor_score(
    item: dict,
    gate: dict,
    viewex: bool,
    scale_safe: bool,
    preserve: bool,
) -> tuple[np.ndarray, dict]:
    """Apply the registered factors; the local NUM branch is fixed."""
    inp = h.make_cond_inputs(item, gate)
    mask, details = h.make_mask("DET_TRIM", inp, "num")
    expanded = h.local.expand_points(mask, 16)
    reachable = h.context_reachable(expanded)
    source_lmp = (
        h.view_excluded_lmp(inp, mask, item["num"])
        if viewex else item["lmp"].copy()
    )
    fallback = False
    safe_count = int((~(mask | reachable)).sum())
    if scale_safe:
        safe = ~(mask | reachable)
        if safe_count >= 240:
            med, scale = scale_stats(item["lmp"][safe])
        else:
            med, scale = scale_stats(source_lmp)
            fallback = True
        if not np.isfinite(scale) or scale <= 1e-12:
            med, scale = scale_stats(source_lmp)
            fallback = True
        zlmp = (source_lmp - med) / scale
    else:
        med, scale = float("nan"), float("nan")
        zlmp = h.h.robust_z(source_lmp)
    score = 0.5 * (zlmp + h.h.robust_z(item["num"]))
    if preserve and mask.any():
        score[mask] = np.maximum(
            score[mask], h.h.robust_z(item["lmp"])[mask]
        )
    return score, {
        "mask_points": int(mask.sum()),
        "gate_triggered": bool(details.get("gate_triggered", False)),
        "viewex": bool(viewex),
        "scale_safe": bool(scale_safe),
        "preserve_inside_lmp": bool(preserve),
        "safe_scale_points": safe_count,
        "safe_scale_fallback": bool(fallback),
        "safe_lmp_median": med,
        "safe_lmp_scaled_mad": scale,
    }


def scores_under_gate(items: dict, gate: dict):
    scores: dict[tuple[str, str, str], np.ndarray] = {}
    diagnostics = []
    for (base, cond), item in items.items():
        # The exact same fold gate is applied to all calibration bases and H.
        scores[(base, cond, "ZFUSE_NUM")] = h.zfuse(
            item["lmp"], item["num"]
        )
        inp = h.make_cond_inputs(item, gate)
        mask, _details = h.make_mask("DET_TRIM", inp, "num")
        expanded = h.local.expand_points(mask, 16)
        reachable = h.context_reachable(expanded)
        safe = ~(mask | reachable)
        source = item["lmp"]
        med, scale = (
            scale_stats(source[safe])
            if safe.sum() >= 240 else scale_stats(source)
        )
        scale_only = 0.5 * (
            (source - med) / scale + h.h.robust_z(item["num"])
        )
        scores[(base, cond, "SCALE_SAFE_ONLY")] = scale_only
        for viewex in (False, True):
            for scale_safe in (False, True):
                for preserve in (False, True):
                    name = (
                        f"VIEWEX_{int(viewex)}_SCALESAFE_{int(scale_safe)}"
                        f"_PRESERVE_{int(preserve)}"
                    )
                    value, diag = factor_score(
                        item, gate, viewex, scale_safe, preserve
                    )
                    scores[(base, cond, name)] = value
                    if name == "VIEWEX_1_SCALESAFE_1_PRESERVE_0":
                        diagnostics.append({
                            "base": base, "cond": cond, **diag,
                        })
    return scores, pd.DataFrame(diagnostics)


def metric_rows(items: dict, labels: dict, held_gates: dict):
    rows = []
    hash_rows = []
    diagnostics = []
    # Each held fold has its own frozen gate and candidate tau. Only held-base
    # scores are evaluated; other-five scores are used solely to calibrate tau.
    for held in h.BASES:
        gate = held_gates[held]
        fold_scores, fold_diag = scores_under_gate(items, gate)
        diagnostics.extend(
            {"held_base": held, **row}
            for row in fold_diag.to_dict("records") if row["base"] == held
        )
        taus = {}
        for method in METHODS:
            normal = [
                fold_scores[(base, cond, method)]
                for base in h.BASES if base != held
                for cond in ("N0", "N1")
            ]
            taus[method] = h.h.threshold_from(normal, 0.01)
        for (base, cond, method), score in fold_scores.items():
            if base != held:
                continue
            values = h.h.metric_values(
                score, labels[(base, cond)], taus[method], norm_iqr=1.0
            )
            for metric, value in values.items():
                if np.isfinite(value):
                    rows.append({
                        "base": base, "held_base": held, "cond": cond,
                        "group": h.group_for(cond),
                        "position": h.position_for(cond),
                        "method": method, "metric": metric,
                        "value": float(value), "tau": float(taus[method]),
                    })
            if base == held:
                hash_rows.append({
                    "held_base": held, "base": base, "cond": cond,
                    "method": method, "score_sha256": h.sha_array(score),
                })
    return (
        pd.DataFrame(rows), pd.DataFrame(hash_rows),
        pd.DataFrame(diagnostics),
    )


def bootstrap_ci(values: np.ndarray) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(x), size=(BOOT_N, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, .025)), float(np.quantile(means, .975))


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, sub in h.group_masks(df):
        for (method, metric), ms in sub.groupby(["method", "metric"], sort=True):
            by_base = ms.groupby("base", sort=True).value.mean()
            lo, hi = bootstrap_ci(by_base.to_numpy())
            rows.append({
                "group": group, "method": method, "metric": metric,
                "mean": float(by_base.mean()), "ci95_lo": lo, "ci95_hi": hi,
                "n_base": len(by_base), "n_condition": len(ms),
            })
    return pd.DataFrame(rows)


def paired_deltas(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, sub in h.group_masks(df):
        for method in METHODS:
            for metric in sorted(sub.metric.unique()):
                m = sub[(sub.method == method) & (sub.metric == metric)]
                c = sub[(sub.method == "ZFUSE_NUM") & (sub.metric == metric)]
                if m.empty or c.empty:
                    continue
                mp = m.groupby("base").value.mean()
                cp = c.groupby("base").value.mean()
                paired = pd.concat([mp.rename("m"), cp.rename("c")], axis=1).dropna()
                delta = (paired.m - paired.c).to_numpy()
                lo, hi = bootstrap_ci(delta)
                rows.append({
                    "group": group, "method": method, "control": "ZFUSE_NUM",
                    "metric": metric, "mean_diff": float(delta.mean()),
                    "ci95_lo": lo, "ci95_hi": hi,
                    "n_pos": int((delta > 0).sum()),
                    "n_neg": int((delta < 0).sum()), "n_base": len(delta),
                })
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    items, labels, _cond_meta, _meta = h.build_data()
    held_gates = h.normal_calibrations(items)
    metrics, hash_df, diagnostics = metric_rows(items, labels, held_gates)
    summaries = summarize(metrics)
    deltas = paired_deltas(metrics)
    frames = {
        "condition_metrics.csv": metrics,
        "metric_summary.csv": summaries,
        "paired_deltas.csv": deltas,
        "candidate_score_hashes.csv": hash_df,
        "selected_candidate_diagnostics.csv": diagnostics,
    }
    for filename, frame in frames.items():
        frame.to_csv(OUT / filename, index=False)
    input_paths = {
        "s2_harness.py": PARENT / "s2_harness.py",
        "run_part_a.py": Path(__file__),
        "v2_manifest": PARENT / "v2/s2_manifest.json",
    }
    result = {
        "analysis": "S2B follow-up 2 Part A; 6 exposed DEV bases",
        "n_bases": len(h.BASES), "n_conditions": len(items),
        "methods": list(METHODS),
        "outer_fold_protocol": (
            "For each held H, calibrate one DET_TRIM gate on other-five N0/N1, "
            "apply that frozen gate to all six bases, and calibrate each method "
            "tau only on the other five bases' N0/N1."
        ),
        "bootstrap_draws": BOOT_N, "bootstrap_seed": BOOT_SEED,
        "no_encode": True, "no_vit_forward": True, "confirm_accessed": False,
        "input_hashes": {k: sha_file(v) for k, v in input_paths.items()},
        "output_hashes": {
            filename: sha_file(OUT / filename) for filename in frames
        },
        "metric_rows": len(metrics), "score_hash_rows": len(hash_df),
        "numpy": np.__version__, "pandas": pd.__version__,
    }
    (OUT / "part_a_manifest.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
