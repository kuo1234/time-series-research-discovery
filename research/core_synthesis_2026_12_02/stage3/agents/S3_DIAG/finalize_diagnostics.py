#!/usr/bin/env python3
"""Add paired matched-FP tables and factorial main effects to S3_DIAG outputs."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/Users/kuo/Desktop/code/tsrd-core")
STAGE3 = ROOT / "research/core_synthesis_2026_12_02/stage3"
sys.path.insert(0, str(STAGE3 / "harness"))
import s3_eval as E  # noqa: E402

BOOT_N, BOOT_SEED = 10_000, 202712050003
METHODS = (
    "BASE_LMP", "BASE_P", "NUM_knn1_m4", "ZFUSE_NUM",
    "STITCHED_PRESERVE_DET_TRIM_NUM", "PRESERVE_VIEWEX_DET_TRIM_NUM",
)
METRICS = (
    "weak_local_ap", "weak_recall_1pct", "strong_coverage_1pct",
    "shift128_inner64_coverage_1pct", "far_point_1pct",
    "fa_ep_per_1k_1pct",
)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize_family_labels():
    mapping = {"ARMA21": "ARMA21_T", "SMOOTH": "SMOOTH_SV"}
    for path in HERE.glob("*.csv"):
        try:
            frame = pd.read_csv(path)
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
        if "family" in frame:
            frame["family"] = frame["family"].replace(mapping)
            frame.to_csv(path, index=False)


def ci(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(x), size=(BOOT_N, len(x)))
    draw = x[idx].mean(axis=1)
    return float(np.quantile(draw, .025)), float(np.quantile(draw, .975))


def factor_main_effects(base):
    x = base[
        base.method.str.startswith("F_")
        & base.group.isin(("WS", "S"))
        & base.metric.isin(METRICS)
    ].copy()
    p = x.method.str.split("_", expand=True)
    x["scale"] = p[1]
    x["fuse"] = p[2]
    x["preserve"] = p[3].str[1:]
    x["viewex"] = p[4].str[1:]
    out = []
    # Factorial marginal effects: average evenly over all other grid factors
    # within base, then use base as the resampling unit.
    factor_levels = {
        "scale": ("RZ", "TAIL"),
        "fuse": ("MEAN", "MAX", "LMP"),
        "preserve": ("0", "1"),
        "viewex": ("0", "1"),
    }
    for factor, levels in factor_levels.items():
        others = [f for f in factor_levels if f != factor]
        keys = ["dataset", "family", "group", "metric", "base", *others, factor]
        balanced = (
            x.groupby(keys, as_index=False, dropna=False).value.mean()
            .groupby(["dataset", "family", "group", "metric", "base", factor], as_index=False)
            .value.mean()
        )
        for a_i in range(len(levels)):
            for b_i in range(a_i + 1, len(levels)):
                a, b = levels[a_i], levels[b_i]
                sub = balanced[balanced[factor].isin((a, b))]
                for other_key, g in sub.groupby(
                    ["dataset", "family", "group", "metric"], sort=True, dropna=False
                ):
                    piv = g.pivot(index="base", columns=factor, values="value").dropna()
                    if a not in piv or b not in piv:
                        continue
                    d = (piv[a] - piv[b]).to_numpy(float)
                    lo, hi = ci(d)
                    out.append({
                        **dict(zip(["dataset", "family", "group", "metric"], other_key)),
                        "factor": factor,
                        "a_level": a,
                        "b_level": b,
                        "delta_a_minus_b": float(d.mean()),
                        "ci95_lo": lo,
                        "ci95_hi": hi,
                        "n_base": int(len(d)),
                        "n_pos": int((d > 1e-12).sum()),
                        "n_neg": int((d < -1e-12).sum()),
                    })
    return pd.DataFrame(out)


def long_factor_shapley(base):
    """Shapley attribution for LMP-only -> preserved equal-fusion + viewex."""
    target = base[
        base.group.isin(("S", "WS"))
        & base.metric.isin(("strong_coverage_1pct", "shift128_inner64_coverage_1pct"))
    ]
    components = ("numeric_fusion", "mask_preservation", "view_exclusion")
    records = []
    for (dataset, family, group, metric), sub in target.groupby(
        ["dataset", "family", "group", "metric"], sort=True
    ):
        piv = sub.pivot(index="base", columns="method", values="value")
        for b, row in piv.iterrows():
            def v(subset):
                fuse = "MEAN" if "numeric_fusion" in subset else "LMP"
                preserve = int("mask_preservation" in subset)
                view = int("view_exclusion" in subset)
                name = f"F_RZ_{fuse}_P{preserve}_V{view}"
                return row.get(name, np.nan)

            baseline = v(set())
            final = v(set(components))
            if not np.isfinite(baseline) or not np.isfinite(final):
                continue
            for feature in components:
                others = [x for x in components if x != feature]
                phi = 0.0
                for bitmask in range(1 << len(others)):
                    subset = {
                        others[j] for j in range(len(others))
                        if bitmask & (1 << j)
                    }
                    k = len(subset)
                    weight = (
                        math.factorial(k)
                        * math.factorial(len(components) - k - 1)
                        / math.factorial(len(components))
                    )
                    phi += weight * (v(subset | {feature}) - v(subset))
                records.append({
                    "dataset": dataset, "family": family, "group": group,
                    "metric": metric, "base": b, "component": feature,
                    "shapley_delta": float(phi),
                    "baseline_lmp_only": float(baseline),
                    "final_preserve_viewex": float(final),
                    "total_delta": float(final - baseline),
                })
    detail = pd.DataFrame(records)
    out = []
    if detail.empty:
        return detail
    for keys, sub in detail.groupby(
        ["dataset", "family", "group", "metric", "component"], sort=True
    ):
        vals = sub.shapley_delta.to_numpy(float)
        lo, hi = ci(vals)
        total = sub.groupby("base").total_delta.first().to_numpy(float)
        out.append({
            **dict(zip(
                ["dataset", "family", "group", "metric", "component"], keys
            )),
            "mean_shapley_delta": float(vals.mean()),
            "ci95_lo": lo, "ci95_hi": hi,
            "mean_total_delta": float(total.mean()),
            "share_of_total_delta": (
                float(vals.mean() / total.mean())
                if abs(total.mean()) > 1e-12 else np.nan
            ),
            "n_base": len(vals),
            "n_pos": int((vals > 1e-12).sum()),
            "n_neg": int((vals < -1e-12).sum()),
        })
    return pd.DataFrame(out)


def legal_summaries(base):
    metrics = (
        "weak_local_ap", "weak_recall_1pct", "weak_coverage_1pct",
        "strong_local_ap", "strong_coverage_1pct",
        "shift128_inner64_coverage_1pct", "far_point_1pct",
        "fa_ep_per_1k_1pct", "vus_pr", "joint_recall_1pct",
    )
    rows = []
    for (dataset, family, group, method, metric), sub in base[
        base.metric.isin(metrics)
    ].groupby(["dataset", "family", "group", "method", "metric"], sort=True):
        v = sub.value.dropna().to_numpy(float)
        if not len(v):
            continue
        lo, hi = ci(v)
        rows.append({
            "dataset": dataset, "family": family, "group": group,
            "method": method, "metric": metric, "mean": float(v.mean()),
            "ci95_lo": lo, "ci95_hi": hi, "n_base": len(v),
        })
    return pd.DataFrame(rows)


def legal_paired(base):
    rows = []
    refs = (
        ("STITCHED_PRESERVE_DET_TRIM_NUM", "ZFUSE_NUM"),
        ("PRESERVE_VIEWEX_DET_TRIM_NUM", "STITCHED_PRESERVE_DET_TRIM_NUM"),
        ("STITCHED_PRESERVE_DET_TRIM_NUM", "BASE_LMP"),
        ("ZFUSE_NUM", "BASE_LMP"),
    )
    for (dataset, family, group, metric), sub in base.groupby(
        ["dataset", "family", "group", "metric"], sort=True
    ):
        piv = sub.pivot(index="base", columns="method", values="value").dropna()
        for a, b in refs:
            if a not in piv or b not in piv:
                continue
            d = (piv[a] - piv[b]).to_numpy(float)
            lo, hi = ci(d)
            rows.append({
                "dataset": dataset, "family": family, "group": group,
                "metric": metric, "a": a, "b": b,
                "delta": float(d.mean()), "ci95_lo": lo, "ci95_hi": hi,
                "n_base": len(d), "n_pos": int((d > 1e-12).sum()),
                "n_neg": int((d < -1e-12).sum()),
            })
    return pd.DataFrame(rows)


def short_decomp_pairs():
    comparisons = (
        ("VIEWEX_NO_FALLBACK", "STITCHED_PRESERVE_DET_TRIM_NUM"),
        ("PRESERVE_VIEWEX_DET_TRIM_NUM", "VIEWEX_NO_FALLBACK"),
        ("VIEWEX_FROZEN_SCALE", "PRESERVE_VIEWEX_DET_TRIM_NUM"),
        ("SHAM_RANDOM_VIEWEX", "STITCHED_PRESERVE_DET_TRIM_NUM"),
    )
    outputs = []
    metric_cols = (
        "weak_local_ap", "weak_recall_1pct",
        "weak_positive_score_mean", "halo_negative_score_mean",
        "clean_negative_score_mean",
    )
    for fname in (
        "dev6_short_viewex_decomposition_conditions.csv",
        "conf2_short_viewex_decomposition_conditions.csv",
    ):
        path = HERE / fname
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for metric in metric_cols:
            if metric not in df:
                continue
            agg = df.groupby(
                ["dataset", "position", "base", "method"], as_index=False
            )[metric].mean()
            for a, b in comparisons:
                s = agg[agg.method.isin((a, b))]
                for (dataset, position), g in s.groupby(["dataset", "position"], sort=True):
                    piv = g.pivot(index="base", columns="method", values=metric).dropna()
                    if a not in piv or b not in piv:
                        continue
                    d = (piv[a] - piv[b]).to_numpy(float)
                    lo, hi = ci(d)
                    outputs.append({
                        "dataset": dataset, "position": position, "metric": metric,
                        "a": a, "b": b, "delta": float(d.mean()),
                        "ci95_lo": lo, "ci95_hi": hi, "n_base": len(d),
                        "n_pos": int((d > 1e-12).sum()),
                        "n_neg": int((d < -1e-12).sum()),
                    })
    return pd.DataFrame(outputs)


def summarize_exposure_diagnostics():
    scale_path = HERE / "per_series_mad_ratios.csv"
    if scale_path.exists():
        scale = pd.read_csv(scale_path)
        fields = ["scale_ratio"]
        base_values = (
            scale.groupby(
                ["dataset", "family", "group", "channel", "base"], as_index=False
            )[fields].mean()
        )
        rows = []
        for keys, sub in base_values.groupby(
            ["dataset", "family", "group", "channel"], sort=True
        ):
            vals = sub.scale_ratio.to_numpy(float)
            lo, hi = ci(vals)
            rows.append({
                **dict(zip(["dataset", "family", "group", "channel"], keys)),
                "mean_scale_ratio_S_WS_over_same_base_N0": float(vals.mean()),
                "ci95_lo": lo, "ci95_hi": hi,
                "n_base": len(vals),
                "n_above_1": int((vals > 1).sum()),
                "n_below_1": int((vals < 1).sum()),
            })
        pd.DataFrame(rows).to_csv(HERE / "per_series_mad_ratio_summary.csv", index=False)

    mask_path = HERE / "long_mask_oracle_diagnostics.csv"
    if mask_path.exists():
        mask = pd.read_csv(mask_path)
        value_cols = [
            c for c in mask.columns
            if c not in ("dataset", "family", "base", "condition", "group", "position")
            and pd.api.types.is_numeric_dtype(mask[c])
        ]
        per_base = (
            mask.groupby(["dataset", "family", "group", "base"], as_index=False)[value_cols]
            .mean()
        )
        rows = []
        for keys, sub in per_base.groupby(
            ["dataset", "family", "group"], sort=True
        ):
            for metric in value_cols:
                vals = sub[metric].dropna().to_numpy(float)
                if not len(vals):
                    continue
                lo, hi = ci(vals)
                rows.append({
                    **dict(zip(["dataset", "family", "group"], keys)),
                    "metric": metric,
                    "mean": float(vals.mean()),
                    "ci95_lo": lo, "ci95_hi": hi,
                    "n_base": len(vals),
                })
        pd.DataFrame(rows).to_csv(HERE / "long_mask_oracle_summary.csv", index=False)


def matched_tables():
    cached_conditions = HERE / "matched_fp_per_base_conditions.csv"
    if cached_conditions.exists():
        # These conditions were emitted by this finalizer's previous replay.
        # Reuse the complete cache so reporting-only reruns do not recompute
        # the expensive outer-LOBO score path.
        raw_wide = pd.read_csv(cached_conditions)
    else:
        per_base_rows = []
        for dataset, loader in (("DEV6", E.load_dev6), ("CONF2", lambda: E.load_cache("conf2"))):
            items, labels = loader()
            methods = {k: v for k, v in E.BASELINES.items() if k in METHODS}
            methods.update(E.stage2_methods())
            frame, taus, kept = E.outer_lobo(items, labels, methods, keep_scores=True)
            for match, targets in (
                ("point", (0.01,)),
                ("episodes", (1.0,)),
            ):
                for target in targets:
                    raw = E.matched_fp(
                        kept, labels, list(METHODS),
                        lambda c: c.startswith("WS|"), target, match=match,
                    )
                    raw["dataset"] = dataset
                    raw["match_type"] = match
                    raw["target"] = target
                    per_base_rows.append(raw)
            print(f"matched thresholds replayed: {dataset}", flush=True)
        raw_wide = pd.concat(per_base_rows, ignore_index=True)
    metric_columns = [m for m in METRICS if m in raw_wide.columns]
    if {"metric", "value"}.issubset(raw_wide.columns):
        raw = raw_wide
    else:
        id_columns = [c for c in raw_wide.columns if c not in metric_columns]
        raw = raw_wide.melt(
            id_vars=id_columns,
            value_vars=metric_columns,
            var_name="metric",
            value_name="value",
        ).dropna(subset=["value"])

    base_metrics = (
        raw.groupby(["dataset", "match_type", "target", "base", "method", "metric"], as_index=False)
        .value.mean()
    )
    base_metrics.to_csv(HERE / "matched_fp_per_base.csv", index=False)
    paired = []
    compare_to = (
        "BASE_LMP",
        "BASE_P",
        "NUM_knn1_m4",
        "ZFUSE_NUM",
        "STITCHED_PRESERVE_DET_TRIM_NUM",
        "PRESERVE_VIEWEX_DET_TRIM_NUM",
    )
    for keys, sub in base_metrics.groupby(
        ["dataset", "match_type", "target", "metric"], sort=True
    ):
        for ref in compare_to:
            piv = sub.pivot(index="base", columns="method", values="value").dropna()
            if ref not in piv:
                continue
            for method in METHODS:
                if method == ref or method not in piv:
                    continue
                d = (piv[method] - piv[ref]).to_numpy(float)
                lo, hi = ci(d)
                paired.append({
                    **dict(zip(["dataset", "match_type", "target", "metric"], keys)),
                    "method": method,
                    "reference": ref,
                    "delta": float(d.mean()),
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                    "n_base": int(len(d)),
                    "n_pos": int((d > 1e-12).sum()),
                    "n_neg": int((d < -1e-12).sum()),
                })
    pd.DataFrame(paired).to_csv(HERE / "matched_fp_paired.csv", index=False)


def main():
    manifest_path = HERE / "run_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("run_s3_diag.py must finish before finalization")
    normalize_family_labels()
    base = pd.read_csv(HERE / "legal_outer_lobo_per_base.csv")
    legal_summaries(base).to_csv(HERE / "legal_outer_lobo_bootstrap_summary.csv", index=False)
    legal_paired(base).to_csv(HERE / "legal_outer_lobo_paired.csv", index=False)
    effects = factor_main_effects(base)
    effects.to_csv(HERE / "factorial_main_effects.csv", index=False)
    long_factor_shapley(base).to_csv(HERE / "long_factor_shapley.csv", index=False)
    short_decomp_pairs().to_csv(HERE / "short_viewex_paired_decomposition.csv", index=False)
    summarize_exposure_diagnostics()
    matched_tables()

    manifest = json.loads(manifest_path.read_text())
    manifest["factorial_marginal_effects"] = (
        "Within-base balanced marginal contrasts across the 2x3x2x2 grid."
    )
    current_runner = (HERE / "run_s3_diag.py").read_text()
    current_family = '''def family_of(base: str) -> str:
    for prefix in ("ARMA21_T", "DUALDRIFT", "SMOOTH_SV", "AR2", "SEAS", "RWS"):
        if base == prefix or base.startswith(prefix + "_"):
            return prefix
    return base.split("_", 1)[0]
'''
    executed_runner = current_runner.replace(
        current_family,
        '''def family_of(base: str) -> str:
    return base.split("_", 1)[0]
''',
        1,
    )
    executed_runner = executed_runner.replace(
        '            aligned_num = candidate.d.rz_aligned_to(item["num"], item["lmp"])\n',
        "",
        1,
    ).replace(
        '                aligned_num,\n                footprint=16,\n',
        '                item["num"],\n                footprint=16,\n',
        1,
    )
    manifest["execution_provenance"] = {
        "executed_run_s3_diag_sha256_reconstructed": hashlib.sha256(
            executed_runner.encode()
        ).hexdigest(),
        "current_run_s3_diag_sha256": sha_file(HERE / "run_s3_diag.py"),
        "posthoc_family_label_fix": (
            "The run began before the family-prefix parser was corrected; "
            "CSV family labels were normalized from base IDs during finalization. "
            "Score computations and numeric metrics were unaffected."
        ),
        "long_mask_oracle_diagnostics": (
            "Recomputed after the primary run using recompute_long_mask.py; "
            "NUM fallback is first aligned to the original LMP robust "
            "location/scale, matching the Stage 2 D_VIEWEX contract."
        ),
        "long_mask_recompute_script_sha256": sha_file(
            HERE / "recompute_long_mask.py"
        ),
    }
    stage2_refs = (
        ROOT / "research/core_synthesis_2026_12_02/stage2/STAGE2_REPORT.md",
        ROOT / "research/core_synthesis_2026_12_02/stage2/confirm_results/CONFIRM_RESULTS.md",
        STAGE3 / "harness/test_parity_dev6.py",
        STAGE3 / "harness/test_parity_conf2.py",
    )
    manifest.setdefault("inputs_sha256", {}).update({
        str(path): sha_file(path) for path in stage2_refs
    })
    manifest["matched_fp_statistics"] = {
        "unit": "base",
        "bootstrap_draws": BOOT_N,
        "bootstrap_seed": BOOT_SEED,
        "contrasts": "paired, method minus reference; label-aware diagnostic only",
        "paired_operating_points": {
            "event_exterior_point_far": 0.01,
            "false_episodes_per_1k": 1.0,
        },
    }
    for path in sorted(HERE.iterdir()):
        if path.is_file() and path.name not in ("run_manifest.json", "run_s3_diag.log"):
            manifest.setdefault("outputs_sha256", {})[path.name] = sha_file(path)
    manifest.setdefault("outputs_sha256", {}).pop("run_s3_diag.log", None)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "factorial_effect_rows": len(effects),
        "matched_pair_rows": len(pd.read_csv(HERE / "matched_fp_paired.csv")),
        "manifest": str(manifest_path),
    }, indent=2))


if __name__ == "__main__":
    main()
