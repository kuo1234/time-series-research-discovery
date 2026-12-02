#!/usr/bin/env python3
"""DEV-only, zero-encode equal robust-z score fusion for H3."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/kuo/Desktop/code/tsrd-core")
OUT = ROOT / "research/core_synthesis_2026_12_02/agents/H3_headroom"
I102 = Path("/Users/kuo/Desktop/code/tsrd-i102/research/i102_temporal_evidence_attribution_2026_12_01")
I96 = ROOT / "research/i96_r1_temporal_refinement_2026_11_27"
I94_CODE = I96 / "code/vendor_i94"
sys.path.insert(0, str(OUT))
import analyze_headroom as h  # noqa: E402
import analyze_local_boundary as local  # noqa: E402

T = h.T
BASES = list(h.BASES)
BOOT = h.BOOT
BOOT_SEED = h.BOOT_SEED
DETECT_FAR = 0.001
EVAL_FAR = 0.01

METHODS = (
    "FZ_TRIM_TILE",
    "FZ_TRIM_NUM",
    "FZ_OR_TILE",
    "ZFUSE",
    "BASE_LMP",
    "JOINT_P",
    "TILE_P",
    "NUM_knn1_m4",
)
FUSION_TREATMENTS = ("FZ_TRIM_TILE", "FZ_TRIM_NUM", "FZ_OR_TILE")
METRICS = (
    "weak_local_ap",
    "weak_recall_1pct",
    "weak_coverage_1pct",
    "strong_local_ap",
    "strong_recall_1pct",
    "strong_coverage_1pct",
    "shift128_inner64_coverage_1pct",
    "far_point_1pct",
    "fa_ep_per_1k_1pct",
    "joint_recall_1pct",
    "vus_pr",
)


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_array(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def zfuse(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Exact #97/#103 rule: per-series robust-z, then fixed equal arithmetic mean."""
    return 0.5 * (h.robust_z(left) + h.robust_z(right))


def allowed_conditions(meta: dict, base: str) -> list[str]:
    return sorted(
        c for c in meta[base]
        if c in ("N0", "N1", "BEN_LVL", "BEN_AMP")
        or c.startswith(("W|", "S|", "WS|"))
    )


def group_for(cond: str) -> str:
    if cond.startswith(("S|", "WS|")):
        return cond.split("|", 1)[0]
    if cond.startswith("W|"):
        return "W"
    if cond.startswith("BEN_"):
        return "BEN"
    if cond in ("N0", "N1"):
        return cond
    raise ValueError(f"unexpected condition {cond}")


def main() -> None:
    meta = {
        p.stem: json.loads(p.read_text())
        for p in sorted((OUT / "input_meta").glob("*.json"))
    }
    assert sorted(meta) == sorted(BASES)

    phase_dir = I102 / "results/factorial"
    i1_dir = I102 / "results/i1/factorial"
    phase = {
        b: np.load(phase_dir / f"{b}.npz", allow_pickle=False)
        for b in BASES
    }
    i1 = {
        b: np.load(i1_dir / f"{b}.npz", allow_pickle=False)
        for b in BASES
    }
    eval_df = pd.read_csv(I96 / "results/dev/eval_all.csv.gz")
    eval_df = eval_df[eval_df.base.isin(BASES)].copy()

    conds = {b: allowed_conditions(meta, b) for b in BASES}
    for base in BASES:
        assert all(meta[base][c]["meta"]["split"] == "DEV" for c in conds[base])
        assert sum(c.startswith(("S|", "WS|")) for c in conds[base]) == 18
        assert sum(c.startswith("W|") for c in conds[base]) == 2
        assert len(conds[base]) == 24

    # Reconstruct only the six named DEV bases and the already exposed conditions.
    raw_scores: dict[tuple[str, str, str], np.ndarray] = {}
    labels: dict[tuple[str, str], dict] = {}
    score_hash_rows = []
    for base in BASES:
        archive = phase[base]
        for cond in conds[base]:
            labels[(base, cond)] = meta[base][cond]["labels"]
            scores = {
                "BASE_LMP": h.stitch(archive[f"self|OEWK|LMP_OEWK|{cond}"]),
                "TILE_P": h.stitch(archive[f"self|OEWK|TILE_P|{cond}"]),
                "JOINT_P": h.stitch(archive[f"self|OEWK|JOINT_P|{cond}"]),
                "NUM_knn1_m4": local.numeric_knn_score(base, cond, meta),
            }
            for method, score in scores.items():
                assert score.shape == (T,) and np.isfinite(score).all()
                raw_scores[(base, cond, method)] = score

    # DET_TRIM × NUM gate: per-held-base 99.9% thresholds from the other five
    # bases' N0/N1 only. This is the frozen local-boundary m=0 rule.
    gate_tau: dict[tuple[str, str], float] = {}
    gate_threshold_rows = []
    for held in BASES:
        for detector in ("BASE_LMP", "NUM_knn1_m4"):
            calibration = [
                raw_scores[(b, cond, detector)]
                for b in BASES if b != held
                for cond in ("N0", "N1")
            ]
            tau = h.threshold_from(calibration, DETECT_FAR)
            gate_tau[(held, detector)] = tau
            gate_threshold_rows.append(dict(
                held_base=held,
                detector=detector,
                far=DETECT_FAR,
                tau=tau,
                n_calibration_series=len(calibration),
                n_calibration_points=sum(len(x) for x in calibration),
                calibration="other five DEV bases x N0,N1",
            ))

    # Prepare de-coupled LMP scores and oracle LMP scores. For conditions with
    # no c-tilde, preserve original LMP (no oracle repair); fusion still applies.
    candidate_scores: dict[tuple[str, str, str], np.ndarray] = {}
    repair_rows = []
    for base in BASES:
        for cond in conds[base]:
            lmp = raw_scores[(base, cond, "BASE_LMP")]
            tile = raw_scores[(base, cond, "TILE_P")]
            num = raw_scores[(base, cond, "NUM_knn1_m4")]
            kind = group_for(cond)
            if kind in ("S", "WS"):
                lb = labels[(base, cond)]
                lmp_hits = lmp > gate_tau[(base, "BASE_LMP")]
                num_hits = num > gate_tau[(base, "NUM_knn1_m4")]
                lmp_runs = local.strict_runs(lmp_hits)
                trim_mask, supported, unsupported = local.trim_lmp_runs(
                    lmp_runs, num_hits, margin=0
                )
                trim_lmp = lmp.copy()
                trim_repair = bool(lmp_hits.any())
                ctilde_lmp = h.stitch(
                    i1[base][f"i1xr|LMP_OEWK|{cond}"]
                )
                if trim_repair:
                    trim_lmp[~trim_mask] = ctilde_lmp[~trim_mask]

                strong = h.span(lb, "strong")
                assert strong is not None
                oracle_mask = h.event_zone(strong, 8)
                oracle_lmp = lmp.copy()
                ctilde_oracle = ctilde_lmp
                oracle_lmp[~oracle_mask] = ctilde_oracle[~oracle_mask]
                repair_rows.append(dict(
                    base=base,
                    cond=cond,
                    group=kind,
                    lmp_gate_runs=len(lmp_runs),
                    num_high_runs=len(local.strict_runs(num_hits)),
                    supported_lmp_runs=supported,
                    unsupported_lmp_runs=unsupported,
                    trim_repair_applied=trim_repair,
                    trim_mask_points=int(trim_mask.sum()),
                    oracle_mask_points=int(oracle_mask.sum()),
                ))
            else:
                # No c-tilde exists for N0/N1/BEN/W. Do not invent a repair.
                trim_lmp = lmp.copy()
                oracle_lmp = lmp.copy()
                repair_rows.append(dict(
                    base=base,
                    cond=cond,
                    group=kind,
                    lmp_gate_runs=np.nan,
                    num_high_runs=np.nan,
                    supported_lmp_runs=np.nan,
                    unsupported_lmp_runs=np.nan,
                    trim_repair_applied=False,
                    trim_mask_points=0,
                    oracle_mask_points=0,
                ))

            candidate_scores[(base, cond, "FZ_TRIM_TILE")] = zfuse(trim_lmp, tile)
            candidate_scores[(base, cond, "FZ_TRIM_NUM")] = zfuse(
                trim_lmp, num
            )
            candidate_scores[(base, cond, "FZ_OR_TILE")] = zfuse(
                oracle_lmp, tile
            )
            candidate_scores[(base, cond, "ZFUSE")] = zfuse(lmp, tile)
            candidate_scores[(base, cond, "BASE_LMP")] = lmp.copy()
            candidate_scores[(base, cond, "JOINT_P")] = raw_scores[
                (base, cond, "JOINT_P")
            ]
            candidate_scores[(base, cond, "TILE_P")] = tile.copy()
            candidate_scores[(base, cond, "NUM_knn1_m4")] = num.copy()

    # Each evaluated arm receives its own LOBO 1% threshold from pooled N0/N1.
    thresholds = {}
    threshold_rows = []
    for held in BASES:
        for method in METHODS:
            calibration = [
                candidate_scores[(b, cond, method)]
                for b in BASES if b != held
                for cond in ("N0", "N1")
            ]
            tau = h.threshold_from(calibration, EVAL_FAR)
            thresholds[(held, method)] = tau
            threshold_rows.append(dict(
                held_base=held,
                method=method,
                far=EVAL_FAR,
                tau=tau,
                n_calibration_series=len(calibration),
                n_calibration_points=sum(len(x) for x in calibration),
                calibration="other five DEV bases x N0,N1",
            ))

    # Check recomputed control thresholds against the frozen published #97/#103
    # evaluator calibration. The analysis still uses the recomputed LOBO values.
    threshold_parity_rows = []
    for held in BASES:
        for method in ("BASE_LMP", "JOINT_P", "TILE_P", "NUM_knn1_m4", "ZFUSE"):
            for cond in ("N0", "N1"):
                row = eval_df[
                    (eval_df.base == held)
                    & (eval_df.cond == cond)
                    & (eval_df.arm == method)
                ]
                assert len(row) == 1, (held, cond, method, len(row))
                published = float(row.iloc[0]["tau@0.01"])
                threshold_parity_rows.append(dict(
                    held_base=held,
                    method=method,
                    condition=cond,
                    recomputed_tau=thresholds[(held, method)],
                    archived_tau=published,
                    abs_diff=abs(thresholds[(held, method)] - published),
                ))

    condition_rows = []
    for base in BASES:
        for cond in conds[base]:
            group = group_for(cond)
            lb = labels[(base, cond)]
            for method in METHODS:
                tau = thresholds[(base, method)]
                values = h.metric_values(
                    candidate_scores[(base, cond, method)],
                    lb,
                    tau,
                    norm_iqr=1.0,
                )
                for metric in METRICS:
                    value = values.get(metric)
                    if value is not None and np.isfinite(value):
                        condition_rows.append(dict(
                            base=base,
                            cond=cond,
                            group=group,
                            method=method,
                            metric=metric,
                            value=float(value),
                            tau=tau,
                        ))

    condition_df = pd.DataFrame(condition_rows)
    condition_df.to_csv(OUT / "fusion_condition_metrics.csv", index=False)
    pd.DataFrame(repair_rows).to_csv(OUT / "fusion_repair_diagnostics.csv", index=False)
    pd.DataFrame(gate_threshold_rows).to_csv(
        OUT / "fusion_gate_thresholds.csv", index=False
    )
    pd.DataFrame(threshold_rows).to_csv(
        OUT / "fusion_thresholds.csv", index=False
    )
    pd.DataFrame(threshold_parity_rows).to_csv(
        OUT / "fusion_threshold_parity.csv", index=False
    )

    # Equal-weight conditions within base; bootstrap the six paired base means.
    summary_rows = []
    for (group, method, metric), sub in condition_df.groupby(
        ["group", "method", "metric"], sort=True
    ):
        per_base = sub.groupby("base", sort=True)["value"].mean()
        vals = per_base.to_numpy(dtype=float)
        lo, hi = h.bootstrap_mean(vals, BOOT_SEED)
        summary_rows.append(dict(
            group=group,
            method=method,
            metric=metric,
            mean=float(vals.mean()),
            ci95_lo=lo,
            ci95_hi=hi,
            n_base=len(vals),
            n_condition=len(sub),
        ))
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT / "fusion_metric_summary.csv", index=False)

    # Paired treatment-minus-ZFUSE contrasts, matching bases and group/metric.
    paired_rows = []
    for group in sorted(condition_df.group.unique()):
        sub = condition_df[condition_df.group == group]
        for treatment in FUSION_TREATMENTS:
            for metric in sorted(sub.metric.unique()):
                v = sub[
                    (sub.metric == metric)
                    & sub.method.isin((treatment, "ZFUSE"))
                ]
                pivot = v.groupby(["base", "method"], sort=True)["value"].mean()
                pivot = pivot.unstack("method")
                if treatment not in pivot or "ZFUSE" not in pivot:
                    continue
                pair = pivot[[treatment, "ZFUSE"]].dropna()
                if len(pair) < 2:
                    continue
                delta = (pair[treatment] - pair["ZFUSE"]).to_numpy(dtype=float)
                lo, hi = h.bootstrap_mean(delta, BOOT_SEED)
                paired_rows.append(dict(
                    group=group,
                    method=treatment,
                    control="ZFUSE",
                    metric=metric,
                    mean_diff=float(delta.mean()),
                    ci95_lo=lo,
                    ci95_hi=hi,
                    n_pos=int((delta > 0).sum()),
                    n_neg=int((delta < 0).sum()),
                    n_base=len(delta),
                ))
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(OUT / "fusion_paired_deltas.csv", index=False)

    score_hash_rows = [
        dict(base=base, cond=cond, method=method,
             score_sha256=sha_array(candidate_scores[(base, cond, method)]))
        for base in BASES
        for cond in conds[base]
        for method in METHODS
    ]
    pd.DataFrame(score_hash_rows).to_csv(
        OUT / "fusion_score_hashes.csv", index=False
    )

    hashed_inputs = [
        Path(__file__),
        OUT / "analyze_headroom.py",
        OUT / "analyze_local_boundary.py",
        I96 / "RESULTS.md",
        I96 / "code/i96_core.py",
        I96 / "code/stageA_run.py",
        I96 / "reviews/p1/PROTOCOL.md",
        I96 / "reviews/p1/code/p1_score.py",
        I96 / "results/dev/eval_all.csv.gz",
        I94_CODE / "i94_eval.py",
        I94_CODE / "p2x_numeric.py",
        I102 / "PROTOCOL_I1.md",
    ]
    hashed_inputs += sorted((OUT / "input_meta").glob("*.json"))
    hashed_inputs += [phase_dir / f"{b}.npz" for b in BASES]
    hashed_inputs += [i1_dir / f"{b}.npz" for b in BASES]
    input_hashes = [
        dict(path=str(path), sha256=sha_file(path), bytes=path.stat().st_size)
        for path in hashed_inputs
    ]
    pd.DataFrame(input_hashes).to_csv(OUT / "fusion_input_hashes.csv", index=False)

    output_names = [
        "fusion_condition_metrics.csv",
        "fusion_metric_summary.csv",
        "fusion_paired_deltas.csv",
        "fusion_thresholds.csv",
        "fusion_gate_thresholds.csv",
        "fusion_threshold_parity.csv",
        "fusion_repair_diagnostics.csv",
        "fusion_score_hashes.csv",
        "fusion_input_hashes.csv",
    ]
    manifest = dict(
        analysis="H3 fixed robust-z score fusion",
        no_new_encode=True,
        no_training=True,
        confirm_accessed=False,
        exploration_only=True,
        n_bases=len(BASES),
        bases=BASES,
        n_event_conditions=108,
        n_no_ctilde_conditions=36,
        n_total_conditions=sum(map(len, conds.values())),
        fusion_rule=(
            "For each 1440-point stitched score series independently, "
            "robust_z=(x-median(x))/(1.4826*median(abs(x-median(x)))); "
            "if scaled MAD <= 1e-12, use std(x)+1e-12. "
            "Fuse as 0.5*(robust_z(left)+robust_z(right))."
        ),
        arms=list(METHODS),
        trim_rule=(
            "DET_TRIM_NUM m=0: BASE_LMP strict > per-base LOBO 99.9% runs; "
            "inside each run retain from first to last NUM_knn1_m4 strict > "
            "point. With c-tilde, preserve original LMP in mask and use cached "
            "I1 c-tilde LMP outside; without c-tilde, keep original LMP."
        ),
        oracle_rule=(
            "FZ_OR_TILE uses the true strong-event span +/-8 only on S/WS "
            "conditions; outside the mask uses cached I1 c-tilde LMP. "
            "No-c-tilde conditions remain unpatched."
        ),
        detector_threshold_far=DETECT_FAR,
        evaluation_threshold_far=EVAL_FAR,
        evaluation_threshold_rule=(
            "Independently per held base and evaluated arm, pooled N0/N1 "
            "points from the other five DEV bases."
        ),
        summary_unit="base; condition means are equal-weighted within base",
        bootstrap_draws=BOOT,
        bootstrap_seed=BOOT_SEED,
        numpy_version=np.__version__,
        n_condition_metric_rows=len(condition_df),
        n_summary_rows=len(summary_df),
        n_paired_delta_rows=len(paired_df),
        n_score_hash_rows=len(score_hash_rows),
        input_hashes=input_hashes,
        output_hashes={name: sha_file(OUT / name) for name in output_names},
    )
    (OUT / "fusion_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "bases": len(BASES),
        "conditions": sum(map(len, conds.values())),
        "condition_metric_rows": len(condition_df),
        "summary_rows": len(summary_df),
        "paired_delta_rows": len(paired_df),
        "score_hash_rows": len(score_hash_rows),
        "max_control_threshold_abs_diff": float(
            pd.DataFrame(threshold_parity_rows).abs_diff.max()
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
