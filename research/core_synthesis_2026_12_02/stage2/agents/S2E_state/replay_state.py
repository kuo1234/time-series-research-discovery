#!/usr/bin/env python3
"""CPU-only raw-sequence state/innovation replay on the six exposed DEV bases.

No image rendering, ViT forward, training, or held-out split access. Existing
visual score maps are read from the #103 factorial cache; numeric and temporal
channels are recomputed from the locally regenerated raw fixtures.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parent
H3 = ROOT / "research/core_synthesis_2026_12_02/agents/H3_headroom"
I102 = Path(
    "/Users/kuo/Desktop/code/tsrd-i102/research/"
    "i102_temporal_evidence_attribution_2026_12_01"
)
I96 = ROOT / "research/i96_r1_temporal_refinement_2026_11_27"
sys.path.insert(0, str(H3))
import analyze_headroom as h  # noqa: E402
import analyze_local_boundary as local  # noqa: E402

T = h.T
BASES = list(h.BASES)
BOOT = 10_000
BOOT_SEED = 2026120307
EVAL_FAR = 0.01
DETECT_FAR = 0.001
CONTROL_METHODS = (
    "BASE_LMP", "ZFUSE", "ZFUSE_NUM", "TILE_P", "NUM_knn1_m4", "JOINT_P",
)
METHODS = CONTROL_METHODS + (
    "AR_INNOV_FIXED", "AR_INNOV_ADAPT", "CP_STATE",
)
FIT_WINDOW = 256
AR_ORDER = 8
REFIT_EVERY = 16
SCALE_WINDOW = 128
CP_MIN_SEGMENT = 16
CP_PENALTY_FACTOR = 2.0


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_array(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def robust_scale(x: np.ndarray, floor: float = 1e-8) -> float:
    x = np.asarray(x, dtype=np.float64)
    med = np.median(x)
    return max(float(1.4826 * np.median(np.abs(x - med))), floor)


def fit_ar(y: np.ndarray, order: int = AR_ORDER) -> np.ndarray:
    """Ridge AR with intercept on a univariate increment sequence."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) <= order + 2:
        return np.r_[np.mean(y) if len(y) else 0.0, np.zeros(order)]
    target = y[order:]
    x = np.column_stack(
        [np.ones(len(target))]
        + [y[order - lag : len(y) - lag] for lag in range(1, order + 1)]
    )
    gram = x.T @ x
    penalty = np.eye(gram.shape[0]) * 1e-5
    penalty[0, 0] = 0.0
    return np.linalg.solve(gram + penalty, x.T @ target)


def forecast_innovations(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Causal rolling AR(8) one-step residuals, in fixed/adaptive scale units.

    Fit updates use only the preceding 256 increments. The fixed scale is
    estimated from a held-out block in the initial 256 points; the adaptive
    scale uses the preceding 128 residuals. Scores before warm-up are zero.
    """
    x = np.asarray(raw, dtype=np.float64)
    d = np.diff(x, prepend=x[0])
    n = len(d)
    residual = np.zeros(n, dtype=np.float64)
    warm_model = fit_ar(d[: FIT_WINDOW // 2])
    for t in range(FIT_WINDOW // 2, FIT_WINDOW):
        lags = d[t - AR_ORDER : t][::-1]
        residual[t] = d[t] - (warm_model[0] + np.dot(warm_model[1:], lags))
    coeff = fit_ar(d[:FIT_WINDOW])
    for t in range(FIT_WINDOW, n):
        if t > FIT_WINDOW and (t - FIT_WINDOW) % REFIT_EVERY == 0:
            coeff = fit_ar(d[max(0, t - FIT_WINDOW) : t])
        lags = d[t - AR_ORDER : t][::-1]
        residual[t] = d[t] - (coeff[0] + np.dot(coeff[1:], lags))

    # Estimate a non-anomalous reference scale from a later block in warm-up.
    validation = residual[FIT_WINDOW // 2 : FIT_WINDOW]
    fixed = robust_scale(validation)
    fixed_score = np.zeros(n, dtype=np.float64)
    adaptive_score = np.zeros(n, dtype=np.float64)
    for t in range(FIT_WINDOW, n):
        lo = max(FIT_WINDOW, t - SCALE_WINDOW)
        past = residual[lo:t]
        adaptive = robust_scale(past) if len(past) >= 16 else fixed
        fixed_score[t] = abs(residual[t]) / fixed
        adaptive_score[t] = abs(residual[t]) / max(adaptive, fixed * 0.25)
    return fixed_score, adaptive_score


def cp_segments(raw: np.ndarray) -> tuple[list[tuple[int, int]], np.ndarray]:
    """BIC-penalized recursive mean-change segmentation (label-free, offline)."""
    x = np.asarray(raw, dtype=np.float64)
    n = len(x)
    prefix = np.r_[0.0, np.cumsum(x)]
    prefix2 = np.r_[0.0, np.cumsum(x * x)]
    scale = max(robust_scale(x[: min(FIT_WINDOW, n)]), float(np.std(x[: min(FIT_WINDOW, n)])) * 0.25, 1e-8)
    segments: list[tuple[int, int]] = []

    def split(a: int, b: int, depth: int = 0) -> None:
        length = b - a
        if length < 2 * CP_MIN_SEGMENT or depth >= 32:
            segments.append((a, b))
            return
        lo, hi = a + CP_MIN_SEGMENT, b - CP_MIN_SEGMENT
        points = np.arange(lo, hi + 1)
        left_n = points - a
        right_n = b - points
        left_sum = prefix[points] - prefix[a]
        right_sum = prefix[b] - prefix[points]
        left_mean = left_sum / left_n
        right_mean = right_sum / right_n
        gain = (left_n * right_n / length) * (left_mean - right_mean) ** 2 / (scale**2)
        best_i = int(np.argmax(gain))
        penalty = CP_PENALTY_FACTOR * np.log(max(length, 2))
        if float(gain[best_i]) <= penalty:
            segments.append((a, b))
            return
        c = int(points[best_i])
        split(a, c, depth + 1)
        split(c, b, depth + 1)

    split(0, n)
    segments.sort()

    # Give each point the standardized contrast between its regime and the
    # nearest adjacent regime. This is the hypothesized state-membership cue.
    score = np.zeros(n, dtype=np.float64)
    means = np.asarray([x[a:b].mean() for a, b in segments])
    for i, (a, b) in enumerate(segments):
        contrasts = []
        if i > 0:
            contrasts.append(abs(means[i] - means[i - 1]))
        if i + 1 < len(segments):
            contrasts.append(abs(means[i] - means[i + 1]))
        state_surprise = max(contrasts, default=0.0) / scale
        score[a:b] = state_surprise
    return segments, score


def group_for(cond: str) -> str:
    if cond.startswith("WS|"):
        return "WS"
    if cond.startswith("S|"):
        return "S"
    if cond.startswith("W|"):
        return "W"
    if cond.startswith("BEN_"):
        return "BEN"
    return cond


def get_conditions(meta: dict, base: str) -> list[str]:
    conds = sorted(meta[base])
    assert len(conds) == 24
    assert all(meta[base][c]["meta"]["split"] == "DEV" for c in conds)
    return conds


def make_scores(phase: dict, raw_by_condition: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for cond, raw in raw_by_condition.items():
        lmp = h.stitch(phase[f"self|OEWK|LMP_OEWK|{cond}"])
        tile = h.stitch(phase[f"self|OEWK|TILE_P|{cond}"])
        joint = h.stitch(phase[f"self|OEWK|JOINT_P|{cond}"])
        num = h.pn.knn_profile(h.pn.prep(raw), 4, 1)
        ar_fixed, ar_adapt = forecast_innovations(raw)
        _segments, cp_score = cp_segments(raw)
        out[f"{cond}|BASE_LMP"] = lmp
        out[f"{cond}|TILE_P"] = tile
        out[f"{cond}|NUM_knn1_m4"] = num
        out[f"{cond}|JOINT_P"] = joint
        out[f"{cond}|ZFUSE"] = 0.5 * (h.robust_z(lmp) + h.robust_z(tile))
        out[f"{cond}|ZFUSE_NUM"] = 0.5 * (h.robust_z(lmp) + h.robust_z(num))
        out[f"{cond}|AR_INNOV_FIXED"] = ar_fixed
        out[f"{cond}|AR_INNOV_ADAPT"] = ar_adapt
        out[f"{cond}|CP_STATE"] = cp_score
    return out


def condition_metrics(scores: np.ndarray, labels: dict, tau: float, norm_iqr: float) -> dict[str, float]:
    return h.metric_values(scores, labels, tau, norm_iqr)


def bootstrap(values: np.ndarray, seed: int = BOOT_SEED) -> tuple[float, float]:
    x = np.asarray(values, dtype=np.float64)
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(x), size=(BOOT, len(x)))
    means = x[draws].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def run() -> None:
    meta = {p.stem: json.loads(p.read_text()) for p in sorted((H3 / "input_meta").glob("*.json"))}
    assert sorted(meta) == sorted(BASES)
    phase_dir = I102 / "results/factorial"
    phase = {base: np.load(phase_dir / f"{base}.npz", allow_pickle=False) for base in BASES}

    raw: dict[tuple[str, str], np.ndarray] = {}
    labels: dict[tuple[str, str], dict] = {}
    scores: dict[tuple[str, str, str], np.ndarray] = {}
    cp_segments_cache: dict[tuple[str, str], list[tuple[int, int]]] = {}
    raw_hash_rows = []
    all_conditions: dict[str, list[str]] = {}
    for base in BASES:
        all_conditions[base] = get_conditions(meta, base)
        raw_by_condition = {}
        for cond in all_conditions[base]:
            lb = meta[base][cond]["labels"]
            x = local.raw_series(base, cond, meta)
            assert x.shape == (T,) and np.isfinite(x).all()
            raw[(base, cond)] = x
            labels[(base, cond)] = lb
            raw_by_condition[cond] = x
            raw_hash_rows.append(dict(base=base, cond=cond, raw_sha256=sha_array(x)))
            cp_segments_cache[(base, cond)] = cp_segments(x)[0]
        generated = make_scores(phase[base], raw_by_condition)
        for key, value in generated.items():
            cond, method = key.rsplit("|", 1)
            assert value.shape == (T,) and np.isfinite(value).all()
            scores[(base, cond, method)] = value

    # Full candidate pipeline per held-out base: score transform first, then
    # threshold pooled on the other five bases' N0/N1 scores only.
    thresholds: dict[tuple[str, str], float] = {}
    detector_thresholds: dict[tuple[str, str], float] = {}
    threshold_rows = []
    for held in BASES:
        for method in METHODS:
            calib = [
                scores[(base, cond, method)]
                for base in BASES if base != held
                for cond in ("N0", "N1")
            ]
            thresholds[(held, method)] = h.threshold_from(calib, EVAL_FAR)
            detector_thresholds[(held, method)] = h.threshold_from(calib, DETECT_FAR)
            threshold_rows.extend([
                dict(held_base=held, method=method, threshold_role="evaluation_1pct",
                     far=EVAL_FAR, tau=thresholds[(held, method)],
                     calibration="other five DEV bases, pooled N0/N1"),
                dict(held_base=held, method=method, threshold_role="diagnostic_gate_0.1pct",
                     far=DETECT_FAR, tau=detector_thresholds[(held, method)],
                     calibration="other five DEV bases, pooled N0/N1"),
            ])

    rows = []
    trigger_rows = []
    score_hash_rows = []
    for base in BASES:
        for cond in all_conditions[base]:
            lb = labels[(base, cond)]
            group = group_for(cond)
            for method in METHODS:
                s = scores[(base, cond, method)]
                tau = thresholds[(base, method)]
                for metric, value in condition_metrics(
                    s, lb, tau, float(np.quantile(scores[(base, "N0", method)], .75)
                                      - np.quantile(scores[(base, "N0", method)], .25))
                ).items():
                    if np.isfinite(value):
                        rows.append(dict(base=base, cond=cond, group=group, method=method,
                                         metric=metric, value=float(value), tau_1pct=tau))
                gate = s > detector_thresholds[(base, method)]
                events = lb.get("events", [])
                event_mask = np.zeros(T, dtype=bool)
                weak_mask = np.zeros(T, dtype=bool)
                strong_mask = np.zeros(T, dtype=bool)
                for event in events:
                    mask = np.zeros(T, dtype=bool)
                    mask[int(event["start"]):int(event["end"])] = True
                    event_mask |= mask
                    if event["cls"] == "weak":
                        weak_mask |= mask
                    else:
                        strong_mask |= mask
                trigger_rows.append(dict(
                    base=base, cond=cond, group=group, method=method,
                    position=(cond.split("|")[-1] if group == "WS" else
                              cond.split("|")[-1] if group == "S" else "NA"),
                    strong_type=(cond.split("|")[-2] if group in ("WS", "S") else "NA"),
                    gate_threshold=detector_thresholds[(base, method)],
                    trigger_rate=float(gate.mean()), trigger_points=int(gate.sum()),
                    trigger_runs=len(local.strict_runs(gate)),
                    mask_precision=float((gate & event_mask).sum() / max(gate.sum(), 1)),
                    mask_recall=float((gate & event_mask).sum() / max(event_mask.sum(), 1)),
                    strong_mask_precision=float((gate & strong_mask).sum() / max(gate.sum(), 1)),
                    strong_mask_recall=float((gate & strong_mask).sum() / max(strong_mask.sum(), 1)),
                    weak_mask_precision=float((gate & weak_mask).sum() / max(gate.sum(), 1)),
                    weak_mask_recall=float((gate & weak_mask).sum() / max(weak_mask.sum(), 1)),
                    mask_target_points=int(event_mask.sum()),
                ))
                score_hash_rows.append(dict(
                    base=base, cond=cond, method=method, score_sha256=sha_array(s)
                ))

    condition_df = pd.DataFrame(rows)
    trigger_df = pd.DataFrame(trigger_rows)
    condition_df.to_csv(OUT / "condition_metrics.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(OUT / "thresholds.csv", index=False)
    trigger_df.to_csv(OUT / "trigger_diagnostics.csv", index=False)
    pd.DataFrame(raw_hash_rows).to_csv(OUT / "regenerated_raw_hashes.csv", index=False)
    pd.DataFrame(score_hash_rows).to_csv(OUT / "score_hashes.csv", index=False)

    summary_rows = []
    paired_rows = []
    metric_groups = [
        ("WS", "WS"),
        ("S", "S"),
        ("WS_SAME", "WS"),
        ("WS_NEAR", "WS"),
        ("WS_FAR", "WS"),
        ("W", "W"),
        ("N0", "N0"),
        ("N1", "N1"),
        ("BEN", "BEN"),
        ("BEN_LVL", "BEN"),
        ("BEN_AMP", "BEN"),
    ]
    for group_name, group in metric_groups:
        sub = condition_df[condition_df.group == group]
        if group_name.startswith("WS_"):
            pos = group_name.removeprefix("WS_")
            sub = sub[sub.cond.str.endswith(f"|{pos}")]
        elif group_name in ("BEN_LVL", "BEN_AMP"):
            sub = sub[sub.cond == group_name]
        for method in METHODS:
            msub = sub[sub.method == method]
            for metric, metric_df in msub.groupby("metric", sort=True):
                per_base = metric_df.groupby("base", sort=True).value.mean()
                vals = per_base.to_numpy(dtype=float)
                lo, hi = bootstrap(vals)
                summary_rows.append(dict(
                    group=group_name, method=method, metric=metric,
                    mean=float(vals.mean()), ci95_low=lo, ci95_high=hi,
                    n_base=len(vals), n_condition=len(metric_df),
                ))
        for method in METHODS:
            if method in CONTROL_METHODS:
                continue
            for control in CONTROL_METHODS:
                common = sub[sub.method.isin((method, control))]
                for metric, mdf in common.groupby("metric", sort=True):
                    per = mdf.groupby(["base", "method"], sort=True).value.mean().unstack("method")
                    if method not in per or control not in per:
                        continue
                    pair = per[[method, control]].dropna()
                    if len(pair) < 2:
                        continue
                    delta = (pair[method] - pair[control]).to_numpy(dtype=float)
                    lo, hi = bootstrap(delta)
                    paired_rows.append(dict(
                        group=group_name, method=method, control=control,
                        metric=metric, mean_diff=float(delta.mean()),
                        ci95_low=lo, ci95_high=hi, positive_bases=int((delta > 0).sum()),
                        negative_bases=int((delta < 0).sum()), n_base=len(delta),
                    ))
    pd.DataFrame(summary_rows).to_csv(OUT / "metric_summary.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(OUT / "paired_deltas.csv", index=False)

    trigger_summary = []
    for (method, group, strong_type), sub in trigger_df.groupby(
        ["method", "group", "strong_type"], sort=True
    ):
        per_base = sub.groupby("base", sort=True)
        rates = per_base.trigger_rate.mean().to_numpy(dtype=float)
        lo, hi = bootstrap(rates)
        trigger_summary.append(dict(
            method=method, group=group, strong_type=strong_type,
            mean_condition_trigger_rate=float(rates.mean()),
            ci95_low=lo, ci95_high=hi, n_base=len(rates),
            any_trigger_condition_rate=float((sub.trigger_points > 0).mean()),
            mean_mask_precision=float(sub.mask_precision.mean()),
            mean_mask_recall=float(sub.mask_recall.mean()),
            mean_strong_mask_precision=float(sub.strong_mask_precision.mean()),
            mean_strong_mask_recall=float(sub.strong_mask_recall.mean()),
            mean_weak_mask_precision=float(sub.weak_mask_precision.mean()),
            mean_weak_mask_recall=float(sub.weak_mask_recall.mean()),
        ))
    pd.DataFrame(trigger_summary).to_csv(OUT / "trigger_summary.csv", index=False)
    trigger_by_condition = []
    for (method, cond), sub in trigger_df.groupby(["method", "cond"], sort=True):
        per_base = sub.groupby("base", sort=True).trigger_rate.mean().to_numpy(dtype=float)
        lo, hi = bootstrap(per_base)
        trigger_by_condition.append(dict(
            method=method, cond=cond, group=group_for(cond),
            mean_trigger_rate=float(per_base.mean()), ci95_low=lo, ci95_high=hi,
            n_base=len(per_base),
            conditions_with_any_trigger=int((sub.groupby("base").trigger_points.sum() > 0).sum()),
            mean_mask_precision=float(sub.mask_precision.mean()),
            mean_mask_recall=float(sub.mask_recall.mean()),
            mean_strong_mask_precision=float(sub.strong_mask_precision.mean()),
            mean_strong_mask_recall=float(sub.strong_mask_recall.mean()),
            mean_weak_mask_precision=float(sub.weak_mask_precision.mean()),
            mean_weak_mask_recall=float(sub.weak_mask_recall.mean()),
        ))
    pd.DataFrame(trigger_by_condition).to_csv(OUT / "trigger_by_condition.csv", index=False)

    input_paths = [
        Path(__file__),
        OUT / "test_replay_state.py",
        H3 / "analyze_headroom.py",
        H3 / "analyze_local_boundary.py",
        I96 / "code/vendor_i94/i94_eval.py",
        I96 / "code/vendor_i94/p2x_numeric.py",
    ]
    input_paths += sorted((H3 / "input_meta").glob("*.json"))
    input_paths += [phase_dir / f"{base}.npz" for base in BASES]
    input_hashes = [
        dict(path=str(path), sha256=sha_file(path), bytes=path.stat().st_size)
        for path in input_paths
    ]
    output_names = [
        "condition_metrics.csv", "metric_summary.csv", "paired_deltas.csv",
        "thresholds.csv", "trigger_diagnostics.csv", "trigger_summary.csv",
        "trigger_by_condition.csv",
        "regenerated_raw_hashes.csv", "score_hashes.csv",
    ]
    if (OUT / "S2E_STATE_REPORT.md").exists():
        output_names.append("S2E_STATE_REPORT.md")
    manifest = dict(
        experiment="causal AR forecast innovations and BIC mean-change state score",
        model="openai/gpt-6-luna", variant="xhigh",
        no_new_encode=True, no_vit_forward=True, no_training=True,
        confirm_accessed=False, exploratory=True,
        bases=BASES, conditions_per_base={b: len(all_conditions[b]) for b in BASES},
        methods=list(METHODS), controls=list(CONTROL_METHODS),
        calibration=(
            "Every arm's full score pipeline calibrated independently at LOBO 1%; "
            "pooled N0/N1 scores from other five bases only. Separate 0.1% "
            "diagnostic gates use the same other-five N0/N1 rule."
        ),
        metric_unit="conditions equally averaged within base; paired bootstrap over base",
        bootstrap=dict(draws=BOOT, seed=BOOT_SEED, ci="percentile 95%"),
        runtime=dict(
            python=sys.version.split()[0], numpy=np.__version__,
            scipy=scipy.__version__, pandas=pd.__version__,
            scikit_learn=sklearn.__version__,
        ),
        innovation=dict(order=AR_ORDER, fit_window=FIT_WINDOW, refit_every=REFIT_EVERY,
                        scale_window=SCALE_WINDOW, causal=True),
        change_point=dict(min_segment=CP_MIN_SEGMENT, penalty_factor=CP_PENALTY_FACTOR,
                          recursion="binary segmentation on raw-level mean SSE gain",
                          score="constant segment score from nearest adjacent segment mean contrast / initial robust level scale"),
        raw_parity_note=(
            "Raw is locally regenerated and known not bit-identical to archived renderer inputs; "
            "all numeric results are exploratory. Existing visual score cache is used unchanged."
        ),
        input_hashes=input_hashes,
        output_hashes={name: sha_file(OUT / name) for name in output_names},
    )
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "bases": len(BASES), "conditions": sum(map(len, all_conditions.values())),
        "methods": len(METHODS), "metric_rows": len(condition_df),
        "paired_rows": len(paired_rows), "out": str(OUT),
    }, indent=2))


def self_test() -> None:
    x = np.r_[np.zeros(96), np.full(64, 8.0), np.zeros(96)]
    segments, state = cp_segments(x)
    assert len(segments) >= 2
    assert state.shape == x.shape and np.isfinite(state).all()
    fixed, adaptive = forecast_innovations(np.sin(np.arange(400) * 0.1))
    assert fixed.shape == adaptive.shape == (400,)
    assert np.isfinite(fixed).all() and np.isfinite(adaptive).all()
    assert np.all(fixed[:FIT_WINDOW] == 0)
    assert np.all(adaptive[:FIT_WINDOW] == 0)
    print("self_test: 5 assertions passed")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        run()
