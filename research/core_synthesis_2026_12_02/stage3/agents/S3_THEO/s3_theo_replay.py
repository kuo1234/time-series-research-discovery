#!/usr/bin/env python3
"""Replayable, NumPy-only DEV diagnostics and synthetic tests for S3_THEO.

No CLIP forward passes are used.  DEV data are read-only and exploratory.
Run from any directory:
    python3 s3_theo_replay.py
Outputs are written beside this script.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEV_DIR = Path(
    "/Users/kuo/Desktop/code/tsrd-i102/research/"
    "i102_temporal_evidence_attribution_2026_12_01/results/factorial"
)
META_DIR = Path(
    "/Users/kuo/Desktop/code/tsrd-core/research/"
    "core_synthesis_2026_12_02/agents/H3_headroom/input_meta"
)
WIN, STEP, T = 240, 60, 1440
STARTS = np.arange(0, T - WIN + 1, STEP)
V, COLS = len(STARTS), np.arange(WIN)
SEED_NAMESPACE = "S3:TOY:THEO"
SEED_START = 202712050101


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def robust_z(x: np.ndarray, axis: int | None = None) -> np.ndarray:
    med = np.median(x, axis=axis, keepdims=True)
    mad = np.median(np.abs(x - med), axis=axis, keepdims=True) * 1.4826
    sd = np.std(x, axis=axis, keepdims=True)
    scale = np.where(mad > 1e-10, mad, np.maximum(sd, 1e-10))
    return (x - med) / scale


def stitch(matrix: np.ndarray) -> np.ndarray:
    out = np.zeros(T, dtype=float)
    count = np.zeros(T, dtype=float)
    for row, start in zip(matrix, STARTS):
        out[start : start + WIN] += row
        count[start : start + WIN] += 1.0
    return out / count


def max_stitch(matrix: np.ndarray) -> np.ndarray:
    out = np.full(T, -np.inf, dtype=float)
    for row, start in zip(matrix, STARTS):
        out[start : start + WIN] = np.maximum(
            out[start : start + WIN], row
        )
    return out


def interval_mask(events: list[dict], cls: str | None = None) -> np.ndarray:
    m = np.zeros(T, dtype=bool)
    for ev in events:
        event_class = ev.get("cls", ev.get("class"))
        if cls is not None and event_class != cls:
            continue
        m[int(ev["start"]) : int(ev["end"])] = True
    return m


def distance_to(mask: np.ndarray) -> np.ndarray:
    idx = np.flatnonzero(mask)
    if not len(idx):
        return np.full(T, T + 1, dtype=int)
    return np.min(np.abs(np.arange(T)[:, None] - idx[None, :]), axis=1)


def percentile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(np.asarray(values, float), q))


def dev_analysis(input_paths: list[Path]) -> tuple[list[dict], dict]:
    """Compare WS/S view cells to paired N0/N1 coordinate references."""
    rows: list[dict] = []
    base_names = sorted(p.stem for p in DEV_DIR.glob("*.npz"))
    for base in base_names:
        npz_path = DEV_DIR / f"{base}.npz"
        meta_path = META_DIR / f"{base}.json"
        input_paths.extend([npz_path, meta_path])
        data = np.load(npz_path, allow_pickle=False)
        meta = json.loads(meta_path.read_text())
        prefix = "self|OEWK|LMP_OEWK|"
        normal = np.stack(
            [data[prefix + "N0"], data[prefix + "N1"]], axis=0
        ).astype(float)
        nref = normal.mean(axis=0)
        null_scale = float(1.4826 * np.median(np.abs(normal - np.median(normal))))
        null_scale = max(null_scale, 1e-12)

        for cond, item in meta.items():
            events = item["labels"].get("events", [])
            if not events:
                continue
            key = prefix + cond
            if key not in data.files:
                continue
            score = data[key].astype(float)
            delta = score - nref
            all_event = interval_mask(events)
            stitched_delta = stitch(delta)
            all_dist = distance_to(all_event)

            for cls in ("weak", "strong"):
                class_events = [ev for ev in events if ev.get("cls") == cls]
                for event_no, ev in enumerate(class_events):
                    one = interval_mask([ev])
                    # Exclude all labeled event cells from off-event/halo controls.
                    off = ~all_event
                    d = distance_to(one)
                    hit_rows = np.zeros(V, dtype=bool)
                    q = np.zeros(V, dtype=float)
                    for i, start in enumerate(STARTS):
                        overlap = max(
                            0,
                            min(int(ev["end"]), int(start + WIN))
                            - max(int(ev["start"]), int(start)),
                        )
                        q[i] = overlap / WIN
                        hit_rows[i] = overlap > 0

                    # Cell-level row groups: event-bearing views versus views
                    # that do not contain this class instance.
                    loc_times = STARTS[:, None] + COLS[None, :]
                    local_off = off[loc_times]
                    hit_off = local_off & hit_rows[:, None]
                    clean_off = local_off & ~hit_rows[:, None]
                    event_cells = one[loc_times]
                    hit_event_delta = float(np.mean(delta[event_cells])) if event_cells.any() else 0.0
                    hit_off_delta = float(np.mean(delta[hit_off])) if hit_off.any() else 0.0
                    clean_off_delta = float(np.mean(delta[clean_off])) if clean_off.any() else 0.0

                    # A raw view-level context lift should co-vary with fraction
                    # of the view occupied by the event; this is only descriptive.
                    row_delta = np.mean(delta, axis=1)
                    slope = 0.0
                    if np.std(q) > 1e-10:
                        slope = float(np.polyfit(q, row_delta, 1)[0] / null_scale)

                    def band_mean(lo: int, hi: int) -> float | None:
                        m = (~all_event) & (d >= lo) & (d < hi)
                        return float(np.mean(stitched_delta[m]) / null_scale) if m.any() else None

                    rows.append(
                        {
                            "base": base,
                            "condition": cond,
                            "class": cls,
                            "event_no": event_no,
                            "start": int(ev["start"]),
                            "end": int(ev["end"]),
                            "n_hit_views": int(hit_rows.sum()),
                            "max_view_fraction": float(q.max()),
                            "event_cell_delta_null_sd": float(
                                np.mean(stitched_delta[one]) / null_scale
                            ),
                            "view_hit_event_delta_null_sd": hit_event_delta / null_scale,
                            "view_hit_off_delta_null_sd": hit_off_delta / null_scale,
                            "view_clean_off_delta_null_sd": clean_off_delta / null_scale,
                            "halo_1_32_null_sd": band_mean(1, 33),
                            "halo_33_120_null_sd": band_mean(33, 121),
                            "halo_121_239_null_sd": band_mean(121, 240),
                            "row_lift_slope_per_fraction_null_sd": slope,
                        }
                    )

    summary: dict[str, dict] = {}
    fields = [
        "event_cell_delta_null_sd",
        "view_hit_off_delta_null_sd",
        "view_clean_off_delta_null_sd",
        "halo_1_32_null_sd",
        "halo_33_120_null_sd",
        "halo_121_239_null_sd",
        "row_lift_slope_per_fraction_null_sd",
    ]
    for cls in ("weak", "strong"):
        subset = [r for r in rows if r["class"] == cls]
        def finite_values(field: str) -> list[float]:
            return [
                float(r[field])
                for r in subset
                if r[field] is not None and np.isfinite(r[field])
            ]

        summary[cls] = {
            "n_base_condition_events": len(subset),
            "median": {
                field: float(np.median(finite_values(field)))
                if finite_values(field)
                else None
                for field in fields
            },
            "positive_base_count": {
                field: sum(
                    1
                    for b in sorted({r["base"] for r in subset})
                    if any(
                        r[field] is not None and np.isfinite(r[field])
                        for r in subset
                        if r["base"] == b
                    )
                    and np.median(
                        [
                            r[field]
                            for r in subset
                            if r["base"] == b
                            and r[field] is not None
                            and np.isfinite(r[field])
                        ]
                    ) > 0
                )
                for field in fields
            },
        }
    return rows, summary


def null_matrix(rng: np.random.Generator, base_scale: float = 1.0) -> np.ndarray:
    """Toy view×time scores with overlap-correlated time noise and row effects."""
    shared = rng.normal(size=T)
    shared = np.convolve(shared, np.array([0.55, 0.30, 0.15]), mode="same")
    shared /= max(float(np.std(shared)), 1e-10)
    row_offset = rng.normal(0.0, 0.28, V)
    local = rng.normal(size=(V, WIN))
    periodic = 0.08 * np.sin(2 * np.pi * COLS / 48.0)[None, :]
    matrix = (
        0.42 * shared[STARTS[:, None] + COLS[None, :]]
        + 0.70 * local
        + row_offset[:, None]
        + periodic
    )
    return matrix * base_scale


def inject_events(
    matrix: np.ndarray, events: list[dict], context_gamma: float = 0.16,
    occupancy_masking: float = 0.25,
) -> np.ndarray:
    """Inject local sensitivity plus view-global context leakage.

    For event e and view v, q_ve is its fraction of the 240-point view.
    Local strength is A_e * (1 - kappa_e*q_ve); all columns in that view
    receive gamma*A_e*q_ve. A weak event is attenuated if another strong event
    shares the view. These are explicit toy assumptions, not measured CLIP laws.
    """
    out = matrix.copy()
    for ev in events:
        start, end = int(ev["start"]), int(ev["end"])
        amp = float(ev["amp"])
        kappa = float(ev.get("kappa", 0.75))
        for i, view_start in enumerate(STARTS):
            overlap = max(0, min(end, int(view_start + WIN)) - max(start, int(view_start)))
            if overlap <= 0:
                continue
            q = overlap / WIN
            row_factor = 1.0
            if ev.get("class") == "weak":
                for other in events:
                    if other.get("class") != "strong":
                        continue
                    ov2 = max(
                        0,
                        min(int(other["end"]), int(view_start + WIN))
                        - max(int(other["start"]), int(view_start)),
                    )
                    row_factor *= 1.0 / (
                        1.0 + occupancy_masking * float(other["amp"]) * ov2 / WIN
                    )
            out[i] += context_gamma * amp * q
            lo, hi = max(start, int(view_start)), min(end, int(view_start + WIN))
            local_lo, local_hi = lo - int(view_start), hi - int(view_start)
            local_amp = amp * max(0.10, 1.0 - kappa * q) * row_factor
            out[i, local_lo:local_hi] += local_amp
    return out


def fisher_survival(z: np.ndarray, sorted_null_z: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(sorted_null_z, z, side="left")
    p = (len(sorted_null_z) - idx + 1.0) / (len(sorted_null_z) + 1.0)
    p = np.clip(p, 1.0 / (len(sorted_null_z) + 1.0), 1.0)
    return stitch(-2.0 * np.log(p))


def score_methods(matrix: np.ndarray, sorted_null_z: np.ndarray) -> dict[str, np.ndarray]:
    z = robust_z(matrix, axis=1)
    return {
        "mean_raw": stitch(matrix),
        "mean_robust_z": stitch(z),
        "max_robust_z": max_stitch(z),
        "tail_fisher_cal": fisher_survival(z, sorted_null_z),
    }


def ap_score(score: np.ndarray, positive: np.ndarray) -> float:
    npos = int(positive.sum())
    if npos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    labels = positive[order].astype(float)
    tp = np.cumsum(labels)
    precision = tp / (np.arange(len(labels)) + 1.0)
    return float(np.sum(precision * labels) / npos)


def false_episodes(pred: np.ndarray, allowed: np.ndarray) -> float:
    outside_pred = pred & allowed
    starts = outside_pred & ~np.r_[False, outside_pred[:-1]]
    return float(starts.sum() / (T / 1000.0))


def metric_one(
    scores: dict[str, np.ndarray], thresholds: dict[str, float], events: list[dict]
) -> dict[str, dict[str, float]]:
    weak = interval_mask(events, "weak")
    strong = interval_mask(events, "strong")
    all_ev = weak | strong
    dist = distance_to(all_ev)
    allowed = (~all_ev) & (dist > 8)
    out: dict[str, dict[str, float]] = {}
    for name, s in scores.items():
        pred = s >= thresholds[name]
        vals: dict[str, float] = {
            "point_far": float(np.mean(pred[allowed])) if allowed.any() else float("nan"),
            "false_episodes_per_1k": false_episodes(pred, allowed),
        }
        if weak.any():
            vals["weak_ap"] = ap_score(s, weak)
            vals["weak_recall"] = float(np.mean(pred[weak]))
        if strong.any():
            vals["strong_coverage"] = float(np.mean(pred[strong]))
            if int(strong.sum()) >= 64:
                ix = np.flatnonzero(strong)
                center = int((ix[0] + ix[-1]) // 2)
                inner = np.zeros(T, dtype=bool)
                inner[max(0, center - 32) : min(T, center + 32)] = True
                vals["inner64"] = float(np.mean(pred[inner]))
        out[name] = vals
    return out


def summarize_replicates(records: list[dict]) -> dict:
    fields = sorted({k for r in records for k in r})
    result = {}
    for field in fields:
        vals = np.asarray([r[field] for r in records if field in r and np.isfinite(r[field])], float)
        if len(vals):
            mean = float(np.mean(vals))
            se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            result[field] = {
                "mean": mean,
                "ci95_low": mean - 1.96 * se,
                "ci95_high": mean + 1.96 * se,
                "n": int(len(vals)),
            }
    return result


def rng_for(stream: int, replicate: int, scenario: int = 0) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence([SEED_START, stream, replicate, scenario])
    )


def event_scenarios() -> dict[str, list[dict]]:
    return {
        "W_SPIKE4": [
            {"class": "weak", "start": 700, "end": 704, "amp": 0.62}
        ],
        "W_SHIFT32": [
            {"class": "weak", "start": 684, "end": 716, "amp": 0.52}
        ],
        "S_SPIKE4": [
            {"class": "strong", "start": 640, "end": 644, "amp": 5.0}
        ],
        "S_SHIFT128": [
            {"class": "strong", "start": 516, "end": 644, "amp": 2.7}
        ],
        "WS_SAME": [
            {"class": "strong", "start": 640, "end": 644, "amp": 5.0},
            {"class": "weak", "start": 668, "end": 672, "amp": 0.62},
        ],
        "WS_NEAR": [
            {"class": "strong", "start": 420, "end": 548, "amp": 2.7},
            {"class": "weak", "start": 668, "end": 672, "amp": 0.62},
        ],
        "WS_FAR": [
            {"class": "strong", "start": 240, "end": 368, "amp": 2.7},
            {"class": "weak", "start": 668, "end": 672, "amp": 0.62},
        ],
    }


def simulate_window_model(n_fit: int = 500, n_threshold: int = 500, n_test: int = 400) -> dict:
    # Fit per-row null tail ranks on one independent normal stream.
    z_pool = []
    for r in range(n_fit):
        mat = null_matrix(rng_for(1, r))
        z_pool.append(robust_z(mat, axis=1).ravel())
    sorted_null_z = np.sort(np.concatenate(z_pool))

    # Independent null sample gives each fused statistic its own pooled 1% point-FAR cutoff.
    threshold_values: dict[str, list[np.ndarray]] = {}
    for r in range(n_threshold):
        mat = null_matrix(rng_for(2, r))
        sm = score_methods(mat, sorted_null_z)
        for name, val in sm.items():
            threshold_values.setdefault(name, []).append(val)
    thresholds = {
        name: percentile(np.concatenate(vals), 0.99)
        for name, vals in threshold_values.items()
    }
    null_realized = {
        name: float(np.mean(np.concatenate(vals) >= thresholds[name]))
        for name, vals in threshold_values.items()
    }

    scenario_output = {}
    for si, (scenario, events) in enumerate(event_scenarios().items()):
        by_method: dict[str, list[dict]] = {name: [] for name in thresholds}
        for r in range(n_test):
            mat = null_matrix(rng_for(3, r, si))
            mat = inject_events(mat, events)
            sm = score_methods(mat, sorted_null_z)
            one = metric_one(sm, thresholds, events)
            for name in thresholds:
                by_method[name].append(one[name])
        scenario_output[scenario] = {
            name: summarize_replicates(by_method[name]) for name in thresholds
        }
    return {
        "replicates": {
            "fit_tail": n_fit,
            "fit_threshold": n_threshold,
            "test_per_scenario": n_test,
        },
        "thresholds_1pct_pooled": thresholds,
        "calibration_sample_far": null_realized,
        "scenario_metrics": scenario_output,
    }


def simulate_calibration_and_scale(n: int = 250) -> dict:
    """Illustrate pooled-vs-base FAR and event contamination of per-series z."""
    # Pooled score thresholds trained on equally represented low/mid/high scale groups.
    scales = [0.65, 1.0, 1.75]
    pooled_raw, pooled_z = [], []
    raw_null_by_scale: dict[float, list[np.ndarray]] = {s: [] for s in scales}
    for bi, scale in enumerate(scales):
        for r in range(n):
            m = null_matrix(rng_for(4, r, bi), base_scale=scale)
            raw = stitch(m)
            z = stitch(robust_z(m, axis=1))
            pooled_raw.append(raw)
            pooled_z.append(z)
            raw_null_by_scale[scale].append(raw)
    raw_thr = percentile(np.concatenate(pooled_raw), 0.99)
    z_thr = percentile(np.concatenate(pooled_z), 0.99)

    by_scale = {}
    for bi, scale in enumerate(scales):
        far_raw, far_z, recall_raw, recall_z = [], [], [], []
        for r in range(n):
            rng = rng_for(5, r, bi)
            null = null_matrix(rng, base_scale=scale)
            # Label-free weak local effect added in score space.
            ev = [{"class": "weak", "start": 700, "end": 704, "amp": 1.15}]
            alt = inject_events(null, ev, context_gamma=0.0, occupancy_masking=0.0)
            nr = stitch(null)
            nz = stitch(robust_z(null, axis=1))
            ar = stitch(alt)
            az = stitch(robust_z(alt, axis=1))
            mask = interval_mask(ev, "weak")
            far_raw.append(float(np.mean(nr >= raw_thr)))
            far_z.append(float(np.mean(nz >= z_thr)))
            recall_raw.append(float(np.mean(ar[mask] >= raw_thr)))
            recall_z.append(float(np.mean(az[mask] >= z_thr)))
        # Label-aware matched-FP diagnostic: each base's own null 99th percentile.
        local_raw_thr = percentile(np.concatenate(raw_null_by_scale[scale]), 0.99)
        local_z_thr = z_thr  # robust-z is already scale normalized, still use its pooled legal cutoff.
        matched_recall_raw, matched_recall_z = [], []
        for r in range(n):
            rng = rng_for(6, r, bi)
            null = null_matrix(rng, base_scale=scale)
            ev = [{"class": "weak", "start": 700, "end": 704, "amp": 1.15}]
            alt = inject_events(null, ev, context_gamma=0.0, occupancy_masking=0.0)
            mask = interval_mask(ev, "weak")
            matched_recall_raw.append(
                float(np.mean(stitch(alt)[mask] >= local_raw_thr))
            )
            matched_recall_z.append(
                float(np.mean(stitch(robust_z(alt, axis=1))[mask] >= local_z_thr))
            )
        by_scale[str(scale)] = {
            "pooled_threshold_far_raw": float(np.mean(far_raw)),
            "pooled_threshold_far_robust_z": float(np.mean(far_z)),
            "pooled_threshold_weak_recall_raw": float(np.mean(recall_raw)),
            "pooled_threshold_weak_recall_robust_z": float(np.mean(recall_z)),
            "matched_base_fp_weak_recall_raw": float(np.mean(matched_recall_raw)),
            "matched_base_fp_weak_recall_robust_z": float(np.mean(matched_recall_z)),
        }

    # Sweep duration fraction for a single persistent score uplift. Shows both
    # median-centering failure and scale changes under per-sequence robust-z.
    durations = [8, 32, 128, 384, 720, 900, 1200]
    contamination = {}
    for length in durations:
        ratios, z_signal = [], []
        for r in range(n):
            x = rng_for(7, r, length).normal(size=T)
            base_scale = 1.4826 * np.median(np.abs(x - np.median(x)))
            event_mask = np.zeros(T, dtype=bool)
            start = (T - length) // 2
            event_mask[start : start + length] = True
            y = x + 3.0 * event_mask
            scale = 1.4826 * np.median(np.abs(y - np.median(y)))
            yz = robust_z(y)
            ratios.append(float(scale / max(base_scale, 1e-10)))
            z_signal.append(float(np.median(yz[event_mask])))
        contamination[str(length)] = {
            "event_fraction": length / T,
            "median_robust_scale_ratio": float(np.median(ratios)),
            "median_event_robust_z": float(np.median(z_signal)),
        }
    return {
        "base_scale_groups": scales,
        "replicates_per_group": n,
        "pooled_thresholds": {
            "raw": raw_thr,
            "robust_z": z_thr,
            "target_nominal_far": 0.01,
        },
        "per_base_operating_points": by_scale,
        "event_fraction_robust_z_contamination": contamination,
    }


def ap_from_arrays(scores: np.ndarray, labels: np.ndarray) -> float:
    return ap_score(scores.ravel(), labels.ravel())


def simulate_context_and_identifiability(n: int = 500) -> dict:
    """Context swap with unchanged marginal distribution; semantic step alias."""
    rng_train = np.random.default_rng(np.random.SeedSequence([SEED_START, 8, 0]))
    period, sigma = 40, 0.35
    t = np.arange(T)
    state = np.where((t % period) < (period // 2), 1.0, -1.0)
    train = []
    for _ in range(n):
        train.append(state + rng_train.normal(0, sigma, T))
    train = np.asarray(train)
    mu_global = float(np.median(train))
    sig_global = float(1.4826 * np.median(np.abs(train - mu_global)))
    mu_state = {
        1.0: float(np.mean(train[:, state == 1.0])),
        -1.0: float(np.mean(train[:, state == -1.0])),
    }
    # Null score thresholds for two label-free score maps.
    global_null, contextual_null = [], []
    for r in range(n):
        rng = np.random.default_rng(np.random.SeedSequence([SEED_START, 9, r]))
        x = state + rng.normal(0, sigma, T)
        sg = np.abs(x - mu_global) / max(sig_global, 1e-10)
        sc = np.abs(x - np.where(state > 0, mu_state[1.0], mu_state[-1.0])) / sigma
        global_null.append(sg)
        contextual_null.append(sc)
    th_global = percentile(np.concatenate(global_null), 0.99)
    th_context = percentile(np.concatenate(contextual_null), 0.99)
    event = np.zeros(T, dtype=bool)
    event[700:732] = True
    score_alt_global, score_alt_context, recall_g, recall_c = [], [], [], []
    for r in range(n):
        rng = np.random.default_rng(np.random.SeedSequence([SEED_START, 10, r]))
        x = state + rng.normal(0, sigma, T)
        # Flip the expected state value for a fixed 32-point contextual anomaly.
        x[event] = -state[event] + rng.normal(0, sigma, int(event.sum()))
        sg = np.abs(x - mu_global) / max(sig_global, 1e-10)
        expected = np.where(state > 0, mu_state[1.0], mu_state[-1.0])
        sc = np.abs(x - expected) / sigma
        score_alt_global.append(sg)
        score_alt_context.append(sc)
        recall_g.append(float(np.mean(sg[event] >= th_global)))
        recall_c.append(float(np.mean(sc[event] >= th_context)))
    labels = np.broadcast_to(event, (n, T))

    # Two possible meanings (benign regime change vs anomalous level shift)
    # can have exactly the same observed sequence and hence the same score.
    rng = np.random.default_rng(np.random.SeedSequence([SEED_START, 11, 0]))
    x = rng.normal(0, 1, T)
    x[720:] += 2.0
    world_benign = x.copy()
    world_anomalous = x.copy()
    observed_hash_equal = hashlib.sha256(world_benign.tobytes()).hexdigest() == hashlib.sha256(
        world_anomalous.tobytes()
    ).hexdigest()
    labels_differ = not np.array_equal(
        np.r_[np.zeros(720, dtype=bool), np.zeros(T - 720, dtype=bool)],
        np.r_[np.zeros(720, dtype=bool), np.ones(T - 720, dtype=bool)],
    )
    return {
        "n_train_and_test_replicates": n,
        "period": period,
        "state_means_estimated_from_normal_train": mu_state,
        "global_marginal_null_threshold_1pct": th_global,
        "context_residual_null_threshold_1pct": th_context,
        "context_swap": {
            "event": [700, 732],
            "global_marginal_novelty_ap": ap_from_arrays(
                np.asarray(score_alt_global), labels
            ),
            "context_residual_ap": ap_from_arrays(
                np.asarray(score_alt_context), labels
            ),
            "global_marginal_recall_at_1pct": float(np.mean(recall_g)),
            "context_residual_recall_at_1pct": float(np.mean(recall_c)),
            "interpretation": "The anomaly preserves the global +/-1 marginal but violates the phase-conditioned state.",
        },
        "semantic_identifiability_counterexample": {
            "same_observed_series_sha256": observed_hash_equal,
            "labels_differ": labels_differ,
            "implication": "A score-only label-free rule must return the same output in both worlds; semantics require context, assumptions, or external labels.",
        },
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    input_paths: list[Path] = []
    dev_rows, dev_summary = dev_analysis(input_paths)
    window = simulate_window_model()
    calibration = simulate_calibration_and_scale()
    context = simulate_context_and_identifiability()
    hashes = {str(p): sha256(p) for p in sorted(set(input_paths))}
    output = {
        "metadata": {
            "seed_namespace": SEED_NAMESPACE,
            "seed_start": SEED_START,
            "seed_streams": {
                "1": "empirical per-view null tail CDF fit",
                "2": "independent pooled null thresholds",
                "3": "event test matrices (scenario id is a seed coordinate)",
                "4-7": "calibration/robust-z contamination diagnostics",
                "8-11": "context and semantic identifiability simulations",
            },
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch_used": False,
            "encode_forwards": 0,
            "dev_inputs_sha256": hashes,
        },
        "dev_exploratory": {
            "warning": "Exposed DEV data; descriptive only, not confirmation.",
            "n_events": len(dev_rows),
            "summary": dev_summary,
        },
        "window_model_toy": window,
        "pooled_vs_matched_fp_and_z_contamination_toy": calibration,
        "context_and_identifiability_toy": context,
    }
    write_csv(HERE / "dev_view_diagnostics.csv", dev_rows)
    results_path = HERE / "s3_theo_results.json"
    csv_path = HERE / "dev_view_diagnostics.csv"
    results_path.write_text(
        json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    manifest = {
        "seed_namespace": SEED_NAMESPACE,
        "seed_start": SEED_START,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch_used": False,
        "encode_forwards": 0,
        "script_sha256": sha256(Path(__file__).resolve()),
        "input_sha256": hashes,
        "output_sha256": {
            results_path.name: sha256(results_path),
            csv_path.name: sha256(csv_path),
        },
    }
    (HERE / "s3_theo_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({
        "output": str(results_path),
        "manifest": str(HERE / "s3_theo_manifest.json"),
        "dev_rows": len(dev_rows),
        "sha256_input_files": len(hashes),
        "toy_scenarios": len(window["scenario_metrics"]),
        "seed_namespace": SEED_NAMESPACE,
        "seed_start": SEED_START,
    }, indent=2))


if __name__ == "__main__":
    main()
