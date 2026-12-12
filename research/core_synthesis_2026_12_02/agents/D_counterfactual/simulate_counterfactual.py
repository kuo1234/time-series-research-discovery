#!/usr/bin/env python3
"""Monte Carlo toy study of paired interventions and context contamination.

The model is intentionally small and transparent: AR(1) raw series -> 8-point
patch moments -> softmax context pooling at three window scales -> kNN normal
memory -> bounded distance score -> overlap stitch.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import softmax
from sklearn.metrics import average_precision_score


OUT = Path(__file__).resolve().parent
SEED = 2026120204
PATCH = 8
T = 1024
N_PATCH = T // PATCH
ALPHA = 0.22
ATTN_TEMP = 0.50
KNN_K = 5
DIST_SCALE = 0.40
CONTEXT_SHRINK = 1.50
HALO_GAIN = 0.65
WINDOWS = ((30, 8), (16, 4), (8, 2))  # (support in patches, stride)
SHORT_WINDOWS = ((8, 2),)
POSITIONS = {"SAME": 24, "NEAR": 120, "FAR": 300}
EVENTS = ("spike", "frequency", "long_shift", "novel_kurtosis")
TRAIN_EVENTS = EVENTS[:3]
METHODS = ("global", "local", "did", "invariant", "metric", "short", "fusion", "robust")
N_TRAIN = 160
N_TEST = 480
BOOTSTRAPS = 1200


def ar1(rng: np.random.Generator, n: int, phi: float = 0.45) -> np.ndarray:
    eps = rng.normal(0.0, np.sqrt(1.0 - phi * phi), n)
    x = np.empty(n, dtype=np.float64)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = phi * x[i - 1] + eps[i]
    return x


def patch_features(x: np.ndarray) -> np.ndarray:
    """Four interpretable local moments, later whitened by normal memory."""
    p = x.reshape(-1, PATCH)
    mu = p.mean(axis=1)
    centered = p - mu[:, None]
    var = np.mean(centered * centered, axis=1)
    diff = np.diff(p, axis=1)
    f0 = mu * np.sqrt(PATCH)
    f1 = (np.mean(p * p, axis=1) - 1.0) / np.sqrt(2.0 / PATCH)
    f2 = (np.mean(diff * diff, axis=1) - 2.0) / np.sqrt(4.0 / (PATCH - 1))
    f3 = (np.mean(centered**4, axis=1) - 3.0 * var**2) / np.sqrt(24.0 / PATCH)
    return np.stack((f0, f1, f2, f3), axis=1)


def event_span(kind: str) -> int:
    return {"spike": 4, "frequency": 32, "long_shift": 128, "novel_kurtosis": 8}[kind]


def inject(x: np.ndarray, kind: str, start: int, strong: bool = False) -> np.ndarray:
    y = x.copy()
    length = event_span(kind) if not strong else 4
    a = 4.0 if strong else {"spike": 1.50, "frequency": 1.00,
                            "long_shift": 0.52, "novel_kurtosis": 1.80}[kind]
    if strong:
        y[start : start + length] += a
    elif kind == "spike":
        y[start : start + length] += a
    elif kind == "frequency":
        k = np.arange(length)
        y[start : start + length] += a * np.sin(2.0 * np.pi * k / 4.0)
    elif kind == "long_shift":
        y[start : start + length] += a
    else:
        # A zero-mean asymmetric burst designed to emphasize the fourth moment.
        y[start : start + length] += a * np.array([0, 0, 0, 1, -0.25, -0.25, -0.25, -0.25])
    return y


def make_whitener(seed: int):
    rng = np.random.default_rng(seed)
    raw = ar1(rng, 120_000)
    mem_raw = patch_features(raw[: (len(raw) // PATCH) * PATCH])
    mean = mem_raw.mean(axis=0)
    cov = np.cov(mem_raw, rowvar=False) + 1e-5 * np.eye(mem_raw.shape[1])
    chol = np.linalg.cholesky(cov)
    transform = np.linalg.inv(chol.T)
    memory = (mem_raw - mean) @ transform
    return mean, transform, memory


def whiten(raw: np.ndarray, mean: np.ndarray, transform: np.ndarray) -> np.ndarray:
    return (patch_features(raw) - mean) @ transform


def window_starts(n: int, width: int, stride: int) -> np.ndarray:
    starts = list(range(0, n - width + 1, stride))
    if starts[-1] != n - width:
        starts.append(n - width)
    return np.asarray(starts, dtype=np.int64)


def _knn_scores(query: np.ndarray, tree: cKDTree) -> np.ndarray:
    d, _ = tree.query(query, k=KNN_K, workers=1)
    if d.ndim == 1:
        return d
    return d.mean(axis=1)


def score_sequence(
    f: np.ndarray,
    tree: cKDTree,
    mode: str,
    alpha: float = ALPHA,
    did_lambda: float = ALPHA,
    metric_weights: np.ndarray | None = None,
    windows: tuple[tuple[int, int], ...] = WINDOWS,
    minmax: bool = False,
    context_shrink: float = CONTEXT_SHRINK,
    halo_gain: float = HALO_GAIN,
) -> np.ndarray:
    """Window attention/kNN/readout/stitch. Outputs one score per patch."""
    base = f - np.median(f, axis=0, keepdims=True) if mode == "robust" else f
    out = np.zeros(len(base), dtype=np.float64)
    coverage = np.zeros(len(base), dtype=np.float64)
    weighted_tree = tree
    root_w = None
    if mode == "metric":
        if metric_weights is None:
            raise ValueError("metric_weights required")
        root_w = np.sqrt(metric_weights)
        weighted_tree = tree  # caller supplies a tree built in this weighted space

    for width, stride in windows:
        starts = window_starts(len(base), width, stride)
        ids = starts[:, None] + np.arange(width)[None, :]
        v = base[ids]
        c_norm = np.linalg.norm(v, axis=2)
        attn = softmax(c_norm / ATTN_TEMP, axis=1)
        c = np.einsum("wl,wld->wd", attn, v)
        # A residual-free attention mixture: contextual pooling dilutes local
        # evidence while writing the pooled vector into every token in the view.
        h = (1.0 - alpha) * v + alpha * c[:, None, :]

        if mode in ("local", "short", "robust", "metric"):
            h = v
        elif mode == "did":
            # Invert the fitted mixture.  Under h=(1-a)f+a*c, a=did_lambda.
            h = (h - did_lambda * c[:, None, :]) / max(1.0 - did_lambda, 1e-6)
        elif mode == "invariant":
            den = np.sum(c * c, axis=1, keepdims=True) + 1e-10
            coef = np.sum(h * c[:, None, :], axis=2) / den
            h = h - coef[:, :, None] * c[:, None, :]

        q = h.reshape(-1, h.shape[-1])
        if mode == "metric":
            q = q * root_w
        d = _knn_scores(q, weighted_tree).reshape(len(starts), width)
        s = d / (d + DIST_SCALE)
        if mode == "global":
            # A bounded context-dependent readout models score compression plus
            # a shared halo. It is deliberately explicit and falsifiable.
            context_strength = np.tanh((alpha / ALPHA) * np.linalg.norm(c, axis=1) / 2.0)
            s = s / (1.0 + context_shrink * context_strength[:, None])
            s = s + halo_gain * context_strength[:, None]
        np.add.at(out, ids.ravel(), s.ravel())
        np.add.at(coverage, ids.ravel(), 1.0)

    out /= np.maximum(coverage, 1.0)
    if minmax:
        lo, hi = out.min(), out.max()
        out = (out - lo) / (hi - lo + 1e-12)
    return out


def average_context_embedding(f: np.ndarray, alpha: float = ALPHA):
    h_out = np.zeros_like(f)
    c_out = np.zeros_like(f)
    n_out = np.zeros(len(f), dtype=np.float64)
    for width, stride in WINDOWS:
        starts = window_starts(len(f), width, stride)
        ids = starts[:, None] + np.arange(width)[None, :]
        v = f[ids]
        c = np.einsum("wl,wld->wd", softmax(np.linalg.norm(v, axis=2) / ATTN_TEMP, axis=1), v)
        h = (1.0 - alpha) * v + alpha * c[:, None, :]
        np.add.at(h_out, ids.ravel(), h.reshape(-1, f.shape[1]))
        np.add.at(c_out, ids.ravel(), np.repeat(c[:, None, :], width, axis=1).reshape(-1, f.shape[1]))
        np.add.at(n_out, ids.ravel(), 1.0)
    return h_out / n_out[:, None], c_out / n_out[:, None]


def make_raw_conditions(rng: np.random.Generator, kind: str):
    x0 = ar1(rng, T)
    w_start = 240
    w_len = event_span(kind)
    xw = inject(x0, kind, w_start)
    start_patch = w_start // PATCH
    w_npatch = max(1, int(np.ceil(w_len / PATCH)))
    out = {"x0": x0, "xw": xw, "w_start": w_start, "w_len": w_len,
           "w_patch": np.arange(start_patch, start_patch + w_npatch)}
    for pos, gap in POSITIONS.items():
        s_start = w_start + w_len + gap
        xs = inject(x0, kind, s_start, strong=True)
        xws = inject(xw, kind, s_start, strong=True)
        out[f"s_{pos}"] = xs
        out[f"ws_{pos}"] = xws
        out[f"s_start_{pos}"] = s_start
    return out


def event_patch_mask(start: int, length: int) -> np.ndarray:
    a = start // PATCH
    b = int(np.ceil((start + length) / PATCH))
    return np.arange(a, b, dtype=np.int64)


def local_ring(mask: np.ndarray, n: int, excluded: list[np.ndarray] | None = None) -> np.ndarray:
    center = int(np.round(mask.mean()))
    cand = np.arange(max(0, center - 14), min(n, center + 15))
    keep = np.ones(len(cand), dtype=bool)
    keep[np.isin(cand, mask)] = False
    for exc in excluded or []:
        keep[np.isin(cand, exc)] = False
    # Restrict to the local annulus, not a full sequence background.
    keep &= (np.abs(cand - center) >= 2)
    return cand[keep]


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int = BOOTSTRAPS):
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 0:
        return [float("nan"), float("nan"), float("nan")]
    draws = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[draws].mean(axis=1)
    return [float(v.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def train_did_and_metric(train_cases, mean, transform):
    did_num = 0.0
    did_den = 0.0
    metric_delta2 = []
    for case in train_cases:
        kind = case["kind"]
        wmask = event_patch_mask(case["w_start"], case["w_len"])
        f0 = whiten(case["x0"], mean, transform)
        fw = whiten(case["xw"], mean, transform)
        hn, cn = average_context_embedding(f0)
        hw, cw = average_context_embedding(fw)
        for pos in POSITIONS:
            fs = whiten(case[f"s_{pos}"], mean, transform)
            fws = whiten(case[f"ws_{pos}"], mean, transform)
            hs, cs = average_context_embedding(fs)
            hws, cws = average_context_embedding(fws)
            # Paired weak effect in WS minus S, compared with W minus N0.
            a = ((hws[wmask] - hs[wmask]) - (hw[wmask] - hn[wmask])).mean(axis=0)
            b = ((cws[wmask] - cs[wmask]) - (cw[wmask] - cn[wmask])).mean(axis=0)
            did_num += float(a @ b)
            did_den += float(b @ b)
        metric_delta2.append(np.mean((fw[wmask] - f0[wmask]) ** 2, axis=0))
    lam = did_num / max(did_den, 1e-12)
    imp = np.mean(metric_delta2, axis=0)
    weights = np.maximum(imp, 0.015)
    weights /= weights.sum()
    return float(lam), weights


def fit_metric_tree(memory: np.ndarray, weights: np.ndarray) -> cKDTree:
    return cKDTree(memory * np.sqrt(weights), balanced_tree=True, compact_nodes=True)


def benign_raw(x: np.ndarray, kind: str) -> np.ndarray:
    y = x.copy()
    p = T // 2
    if kind == "BEN_LVL":
        y[p:] += 0.8
    else:
        y[p:] *= 1.8
    return y


def contextual_counterexample(rng: np.random.Generator, tree: cKDTree, mean, transform):
    """Same local shape under two regimes; only the relation determines anomaly."""
    n = 500
    local = rng.normal(0.0, 0.12, size=(n, 4))
    regime = rng.integers(0, 2, size=n)
    signal = rng.integers(0, 2, size=n)
    local[:, 0] += signal * 1.0
    labels = (signal & regime).astype(int)
    # Local-only score cannot separate the paired identical shape in regime 0/1.
    local_score = np.linalg.norm(local, axis=1)
    relation_score = np.linalg.norm(local, axis=1) * (0.05 + 0.95 * regime)
    # The strict invariance model drops the regime coordinate and is local-only.
    return {
        "local": float(average_precision_score(labels, local_score)),
        "invariant": float(average_precision_score(labels, local_score)),
        "factorized_relation": float(average_precision_score(labels, relation_score)),
        "n": n,
        "positive": int(labels.sum()),
    }


def main():
    rng = np.random.default_rng(SEED)
    mean, transform, memory = make_whitener(SEED + 1)
    tree = cKDTree(memory, balanced_tree=True, compact_nodes=True)

    train_cases = []
    for i in range(N_TRAIN):
        kind = TRAIN_EVENTS[i % len(TRAIN_EVENTS)]
        train_cases.append({"kind": kind, **make_raw_conditions(np.random.default_rng(SEED + 1000 + i), kind)})
    did_lambda, metric_weights = train_did_and_metric(train_cases, mean, transform)
    metric_tree = fit_metric_tree(memory, metric_weights)

    # Normal calibration thresholds are learned only from synthetic training N0.
    thresholds = {m: [] for m in METHODS}
    for case in train_cases:
        f0 = whiten(case["x0"], mean, transform)
        scores = score_all_with_metric_tree(f0, tree, metric_tree, did_lambda, metric_weights)
        for m in METHODS:
            thresholds[m].append(scores[m])
    thresholds = {
        m: float(np.quantile(np.concatenate([s for s in values]), 0.995))
        for m, values in thresholds.items()
    }

    # Per-base test summaries; base, not patch, is the resampling unit.
    ap_records = {(m, task, pos, kind): [] for m in METHODS
                  for task in ("weak_only", "weak_WS")
                  for pos in ("W", *POSITIONS.keys())
                  for kind in EVENTS}
    contrast_records = {(m, pos, kind): [] for m in METHODS for pos in POSITIONS for kind in EVENTS}
    marginal_records = {(m, pos, kind): [] for m in METHODS for pos in POSITIONS for kind in EVENTS}
    increment_contrast_records = {
        (m, pos, kind): [] for m in METHODS for pos in POSITIONS for kind in EVENTS
    }
    halo_records = {(m, pos, band): [] for m in METHODS for pos in POSITIONS
                    for band in ("0_60", "60_120", "120_240", "gt240")}
    benign_records = {(m, kind): [] for m in METHODS for kind in ("BEN_LVL", "BEN_AMP")}
    normal_records = {m: [] for m in METHODS}

    for i in range(N_TEST):
        kind = EVENTS[i % len(EVENTS)]
        case = make_raw_conditions(np.random.default_rng(SEED + 10_000 + i), kind)
        f0 = whiten(case["x0"], mean, transform)
        fw = whiten(case["xw"], mean, transform)
        s0 = score_all_with_metric_tree(f0, tree, metric_tree, did_lambda, metric_weights)
        sw = score_all_with_metric_tree(fw, tree, metric_tree, did_lambda, metric_weights)
        nmask = np.zeros(N_PATCH, dtype=bool)
        wmask = np.zeros(N_PATCH, dtype=bool)
        wmask[case["w_patch"]] = True

        for m in METHODS:
            normal_records[m].append(s0[m])
            ap_records[(m, "weak_only", "W", kind)].append(
                float(average_precision_score(wmask.astype(int), sw[m]))
            )

        for pos in POSITIONS:
            fs = whiten(case[f"s_{pos}"], mean, transform)
            fws = whiten(case[f"ws_{pos}"], mean, transform)
            ss = score_all_with_metric_tree(fs, tree, metric_tree, did_lambda, metric_weights)
            sws = score_all_with_metric_tree(fws, tree, metric_tree, did_lambda, metric_weights)
            smask = event_patch_mask(case[f"s_start_{pos}"], 4)
            ring_ws = local_ring(case["w_patch"], N_PATCH, excluded=[smask])
            for m in METHODS:
                w_contrast = float(np.mean(sw[m][wmask]) - np.median(sw[m][ring_ws]))
                w_increment_contrast = float(
                    np.mean((sw[m] - s0[m])[wmask]) -
                    np.median((sw[m] - s0[m])[ring_ws])
                )
                ap_records[(m, "weak_WS", pos, kind)].append(
                    float(average_precision_score(wmask.astype(int), sws[m]))
                )
                ws_contrast = float(np.mean(sws[m][wmask]) - np.median(sws[m][ring_ws]))
                contrast_records[(m, pos, kind)].append(ws_contrast - w_contrast)
                # Paired intervention marginal effect at weak points.
                marginal_records[(m, pos, kind)].append(
                    float(np.mean((sws[m][wmask] - ss[m][wmask]) -
                                  (sw[m][wmask] - s0[m][wmask])))
                )
                ws_increment_contrast = float(
                    np.mean((sws[m] - ss[m])[wmask]) -
                    np.median((sws[m] - ss[m])[ring_ws])
                )
                increment_contrast_records[(m, pos, kind)].append(
                    ws_increment_contrast - w_increment_contrast
                )

                # Strong-event halo against the matched N0, excluding the event.
                dist = np.abs((np.arange(N_PATCH) + 0.5) * PATCH -
                              (case[f"s_start_{pos}"] + 2.0))
                normal = np.ones(N_PATCH, dtype=bool)
                normal[smask] = False
                for band, lo, hi in (("0_60", 0, 60), ("60_120", 60, 120),
                                     ("120_240", 120, 240), ("gt240", 240, np.inf)):
                    mask = normal & (dist >= lo) & (dist < hi)
                    if mask.any():
                        halo_records[(m, pos, band)].append(float(np.mean(ss[m][mask] - s0[m][mask])))

    # Benign global changes: independent bases, score-thresholded at training N0 q99.5.
    for i in range(min(240, N_TEST)):
        kind = "BEN_LVL" if i % 2 == 0 else "BEN_AMP"
        rng_i = np.random.default_rng(SEED + 20_000 + i)
        x = ar1(rng_i, T)
        fben = whiten(benign_raw(x, kind), mean, transform)
        scores = score_all_with_metric_tree(fben, tree, metric_tree, did_lambda, metric_weights)
        for m in METHODS:
            benign_records[(m, kind)].append(float(np.mean(scores[m] > thresholds[m])))

    # Contextual counterexample: relation, not the local shape, defines the anomaly.
    contextual = contextual_counterexample(np.random.default_rng(SEED + 30_000), tree, mean, transform)

    # Sensitivity on a separate paired Monte Carlo subset: short weak spike, SAME.
    # This varies one context control at a time and reports the weak-intervention
    # local contrast, not raw score contrast.
    sensitivity_specs = [
        ("alpha", a, CONTEXT_SHRINK, HALO_GAIN) for a in (0.0, 0.10, 0.22, 0.40)
    ] + [
        ("context_shrink", ALPHA, c, HALO_GAIN) for c in (0.0, 0.75, 1.50, 3.0)
    ]
    sensitivity_values = {
        (name, val if name == "alpha" else shrink): []
        for name, val, shrink, _ in sensitivity_specs
    }
    for i in range(120):
        case = make_raw_conditions(np.random.default_rng(SEED + 40_000 + i), "spike")
        f0 = whiten(case["x0"], mean, transform)
        fw = whiten(case["xw"], mean, transform)
        fs = whiten(case["s_SAME"], mean, transform)
        fws = whiten(case["ws_SAME"], mean, transform)
        wmask = case["w_patch"]
        smask = event_patch_mask(case["s_start_SAME"], 4)
        ring_w = local_ring(wmask, N_PATCH, excluded=[smask])
        ring_ws = local_ring(wmask, N_PATCH, excluded=[smask])
        for name, val, shrink, gain in sensitivity_specs:
            alpha = val if name == "alpha" else ALPHA

            def sens_score(f):
                return score_sequence(
                    f, tree, "global", alpha=alpha, minmax=True,
                    context_shrink=shrink, halo_gain=gain,
                )

            s0_sens = sens_score(f0)
            sw_sens = sens_score(fw)
            ss_sens = sens_score(fs)
            sws_sens = sens_score(fws)
            dw = sw_sens - s0_sens
            dws = sws_sens - ss_sens
            margin_w = float(np.mean(dw[wmask]) - np.median(dw[ring_w]))
            margin_ws = float(np.mean(dws[wmask]) - np.median(dws[ring_ws]))
            key_value = val if name == "alpha" else shrink
            sensitivity_values[(name, key_value)].append(margin_ws - margin_w)

    rng_boot = np.random.default_rng(SEED + 999)
    metric_rows = []
    for key, vals in ap_records.items():
        if not vals:
            continue
        m, task, pos, kind = key
        mean_ap, lo, hi = bootstrap_mean_ci(np.asarray(vals), rng_boot)
        metric_rows.append({"method": m, "task": task, "position": pos, "event": kind,
                            "n_bases": len(vals), "mean_base_AP": mean_ap,
                            "bootstrap95_low": lo, "bootstrap95_high": hi})
    write_csv(OUT / "ap_metrics.csv", metric_rows)

    contrast_rows = []
    for (m, pos, kind), vals in contrast_records.items():
        mean_d, lo, hi = bootstrap_mean_ci(np.asarray(vals), rng_boot)
        # Contrast delta is paired per base; positive values mean WS improved over W.
        contrast_rows.append({"method": m, "position": pos, "event": kind, "n_bases": len(vals),
                              "mean_WS_minus_W_local_contrast": mean_d,
                              "bootstrap95_low": lo, "bootstrap95_high": hi,
                              "positive_bases": int(np.sum(np.asarray(vals) > 0)),
                              "negative_bases": int(np.sum(np.asarray(vals) < 0))})
    write_csv(OUT / "paired_local_contrast.csv", contrast_rows)

    marginal_rows = []
    for (m, pos, kind), vals in marginal_records.items():
        mean_d, lo, hi = bootstrap_mean_ci(np.asarray(vals), rng_boot)
        marginal_rows.append({"method": m, "position": pos, "event": kind, "n_bases": len(vals),
                              "DiD_interaction_at_weak": mean_d, "bootstrap95_low": lo,
                              "bootstrap95_high": hi})
    write_csv(OUT / "paired_did_interaction.csv", marginal_rows)

    increment_rows = []
    for (m, pos, kind), vals in increment_contrast_records.items():
        mean_d, lo, hi = bootstrap_mean_ci(np.asarray(vals), rng_boot)
        increment_rows.append({
            "method": m, "position": pos, "event": kind, "n_bases": len(vals),
            "WS_minus_W_incremental_local_contrast": mean_d,
            "bootstrap95_low": lo, "bootstrap95_high": hi,
            "positive_bases": int(np.sum(np.asarray(vals) > 0)),
            "negative_bases": int(np.sum(np.asarray(vals) < 0)),
        })
    write_csv(OUT / "paired_increment_contrast.csv", increment_rows)

    halo_rows = []
    for (m, pos, band), vals in halo_records.items():
        mean_d, lo, hi = bootstrap_mean_ci(np.asarray(vals), rng_boot)
        halo_rows.append({"method": m, "position": pos, "distance_band": band, "n_bases": len(vals),
                          "mean_S_minus_N0_halo": mean_d, "bootstrap95_low": lo,
                          "bootstrap95_high": hi})
    write_csv(OUT / "halo_metrics.csv", halo_rows)

    benign_rows = []
    for (m, kind), vals in benign_records.items():
        mean_fpr, lo, hi = bootstrap_mean_ci(np.asarray(vals), rng_boot)
        benign_rows.append({"method": m, "benign_change": kind, "n_bases": len(vals),
                            "mean_fraction_over_train_N0_q995": mean_fpr,
                            "bootstrap95_low": lo, "bootstrap95_high": hi})
    write_csv(OUT / "benign_metrics.csv", benign_rows)

    sensitivity_rows = []
    for (name, val), vals in sensitivity_values.items():
        mean_d, lo, hi = bootstrap_mean_ci(np.asarray(vals), rng_boot)
        sensitivity_rows.append({
            "parameter": name, "value": val, "n_bases": len(vals),
            "WS_minus_W_incremental_local_contrast": mean_d,
            "bootstrap95_low": lo, "bootstrap95_high": hi,
        })
    write_csv(OUT / "sensitivity_metrics.csv", sensitivity_rows)

    # Save a compact reproducibility manifest and key summary.
    summary = {
        "seed": SEED, "n_train_bases": N_TRAIN, "n_test_bases": N_TEST,
        "test_base_count_per_event": N_TEST // len(EVENTS), "alpha_true": ALPHA,
        "did_lambda_fit_from_train_pairs": did_lambda,
        "metric_feature_weights": metric_weights.tolist(),
        "context_readout": {
            "context_shrink": CONTEXT_SHRINK, "halo_gain": HALO_GAIN,
            "score": "knn/(1+shrink*tanh(alpha/alpha0*||context||/2)) + halo_gain*tanh(...)",
        },
        "attention_windows_patches_stride": [list(x) for x in WINDOWS],
        "positions_gap_samples": POSITIONS,
        "contextual_counterexample": contextual,
        "threshold_rule": "training-N0 patch-score 99.5th percentile; base-level bootstrap",
        "caveat": "Synthetic controlled toy; event type is assigned per base; no CLIP/ViT4TS encoding.",
    }
    (OUT / "simulation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Wrote simulation outputs to {OUT}")


def score_all_with_metric_tree(f, tree, metric_tree, did_lambda, metric_weights):
    result = {}
    for m in ("global", "local", "did", "invariant", "short", "robust"):
        mode = {"global": "global", "local": "local", "did": "did",
                "invariant": "invariant", "short": "short", "robust": "robust"}[m]
        opts = {"minmax": m == "global"}
        if m == "did":
            opts["did_lambda"] = did_lambda
        if m == "short":
            opts["windows"] = SHORT_WINDOWS
        result[m] = score_sequence(f, tree, mode, **opts)
    # Metric distance has its own weighted memory tree.
    result["metric"] = score_sequence(f, metric_tree, "metric", metric_weights=metric_weights)
    result["fusion"] = 0.5 * result["global"] + 0.5 * result["short"]
    return result


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
