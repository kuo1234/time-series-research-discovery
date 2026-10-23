"""Frozen numeric AR/ARX baseline for the SWAT P2 case-controlled pilot.

Targets are one-step changes in the fit-standardized LIT101 level. A case uses
only its own 224 raw rows: rows 0..8 are warm context and exactly the following
215 target differences contribute to its RMS score.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time

import numpy as np


WINDOW = 224
WARM = 9
RIDGE = 1e-3


def _samples(pair, ts, start, stop, center, scale):
    """Build target/features only where the complete nine-row support is continuous."""
    pair = np.asarray(pair, dtype=np.float64)
    ts = np.asarray(ts)
    zfit = (pair[:, 0] - center[0]) / scale[0]
    zlit = (pair[:, 1] - center[1]) / scale[1]
    # A prediction at t uses target delta[t], own deltas t-1..t-8 and x[t-lag].
    valid = np.zeros(len(ts), dtype=bool)
    for t in range(start + WARM, min(stop, len(ts))):
        valid[t] = np.all(np.diff(ts[t - WARM:t + 1]) == 1)
    indexes = np.flatnonzero(valid)
    y = zlit[indexes] - zlit[indexes - 1]
    own = np.column_stack([zlit[indexes - k] - zlit[indexes - k - 1]
                           for k in range(1, 9)])
    return indexes, y, own, zfit


def _design(indexes, own, zfit, model, lag=0):
    cols = [np.ones(len(indexes)), *[own[:, i] for i in range(8)]]
    if model == "ARX":
        cols.append(zfit[indexes - lag])
    return np.column_stack(cols)


def _ridge(x, y):
    penalty = np.eye(x.shape[1]) * RIDGE
    penalty[0, 0] = 0.0
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def _window_score(pair, ts, start, beta, model, lag, center, scale):
    pair = np.asarray(pair, dtype=np.float64)
    ts = np.asarray(ts)
    if start < 0 or start + WINDOW > len(pair):
        raise ValueError(f"case window [{start}, {start + WINDOW}) is outside input")
    if not np.all(np.diff(ts[start:start + WINDOW]) == 1):
        raise ValueError(f"case window at {start} crosses a timestamp gap")
    zfit = (pair[start:start + WINDOW, 0] - center[0]) / scale[0]
    zlit = (pair[start:start + WINDOW, 1] - center[1]) / scale[1]
    t = np.arange(WARM, WINDOW)
    y = zlit[t] - zlit[t - 1]
    own = np.column_stack([zlit[t - k] - zlit[t - k - 1] for k in range(1, 9)])
    x = _design(t, own, zfit, model, lag)
    return float(np.sqrt(np.mean((y - x @ beta) ** 2)))


def fit_score(normal_pair, attack_pair, normal_ts, attack_ts, manifest) -> dict:
    """Fit normal-only ridge AR/ARX and score frozen cases and normal calibration.

    Arrays are ordered FIT101, LIT101. ``manifest`` supplies the frozen fit and
    calibration row ranges, case index, and calibration starts. No data files
    are opened here. The return keeps each case score aligned to manifest order.
    """
    start_clock = time.perf_counter()
    normal = np.asarray(normal_pair, dtype=np.float64)
    attack = np.asarray(attack_pair, dtype=np.float64)
    nts = np.asarray(normal_ts)
    ats = np.asarray(attack_ts)
    if normal.ndim != 2 or normal.shape[1] != 2 or attack.ndim != 2 or attack.shape[1] != 2:
        raise ValueError("normal_pair and attack_pair must have shape (rows, 2) in FIT101,LIT101 order")
    if len(nts) != len(normal) or len(ats) != len(attack):
        raise ValueError("timestamps must have one entry per input row")
    if not np.isfinite(normal).all() or not np.isfinite(attack).all():
        raise ValueError("numeric input contains non-finite values")
    rows = manifest["normal_fit_calibration_rows"]
    fit_start, fit_stop = map(int, rows[0])
    cal_start, cal_stop = map(int, rows[1])
    if fit_start != 0 or not (fit_stop <= cal_start < cal_stop <= len(normal)):
        raise ValueError("invalid frozen normal fit/calibration row ranges")
    if list(manifest.get("pair", ["FIT101", "LIT101"])) != ["FIT101", "LIT101"]:
        raise ValueError("pair order must be FIT101, LIT101")

    fit_values = normal[fit_start:fit_stop]
    center = fit_values.mean(axis=0)
    scale = fit_values.std(axis=0)
    if np.any(scale == 0) or not np.isfinite(scale).all():
        raise ValueError("fit-only z-score scale is zero or non-finite")

    half = fit_stop // 2
    train_idx, y_train, own_train, zfit = _samples(normal, nts, fit_start, half, center, scale)
    val_idx, y_val, own_val, _ = _samples(normal, nts, half, fit_stop, center, scale)
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError("fit split has no continuous training or validation predictions")
    fit_selection_started = time.perf_counter()
    lag_mse = []
    for lag in range(9):
        beta = _ridge(_design(train_idx, own_train, zfit, "ARX", lag), y_train)
        pred = _design(val_idx, own_val, zfit, "ARX", lag) @ beta
        lag_mse.append(float(np.mean((y_val - pred) ** 2)))
    chosen_lag = int(np.argmin(lag_mse))
    fit_selection_seconds = time.perf_counter() - fit_selection_started

    final_fit_started = time.perf_counter()
    all_idx, all_y, all_own, all_zfit = _samples(normal, nts, fit_start, fit_stop, center, scale)
    ar_beta = _ridge(_design(all_idx, all_own, all_zfit, "AR"), all_y)
    arx_beta = _ridge(_design(all_idx, all_own, all_zfit, "ARX", chosen_lag), all_y)
    final_fit_seconds = time.perf_counter() - final_fit_started

    scoring_started = time.perf_counter()
    cases = manifest["case_index"]["cases"]
    case_scores = {"AR": [], "ARX": []}
    normal_case_scores = {"AR": [], "ARX": []}
    attack_scores = {"AR": [], "ARX": []}
    for case in cases:
        start = int(case["start"])
        # Both matched normal and positive cases are indexed in Attack_v0.
        target = attack
        target_ts = ats
        scores_for_case = {
            "AR": _window_score(target, target_ts, start, ar_beta, "AR", 0, center, scale),
            "ARX": _window_score(target, target_ts, start, arx_beta, "ARX", chosen_lag, center, scale),
        }
        for model, value in scores_for_case.items():
            case_scores[model].append(value)
            (normal_case_scores if case["kind"] == "negative" else attack_scores)[model].append(value)
    calibration = {"AR": [], "ARX": []}
    for start in manifest["calibration_starts"]:
        for model, beta, lag in (("AR", ar_beta, 0), ("ARX", arx_beta, chosen_lag)):
            calibration[model].append(_window_score(normal, nts, int(start), beta, model, lag, center, scale))
    scoring_seconds = time.perf_counter() - scoring_started

    params = {"center": center.tolist(), "scale": scale.tolist(), "chosen_lag": chosen_lag,
              "ridge": RIDGE, "AR": ar_beta.tolist(), "ARX": arx_beta.tolist()}
    scores = {"cases": case_scores, "normal": normal_case_scores,
              "attack": attack_scores, "calibration": calibration}
    canonical = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {
        "chosen_lag": chosen_lag,
        "lag_validation_mse": lag_mse,
        "case_scores": case_scores,
        "normal_case_scores": normal_case_scores,
        "attack_case_scores": attack_scores,
        "normal_calibration_scores": calibration,
        "window_score_points": WINDOW - WARM,
        "warm_context_points": WARM,
        "target": "delta of fit-standardized LIT101 level",
        "timings_seconds": {"fit_selection": fit_selection_seconds,
                            "final_fit": final_fit_seconds,
                            "scoring": scoring_seconds,
                            "total": time.perf_counter() - start_clock},
        "parameter_sha256": hashlib.sha256(canonical(params)).hexdigest(),
        "score_sha256": hashlib.sha256(canonical(scores)).hexdigest(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
    }
