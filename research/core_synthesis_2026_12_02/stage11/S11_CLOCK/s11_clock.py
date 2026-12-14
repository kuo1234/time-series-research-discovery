#!/usr/bin/env python3
"""CPU-only prototype and reproducible checks for the S11_CLOCK study.

The program intentionally uses only Python's standard library so it can be
run with ``python3 -I`` on the isolated lab host.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Iterable, Sequence


def _local_cost(a: Sequence[float], b: Sequence[float]) -> float:
    d = a - b
    return d * d


def dtw_cost(
    x: Sequence[Sequence[float]],
    y: Sequence[Sequence[float]],
    band: int = 24,
) -> float:
    """Mean squared multivariate DTW cost with one shared monotone path."""
    n, m = len(x), len(y)
    if not n or not m:
        return math.inf
    previous: dict[int, tuple[float, int]] = {}
    for i in range(n):
        current: dict[int, tuple[float, int]] = {}
        lo, hi = max(0, i - band), min(m - 1, i + band)
        for j in range(lo, hi + 1):
            local = sum(_local_cost(x[i][c], y[j][c]) for c in range(len(x[i]))) / len(x[i])
            if i == 0 and j == 0:
                current[j] = (local, 1)
                continue
            candidates = []
            if i > 0 and j in previous:
                candidates.append(previous[j])
            if j > lo and j - 1 in current:
                candidates.append(current[j - 1])
            if i > 0 and j > 0 and j - 1 in previous:
                candidates.append(previous[j - 1])
            if candidates:
                cost, length = min(candidates, key=lambda item: item[0])
                current[j] = (cost + local, length + 1)
        previous = current
    result = previous.get(m - 1)
    return result[0] / result[1] if result else math.inf


def dtw_costs_per_channel(
    x: Sequence[Sequence[float]],
    y: Sequence[Sequence[float]],
    band: int = 24,
) -> list[float]:
    """Independent univariate DTW cost per channel."""
    channels = len(x[0])
    out = []
    for channel in range(channels):
        xx = [[row[channel]] for row in x]
        yy = [[row[channel]] for row in y]
        out.append(dtw_cost(xx, yy, band))
    return out


def _path_exists(mask: Sequence[Sequence[bool]], band: int) -> bool:
    n, m = len(mask), len(mask[0]) if mask else 0
    reachable: set[int] = set()
    for i in range(n):
        current: set[int] = set()
        for j in range(max(0, i - band), min(m, i + band + 1)):
            if not mask[i][j]:
                continue
            if i == 0 and j == 0:
                current.add(j)
            elif (j in reachable) or (j > 0 and j - 1 in current) or (
                i > 0 and j > 0 and j - 1 in reachable
            ):
                current.add(j)
        reachable = current
    return bool(m and m - 1 in reachable)


def path_feasibility_conflict(
    x: Sequence[Sequence[float]],
    y: Sequence[Sequence[float]],
    channel_tolerances: Sequence[float],
    band: int = 24,
) -> bool:
    """True iff each channel has a path, but the same pairwise path cannot fit all."""
    n, m = len(x), len(y)
    channels = len(channel_tolerances)
    masks = [[[False] * m for _ in range(n)] for _ in range(channels)]
    joint = [[False] * m for _ in range(n)]
    for i in range(n):
        for j in range(max(0, i - band), min(m, i + band + 1)):
            all_ok = True
            for c, tolerance in enumerate(channel_tolerances):
                ok = abs(x[i][c] - y[j][c]) <= tolerance
                masks[c][i][j] = ok
                all_ok = all_ok and ok
            joint[i][j] = all_ok
    individual = all(_path_exists(mask, band) for mask in masks)
    return individual and not _path_exists(joint, band)


def _best_lag(x: Sequence[float], y: Sequence[float], band: int) -> int:
    best_lag, best_corr = 0, -math.inf
    for lag in range(-band, band + 1):
        pairs = [
            (x[i], y[i + lag])
            for i in range(len(x))
            if 0 <= i + lag < len(y)
        ]
        if len(pairs) < 8:
            continue
        xm = sum(a for a, _ in pairs) / len(pairs)
        ym = sum(b for _, b in pairs) / len(pairs)
        xx = sum((a - xm) ** 2 for a, _ in pairs)
        yy = sum((b - ym) ** 2 for _, b in pairs)
        if xx <= 1e-20 or yy <= 1e-20:
            corr = 0.0
        else:
            corr = sum((a - xm) * (b - ym) for a, b in pairs) / math.sqrt(xx * yy)
        if corr > best_corr:
            best_lag, best_corr = lag, corr
    return best_lag


def score_window(
    x: Sequence[Sequence[float]],
    y: Sequence[Sequence[float]],
    channel_tolerances: Sequence[float],
    band: int = 24,
) -> dict[str, float]:
    """Return the six preregistered scores for one paired multichannel window."""
    independent = dtw_costs_per_channel(x, y, band)
    common = dtw_cost(x, y, band)
    lags = [
        _best_lag([row[c] for row in x], [row[c] for row in y], band)
        for c in range(len(channel_tolerances))
    ]
    lag_center = sorted(lags)[len(lags) // 2]
    lag_dispersion = math.sqrt(
        sum((lag - lag_center) ** 2 for lag in lags) / len(lags)
    )
    return {
        "common_dtw": common,
        "independent_dtw": sum(independent) / len(independent),
        "independent_minus_common": sum(independent) / len(independent) - common,
        "xcorr_delay_dispersion": lag_dispersion,
        "single_channel_residual": max(independent),
        "path_feasibility_conflict": float(
            path_feasibility_conflict(x, y, channel_tolerances, band)
        ),
    }


def _signal(t: float, channel: int) -> float:
    # A shared latent progression with fixed sensor-specific transport delay.
    # This makes the synthetic distinction about *changes* in relative timing,
    # not different spectra that would make cross-correlation incomparable.
    t -= channel * 2.0
    return (
        0.9 * math.sin(0.055 * t)
        + 0.35 * math.sin(0.021 * t + 0.3)
        + 0.0025 * t
        + 0.12 * math.sin(0.11 * t + 0.8)
    )


def _make_pair(
    rng: random.Random,
    offsets: Sequence[int] | None = None,
    smooth_warp: bool = False,
    affine: bool = False,
    noisy: bool = True,
    length: int = 120,
    channels: int = 8,
) -> tuple[list[list[float]], list[list[float]]]:
    offsets = list(offsets or [0] * channels)
    template = [[_signal(40 + t, c) for c in range(channels)] for t in range(length)]
    query: list[list[float]] = []
    scales = [rng.uniform(0.72, 1.35) for _ in range(channels)] if affine else [1.0] * channels
    biases = [rng.uniform(-0.45, 0.45) for _ in range(channels)] if affine else [0.0] * channels
    for t in range(length):
        row = []
        for c in range(channels):
            offset = offsets[c]
            if smooth_warp:
                offset = offset * math.sin(math.pi * t / (length - 1))
            value = _signal(40 + t + offset, c) * scales[c] + biases[c]
            if noisy:
                value += rng.gauss(0.0, 0.018)
            row.append(value)
        query.append(row)
    if noisy:
        template = [
            [value + rng.gauss(0.0, 0.008) for value in row]
            for row in template
        ]
    return template, query


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.inf
    index = min(len(ordered) - 1, max(0, math.ceil(probability * len(ordered)) - 1))
    return ordered[index]


def run_synthetic(seed: int = 116, trials: int = 64) -> dict:
    """Run preregistered synthetic common-clock and desynchronization checks."""
    rng = random.Random(seed)
    channels, length, band = 8, 120, 24

    clean_train = [_make_pair(rng, noisy=True) for _ in range(128)]
    tolerances = []
    for c in range(channels):
        window_maxima = [
            max(abs(x[i][c] - y[i][c]) for i in range(length))
            for x, y in clean_train
        ]
        tolerances.append(_quantile(window_maxima, 0.95))

    arm_names = (
        "common_dtw",
        "independent_dtw",
        "independent_minus_common",
        "xcorr_delay_dispersion",
        "single_channel_residual",
        "path_feasibility_conflict",
    )
    clean_cal = [_make_pair(rng, noisy=True) for _ in range(256)]
    lower_tail_arms = {"independent_minus_common"}
    thresholds = {
        arm: _quantile(
            [score_window(x, y, tolerances, band)[arm] for x, y in clean_cal],
            0.01 if arm in lower_tail_arms else 0.99,
        )
        for arm in arm_names
    }

    scenarios: dict[str, tuple[list[int], bool] | str] = {
        "common_early": ([-12] * channels, True),
        "common_late": ([12] * channels, True),
        "opposed_early_late": (
            [-12] * (channels // 2) + [12] * (channels // 2),
            True,
        ),
        "opposed_late_early": (
            [12] * (channels // 2) + [-12] * (channels // 2),
            True,
        ),
        "amplitude_only": "affine",
        "single_sensor_measurement_delay": ([6] + [0] * (channels - 1), False),
        "clean": ([0] * channels, False),
    }
    outcomes = {}
    for name, intervention in scenarios.items():
        per_arm = {arm: [] for arm in arm_names}
        for _ in range(trials):
            if intervention == "affine":
                x, y = _make_pair(rng, affine=True, noisy=True)
            else:
                offsets, smooth_warp = intervention
                x, y = _make_pair(
                    rng, offsets=offsets, smooth_warp=smooth_warp, noisy=True
                )
            scores = score_window(x, y, tolerances, band)
            for arm in arm_names:
                alarm = (
                    scores[arm] < thresholds[arm]
                    if arm in lower_tail_arms
                    else scores[arm] > thresholds[arm]
                )
                per_arm[arm].append(alarm)
        outcomes[name] = {
            arm: {
                "alerts": sum(flags),
                "trials": len(flags),
                "rate": sum(flags) / len(flags) if flags else 0.0,
            }
            for arm, flags in per_arm.items()
        }
    conflict_arms = ("independent_minus_common", "xcorr_delay_dispersion", "path_feasibility_conflict")
    common_shift_rate = max(
        outcomes[name][arm]["rate"]
        for name in ("common_early", "common_late")
        for arm in conflict_arms
    )
    opposing_detection = min(
        outcomes[name][arm]["rate"]
        for name in ("opposed_early_late", "opposed_late_early")
        for arm in conflict_arms
    )
    amplitude_conflict_rate = max(
        outcomes["amplitude_only"][arm]["rate"] for arm in conflict_arms
    )
    return {
        "study": "S11_CLOCK",
        "kind": "synthetic_sanity_check",
        "seed": seed,
        "trials_per_scenario": trials,
        "channels": channels,
        "window_seconds": length,
        "band_seconds": band,
        "clean_calibration_pairs": len(clean_cal),
        "clean_thresholds_99pct": thresholds,
        "threshold_tail": {
            arm: ("lower" if arm in lower_tail_arms else "upper")
            for arm in arm_names
        },
        "path_tolerances_95pct": tolerances,
        "outcomes": outcomes,
        "pre_registered_sanity_criteria": {
            "common_early_late_conflict_alert_rate_max": 0.10,
            "opposite_group_shift_detection_rate_min": 0.90,
            "amplitude_only_conflict_alert_rate_max": 0.10,
        },
        "sanity_summary": {
            "max_common_shift_conflict_alert_rate": common_shift_rate,
            "min_opposed_shift_conflict_detection_rate": opposing_detection,
            "max_amplitude_only_conflict_alert_rate": amplitude_conflict_rate,
            "passed": (
                common_shift_rate <= 0.10
                and opposing_detection >= 0.90
                and amplitude_conflict_rate <= 0.10
            ),
        },
        "interpretation_note": (
            "A single-channel acquisition delay is timing evidence but is not "
            "identified as a process fault or root cause."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=116)
    parser.add_argument("--trials", type=int, default=64)
    args = parser.parse_args()
    if not args.synthetic_only:
        parser.error("measured-data mode is not implemented yet; use --synthetic-only")
    result = run_synthetic(args.seed, args.trials)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
