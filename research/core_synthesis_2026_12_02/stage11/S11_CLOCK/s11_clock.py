#!/usr/bin/env python3
"""CPU-only prototype and reproducible checks for the S11_CLOCK study.

The program intentionally uses only Python's standard library so it can be
run with ``python3 -I`` on the isolated lab host.
"""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import math
import os
import random
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, Sequence

CHANNELS = (
    "FT703",
    "FT704",
    "FYI702",
    "PDI701",
    "PDI702",
    "PY23",
    "T703",
    "T705",
    "T709",
    "T711",
    "T712",
)
SENSOR_ARCHIVE = "01_Batch_Distillation_Plant_M-202210_Timeseries_Sensors.zip"
UNCERTAINTY_ARCHIVE = (
    "03_Batch_Distillation_Plant_M-202210_Timeseries_Sensor_Uncertainties.zip"
)
LABEL_ARCHIVE = (
    "00_Batch_Distillation_Plant_M-202210_Timeseries_Label_Anomaly_Metadata.zip"
)
SENSOR_ROOT = "01_Batch_Distillation_Plant_M-202210_Timeseries_Sensors"
UNCERTAINTY_ROOT = (
    "03_Batch_Distillation_Plant_M-202210_Timeseries_Sensor_Uncertainties"
)
LABEL_ROOT = "00_Batch_Distillation_Plant_M-202210_Timeseries_Label_Anomaly_Metadata"
WINDOW_SECONDS = 120
WINDOW_STRIDE_SECONDS = 10
DTW_BAND_SECONDS = 24
ALARM_MERGE_GAP_SECONDS = 30
TARGET_FALSE_ALARMS_PER_HOUR = 1.0
ARM_NAMES = (
    "common_dtw",
    "independent_dtw",
    "independent_minus_common",
    "xcorr_delay_dispersion",
    "single_channel_residual",
    "path_feasibility_conflict",
)
LOWER_TAIL_ARMS = {"independent_minus_common"}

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


def dtw_common_path_errors(
    x: Sequence[Sequence[float]],
    y: Sequence[Sequence[float]],
    band: int = 24,
) -> tuple[float, list[float]]:
    """Per-channel RMSEs along the minimum-mean-cost shared DTW path."""
    n, m = len(x), len(y)
    if not n or not m:
        return math.inf, [math.inf] * (len(x[0]) if x else 0)
    previous: dict[int, tuple[float, int]] = {}
    parents: dict[tuple[int, int], tuple[int, int] | None] = {}
    for i in range(n):
        current: dict[int, tuple[float, int]] = {}
        lo, hi = max(0, i - band), min(m - 1, i + band)
        for j in range(lo, hi + 1):
            local = sum(_local_cost(x[i][c], y[j][c]) for c in range(len(x[i]))) / len(x[i])
            if i == 0 and j == 0:
                current[j] = (local, 1)
                parents[(i, j)] = None
                continue
            candidates: list[tuple[float, int, tuple[int, int]]] = []
            if i > 0 and j in previous:
                cost, length = previous[j]
                candidates.append((cost, length, (i - 1, j)))
            if j > lo and j - 1 in current:
                cost, length = current[j - 1]
                candidates.append((cost, length, (i, j - 1)))
            if i > 0 and j > 0 and j - 1 in previous:
                cost, length = previous[j - 1]
                candidates.append((cost, length, (i - 1, j - 1)))
            if candidates:
                cost, length, parent = min(candidates, key=lambda item: item[0])
                current[j] = (cost + local, length + 1)
                parents[(i, j)] = parent
        previous = current
    if m - 1 not in previous:
        return math.inf, [math.inf] * len(x[0])
    path = []
    cursor: tuple[int, int] | None = (n - 1, m - 1)
    while cursor is not None:
        path.append(cursor)
        cursor = parents.get(cursor)
    path.reverse()
    channels = len(x[0])
    errors = [
        math.sqrt(
            sum((x[i][c] - y[j][c]) ** 2 for i, j in path) / len(path)
        )
        for c in range(channels)
    ]
    common_cost = previous[m - 1][0] / previous[m - 1][1]
    return common_cost, errors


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
    """True iff each channel has a tolerance-feasible path, but no shared path."""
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
    individually_feasible = all(_path_exists(mask, band) for mask in masks)
    jointly_feasible = _path_exists(joint, band)
    return individually_feasible and not jointly_feasible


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
        0.62 * math.sin(0.041 * t + 0.15)
        + 0.39 * math.sin(0.103 * t + 0.4)
        + 0.24 * math.sin(0.173 * t + 0.8)
        + 0.13 * math.sin(0.257 * t + 0.2)
        + 0.0025 * t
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
        residuals = [
            abs(x[i][c] - y[i][c])
            for x, y in clean_train
            for i in range(length)
        ]
        tolerances.append(_quantile(residuals, 1.0))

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
        "clean_calibration_thresholds": thresholds,
        "threshold_tail": {
            arm: ("lower" if arm in lower_tail_arms else "upper")
            for arm in arm_names
        },
        "path_tolerances_max_clean_residual": tolerances,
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


def _member_path(root: str, run_id: str) -> str:
    return f"{root}/Operation/{run_id}.csv"


def read_run_series(data_dir: str | Path, run_id: str) -> dict:
    """Read only sensor and interpolation-mask modalities for one run."""
    data_dir = Path(data_dir)
    sensor_member = _member_path(SENSOR_ROOT, run_id)
    uncertainty_member = _member_path(UNCERTAINTY_ROOT, run_id)
    with (
        zipfile.ZipFile(data_dir / SENSOR_ARCHIVE) as sensor_zip,
        zipfile.ZipFile(data_dir / UNCERTAINTY_ARCHIVE) as uncertainty_zip,
    ):
        with io.TextIOWrapper(
            sensor_zip.open(sensor_member), encoding="utf-8-sig"
        ) as sensor_file:
            sensor_rows = list(csv.DictReader(sensor_file))
        with io.TextIOWrapper(
            uncertainty_zip.open(uncertainty_member), encoding="utf-8-sig"
        ) as uncertainty_file:
            uncertainty_rows = list(csv.DictReader(uncertainty_file))
    values: list[list[float]] = []
    valid: list[bool] = []
    times: list[str] = []
    sentinel = object()
    for sensor_row, uncertainty_row in itertools.zip_longest(
        sensor_rows, uncertainty_rows, fillvalue=sentinel
    ):
        sensor_present = sensor_row is not sentinel
        uncertainty_present = uncertainty_row is not sentinel
        if sensor_row is sentinel:
            sensor_row = {}
        if uncertainty_row is sentinel:
            uncertainty_row = {}
        time = sensor_row.get("Time", "")
        row_values = []
        row_valid = (
            sensor_present
            and uncertainty_present
            and time == uncertainty_row.get("Time", None)
        )
        try:
            row_valid = row_valid and float(uncertainty_row["Data_interpolated"]) == 0.0
        except (KeyError, TypeError, ValueError):
            row_valid = False
        for channel in CHANNELS:
            try:
                value = float(sensor_row[channel])
                if not math.isfinite(value):
                    row_valid = False
                row_values.append(value if math.isfinite(value) else 0.0)
            except (KeyError, TypeError, ValueError):
                row_values.append(0.0)
                row_valid = False
        values.append(row_values)
        valid.append(bool(row_valid))
        times.append(time)
    return {"values": values, "valid": valid, "times": times}


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _normalise_rows(
    values: Sequence[Sequence[float]],
    valid: Sequence[bool],
    centers: Sequence[float],
    scales: Sequence[float],
) -> list[list[float]]:
    return [
        [
            (value - centers[c]) / scales[c] if valid[i] else 0.0
            for c, value in enumerate(row)
        ]
        for i, row in enumerate(values)
    ]


def _prepare_reference_context(
    data_dir: str | Path, manifest: dict
) -> dict:
    reference_runs = [
        run
        for run in manifest["runs"]
        if run["split"] == "reference" and run["path_status"] == "normal"
    ]
    by_system: dict[str, list[tuple[dict, dict]]] = {}
    values_by_system: dict[str, list[list[float]]] = {}
    for run in reference_runs:
        system = run["run_id"].split("/", 1)[0]
        series = read_run_series(data_dir, run["run_id"])
        by_system.setdefault(system, []).append((run, series))
        values_by_system.setdefault(system, [[] for _ in CHANNELS])
        for row, is_valid in zip(series["values"], series["valid"]):
            if is_valid:
                for c, value in enumerate(row):
                    values_by_system[system][c].append(value)

    systems = {}
    for system, candidates in by_system.items():
        channel_values = values_by_system[system]
        centers = [_median(channel) for channel in channel_values]
        scales = []
        for c, channel in enumerate(channel_values):
            mad = _median([abs(value - centers[c]) for value in channel])
            scale = 1.4826 * mad
            scales.append(scale if math.isfinite(scale) and scale > 1e-12 else 1.0)
        candidates.sort(key=lambda item: (-sum(item[1]["valid"]), item[0]["run_id"]))
        template_run, raw_template = candidates[0]
        normalized_template = _normalise_rows(
            raw_template["values"], raw_template["valid"], centers, scales
        )
        systems[system] = {
            "template_run_id": template_run["run_id"],
            "template": normalized_template,
            "template_valid": raw_template["valid"],
            "template_times": raw_template["times"],
            "centers": centers,
            "scales": scales,
            "reference_candidate_count": len(candidates),
        }
    return {
        "data_dir": str(Path(data_dir).resolve()),
        "systems": systems,
        "channels": list(CHANNELS),
    }


def _calibrate_path_tolerances(context: dict, manifest: dict) -> dict:
    """Use normal calibration runs only to set path-feasibility tolerances."""
    residuals = {
        system: [[] for _ in CHANNELS] for system in context["systems"]
    }
    calibration_runs = [
        run
        for run in manifest["runs"]
        if run["split"] == "calibration" and run["path_status"] == "normal"
    ]
    for run in calibration_runs:
        system = run["run_id"].split("/", 1)[0]
        if system not in context["systems"]:
            continue
        series = read_run_series(context["data_dir"], run["run_id"])
        model = context["systems"][system]
        limit = min(len(series["values"]), len(model["template"]))
        eligible_indices: set[int] = set()
        for end in range(
            WINDOW_SECONDS - 1, limit, WINDOW_STRIDE_SECONDS
        ):
            start = end - WINDOW_SECONDS + 1
            if all(series["valid"][start : end + 1]) and all(
                model["template_valid"][start : end + 1]
            ):
                eligible_indices.update(range(start, end + 1))
        for i in sorted(eligible_indices):
            if not series["valid"][i] or not model["template_valid"][i]:
                continue
            for c in range(len(CHANNELS)):
                value = (
                    series["values"][i][c] - model["centers"][c]
                ) / model["scales"][c]
                residuals[system][c].append(
                    abs(value - model["template"][i][c])
                )
    tolerances = {}
    for system, per_channel in residuals.items():
        tolerances[system] = [
            _quantile(values, 0.999) if values else math.inf
            for values in per_channel
        ]
        context["systems"][system]["path_tolerances"] = tolerances[system]
        context["systems"][system]["path_tolerance_calibration_points"] = [
            len(values) for values in per_channel
        ]
    return tolerances


_WORKER_CONTEXT: dict | None = None


def _init_score_worker(context: dict) -> None:
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = context


def _score_run_worker(task: dict) -> dict:
    if _WORKER_CONTEXT is None:
        raise RuntimeError("score worker was not initialized")
    context = _WORKER_CONTEXT
    run_id = task["run_id"]
    system = task["system"]
    model = context["systems"][system]
    series = read_run_series(context["data_dir"], run_id)
    normalized_query = _normalise_rows(
        series["values"], series["valid"], model["centers"], model["scales"]
    )
    template = model["template"]
    template_valid = model["template_valid"]
    windows = []
    last_end = min(len(normalized_query), len(template)) - 1
    for end in range(WINDOW_SECONDS - 1, last_end + 1, WINDOW_STRIDE_SECONDS):
        start = end - WINDOW_SECONDS + 1
        if not all(series["valid"][start : end + 1]):
            continue
        if not all(template_valid[start : end + 1]):
            continue
        query_window = normalized_query[start : end + 1]
        template_window = template[start : end + 1]
        score = score_window(
            query_window,
            template_window,
            model["path_tolerances"],
            DTW_BAND_SECONDS,
        )
        windows.append(
            {
                "end_index": end,
                "time": series["times"][end],
                "scores": score,
            }
        )
    return {
        "run_id": run_id,
        "split": task["split"],
        "system": system,
        "template_run_id": model["template_run_id"],
        "n_rows": len(series["values"]),
        "valid_rows": sum(series["valid"]),
        "scored_windows": len(windows),
        "windows": windows,
    }


def score_dataset(
    data_dir: str | Path, manifest_path: str | Path, workers: int = 16
) -> dict:
    """Score normal calibration and held-out evaluation runs without labels."""
    if workers < 1 or workers > 25:
        raise ValueError("workers must be in the inclusive range 1..25")
    cpu_count = os.cpu_count() or 1
    if workers > math.floor(cpu_count * 0.8):
        raise ValueError(
            f"{workers} workers exceeds 80% of the reported {cpu_count} CPUs"
        )
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    context = _prepare_reference_context(data_dir, manifest)
    tolerance_summary = _calibrate_path_tolerances(context, manifest)
    tasks = []
    for run in manifest["runs"]:
        if run["split"] == "evaluation" or (
            run["split"] == "calibration" and run["path_status"] == "normal"
        ):
            system = run["run_id"].split("/", 1)[0]
            if system in context["systems"]:
                tasks.append(
                    {"run_id": run["run_id"], "split": run["split"], "system": system}
                )
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_score_worker,
        initargs=(context,),
    ) as executor:
        scored = list(executor.map(_score_run_worker, tasks, chunksize=1))
    return {
        "study": "S11_CLOCK",
        "kind": "measured_raw_scores_no_labels",
        "dataset": "Batch Distillation v1.1.3",
        "zenodo_record": 22250958,
        "channels": list(CHANNELS),
        "window_seconds": WINDOW_SECONDS,
        "window_stride_seconds": WINDOW_STRIDE_SECONDS,
        "dtw_band_seconds": DTW_BAND_SECONDS,
        "alarm_merge_gap_seconds": ALARM_MERGE_GAP_SECONDS,
        "score_direction": {
            arm: ("lower" if arm in LOWER_TAIL_ARMS else "upper")
            for arm in ARM_NAMES
        },
        "worker_count": workers,
        "inference_inputs": [
            "selected sensor channels",
            "Data_interpolated validity mask",
        ],
        "cohort_status_use": (
            "The frozen split manifest's path_status is used only to include "
            "fault-free reference/calibration runs and retain all evaluation "
            "runs; it is never passed to a scoring function."
        ),
        "label_archive_opened_by_score_pass": False,
        "annotation_audit_read_labels_before_scoring": True,
        "annotation_audit_used_for": (
            "held-out event/channel feasibility only; its labels and annotations "
            "were not passed to scoring or threshold selection"
        ),
        "operation_logs_opened": False,
        "archive_files_read": [SENSOR_ARCHIVE, UNCERTAINTY_ARCHIVE],
        "normalizer_and_template": {
            system: {
                "reference_run_id": model["template_run_id"],
                "reference_normal_candidates": model["reference_candidate_count"],
                "centers": model["centers"],
                "scales": model["scales"],
                "path_tolerances_from_normal_calibration": model["path_tolerances"],
                "path_tolerance_points_per_channel": model[
                    "path_tolerance_calibration_points"
                ],
            }
            for system, model in context["systems"].items()
        },
        "unscorable_systems_without_reference_normal": sorted(
            {
                run["run_id"].split("/", 1)[0]
                for run in manifest["runs"]
                if run["split"] == "evaluation"
            }
            - set(context["systems"])
        ),
        "path_tolerances": tolerance_summary,
        "runs": sorted(scored, key=lambda result: result["run_id"]),
    }


def _load_label_values(data_dir: str | Path, run_id: str) -> list[int | None]:
    member = _member_path(LABEL_ROOT, run_id)
    with zipfile.ZipFile(Path(data_dir) / LABEL_ARCHIVE) as archive:
        with io.TextIOWrapper(archive.open(member), encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
    values = []
    for row in rows:
        try:
            values.append(int(row["Label (anomaly)"]))
        except (KeyError, TypeError, ValueError):
            values.append(None)
    return values


def _label_segments(values: Sequence[int | None], label: int) -> list[tuple[int, int]]:
    segments = []
    start = None
    for index, value in enumerate(values):
        if value == label and start is None:
            start = index
        elif value != label and start is not None:
            segments.append((start, index - 1))
            start = None
    if start is not None:
        segments.append((start, len(values) - 1))
    return segments


def _episodes(
    run: dict, arm: str, threshold: float
) -> list[dict[str, int | float]]:
    alerts = []
    for window in run["windows"]:
        value = window["scores"][arm]
        is_alert = (
            value < threshold if arm in LOWER_TAIL_ARMS else value > threshold
        )
        if is_alert:
            alerts.append(int(window["end_index"]))
    if not alerts:
        return []
    episodes = []
    start = previous = alerts[0]
    for timestamp in alerts[1:]:
        if timestamp - previous <= ALARM_MERGE_GAP_SECONDS:
            previous = timestamp
            continue
        episodes.append(
            {
                "start_index": start,
                "end_index": previous,
                "duration_seconds": previous - start + WINDOW_STRIDE_SECONDS,
            }
        )
        start = previous = timestamp
    episodes.append(
        {
            "start_index": start,
            "end_index": previous,
            "duration_seconds": previous - start + WINDOW_STRIDE_SECONDS,
        }
    )
    return episodes


def _choose_threshold(
    arm: str, calibration_runs: Sequence[dict], target_faph: float
) -> dict:
    values = sorted(
        {
            window["scores"][arm]
            for run in calibration_runs
            for window in run["windows"]
        }
    )
    exposure_hours = (
        sum(run["scored_windows"] * WINDOW_STRIDE_SECONDS for run in calibration_runs)
        / 3600.0
    )
    if not values or exposure_hours <= 0:
        return {
            "threshold": None,
            "calibration_faph": None,
            "calibration_alert_episodes": 0,
            "calibration_exposure_hours": exposure_hours,
        }
    margin = max(1.0, abs(values[0]), abs(values[-1])) * 2.0
    candidates = [values[0] - margin]
    candidates.extend((left + right) / 2.0 for left, right in zip(values, values[1:]))
    candidates.append(values[-1] + margin)
    ranked = []
    for threshold in candidates:
        episodes = sum(len(_episodes(run, arm, threshold)) for run in calibration_runs)
        faph = episodes / exposure_hours
        ranked.append(
            (
                abs(faph - target_faph),
                faph,
                threshold,
                episodes,
            )
        )
    _, faph, threshold, episodes = min(ranked, key=lambda item: (item[0], item[1]))
    return {
        "threshold": threshold,
        "calibration_faph": faph,
        "calibration_alert_episodes": episodes,
        "calibration_exposure_hours": exposure_hours,
    }


def evaluate_dataset(
    data_dir: str | Path,
    manifest_path: str | Path,
    score_path: str | Path,
) -> dict:
    """Apply normal-calibration thresholds and evaluate labels post hoc."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    raw = json.loads(Path(score_path).read_text(encoding="utf-8"))
    scored_by_id = {run["run_id"]: run for run in raw["runs"]}
    manifest_by_id = {run["run_id"]: run for run in manifest["runs"]}
    calibration_normal = [
        scored_by_id[run["run_id"]]
        for run in manifest["runs"]
        if run["split"] == "calibration"
        and run["path_status"] == "normal"
        and run["run_id"] in scored_by_id
    ]
    thresholds = {
        arm: _choose_threshold(
            arm, calibration_normal, TARGET_FALSE_ALARMS_PER_HOUR
        )
        for arm in ARM_NAMES
    }
    eval_entries = [
        run for run in manifest["runs"] if run["split"] == "evaluation"
    ]
    eval_runs = [
        scored_by_id[entry["run_id"]]
        for entry in eval_entries
        if entry["run_id"] in scored_by_id
    ]
    eval_normal = [
        run
        for run in eval_runs
        if manifest_by_id.get(run["run_id"], {}).get("path_status") == "normal"
    ]
    calibration_runs_with_windows = sum(
        run["scored_windows"] > 0 for run in calibration_normal
    )
    evaluation_runs_with_windows = sum(
        run["scored_windows"] > 0 for run in eval_runs
    )
    evaluation_normal_runs_with_windows = sum(
        run["scored_windows"] > 0 for run in eval_normal
    )
    eval_normal_exposure = (
        sum(run["scored_windows"] * WINDOW_STRIDE_SECONDS for run in eval_normal)
        / 3600.0
    )
    results = {}
    all_run_summaries = {}
    for arm in ARM_NAMES:
        threshold = thresholds[arm]["threshold"]
        if threshold is None:
            results[arm] = {"status": "no_normal_calibration_scores"}
            continue
        eval_normal_episodes = sum(
            len(_episodes(run, arm, threshold)) for run in eval_normal
        )
        event_count = hit_count = unknown_count = 0
        delays = []
        event_details = []
        total_alert_seconds = 0
        total_eval_episodes = 0
        for entry in eval_entries:
            run_id = entry["run_id"]
            run = scored_by_id.get(run_id)
            episodes = _episodes(run, arm, threshold) if run else []
            total_eval_episodes += len(episodes)
            total_alert_seconds += sum(
                int(episode["duration_seconds"]) for episode in episodes
            )
            if entry["path_status"] != "anomalous":
                continue
            labels = _load_label_values(data_dir, run_id)
            phase_two = _label_segments(labels, 2)
            for start, end in phase_two:
                event_count += 1
                if run is None:
                    unknown_count += 1
                    event_details.append(
                        {
                            "run_id": run_id,
                            "start_index": start,
                            "end_index": end,
                            "status": "unknown_no_reference_template",
                        }
                    )
                    continue
                covered = any(
                    int(window["end_index"]) >= start
                    and int(window["end_index"]) <= end
                    for window in run["windows"]
                )
                if not covered:
                    unknown_count += 1
                    event_details.append(
                        {
                            "run_id": run_id,
                            "start_index": start,
                            "end_index": end,
                            "status": "unknown_no_scored_endpoint_in_event",
                        }
                    )
                    continue
                overlapping = [
                    episode
                    for episode in episodes
                    if int(episode["start_index"]) <= end
                    and int(episode["end_index"]) >= start
                ]
                if overlapping:
                    hit_count += 1
                    first_intersection = min(
                        max(start, int(episode["start_index"]))
                        for episode in overlapping
                    )
                    delay = max(0, first_intersection - start)
                    delays.append(delay)
                    event_details.append(
                        {
                            "run_id": run_id,
                            "start_index": start,
                            "end_index": end,
                            "status": "detected",
                            "delay_seconds": delay,
                        }
                    )
                else:
                    event_details.append(
                        {
                            "run_id": run_id,
                            "start_index": start,
                            "end_index": end,
                            "status": "missed",
                        }
                    )
        known = event_count - unknown_count
        sorted_delays = sorted(delays)
        median_delay = _median(sorted_delays) if sorted_delays else None
        results[arm] = {
            "threshold": thresholds[arm]["threshold"],
            "threshold_direction": "lower" if arm in LOWER_TAIL_ARMS else "upper",
            "calibration_faph": thresholds[arm]["calibration_faph"],
            "calibration_faph_absolute_gap_to_target": abs(
                thresholds[arm]["calibration_faph"] - TARGET_FALSE_ALARMS_PER_HOUR
            ),
            "calibration_target_achieved": math.isclose(
                thresholds[arm]["calibration_faph"],
                TARGET_FALSE_ALARMS_PER_HOUR,
                rel_tol=0.0,
                abs_tol=1e-12,
            ),
            "calibration_alert_episodes": thresholds[arm][
                "calibration_alert_episodes"
            ],
            "calibration_exposure_hours": thresholds[arm][
                "calibration_exposure_hours"
            ],
            "evaluation_normal_faph": (
                eval_normal_episodes / eval_normal_exposure
                if eval_normal_exposure > 0
                else None
            ),
            "evaluation_normal_alert_episodes": eval_normal_episodes,
            "evaluation_normal_exposure_hours": eval_normal_exposure,
            "observable_phase2_events": event_count,
            "events_with_scored_endpoint": known,
            "unknown_events_no_scored_endpoint": unknown_count,
            "detected_events": hit_count,
            "event_recall_on_known_events": hit_count / known if known else None,
            "event_recall_including_unknown_as_miss": (
                hit_count / event_count if event_count else None
            ),
            "median_detection_delay_seconds": median_delay,
            "mean_detection_delay_seconds": (
                sum(delays) / len(delays) if delays else None
            ),
            "evaluation_alert_episode_count": total_eval_episodes,
            "evaluation_alert_duration_minutes": total_alert_seconds / 60.0,
            "events": event_details,
        }
        all_run_summaries[arm] = {
            run["run_id"]: len(_episodes(run, arm, threshold))
            for run in eval_runs
        }
    return {
        "study": "S11_CLOCK",
        "kind": "measured_general_event_detection_posthoc",
        "dataset": "Batch Distillation v1.1.3",
        "raw_scores_file": str(score_path),
        "label_2_values_opened_for_metric_evaluation_after_raw_scoring": True,
        "annotation_audit_read_labels_before_scoring": True,
        "operation_logs_opened": False,
        "target_normal_faph": TARGET_FALSE_ALARMS_PER_HOUR,
        "evaluation_run_count": len(eval_entries),
        "evaluation_scored_run_count": len(eval_runs),
        "evaluation_unscored_run_count": len(eval_entries) - len(eval_runs),
        "evaluation_runs_with_any_scored_window": evaluation_runs_with_windows,
        "evaluation_runs_with_no_scored_windows": len(eval_runs)
        - evaluation_runs_with_windows,
        "evaluation_normal_run_count": sum(
            entry["path_status"] == "normal" for entry in eval_entries
        ),
        "evaluation_normal_scored_run_count": len(eval_normal),
        "evaluation_normal_runs_with_any_scored_window": (
            evaluation_normal_runs_with_windows
        ),
        "evaluation_scored_window_count": sum(
            run["scored_windows"] for run in eval_runs
        ),
        "calibration_normal_run_count": len(calibration_normal),
        "calibration_normal_runs_with_any_scored_window": (
            calibration_runs_with_windows
        ),
        "calibration_normal_scored_window_count": sum(
            run["scored_windows"] for run in calibration_normal
        ),
        "calibration_normal_exposure_hours": (
            sum(run["scored_windows"] for run in calibration_normal)
            * WINDOW_STRIDE_SECONDS
            / 3600.0
        ),
        "label_definition": "contiguous Label (anomaly)==2 samples; labels are evaluation-only",
        "arms": results,
        "alarm_episode_counts_by_run": all_run_summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument(
        "--mode", choices=("synthetic", "score", "evaluate"), default="synthetic"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=116)
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    mode = "synthetic" if args.synthetic_only else args.mode
    if mode == "synthetic":
        result = run_synthetic(args.seed, args.trials)
    elif mode == "score":
        if not args.data_dir or not args.manifest:
            parser.error("--mode score requires --data-dir and --manifest")
        result = score_dataset(args.data_dir, args.manifest, args.workers)
    else:
        if not args.data_dir or not args.manifest or not args.scores:
            parser.error(
                "--mode evaluate requires --data-dir, --manifest, and --scores"
            )
        result = evaluate_dataset(args.data_dir, args.manifest, args.scores)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
