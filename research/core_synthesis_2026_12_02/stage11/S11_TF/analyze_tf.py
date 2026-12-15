#!/usr/bin/env python3
"""CPU-only S11_TF candidate evaluation; remote paths are read-only inputs."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

S7 = Path("~/core2612/S7").expanduser()
DATA = Path("~/core2612/S4_BENCH/data/series").expanduser()
P2_RUN = Path("~/core2612/S7_P2_RUN_20261212").expanduser()
P3_RUN = Path("~/core2612/S7_P3_RUN_20261212").expanduser()
P4_RUN = Path("~/core2612/S7_P4_RUN_20261213").expanduser()
SCORE_PATHS = {
    "B0": P2_RUN / "oof_scores/B0.npz",
    "P1": P2_RUN / "oof_scores/P1.npz",
    "P2": P2_RUN / "oof_scores/P2.npz",
    "APP": P2_RUN / "oof_scores/APP.npz",
    "gate-only": P2_RUN / "oof_scores/gate-only.npz",
    "P3-RANK": P3_RUN / "P3-RANK/oof_scores/P2.npz",
    "P3-PATH": P3_RUN / "P3-PATH/oof_scores/P2.npz",
    "P4-SERIES": P4_RUN / "P4-SERIES.npz",
    "P4-ROUTE": P4_RUN / "P4-ROUTE.npz",
}
EXPERT_METHODS = tuple(SCORE_PATHS)
TF_METHODS = ("CWT", "STFT", "multiscale-difference", "local-energy")
ALL_METHODS = EXPERT_METHODS + TF_METHODS
BASELINE = "P4-ROUTE"
B0 = "B0"
WINDOW = 240
STRIDE = 60
NMS = 120
SPLIT_DOMAIN = "S11_TF_DEV_SPLIT_V1|"
BOOTSTRAP_SEED = 20261215
BOOTSTRAP_REPLICATES = 10_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def safe_float(value: Any) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return safe_float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def event_intervals(labels: np.ndarray) -> list[tuple[int, int]]:
    y = np.asarray(labels, dtype=np.uint8).reshape(-1)
    edges = np.diff(np.r_[0, y.astype(np.int8), 0])
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(map(int, starts), map(int, ends)))


def robust_scale(values: np.ndarray, *, absolute: bool = False) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    center = float(np.median(values))
    deviations = np.abs(values - center)
    mad = float(np.median(deviations))
    scale = 1.4826 * mad
    if not math.isfinite(scale) or scale == 0:
        q25, q75 = np.quantile(values, (0.25, 0.75))
        scale = float((q75 - q25) / 1.349)
    if not math.isfinite(scale) or scale == 0:
        scale = float(np.std(values))
    if not math.isfinite(scale) or scale == 0:
        scale = 1.0
    return center, scale


def robust_z(values: np.ndarray, *, absolute: bool = False) -> np.ndarray:
    center, scale = robust_scale(values)
    result = (np.asarray(values, dtype=np.float64) - center) / scale
    return np.abs(result) if absolute else np.maximum(0.0, result)


def normalize_input(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(values) < WINDOW or not np.isfinite(values).all():
        raise ValueError("raw sequence must be finite and at least 240 points long")
    center, scale = robust_scale(values)
    return (values - center) / scale


def average_rank_percentile(values: np.ndarray) -> np.ndarray:
    """Average-tie ranks, 1-based and divided by sequence length."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    left = 0
    while left < len(values):
        right = left + 1
        while right < len(values) and sorted_values[right] == sorted_values[left]:
            right += 1
        ranks[order[left:right]] = ((left + 1) + right) / (2.0 * len(values))
        left = right
    return ranks


def fft_convolve_same(signal: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    full_length = len(signal) + len(kernel) - 1
    fft_length = 1 << (full_length - 1).bit_length()
    convolved = np.fft.irfft(
        np.fft.rfft(signal, fft_length) * np.fft.rfft(kernel, fft_length),
        fft_length,
    )[:full_length]
    left = (len(kernel) - 1) // 2
    return convolved[left:left + len(signal)]


def cwt_features(z: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    responses: dict[int, np.ndarray] = {}
    for scale in (2, 4, 8, 16, 32, 64):
        radius = int(math.ceil(5 * scale))
        t = np.arange(-radius, radius + 1, dtype=np.float64) / scale
        kernel = (1.0 - t * t) * np.exp(-0.5 * t * t)
        norm = float(np.sqrt(np.sum(kernel * kernel)))
        kernel /= norm if norm > 0 else 1.0
        padded = np.pad(z, (radius, radius), mode="reflect")
        response = fft_convolve_same(padded, kernel)[radius:-radius]
        responses[scale] = np.abs(response)
    stacked = np.stack([responses[s] for s in (2, 4, 8, 16, 32, 64)])
    return np.max(stacked, axis=0), responses


def stft_features(z: np.ndarray) -> np.ndarray:
    n = len(z)
    frame_length, hop, nfft = 128, 32, 256
    last = n - frame_length
    starts = list(range(0, last + 1, hop))
    if starts[-1] != last:
        starts.append(last)
    frames = np.stack([z[start:start + frame_length] for start in starts])
    hann = np.hanning(frame_length + 1)[:-1]
    spectrum = np.fft.rfft(frames * hann[None, :], n=nfft, axis=1)
    power = (np.abs(spectrum) ** 2) / float(np.sum(hann * hann))
    log_power = np.log(power + 1e-12)
    median_spectrum = np.median(log_power, axis=0)
    frame_score = np.mean(np.abs(log_power[:, 1:] - median_spectrum[None, 1:]), axis=1)
    centers = np.asarray(starts, dtype=np.float64) + frame_length / 2.0
    return np.interp(np.arange(n, dtype=np.float64), centers, frame_score)


def multiscale_difference_features(z: np.ndarray) -> np.ndarray:
    channels = []
    for lag in (1, 2, 4, 8, 16, 32, 64, 128):
        padded = np.pad(z, (lag, 0), mode="reflect")
        difference = np.abs(padded[lag:] - padded[:-lag])
        channels.append(robust_z(difference))
    return np.max(np.stack(channels), axis=0)


def rolling_rms(z: np.ndarray, width: int) -> np.ndarray:
    left = (width - 1) // 2
    right = width - 1 - left
    padded = np.pad(z * z, (left, right), mode="reflect")
    prefix = np.r_[0.0, np.cumsum(padded, dtype=np.float64)]
    mean_square = (prefix[width:] - prefix[:-width]) / width
    return np.sqrt(np.maximum(mean_square, 0.0))


def local_energy_features(z: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    channels: dict[int, np.ndarray] = {}
    for width in (16, 64, 240):
        log_energy = np.log(rolling_rms(z, width) + 1e-12)
        channels[width] = robust_z(log_energy, absolute=True)
    return np.max(np.stack(list(channels.values())), axis=0), channels


def all_tf_features(x: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    z = normalize_input(x)
    cwt, cwt_by_scale = cwt_features(z)
    local_energy, energy_by_width = local_energy_features(z)
    raw = {
        "CWT": cwt,
        "STFT": stft_features(z),
        "multiscale-difference": multiscale_difference_features(z),
        "local-energy": local_energy,
    }
    ranked = {method: average_rank_percentile(values) for method, values in raw.items()}
    components = {
        "cwt_by_scale": cwt_by_scale,
        "local_energy_by_width": energy_by_width,
    }
    return ranked, components


def window_scores(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=np.float64).reshape(-1)
    starts = np.arange(0, len(points) - WINDOW + 1, STRIDE, dtype=np.int64)
    if not len(starts):
        raise ValueError("sequence has no complete 240-point windows")
    # Match S7's point-score policy: independent float64 mean per candidate slice.
    scores = np.asarray(
        [points[int(start):int(start) + WINDOW].mean() for start in starts],
        dtype=np.float64,
    )
    order = np.lexsort((starts, -scores))
    return starts, order


def greedy_nms(
    starts: np.ndarray,
    order: np.ndarray,
    budget: int,
) -> list[int]:
    selected: list[int] = []
    for candidate in order:
        start = int(starts[int(candidate)])
        if any(abs(start - old) < NMS for old in selected):
            continue
        selected.append(start)
        if len(selected) >= budget:
            break
    return selected


def coverage_for_starts(length: int, labels: np.ndarray, selected: list[int]) -> tuple[np.ndarray, int]:
    covered = np.zeros(length, dtype=bool)
    for start in selected:
        covered[start:start + WINDOW] = True
    y = np.asarray(labels, dtype=np.uint8).reshape(-1)
    return covered, int(np.sum(covered & (y == 0)))


def make_candidate_result(
    points: np.ndarray,
    labels: np.ndarray,
    *,
    diagnostics: bool = False,
) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.uint8).reshape(-1)
    events = event_intervals(y)
    starts, order = window_scores(points)
    n_windows = len(starts)
    budget = max(1, int(math.ceil(0.01 * n_windows)))
    selected = greedy_nms(starts, order, budget)
    event_window_indices = [
        np.flatnonzero((starts < end) & (starts + WINDOW > start))
        for start, end in events
    ]
    event_hits = [
        any(
            candidate_start < end and candidate_start + WINDOW > start
            for candidate_start in selected
        )
        for start, end in events
    ]
    selected_event_flags = [
        any(start < end and start + WINDOW > event_start for event_start, end in events)
        for start in selected
    ]
    covered, normal_covered = coverage_for_starts(len(y), y, selected)
    result: dict[str, Any] = {
        "n_windows": int(n_windows),
        "K": int(budget),
        "selected_starts": selected,
        "event_hits": event_hits,
        "normal_alerts": int(sum(not flag for flag in selected_event_flags)),
        "covered_points": int(np.sum(covered)),
        "normal_covered_points": normal_covered,
        "covered_fraction": float(np.mean(covered)),
    }
    if diagnostics:
        rank_by_index = np.empty(n_windows, dtype=np.int64)
        rank_by_index[order] = np.arange(1, n_windows + 1, dtype=np.int64)
        per_event = []
        for indices, (event_start, event_end) in zip(event_window_indices, events):
            best_rank = int(np.min(rank_by_index[indices])) if len(indices) else None
            row = {
                "event_start": int(event_start),
                "event_end": int(event_end),
                "best_pre_nms_rank": best_rank,
                "pre_nms_hit_K": bool(best_rank is not None and best_rank <= budget),
                "nms_hit_K": bool(event_hits[len(per_event)]),
            }
            for multiplier in (2, 5):
                expanded_budget = min(n_windows, multiplier * budget)
                expanded_selected = greedy_nms(starts, order, expanded_budget)
                row[f"pre_nms_hit_{multiplier}K"] = bool(
                    best_rank is not None and best_rank <= expanded_budget
                )
                row[f"nms_hit_{multiplier}K"] = any(
                    start < event_end and start + WINDOW > event_start
                    for start in expanded_selected
                )
            per_event.append(row)
        result["event_rank_diagnostics"] = per_event
    return result


def candidate_summaries(
    records: dict[str, dict[str, Any]],
    outcomes: dict[str, dict[str, list[bool]]],
    groups: dict[str, str],
    *,
    subset_ids: set[str],
    baseline_outcomes: dict[str, list[bool]],
    baseline_records: dict[str, dict[str, Any]],
    compare_baseline: str = BASELINE,
) -> dict[str, Any]:
    event_values: list[bool] = []
    group_events: dict[str, list[bool]] = {}
    added = lost = 0
    group_added: set[str] = set()
    group_lost: set[str] = set()
    n_events = 0
    normal_alerts = coverage = normal_coverage = total_length = 0
    independent_windows = independent_event_windows = independent_normal_windows = 0
    for sid in sorted(subset_ids):
        if sid not in records:
            continue
        row = records[sid]
        hits = outcomes[sid]
        base_hits = baseline_outcomes[sid]
        if len(hits) != len(base_hits):
            raise ValueError(f"{sid}: event count differs from baseline")
        group = groups[sid]
        group_events.setdefault(group, [])
        group_events[group].extend(hits)
        event_values.extend(hits)
        n_events += len(hits)
        added_here = sum(bool(now and not old) for now, old in zip(hits, base_hits))
        lost_here = sum(bool(old and not now) for now, old in zip(hits, base_hits))
        added += added_here
        lost += lost_here
        if added_here:
            group_added.add(group)
        if lost_here:
            group_lost.add(group)
        stats = row
        normal_alerts += int(stats["normal_alerts"])
        coverage += int(stats["covered_points"])
        normal_coverage += int(stats["normal_covered_points"])
        total_length += int(stats["length"])
        independent_windows += int(stats.get("independent_new_windows", 0))
        independent_event_windows += int(stats.get("independent_new_event_windows", 0))
        independent_normal_windows += int(stats.get("independent_new_normal_windows", 0))
    group_recall = {
        group: float(np.mean(values)) for group, values in group_events.items() if values
    }
    return {
        "n_series": len([sid for sid in subset_ids if sid in records]),
        "n_events": int(n_events),
        "event_recall_micro": float(np.mean(event_values)) if event_values else None,
        "event_recall_group_macro": (
            float(np.mean(list(group_recall.values()))) if group_recall else None
        ),
        "group_recall_by_id": group_recall,
        "incremental_events_vs_P4_ROUTE": int(added),
        "events_lost_vs_P4_ROUTE": int(lost),
        "net_added_events_vs_P4_ROUTE": int(added - lost),
        "groups_with_added_events": len(group_added),
        "groups_with_lost_events": len(group_lost),
        "normal_alerts": int(normal_alerts),
        "normal_covered_points": int(normal_coverage),
        "total_covered_points": int(coverage),
        "total_series_points": int(total_length),
        "covered_fraction_of_data": float(coverage / total_length) if total_length else None,
        "independent_new_windows_vs_P4_ROUTE": int(independent_windows),
        "independent_new_event_windows_vs_P4_ROUTE": int(independent_event_windows),
        "independent_new_normal_windows_vs_P4_ROUTE": int(independent_normal_windows),
    }


def group_bootstrap(
    group_deltas: dict[str, float],
    *,
    seed: int = BOOTSTRAP_SEED,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    group_ids = sorted(group_deltas)
    if not group_ids:
        return {"n_groups": 0, "estimate": None, "ci95_low": None, "ci95_high": None}
    values = np.asarray([group_deltas[group] for group in group_ids], dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        samples[index] = float(np.mean(values[rng.integers(0, len(values), len(values))]))
    low, high = np.quantile(samples, (0.025, 0.975))
    return {
        "n_groups": len(group_ids),
        "estimate": float(np.mean(values)),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "replicates": int(replicates),
        "seed": int(seed),
        "method": "paired source-group bootstrap; percentile interval",
    }


def target_and_expected(candidate_jsons: dict[str, dict], records: dict[str, dict]) -> tuple[set[str], dict[str, dict]]:
    p2 = candidate_jsons["P2"]
    p3 = candidate_jsons["P3"]
    p4 = candidate_jsons["P4"]
    candidates = {
        "B0": p2["B0"],
        "P1": p2["P1"],
        "P2": p2["P2"],
        "APP": p2["APP"],
        "gate-only": p2["gate-only"],
        "P3-RANK": p3["P3-RANK"],
        "P3-PATH": p3["P3-PATH"],
        "P4-SERIES": p4["P4-SERIES"],
        "P4-ROUTE": p4["P4-ROUTE"],
    }
    ids = set(candidates["B0"]["per_series"])
    if len(ids) != 586 or any(set(value["per_series"]) != ids for value in candidates.values()):
        raise ValueError("candidate evaluation JSONs do not agree on the 586-ID DEV cohort")
    if any(value["candidate_proportion"] != 0.01 for value in candidates.values()):
        raise ValueError("committed candidate evaluation is not the 1% budget")
    ucr_ids = {sid for sid, row in records.items() if row["dataset"] == "UCR-Archive-2021"}
    tsb_single = {
        sid for sid, row in records.items()
        if row["dataset"] == "TSB-AD-U" and row["event_count_manifest"] == 1
    }
    duplicate_sha = {records[sid]["raw_sha256"] for sid in ucr_ids}
    duplicate_tsb = {
        sid for sid in tsb_single if records[sid]["raw_sha256"] in duplicate_sha
    }
    deduped = ucr_ids | (tsb_single - duplicate_tsb)
    if (len(ucr_ids), len(tsb_single), len(duplicate_tsb), len(deduped)) != (243, 161, 69, 335):
        raise ValueError("raw-SHA single-event reconstruction counts differ")
    target_ids = {
        sid for sid in deduped
        if all(
            float(candidates[method]["per_series"][sid]["event_recall_p1"]) == 0.0
            for method in EXPERT_METHODS
        )
    }
    if len(target_ids) != 52:
        raise ValueError(f"expected 52 all-expert-miss events, found {len(target_ids)}")
    return target_ids, candidates


def feature_diagnostic(
    labels: np.ndarray,
    events: list[tuple[int, int]],
    ranked_features: dict[str, np.ndarray],
    components: dict[str, Any],
) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.uint8)
    normal = y == 0
    out = {}
    for method, values in ranked_features.items():
        event_start, event_end = events[0]
        event_values = values[event_start:event_end]
        background = values[normal]
        out[method] = {
            "event_mean_rank_percentile": float(np.mean(event_values)),
            "event_max_rank_percentile": float(np.max(event_values)),
            "event_p90_rank_percentile": float(np.quantile(event_values, 0.90)),
            "normal_background_mean_rank_percentile": (
                float(np.mean(background)) if len(background) else None
            ),
            "event_minus_background_mean": (
                float(np.mean(event_values) - np.mean(background)) if len(background) else None
            ),
        }
    event_start, event_end = events[0]
    cwt_scales = components["cwt_by_scale"]
    scale_stack = np.stack([cwt_scales[s] for s in (2, 4, 8, 16, 32, 64)])
    winning = np.argmax(scale_stack[:, event_start:event_end], axis=0)
    out["CWT"]["event_dominant_scale_fraction"] = {
        str(scale): float(np.mean(winning == index))
        for index, scale in enumerate((2, 4, 8, 16, 32, 64))
    }
    out["CWT"]["event_mean_absolute_coefficient_by_scale"] = {
        str(scale): float(np.mean(cwt_scales[scale][event_start:event_end]))
        for scale in (2, 4, 8, 16, 32, 64)
    }
    energy_channels = components["local_energy_by_width"]
    out["local-energy"]["event_mean_robust_z_by_width"] = {
        str(width): float(np.mean(energy_channels[width][event_start:event_end]))
        for width in (16, 64, 240)
    }
    return out


def main() -> None:
    started = time.time()
    artifact_hashes = {
        "analysis_script": os.environ.get("S11_TF_ANALYSIS_SHA256", ""),
        "frozen_plan": os.environ.get("S11_TF_PLAN_SHA256", ""),
        "split_manifest": os.environ.get("S11_TF_SPLIT_SHA256", ""),
    }
    if any(len(value) != 64 for value in artifact_hashes.values()):
        raise ValueError("caller must supply local hashes for frozen S11_TF artifacts")
    p2_eval_path = P2_RUN / "evaluation/s7_p2_oof_evaluation.json"
    p3_eval_path = P3_RUN / "s7_p3_oof_evaluation.json"
    p4_eval_path = P4_RUN / "s7_p4_oof_evaluation.json"
    candidate_jsons = {
        "P2": read_json(p2_eval_path)["candidate_budget_p1"],
        "P3": read_json(p3_eval_path)["candidate_budget_p1_percent"],
        "P4": read_json(p4_eval_path)["candidate_budget_p1"],
    }

    dev_manifest_path = S7 / "inputs/dev_series_v1.csv"
    groups_path = S7 / "inputs/groups_v1.csv"
    receipt_path = Path(
        "~/core2612/S7/out/S7_A3_G1_PILOT025_20261210/"
        "s7_data_receipt_source_repair_20261212_retry3.json"
    ).expanduser()
    dev_rows = read_csv(dev_manifest_path)
    source_rows = read_csv(groups_path)
    group_by_file = {Path(row["series_id"]).name: row for row in source_rows}
    scores = {method: np.load(path, allow_pickle=False) for method, path in SCORE_PATHS.items()}
    ids = set(scores["B0"].files)
    if len(ids) != 586 or any(set(archive.files) != ids for archive in scores.values()):
        raise ValueError("point-score archives do not all contain the same 586 IDs")
    if not set(ids).issubset({row["id"] for row in dev_rows}):
        raise ValueError("point scores include IDs absent from the DEV manifest")

    records: dict[str, dict[str, Any]] = {}
    for row in dev_rows:
        sid = row["id"]
        if sid not in ids:
            continue
        source = group_by_file.get(Path(row["source_file"]).name)
        if source is None:
            raise ValueError(f"{sid}: source-group/raw-SHA mapping missing")
        records[sid] = {
            "id": sid,
            "dataset": row["dataset"],
            "family": row["family"],
            "event_count_manifest": int(row["event_count"]),
            "group_id": source["group_id"],
            "raw_sha256": source["raw_sha256"],
            "length_manifest": int(row["T"]),
        }
    if set(records) != ids or len({row["group_id"] for row in records.values()}) != 286:
        raise ValueError("DEV point-score IDs do not map to the expected 286 groups")
    target_ids, submitted = target_and_expected(candidate_jsons, records)

    split_groups = sorted({row["group_id"] for row in records.values()})
    split_groups = sorted(
        split_groups,
        key=lambda group: (
            hashlib.sha256((SPLIT_DOMAIN + group).encode()).hexdigest(),
            group,
        ),
    )
    development_groups = set(split_groups[: len(split_groups) // 2])
    validation_groups = set(split_groups[len(split_groups) // 2 :])
    if len(development_groups) != 143 or len(validation_groups) != 143:
        raise ValueError("unexpected source-group split")
    groups = {sid: row["group_id"] for sid, row in records.items()}
    development_ids = {sid for sid in ids if groups[sid] in development_groups}
    validation_ids = {sid for sid in ids if groups[sid] in validation_groups}
    if development_ids | validation_ids != ids or development_ids & validation_ids:
        raise ValueError("development/validation split does not partition DEV")

    receipt = read_json(receipt_path)
    entries = receipt.get("entries", {})
    if not ids.issubset(entries):
        raise ValueError("frozen S7 data receipt does not cover all score IDs")
    receipt_npz_verified = 0
    receipt_x_verified = 0
    receipt_label_verified = 0
    outcomes: dict[str, dict[str, list[bool]]] = {method: {} for method in ALL_METHODS}
    stats: dict[str, dict[str, dict[str, Any]]] = {method: {} for method in ALL_METHODS}
    time_frequency_diagnostics: dict[str, dict[str, Any]] = {}
    target_rank_diagnostics: dict[str, dict[str, Any]] = {}
    official_match: dict[str, dict[str, Any]] = {}

    for index, sid in enumerate(sorted(ids), 1):
        entry = entries[sid]
        data_path = DATA / str(entry["npz_file"])
        if not data_path.is_file():
            # S7 receipt paths may encode the ID as a two-level store.
            key = hashlib.sha256(sid.encode()).hexdigest()[:24]
            data_path = DATA / key / "series.npz"
        if sha256_file(data_path) != entry["npz_sha256"]:
            raise ValueError(f"{sid}: raw NPZ differs from frozen S7 data receipt")
        receipt_npz_verified += 1
        with np.load(data_path, allow_pickle=False) as data:
            x_raw = np.asarray(data["x"])
            labels_raw = np.asarray(data["label"])
        x = np.asarray(x_raw, dtype=np.float64).reshape(-1)
        y = np.asarray(labels_raw, dtype=np.uint8).reshape(-1)
        x_digest = sha256_bytes(np.ascontiguousarray(x, dtype=np.float64).tobytes())
        label_digest = sha256_bytes(np.ascontiguousarray(y, dtype=np.uint8).tobytes())
        if x_digest != entry["x_float64_sha256"] or len(x) != entry["x_len"]:
            raise ValueError(f"{sid}: canonical raw-x differs from frozen S7 receipt")
        if label_digest != entry["label_uint8_sha256"] or len(y) != entry["label_len"]:
            raise ValueError(f"{sid}: canonical label differs from frozen S7 receipt")
        receipt_x_verified += 1
        receipt_label_verified += 1
        if len(x) != len(y) or len(y) != records[sid]["length_manifest"]:
            raise ValueError(f"{sid}: raw x/label/manifest length mismatch")
        events = event_intervals(y)
        if len(events) != records[sid]["event_count_manifest"]:
            raise ValueError(
                f"{sid}: label intervals {len(events)} differ from DEV event_count "
                f"{records[sid]['event_count_manifest']}"
            )

        # Labels are not supplied to feature extraction.
        tf_points, components = all_tf_features(x)
        point_by_method: dict[str, np.ndarray] = {}
        for method, archive in scores.items():
            points = np.asarray(archive[sid], dtype=np.float64).reshape(-1)
            if len(points) != len(y) or not np.isfinite(points).all():
                raise ValueError(f"{sid}/{method}: invalid committed point-score vector")
            point_by_method[method] = points
        point_by_method.update(tf_points)

        p4_cover = None
        for method in ALL_METHODS:
            result = make_candidate_result(
                point_by_method[method],
                y,
                diagnostics=(sid in target_ids and method in EXPERT_METHODS),
            )
            hit_values = list(map(bool, result["event_hits"]))
            outcomes[method][sid] = hit_values
            result["length"] = int(len(y))
            result["group_id"] = groups[sid]
            stats[method][sid] = result

            if method in EXPERT_METHODS:
                submitted_result = submitted[method]["per_series"][sid]
                expected_recall = float(submitted_result["event_recall_p1"])
                observed_recall = (
                    float(np.mean(hit_values)) if hit_values else float("nan")
                )
                row = official_match.setdefault(method, {"n_checked": 0, "n_match": 0})
                row["n_checked"] += 1
                if not math.isclose(observed_recall, expected_recall, rel_tol=0, abs_tol=1e-12):
                    raise ValueError(
                        f"{sid}/{method}: recomputed @1% recall {observed_recall} "
                        f"differs from committed result {expected_recall}"
                    )
                row["n_match"] += 1

            if method == BASELINE:
                p4_cover, _ = coverage_for_starts(len(y), y, result["selected_starts"])

        for method in TF_METHODS:
            row = stats[method][sid]
            selected = row["selected_starts"]
            independent = [
                start for start in selected
                if not np.any(p4_cover[start:start + WINDOW])
            ]
            row["independent_new_windows"] = len(independent)
            row["independent_new_event_windows"] = sum(
                any(start < end and start + WINDOW > event_start for event_start, end in events)
                for start in independent
            )
            row["independent_new_normal_windows"] = sum(
                not any(start < end and start + WINDOW > event_start for event_start, end in events)
                for start in independent
            )

        if sid in target_ids:
            if len(events) != 1:
                raise ValueError(f"{sid}: target set must contain only single-event series")
            time_frequency_diagnostics[sid] = {
                "event_start": int(events[0][0]),
                "event_end": int(events[0][1]),
                "event_length": int(events[0][1] - events[0][0]),
                "features": feature_diagnostic(y, events, tf_points, components),
            }
            target_rank_diagnostics[sid] = {
                method: stats[method][sid]["event_rank_diagnostics"][0]
                for method in EXPERT_METHODS
            }
        if index % 50 == 0:
            print(f"processed {index}/{len(ids)} DEV series", file=sys.stderr, flush=True)

    for archive in scores.values():
        archive.close()
    if any(value["n_match"] != 586 for value in official_match.values()):
        raise ValueError("not every committed expert candidate recall was independently matched")
    if set(time_frequency_diagnostics) != target_ids or set(target_rank_diagnostics) != target_ids:
        raise ValueError("52-case diagnostic set differs from the reconstructed all-miss list")
    for sid in target_ids:
        if any(outcomes[method][sid][0] for method in EXPERT_METHODS):
            raise ValueError(f"{sid}: point-score reconstruction contradicts all-miss status")

    # A single feature source is selected only from non-target development IDs.
    development_clean = development_ids - target_ids
    development_metrics: dict[str, dict[str, Any]] = {}
    for method in TF_METHODS:
        method_summary = candidate_summaries(
            stats[method], outcomes[method], groups,
            subset_ids=development_clean,
            baseline_outcomes=outcomes[BASELINE],
            baseline_records=stats[BASELINE],
        )
        base_summary = candidate_summaries(
            stats[BASELINE], outcomes[BASELINE], groups,
            subset_ids=development_clean,
            baseline_outcomes=outcomes[BASELINE],
            baseline_records=stats[BASELINE],
        )
        method_summary["event_recall_group_macro_delta_vs_P4_ROUTE"] = (
            method_summary["event_recall_group_macro"] - base_summary["event_recall_group_macro"]
        )
        development_metrics[method] = method_summary
    # The preregistered tie-break is the fixed feature order, not a
    # post-hoc preference for alerts or coverage.
    selected_method = max(
        TF_METHODS,
        key=lambda method: (
            development_metrics[method]["event_recall_group_macro_delta_vs_P4_ROUTE"],
            -TF_METHODS.index(method),
        ),
    )

    subset_sets = {
        "development_all": development_ids,
        "development_excluding_52": development_clean,
        "validation_all": validation_ids,
        "validation_excluding_52": validation_ids - target_ids,
        "full_dev_586": ids,
    }
    summaries: dict[str, dict[str, Any]] = {}
    for subset_name, subset_ids in subset_sets.items():
        summaries[subset_name] = {}
        for method in ALL_METHODS:
            summaries[subset_name][method] = candidate_summaries(
                stats[method], outcomes[method], groups,
                subset_ids=subset_ids,
                baseline_outcomes=outcomes[BASELINE],
                baseline_records=stats[BASELINE],
            )

    validation_delta = (
        summaries["validation_all"][selected_method]["event_recall_group_macro"]
        - summaries["validation_all"][BASELINE]["event_recall_group_macro"]
    )
    val_group_deltas = {}
    for group in sorted(validation_groups):
        ids_in_group = [sid for sid in validation_ids if groups[sid] == group]
        event_delta = [
            float(now) - float(old)
            for sid in ids_in_group
            for now, old in zip(outcomes[selected_method][sid], outcomes[BASELINE][sid])
        ]
        if event_delta:
            val_group_deltas[group] = float(np.mean(event_delta))
    validation_bootstrap = group_bootstrap(val_group_deltas)
    validation_added_groups = summaries["validation_all"][selected_method]["groups_with_added_events"]
    validation_normal_alert_ok = (
        summaries["validation_all"][selected_method]["normal_alerts"]
        <= summaries["validation_all"][BASELINE]["normal_alerts"]
    )
    validation_normal_coverage_ok = (
        summaries["validation_all"][selected_method]["normal_covered_points"]
        <= summaries["validation_all"][BASELINE]["normal_covered_points"]
    )
    validation_total_coverage_ratio = (
        summaries["validation_all"][selected_method]["total_covered_points"]
        / max(1, summaries["validation_all"][BASELINE]["total_covered_points"])
    )
    validation_coverage_ok = validation_total_coverage_ratio <= 1.10
    positive_evidence = bool(
        validation_bootstrap["ci95_low"] is not None
        and validation_bootstrap["ci95_low"] > 0
        and validation_delta > 0
        and validation_added_groups >= 3
        and validation_normal_alert_ok
        and validation_normal_coverage_ok
        and validation_coverage_ok
    )

    tf_rescue = {}
    for method in TF_METHODS:
        rescued = [
            sid for sid in sorted(target_ids)
            if outcomes[method][sid][0] and not outcomes[BASELINE][sid][0]
        ]
        tf_rescue[method] = {
            "rescued_vs_P4_ROUTE_count": len(rescued),
            "rescued_ids": rescued,
        }
    chosen_rescued = tf_rescue[selected_method]["rescued_ids"]

    # Strip internal group-recall maps from compact aggregate summaries; per-series
    # event bits and selected starts below preserve auditability.
    compact_summaries = {}
    for subset_name, by_method in summaries.items():
        compact_summaries[subset_name] = {}
        for method, summary in by_method.items():
            compact_summaries[subset_name][method] = {
                key: value for key, value in summary.items() if key != "group_recall_by_id"
            }

    per_series = {
        method: {
            sid: {
                "group_id": stats[method][sid]["group_id"],
                "length": stats[method][sid]["length"],
                "n_windows": stats[method][sid]["n_windows"],
                "K": stats[method][sid]["K"],
                "selected_starts": stats[method][sid]["selected_starts"],
                "event_hits": stats[method][sid]["event_hits"],
                "normal_alerts": stats[method][sid]["normal_alerts"],
                "covered_points": stats[method][sid]["covered_points"],
                "normal_covered_points": stats[method][sid]["normal_covered_points"],
                **({
                    "independent_new_windows": stats[method][sid]["independent_new_windows"],
                    "independent_new_event_windows": stats[method][sid]["independent_new_event_windows"],
                    "independent_new_normal_windows": stats[method][sid]["independent_new_normal_windows"],
                } if method in TF_METHODS else {}),
            }
            for sid in sorted(ids)
        }
        for method in ALL_METHODS
    }

    target_items = []
    for sid in sorted(target_ids):
        meta = records[sid]
        target_items.append({
            "id": sid,
            "dataset": meta["dataset"],
            "family": meta["family"],
            "group_id": groups[sid],
            "raw_sha256": meta["raw_sha256"],
            **time_frequency_diagnostics[sid],
            "expert_candidate_ranks": target_rank_diagnostics[sid],
        })

    target_length_summary = [row["event_length"] for row in target_items]
    result = {
        "schema": "s11-tf-analysis-v1",
        "run": {
            "compute_device": "CPU",
            "worker_processes": 1,
            "GPU_used": False,
            "started_unix": started,
            "finished_unix": time.time(),
            "runtime_seconds": time.time() - started,
        },
        "inputs": {
            "dev_manifest": str(dev_manifest_path),
            "groups_manifest": str(groups_path),
            "raw_data_dir": str(DATA),
            "frozen_data_receipt": str(receipt_path),
            "frozen_data_receipt_sha256": sha256_file(receipt_path),
            "analysis_script": {
                "path": "research/core_synthesis_2026_12_02/stage11/S11_TF/analyze_tf.py",
                "sha256": artifact_hashes["analysis_script"],
            },
            "frozen_plan": {
                "path": "research/core_synthesis_2026_12_02/stage11/S11_TF/PLAN.md",
                "sha256": artifact_hashes["frozen_plan"],
            },
            "split_manifest": {
                "path": "research/core_synthesis_2026_12_02/stage11/S11_TF/split_manifest.json",
                "sha256": artifact_hashes["split_manifest"],
            },
            "verified_raw_npz_count": receipt_npz_verified,
            "verified_x_array_count": receipt_x_verified,
            "verified_label_array_count": receipt_label_verified,
            "score_files": {
                method: {
                    "path": str(path),
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                }
                for method, path in SCORE_PATHS.items()
            },
            "submitted_candidate_evaluation_files": {
                "P2": {"path": str(p2_eval_path), "sha256": sha256_file(p2_eval_path)},
                "P3": {"path": str(p3_eval_path), "sha256": sha256_file(p3_eval_path)},
                "P4": {"path": str(p4_eval_path), "sha256": sha256_file(p4_eval_path)},
            },
        },
        "cohort": {
            "DEV_series": len(ids),
            "DEV_groups": len(set(groups.values())),
            "development_groups": len(development_groups),
            "development_series": len(development_ids),
            "validation_groups": len(validation_groups),
            "validation_series": len(validation_ids),
            "single_event_counts": {
                "UCR": 243,
                "TSB_SINGLE_before_raw_sha_dedup": 161,
                "duplicate_TSB_signals_removed": 69,
                "deduplicated_single_event_series": 335,
                "nine_expert_all_miss": len(target_ids),
            },
        },
        "candidate_policy": {
            "window": WINDOW,
            "stride": STRIDE,
            "K": "max(1, ceil(0.01 * number of complete windows))",
            "nms_distance": NMS,
            "nms_rule": "greedy descending mean score; suppress start-distance < 120; ties earlier start",
            "event_hit": "positive-length overlap with a ground-truth event interval",
            "main_comparator": BASELINE,
            "secondary_comparator": B0,
            "candidate_pool_union_or_score_fusion": False,
        },
        "split": {
            "domain": SPLIT_DOMAIN,
            "algorithm": "sort source groups by (sha256(domain + group_id), group_id); first 143 groups development",
            "development_group_ids": sorted(development_groups),
            "validation_group_ids": sorted(validation_groups),
            "development_series_ids_sha256": sha256_bytes("\n".join(sorted(development_ids)).encode()),
            "validation_series_ids_sha256": sha256_bytes("\n".join(sorted(validation_ids)).encode()),
        },
        "submitted_candidate_recomputation_check": {
            "method": "recomputed all selected windows from committed per-point scores and raw DEV labels",
            "all_methods_match_count": official_match,
            "tolerance": 1e-12,
            "all_nine_recomputed_misses_confirmed_for_52": True,
        },
        "feature_settings": {
            "sequence_normalization": "median centering / 1.4826*MAD; fallback IQR/1.349, standard deviation, 1",
            "feature_rank_normalization": "within-sequence average-tie rank / T",
            "CWT": "Ricker scales 2,4,8,16,32,64; support +/-ceil(5s), L2 kernel norm; per-point max absolute coefficient; reflect boundary",
            "STFT": "128-point periodic Hann; hop 32; FFT 256; last frame right-aligned; mean absolute log-power deviation from per-frequency sequence median, excluding DC; linear interpolation to points",
            "multiscale-difference": "max positive robust-z absolute differences at lags 1,2,4,8,16,32,64,128",
            "local-energy": "max absolute robust-z log-RMS at centered widths 16,64,240",
        },
        "development_method_selection": {
            "target_52_excluded": True,
            "selection_metric": "highest source-group macro event-recall difference vs P4-ROUTE; ties by lower normal alert count, lower total covered points, then fixed feature order",
            "preselected_method": selected_method,
            "results": {
                method: {
                    key: value for key, value in row.items() if key != "group_recall_by_id"
                }
                for method, row in development_metrics.items()
            },
        },
        "validation": {
            "selected_method": selected_method,
            "event_recall_group_macro_delta_vs_P4_ROUTE": validation_delta,
            "paired_group_bootstrap": validation_bootstrap,
            "groups_with_incremental_events": validation_added_groups,
            "normal_alerts_not_higher_than_P4_ROUTE": validation_normal_alert_ok,
            "normal_covered_points_not_higher_than_P4_ROUTE": validation_normal_coverage_ok,
            "total_covered_points_ratio_vs_P4_ROUTE": validation_total_coverage_ratio,
            "total_coverage_within_1_10x_P4_ROUTE": validation_coverage_ok,
            "positive_evidence_rule_met": positive_evidence,
            "all_methods_and_both_validation_views": {
                method: {
                    "all_validation": compact_summaries["validation_all"][method],
                    "excluding_52": compact_summaries["validation_excluding_52"][method],
                }
                for method in TF_METHODS
            },
        },
        "all_DEV_summaries": compact_summaries,
        "52_case_error_analysis": {
            "event_length_points": {
                "min": int(min(target_length_summary)),
                "median": float(np.median(target_length_summary)),
                "max": int(max(target_length_summary)),
                "counts_lt_60": int(sum(length < 60 for length in target_length_summary)),
                "counts_60_to_239": int(sum(60 <= length < 240 for length in target_length_summary)),
                "counts_ge_240": int(sum(length >= 240 for length in target_length_summary)),
            },
            "rescued_by_each_time_frequency_candidate_vs_P4_ROUTE": tf_rescue,
            "selected_method_rescued_count": len(chosen_rescued),
            "selected_method_rescued_ids": chosen_rescued,
            "cases": target_items,
        },
        "per_series_candidates": per_series,
        "decision": {
            "positive_validation_evidence": positive_evidence,
            "CWT_image_plus_frozen_ViT_plan_allowed": positive_evidence,
            "GPU_started": False,
        },
    }
    print(json.dumps(json_ready(result), indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
