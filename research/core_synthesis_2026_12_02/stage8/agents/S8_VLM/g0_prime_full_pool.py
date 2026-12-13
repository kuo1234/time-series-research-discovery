#!/usr/bin/env python3
"""Run label-informed, descriptive S8-A1 G0-prime diagnostics on P5."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time
from typing import Mapping, Sequence
import zipfile

import numpy as np

from g0_full_pool import (
    _active_headroom_processes,
    _load_metadata_pool,
    _score_snapshot,
    assert_score_artifacts_stable,
)
from g0_ledger import Candidate, event_spans, select_fixed_candidates

EXPECTED_SERIES = 511
EXPECTED_GROUPS = 381
WINDOW = 240
STRIDE = 60
NMS_DISTANCE = 120
TIER1_PERCENT = 1.0
TIER5_PERCENT = 5.0
D_PACKET_COUNT = 48
ORACLE_GAIN_STOP = 0.03
REACHABLE_D48_STOP = 6.0
B1_ORACLE_FRACTION_STOP = 0.80


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def _canonical_json(value) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate_rows(candidates: Sequence[Candidate]) -> list[dict]:
    return [
        {
            "candidate_id": str(candidate.candidate_id),
            "start": int(candidate.start),
            "end": int(candidate.end),
        }
        for candidate in candidates
    ]


def _candidate_hash(candidates: Sequence[Candidate]) -> str:
    return hashlib.sha256(_canonical_json(_candidate_rows(candidates))).hexdigest()


def _rows_hash(rows: Sequence[Mapping]) -> str:
    return hashlib.sha256(_canonical_json(list(rows))).hexdigest()


def _metadata_pool_hash(rows: Sequence[Mapping]) -> str:
    normalized = sorted(
        [
            {
                "series": str(row["series"]),
                "group_id": str(row["group_id"]),
                "stratum": str(row["stratum"]),
                "T": int(row["T"]),
                "n_windows": int(row["n_windows"]),
                "crop": bool(row["crop"]),
            }
            for row in rows
        ],
        key=lambda row: row["series"],
    )
    return hashlib.sha256(_canonical_json(normalized)).hexdigest()


def _read_manifest(path: Path, expected_sha256: str) -> tuple[dict, dict]:
    contents = path.read_bytes()
    actual = hashlib.sha256(contents).hexdigest()
    if actual != expected_sha256:
        raise RuntimeError(
            f"manifest SHA mismatch: expected {expected_sha256}, received {actual}"
        )
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if sidecar.is_file() and sidecar.read_text(encoding="utf-8").split()[0] != actual:
        raise RuntimeError("manifest SHA sidecar does not match manifest bytes")
    manifest = json.loads(contents)
    if manifest.get("schema") != "S8_VLM_RECALL_PACKET_MANIFEST_V2":
        raise RuntimeError("G0-prime requires the frozen S8-A1 manifest v2")
    if manifest.get("manifest_status") != "RECALL_CANDIDATE_MANIFEST_V2_READY_FOR_COMMIT":
        raise RuntimeError("manifest v2 is not frozen/ready")
    packetization = manifest["packetization"]
    packets = packetization["packets"]
    if len(packets) != 64:
        raise RuntimeError(f"manifest v2 must contain 64 packets, found {len(packets)}")
    if (
        packetization["final_packet_count_D"] != 48
        or packetization["final_packet_count_C"] != 16
    ):
        raise RuntimeError("manifest v2 D/C allocation must remain 48/16")
    if sum(packet["split"] == "D" for packet in packets) != 48 or sum(
        packet["split"] == "C" for packet in packets
    ) != 16:
        raise RuntimeError("manifest v2 packet rows do not match its D/C allocation")
    if not packetization["tier2_is_5pct_selector_minus_tier1"]:
        raise RuntimeError("manifest v2 does not declare the frozen tier-2 rule")
    if not packetization["fixed_k_per_packet"]:
        raise RuntimeError("manifest v2 does not declare fixed-k selection")
    packet_ids = [str(packet["packet_id"]) for packet in packets]
    series_ids = [str(packet["series_id"]) for packet in packets]
    if len(set(packet_ids)) != 64 or len(set(series_ids)) != 64:
        raise RuntimeError("manifest packet IDs and series IDs must be unique")
    return manifest, {"sha256": actual, "packet_count": len(packets)}


def _validate_manifest_pool(
    manifest: Mapping, rows: Sequence[Mapping]
) -> tuple[dict[str, Mapping], dict[str, Mapping]]:
    by_series = {str(row["series"]): row for row in rows}
    if len(by_series) != EXPECTED_SERIES:
        raise RuntimeError(f"expected {EXPECTED_SERIES} P5 series, found {len(by_series)}")
    if len({str(row["group_id"]) for row in rows}) != EXPECTED_GROUPS:
        raise RuntimeError(f"expected {EXPECTED_GROUPS} P5 groups")
    actual_metadata_hash = _metadata_pool_hash(rows)
    expected_metadata_hash = manifest["selection"]["metadata_pool_sha256"]
    if actual_metadata_hash != expected_metadata_hash:
        raise RuntimeError("current P5 metadata pool differs from frozen manifest v2")

    by_packet_series = {}
    packets = manifest["packetization"]["packets"]
    d_groups, c_groups = set(), set()
    for packet in packets:
        series = str(packet["series_id"])
        if series not in by_series:
            raise RuntimeError(f"manifest sequence is absent from P5 metadata: {series}")
        metadata = by_series[series]
        expected = {
            "group_id": str(metadata["group_id"]),
            "stratum": str(metadata["stratum"]),
            "source_sequence_length": int(metadata["T"]),
            "n_windows": int(metadata["n_windows"]),
            "crop": bool(metadata["crop"]),
        }
        for key, value in expected.items():
            if packet[key] != value:
                raise RuntimeError(f"{series}: manifest metadata mismatch at {key}")
        if (
            int(packet["segment_start"]) != 0
            or int(packet["segment_end"]) != int(metadata["T"])
            or int(packet["segment_length"]) != int(metadata["T"])
        ):
            raise RuntimeError(f"{series}: manifest packet is not the full sequence")
        if packet["split"] == "D":
            d_groups.add(str(packet["group_id"]))
        elif packet["split"] == "C":
            c_groups.add(str(packet["group_id"]))
        else:
            raise RuntimeError(f"{series}: unknown manifest split {packet['split']!r}")
        by_packet_series[series] = packet
    if len(d_groups) != 36 or len(c_groups) != 12 or d_groups & c_groups:
        raise RuntimeError("manifest v2 must preserve 36 D / 12 C disjoint groups")
    return by_series, by_packet_series


def _read_h0_x30(score_dir: Path, series: str, expected_length: int) -> np.ndarray:
    path = score_dir / f"{series}.npz"
    with np.load(path, allow_pickle=False) as archive:
        if "H0_x30" not in archive.files:
            raise RuntimeError(f"{series}: H0_x30 score member missing")
        scores = np.asarray(archive["H0_x30"], dtype=np.float64)
    if (
        scores.ndim != 1
        or len(scores) != expected_length
        or not np.isfinite(scores).all()
    ):
        raise RuntimeError(f"{series}: invalid H0_x30 point scores")
    return scores


def _read_signal(
    data_dir: Path, series: str, expected_length: int, crop: bool
) -> np.ndarray:
    import pandas as pd

    frame = pd.read_csv(data_dir / f"{series}.csv", usecols=["Data"])
    signal = frame["Data"].to_numpy(dtype=np.float64)
    if crop:
        signal = signal[:40_000]
    if (
        signal.ndim != 1
        or len(signal) != expected_length
        or not np.isfinite(signal).all()
    ):
        raise RuntimeError(f"{series}: raw signal does not match frozen P5 metadata")
    return signal


def _split_layers(
    tier1: Sequence[Candidate], tier5: Sequence[Candidate]
) -> tuple[list[Candidate], list[Candidate], list[Candidate]]:
    first = list(tier1)
    expanded = list(tier5)
    if len(expanded) < len(first):
        raise RuntimeError("5% selector returned fewer candidates than 1% selector")
    for index, candidate in enumerate(first):
        other = expanded[index]
        if (
            candidate.candidate_id != other.candidate_id
            or (candidate.start, candidate.end) != (other.start, other.end)
        ):
            raise RuntimeError("1% selector is not an exact prefix of 5% selector")
    first_intervals = {(item.start, item.end) for item in first}
    if len(first_intervals) != len(first):
        raise RuntimeError("1% selector returned duplicate intervals")
    second = [
        item for item in expanded if (item.start, item.end) not in first_intervals
    ]
    union = first + second
    if len(union) != len(expanded):
        raise RuntimeError("candidate union does not equal 5% selector result")
    if len({item.candidate_id for item in union}) != len(union):
        raise RuntimeError("candidate IDs are not unique across selector layers")
    return first, second, union


def _verify_manifest_candidates(
    packet: Mapping, tier1: Sequence[Candidate], tier2: Sequence[Candidate]
) -> None:
    first_rows = _candidate_rows(tier1)
    second_rows = _candidate_rows(tier2)
    union_rows = [
        {**row, "tier": "T1"} for row in first_rows
    ] + [{**row, "tier": "T2"} for row in second_rows]
    if first_rows != packet["tier1_candidates"]:
        raise RuntimeError(f"{packet['packet_id']}: tier-1 candidate rows changed")
    if second_rows != packet["tier2_candidates"]:
        raise RuntimeError(f"{packet['packet_id']}: tier-2 candidate rows changed")
    if union_rows != packet["candidates"]:
        raise RuntimeError(f"{packet['packet_id']}: candidate union/order changed")
    if _candidate_hash(tier1) != packet["tier1_candidate_list_sha256"]:
        raise RuntimeError(f"{packet['packet_id']}: tier-1 candidate SHA mismatch")
    if _candidate_hash(tier2) != packet["tier2_candidate_list_sha256"]:
        raise RuntimeError(f"{packet['packet_id']}: tier-2 candidate SHA mismatch")
    if _candidate_hash([*tier1, *tier2]) != packet["union_candidate_list_sha256"]:
        raise RuntimeError(f"{packet['packet_id']}: union candidate SHA mismatch")
    if _rows_hash(union_rows) != packet["union_layered_list_sha256"]:
        raise RuntimeError(f"{packet['packet_id']}: layered union SHA mismatch")
    if _rows_hash([{**row, "tier": "T2"} for row in second_rows]) != packet[
        "tier2_membership_sha256"
    ]:
        raise RuntimeError(f"{packet['packet_id']}: tier-2 membership SHA mismatch")
    if int(packet["k_fixed_output_count"]) != len(tier1):
        raise RuntimeError(f"{packet['packet_id']}: frozen k does not match tier 1")


def _b1_robust_z(signal: np.ndarray, candidate: Candidate) -> float | None:
    """Return the frozen B1 max-absolute robust-z, or None for default KEEP."""
    start, end = int(candidate.start), int(candidate.end)
    reference = np.concatenate(
        (signal[max(0, start - WINDOW) : start], signal[end : min(len(signal), end + WINDOW)])
    )
    if len(reference) < 30:
        return None
    center = float(np.median(reference))
    mad = float(np.median(np.abs(reference - center)))
    scale = 1.4826 * mad
    if scale == 0:
        q1, q3 = np.quantile(reference, [0.25, 0.75])
        scale = float((q3 - q1) / 1.349)
    if not math.isfinite(scale) or scale <= 0:
        return None
    score = float(np.max(np.abs(signal[start:end] - center)) / scale)
    return score if math.isfinite(score) else None


def _rank_b1(
    candidates: Sequence[Candidate],
    robust_z_by_id: Mapping[str, float | None],
    k: int,
) -> list[Candidate]:
    """Rank high robust-z first; exact ties retain frozen union order.

    Missing numeric evidence follows B1's default-KEEP rule (positive infinity)
    and ties are resolved T1-first because the union is stored T1 then T2.
    """
    if not 0 <= k <= len(candidates):
        raise ValueError("fixed k must be between zero and candidate union size")
    indexed = list(enumerate(candidates))

    def key(pair):
        rank, candidate = pair
        value = robust_z_by_id.get(candidate.candidate_id)
        score = math.inf if value is None else float(value)
        return (-score, rank)

    return [candidate for _rank, candidate in sorted(indexed, key=key)[:k]]


def _event_ranges(
    candidates: Sequence[Candidate], events: Sequence[tuple[int, int]]
) -> list[tuple[int, int] | None]:
    """Map each candidate to its contiguous inclusive event-index interval."""
    if not events:
        return [None] * len(candidates)
    event_starts = [start for start, _end in events]
    event_ends = [end for _start, end in events]
    result = []
    for candidate in candidates:
        first = bisect_right(event_ends, candidate.start)
        stop = bisect_left(event_starts, candidate.end)
        result.append((first, stop - 1) if first < stop else None)
    return result


def _hits_from_ranges(
    ranges: Sequence[tuple[int, int] | None], event_count: int
) -> list[bool]:
    delta = [0] * (event_count + 1)
    for interval in ranges:
        if interval is None:
            continue
        left, right = interval
        delta[left] += 1
        delta[right + 1] -= 1
    hits = []
    active = 0
    for index in range(event_count):
        active += delta[index]
        hits.append(active > 0)
    return hits


def _max_unique_event_oracle(
    candidates: Sequence[Candidate],
    event_ranges: Sequence[tuple[int, int] | None],
    k: int,
    *,
    tier1_count: int,
) -> tuple[list[Candidate], int]:
    """Exact max-coverage oracle for interval-shaped event supports.

    Candidate windows cover a contiguous range of ordered event indices.
    The DP processes intervals by left endpoint and tracks the right edge of
    the current rightmost covered component, making this exact and avoiding
    combinatorial enumeration of candidate subsets.
    """
    if len(candidates) != len(event_ranges):
        raise ValueError("candidate and event-range lengths differ")
    if not 0 <= tier1_count <= len(candidates):
        raise ValueError("invalid tier-1 candidate count")
    if not 0 <= k <= len(candidates):
        raise ValueError("fixed k must be between zero and union size")

    ordered = sorted(
        (
            (interval[0], index, interval[1])
            for index, interval in enumerate(event_ranges)
            if interval is not None
        ),
        key=lambda item: (item[0], item[1], item[2]),
    )
    # (used candidates, right edge) -> (covered event count, selected indices)
    states: dict[tuple[int, int], tuple[int, tuple[int, ...]]] = {
        (0, -1): (0, ())
    }
    for left, candidate_index, right in ordered:
        previous = list(states.items())
        for (used, old_right), (covered, chosen) in previous:
            if used >= k:
                continue
            if left <= old_right:
                gain = max(0, right - old_right)
                new_right = max(old_right, right)
            else:
                gain = right - left + 1
                new_right = right
            key = (used + 1, new_right)
            value = (covered + gain, chosen + (candidate_index,))
            current = states.get(key)
            if current is None or value[0] > current[0] or (
                value[0] == current[0] and value[1] < current[1]
            ):
                states[key] = value

    best_key = None
    best_value = None
    for state_key, state_value in states.items():
        used, _right = state_key
        if best_value is None:
            best_key, best_value = state_key, state_value
            continue
        if (
            state_value[0] > best_value[0]
            or (
                state_value[0] == best_value[0]
                and (
                    used < best_key[0]
                    or (
                        used == best_key[0]
                        and state_value[1] < best_value[1]
                    )
                )
            )
        ):
            best_key, best_value = state_key, state_value
    assert best_value is not None
    selected_indices = set(best_value[1])
    # Fill to exactly k without reducing oracle coverage; retain baseline T1
    # candidates first, then use frozen union order.
    for index in list(range(tier1_count)) + list(range(tier1_count, len(candidates))):
        if len(selected_indices) >= k:
            break
        selected_indices.add(index)
    if len(selected_indices) != k:
        raise AssertionError("oracle did not return exactly fixed k candidates")
    selected = [candidate for i, candidate in enumerate(candidates) if i in selected_indices]
    selected_ranges = [
        interval for i, interval in enumerate(event_ranges) if i in selected_indices
    ]
    hit_count = sum(_hits_from_ranges(selected_ranges, max(
        (right for interval in event_ranges if interval is not None for right in [interval[1]]),
        default=-1,
    ) + 1))
    if hit_count != best_value[0]:
        raise AssertionError("oracle DP coverage disagrees with selected candidate union")
    return selected, hit_count


def _r_del_prime(
    baseline_event_hits: Sequence[bool], selected_event_hits: Sequence[bool]
) -> dict:
    """Event deletion diagnostic used by the S8-A1 G1-prime success criterion."""
    if len(baseline_event_hits) != len(selected_event_hits):
        raise ValueError("baseline/output event-hit vectors must align")
    baseline_hits = sum(bool(hit) for hit in baseline_event_hits)
    deleted = sum(
        bool(base) and not bool(selected)
        for base, selected in zip(baseline_event_hits, selected_event_hits)
    )
    return {
        "deleted_baseline_hit_events": int(deleted),
        "baseline_hit_events": int(baseline_hits),
        "r_del_prime": float(deleted / baseline_hits) if baseline_hits else None,
    }


def _group_equal_rate(
    rows: Sequence[Mapping], numerator_key: str, denominator_key: str
) -> dict:
    by_group: dict[str, dict[str, list[Mapping]]] = defaultdict(
        lambda: defaultdict(list)
    )
    raw_numerator = raw_denominator = 0
    for row in rows:
        numerator = int(row[numerator_key])
        denominator = int(row[denominator_key])
        raw_numerator += numerator
        raw_denominator += denominator
        by_group[str(row["group_id"])][str(row["series_id"])].append(row)
    group_rates = []
    for series_by_group in by_group.values():
        series_rates = []
        for series_rows in series_by_group.values():
            numerator = sum(int(row[numerator_key]) for row in series_rows)
            denominator = sum(int(row[denominator_key]) for row in series_rows)
            if denominator:
                series_rates.append(numerator / denominator)
        if series_rates:
            group_rates.append(float(np.mean(series_rates)))
    return {
        "raw_numerator": raw_numerator,
        "raw_denominator": raw_denominator,
        "raw_rate": raw_numerator / raw_denominator if raw_denominator else None,
        "groups_with_denominator": len(group_rates),
        "group_equal_rate": float(np.mean(group_rates)) if group_rates else None,
    }


def _group_equal_count_per_sequence(
    rows: Sequence[Mapping], value_key: str
) -> dict:
    by_group: dict[str, list[float]] = defaultdict(list)
    total = 0
    for row in rows:
        value = int(row[value_key])
        total += value
        by_group[str(row["group_id"])].append(float(value))
    group_means = [float(np.mean(values)) for values in by_group.values()]
    mean = float(np.mean(group_means)) if group_means else None
    return {
        "raw_total": total,
        "groups": len(by_group),
        "group_equal_mean_per_sequence": mean,
        "group_equal_scaled_to_D48": mean * D_PACKET_COUNT if mean is not None else None,
    }


def _group_equal_recall_increment(
    rows: Sequence[Mapping], selected_key: str
) -> dict:
    by_group: dict[str, dict[str, list[Mapping]]] = defaultdict(
        lambda: defaultdict(list)
    )
    raw_events = raw_h0_hits = raw_selected_hits = 0
    for row in rows:
        raw_events += int(row["event_count"])
        raw_h0_hits += int(row["h0_hit_events"])
        raw_selected_hits += int(row[selected_key])
        by_group[str(row["group_id"])][str(row["series_id"])].append(row)
    group_h0, group_selected, group_gain = [], [], []
    for series_by_group in by_group.values():
        h0_rates, selected_rates, gains = [], [], []
        for series_rows in series_by_group.values():
            n_events = sum(int(row["event_count"]) for row in series_rows)
            if not n_events:
                continue
            h0_hits = sum(int(row["h0_hit_events"]) for row in series_rows)
            selected_hits = sum(int(row[selected_key]) for row in series_rows)
            h0_rate = h0_hits / n_events
            selected_rate = selected_hits / n_events
            h0_rates.append(h0_rate)
            selected_rates.append(selected_rate)
            gains.append(selected_rate - h0_rate)
        if h0_rates:
            group_h0.append(float(np.mean(h0_rates)))
            group_selected.append(float(np.mean(selected_rates)))
            group_gain.append(float(np.mean(gains)))
    return {
        "raw_event_count": raw_events,
        "raw_h0_hit_events": raw_h0_hits,
        "raw_selected_hit_events": raw_selected_hits,
        "raw_h0_recall": raw_h0_hits / raw_events if raw_events else None,
        "raw_selected_recall": (
            raw_selected_hits / raw_events if raw_events else None
        ),
        "raw_recall_increment": (
            (raw_selected_hits - raw_h0_hits) / raw_events if raw_events else None
        ),
        "groups_with_events": len(group_gain),
        "group_equal_h0_recall": float(np.mean(group_h0)) if group_h0 else None,
        "group_equal_selected_recall": (
            float(np.mean(group_selected)) if group_selected else None
        ),
        "group_equal_recall_increment": (
            float(np.mean(group_gain)) if group_gain else None
        ),
    }


def _quantile_bin(length: int, q1: float, q2: float) -> str:
    if length <= q1:
        return "short"
    if length <= q2:
        return "middle"
    return "long"


def _event_type_profiles(event_rows: Sequence[Mapping]) -> dict:
    dimensions = ("stratum", "sequence_event_count_bin", "event_length_tercile")
    result = {}
    for dimension in dimensions:
        levels = sorted({str(row[dimension]) for row in event_rows})
        result[dimension] = {}
        for level in levels:
            subset = [row for row in event_rows if str(row[dimension]) == level]
            result[dimension][level] = {
                "all_events": len(subset),
                "h0_missed_events": sum(not row["h0_hit"] for row in subset),
                "reachable_h0_misses": sum(
                    not row["h0_hit"] and row["tier2_hit"] for row in subset
                ),
                "unreachable_h0_misses": sum(
                    not row["h0_hit"] and not row["tier2_hit"] for row in subset
                ),
            }
    return result


def _stop_gate(
    *,
    oracle_gain: float,
    reachable_scaled_d48: float,
    b1_gain: float,
) -> dict:
    stops = {
        "STOP_NO_RECALL_ROOM": oracle_gain < ORACLE_GAIN_STOP,
        "STOP_TOO_FEW": reachable_scaled_d48 < REACHABLE_D48_STOP,
        "STOP_NUMERIC_SUFFICIENT": b1_gain >= B1_ORACLE_FRACTION_STOP * oracle_gain,
    }
    triggered = [name for name, value in stops.items() if value]
    return {
        "thresholds": {
            "oracle_group_equal_absolute_recall_gain_minimum": ORACLE_GAIN_STOP,
            "reachable_missed_events_D48_minimum": REACHABLE_D48_STOP,
            "b1_prime_fraction_of_oracle_gain": B1_ORACLE_FRACTION_STOP,
        },
        "triggered_conditions": triggered,
        "conditions": stops,
        "decision": "STOP_G0_PRIME" if triggered else "G0_PRIME_GATE_PASSES",
        "note": "Any one S8-A1 §4 condition is sufficient to stop before G1-prime.",
    }


def run_g0_prime(
    *,
    headroom_code: Path,
    score_dir: Path,
    data_dir: Path,
    labels_dir: Path,
    manifest_path: Path,
    manifest_sha256: str,
    prereg_sha256: str,
    prereg_path: Path,
    source_commit: str,
    settle_seconds: float = 3.0,
    progress=None,
) -> dict:
    started_utc = _utc_now()
    started_monotonic = time.monotonic()
    actual_prereg_sha256 = _sha256_file(prereg_path)
    if actual_prereg_sha256 != prereg_sha256:
        raise RuntimeError(
            f"prereg SHA mismatch: expected {prereg_sha256}, got {actual_prereg_sha256}"
        )
    manifest, manifest_receipt = _read_manifest(manifest_path, manifest_sha256)
    metadata_rows = _load_metadata_pool(headroom_code)
    by_series, manifest_packets = _validate_manifest_pool(manifest, metadata_rows)
    expected_series = set(by_series)
    score_receipt = assert_score_artifacts_stable(
        score_dir, expected_series, settle_seconds=settle_seconds
    )

    # Pass 1 is label-blind over all 511 series: freeze both selector layers
    # and B1' scores before opening any label file.
    selection_started_utc = _utc_now()
    selected_by_series = {}
    b1_missing_scores = 0
    b1_total_scores = 0
    for index, row in enumerate(metadata_rows, start=1):
        series = str(row["series"])
        length = int(row["T"])
        scores = _read_h0_x30(score_dir, series, length)
        tier1 = select_fixed_candidates(scores, fraction_percent=TIER1_PERCENT)
        tier5 = select_fixed_candidates(scores, fraction_percent=TIER5_PERCENT)
        first, second, union = _split_layers(tier1, tier5)
        packet = manifest_packets.get(series)
        if packet is not None:
            _verify_manifest_candidates(packet, first, second)
        signal = _read_signal(data_dir, series, length, bool(row["crop"]))
        robust_z_by_id = {
            candidate.candidate_id: _b1_robust_z(signal, candidate)
            for candidate in union
        }
        b1_missing_scores += sum(value is None for value in robust_z_by_id.values())
        b1_total_scores += len(robust_z_by_id)
        b1_selected = _rank_b1(union, robust_z_by_id, len(first))
        selected_by_series[series] = {
            "series_id": series,
            "group_id": str(row["group_id"]),
            "stratum": str(row["stratum"]),
            "length": length,
            "n_windows": int(row["n_windows"]),
            "tier1": first,
            "tier2": second,
            "union": union,
            "k": len(first),
            "b1_robust_z_by_id": robust_z_by_id,
            "b1_selected": b1_selected,
            "b1_invalid_count": sum(value is None for value in robust_z_by_id.values()),
        }
        if progress is not None and (index % 50 == 0 or index == len(metadata_rows)):
            progress(
                {
                    "stage": "G0_PRIME_LABEL_BLIND_SELECTION_COMPLETE",
                    "completed": index,
                    "of": len(metadata_rows),
                    "utc": _utc_now(),
                }
            )
    selection_completed_utc = _utc_now()
    if set(selected_by_series) != expected_series:
        raise RuntimeError("label-blind candidate selection did not cover the P5 pool")
    manifest_candidate_count = sum(
        len(manifest_packets[series]["candidates"]) for series in manifest_packets
    )
    if manifest_candidate_count != manifest["packetization"]["union_candidate_total"]:
        raise RuntimeError("manifest v2 union-candidate total receipt is inconsistent")

    # Pass 2 uses labels only after all 511 candidate unions and B1' ranks freeze.
    label_read_started_utc = _utc_now()
    label_hashes = {}
    sequence_rows = []
    event_rows = []
    length_values = []
    for index, row in enumerate(metadata_rows, start=1):
        series = str(row["series"])
        selected = selected_by_series[series]
        label_path = labels_dir / f"{series}.npy"
        raw_label = label_path.read_bytes()
        label_hashes[series] = hashlib.sha256(raw_label).hexdigest()
        labels = np.asarray(np.load(io.BytesIO(raw_label), allow_pickle=False))
        if bool(row["crop"]):
            labels = labels[:40_000]
        if (
            labels.ndim != 1
            or len(labels) != int(row["T"])
            or not np.isin(labels, (0, 1, False, True)).all()
        ):
            raise RuntimeError(f"{series}: label vector does not match P5 metadata")
        events = event_spans(labels.astype(bool))
        length_values.extend(end - start for start, end in events)

        union = selected["union"]
        ranges = _event_ranges(union, events)
        tier1_count = len(selected["tier1"])
        tier1_hits = _hits_from_ranges(ranges[:tier1_count], len(events))
        tier2_hits = _hits_from_ranges(ranges[tier1_count:], len(events))
        union_hits = _hits_from_ranges(ranges, len(events))
        b1_indices = {candidate.candidate_id for candidate in selected["b1_selected"]}
        b1_ranges = [
            ranges[candidate_index]
            for candidate_index, candidate in enumerate(union)
            if candidate.candidate_id in b1_indices
        ]
        b1_hits = _hits_from_ranges(b1_ranges, len(events))
        oracle_selected, oracle_hit_count = _max_unique_event_oracle(
            union, ranges, selected["k"], tier1_count=tier1_count
        )
        oracle_indices = {candidate.candidate_id for candidate in oracle_selected}
        oracle_ranges = [
            interval
            for candidate_index, interval in enumerate(ranges)
            if union[candidate_index].candidate_id in oracle_indices
        ]
        oracle_hits = _hits_from_ranges(oracle_ranges, len(events))
        if sum(oracle_hits) != oracle_hit_count:
            raise AssertionError(f"{series}: oracle event-hit count mismatch")

        h0_hit_count = sum(tier1_hits)
        h0_missed_count = len(events) - h0_hit_count
        reachable_count = sum(
            (not h0_hit) and tier2_hit
            for h0_hit, tier2_hit in zip(tier1_hits, tier2_hits)
        )
        tier2_candidate_hit_count = sum(
            interval is not None for interval in ranges[tier1_count:]
        )
        b1_hit_count = sum(b1_hits)
        oracle_del = _r_del_prime(tier1_hits, oracle_hits)
        b1_del = _r_del_prime(tier1_hits, b1_hits)
        item = {
            **{
                key: selected[key]
                for key in ("series_id", "group_id", "stratum", "length", "n_windows")
            },
            "event_count": len(events),
            "tier1_candidate_count": tier1_count,
            "tier2_candidate_count": len(selected["tier2"]),
            "union_candidate_count": len(union),
            "k_fixed": selected["k"],
            "h0_hit_events": h0_hit_count,
            "h0_missed_events": h0_missed_count,
            "tier2_reachable_h0_missed_events": reachable_count,
            "tier2_candidate_event_hits": tier2_candidate_hit_count,
            "tier2_candidate_event_nonhits": (
                len(selected["tier2"]) - tier2_candidate_hit_count
            ),
            "oracle_hit_events": oracle_hit_count,
            "b1_prime_hit_events": b1_hit_count,
            "oracle_selected_candidate_ids": [
                candidate.candidate_id for candidate in oracle_selected
            ],
            "b1_prime_selected_candidate_ids": [
                candidate.candidate_id for candidate in selected["b1_selected"]
            ],
            "oracle_r_del_prime_diagnostic": oracle_del,
            "b1_prime_r_del_prime_diagnostic": b1_del,
            "b1_invalid_candidate_scores": selected["b1_invalid_count"],
            "candidates": [
                {
                    **_candidate_rows([candidate])[0],
                    "tier": "T1" if candidate_index < tier1_count else "T2",
                    "b1_robust_z": selected["b1_robust_z_by_id"][
                        candidate.candidate_id
                    ],
                    "event_index_range": (
                        list(ranges[candidate_index])
                        if ranges[candidate_index] is not None
                        else None
                    ),
                }
                for candidate_index, candidate in enumerate(union)
            ],
        }
        sequence_rows.append(item)
        for event_index, (begin, end) in enumerate(events):
            event_rows.append(
                {
                    "series_id": series,
                    "group_id": str(row["group_id"]),
                    "stratum": str(row["stratum"]),
                    "sequence_event_count_bin": (
                        "1" if len(events) == 1 else ("2-5" if len(events) <= 5 else ">5")
                    ),
                    "event_index": event_index + 1,
                    "start": int(begin),
                    "end": int(end),
                    "length": int(end - begin),
                    "h0_hit": bool(tier1_hits[event_index]),
                    "tier2_hit": bool(tier2_hits[event_index]),
                    "reachable_h0_miss": bool(
                        not tier1_hits[event_index] and tier2_hits[event_index]
                    ),
                }
            )
        if progress is not None and (index % 50 == 0 or index == len(metadata_rows)):
            progress(
                {
                    "stage": "G0_PRIME_LABELLED_SERIES_COMPLETE",
                    "completed": index,
                    "of": len(metadata_rows),
                    "utc": _utc_now(),
                }
            )
    label_read_completed_utc = _utc_now()

    if _active_headroom_processes():
        raise RuntimeError("a HEADROOM process appeared during G0-prime")
    final_score_snapshot = _score_snapshot(score_dir, expected_series)
    if (
        final_score_snapshot["file_stat_receipt_sha256"]
        != score_receipt["file_stat_receipt_sha256"]
    ):
        raise RuntimeError("HEADROOM score artifacts changed during G0-prime")
    score_receipt["unchanged_after_g0_prime_read"] = True

    if len(length_values) == 0:
        raise RuntimeError("P5 pool unexpectedly contains no labeled events")
    q1, q2 = np.quantile(length_values, [1 / 3, 2 / 3]).tolist()
    for event in event_rows:
        event["event_length_tercile"] = _quantile_bin(int(event["length"]), q1, q2)

    reachable_rows = [
        row for row in sequence_rows if row["h0_missed_events"] > 0
    ]
    reachable_ratio = _group_equal_rate(
        reachable_rows,
        "tier2_reachable_h0_missed_events",
        "h0_missed_events",
    )
    tier2_precision = _group_equal_rate(
        sequence_rows, "tier2_candidate_event_hits", "tier2_candidate_count"
    )
    reachable_count_scale = _group_equal_count_per_sequence(
        sequence_rows, "tier2_reachable_h0_missed_events"
    )
    oracle_metrics = _group_equal_recall_increment(sequence_rows, "oracle_hit_events")
    b1_metrics = _group_equal_recall_increment(sequence_rows, "b1_prime_hit_events")
    stop_gate = _stop_gate(
        oracle_gain=float(oracle_metrics["group_equal_recall_increment"]),
        reachable_scaled_d48=float(
            reachable_count_scale["group_equal_scaled_to_D48"]
        ),
        b1_gain=float(b1_metrics["group_equal_recall_increment"]),
    )

    profile = _event_type_profiles(event_rows)
    reachable_lengths = [row["length"] for row in event_rows if row["reachable_h0_miss"]]
    h0_miss_lengths = [row["length"] for row in event_rows if not row["h0_hit"]]
    completed_utc = _utc_now()
    label_manifest_digest = hashlib.sha256(
        _canonical_json(
            [
                {"series_id": series, "sha256": digest}
                for series, digest in sorted(label_hashes.items())
            ]
        )
    ).hexdigest()
    return {
        "schema": "S8_VLM_G0_PRIME_FULL_POOL_V1",
        "status": stop_gate["decision"],
        "diagnostic_only": True,
        "run": {
            "started_utc": started_utc,
            "completed_utc": completed_utc,
            "runtime_seconds": round(time.monotonic() - started_monotonic, 3),
            "host_cpu_only": True,
            "gpu_used": False,
            "source_commit": source_commit,
        },
        "implementation": {
            "runner_sha256": _sha256_file(Path(__file__)),
            "g0_full_pool_helpers_sha256": _sha256_file(
                Path(__file__).with_name("g0_full_pool.py")
            ),
            "candidate_selector_sha256": _sha256_file(
                Path(__file__).with_name("g0_ledger.py")
            ),
        },
        "prereg": {
            "file": "stage8/PREREG_S8_VLM.md",
            "amendment": "S8-A1",
            "sha256": prereg_sha256,
            "section": "§3(a)-(e), §4",
        },
        "manifest": {
            "path": str(manifest_path),
            "sha256": manifest_receipt["sha256"],
            "packets": 64,
            "D_packets": 48,
            "C_packets": 16,
            "tier1_candidates": manifest["packetization"]["tier1_candidate_total"],
            "tier2_candidates": manifest["packetization"]["tier2_candidate_total"],
            "union_candidates": manifest_candidate_count,
            "all_64_packet_layer_hashes_verified": True,
        },
        "data": {
            "source": "HEADROOM-A1 H0 (PCW_x30), P5 full DEV pool",
            "series": len(sequence_rows),
            "groups": len({row["group_id"] for row in sequence_rows}),
            "strata": sorted({row["stratum"] for row in sequence_rows}),
            "labels_used_only_after_all_candidate_and_B1_prime_selection_frozen": True,
            "external_or_EDB_data_used": False,
            "stage7_outputs_used": False,
            "VLM_calls": 0,
        },
        "candidate_contract": {
            "window": WINDOW,
            "stride": STRIDE,
            "nms_start_distance": NMS_DISTANCE,
            "tier1_selector_percent": TIER1_PERCENT,
            "tier2_selector_percent": TIER5_PERCENT,
            "tier2_definition": "5% selector output minus exact 1% selector prefix",
            "union_definition": "all 5%-selected candidates",
            "k_definition": "per-series count of T1 candidates",
            "oracle_objective": (
                "exactly k union candidates maximizing the number of unique true events "
                "with any interval overlap; solved exactly over candidate event-index intervals"
            ),
            "B1_prime": {
                "statistic": (
                    "max absolute raw-sample robust-z within candidate; reference is "
                    "available raw samples in [s-240,s) and [e,e+240); scale=1.4826*MAD, "
                    "fallback IQR/1.349 when MAD=0"
                ),
                "invalid_reference": (
                    "fewer than 30 reference samples or zero MAD and zero IQR; follows "
                    "B1 default KEEP by ranking as +infinity"
                ),
                "ranking": (
                    "descending robust-z; exact ties use frozen union order (T1 selector "
                    "rank first, then T2 selector rank)"
                ),
                "selected_exactly_k": True,
            },
        },
        "score_artifact_receipt": {
            **score_receipt,
            "arm_and_member_read": "H0_x30 only",
            "score_archive_count": EXPECTED_SERIES,
            "metadata_json_read": False,
            "HEADROOM_metrics_json_read": False,
            "unchanged_after_g0_prime_read": True,
        },
        "information_state": {
            "labels_read": True,
            "label_files_read": len(label_hashes),
            "label_directory": str(labels_dir),
            "label_read_started_utc": label_read_started_utc,
            "label_read_completed_utc": label_read_completed_utc,
            "label_file_manifest_sha256": label_manifest_digest,
            "label_file_sha256_by_series": label_hashes,
            "label_blind_candidate_selection_started_utc": selection_started_utc,
            "label_blind_candidate_selection_completed_utc": selection_completed_utc,
            "candidate_and_B1_prime_selection_completed_before_label_read": (
                selection_completed_utc <= label_read_started_utc
            ),
            "pre_manifest_partial_label_output_exposure": (
                "2026-12-11T15:02:48+08:00; previously recorded in "
                "INFO_STATE_LEDGER.md and prior G0 report"
            ),
            "no_model_response_or_VLM_call": True,
        },
        "summary": {
            "true_event_count": len(event_rows),
            "h0_missed_event_count": sum(
                row["h0_missed_events"] for row in sequence_rows
            ),
            "reachable_missed_events": {
                **reachable_ratio,
                **reachable_count_scale,
                "definition": (
                    "an event missed by all T1 candidates and overlapped by at least "
                    "one T2 candidate"
                ),
            },
            "tier2_candidate_event_hit_proportion": {
                **tier2_precision,
                "group_equal_definition": (
                    "within each sequence, hit T2 candidates / all T2 candidates; "
                    "average sequences within group then give groups equal weight"
                ),
            },
            "h0_event_recall": {
                "raw": (
                    sum(row["h0_hit_events"] for row in sequence_rows)
                    / len(event_rows)
                ),
                "group_equal": _group_equal_recall_increment(
                    sequence_rows, "h0_hit_events"
                )["group_equal_h0_recall"],
            },
            "oracle_rerank": oracle_metrics,
            "b1_prime_rerank": b1_metrics,
            "b1_prime_invalid_score_count": b1_missing_scores,
            "b1_prime_candidate_score_count": b1_total_scores,
            "event_type_profiles": profile,
            "event_length_distribution": {
                "tercile_cutpoints_points": [float(q1), float(q2)],
                "all_events": {
                    "count": len(length_values),
                    "min": int(np.min(length_values)),
                    "median": float(np.median(length_values)),
                    "max": int(np.max(length_values)),
                },
                "h0_missed_events": {
                    "count": len(h0_miss_lengths),
                    "min": int(np.min(h0_miss_lengths)) if h0_miss_lengths else None,
                    "median": (
                        float(np.median(h0_miss_lengths)) if h0_miss_lengths else None
                    ),
                    "max": int(np.max(h0_miss_lengths)) if h0_miss_lengths else None,
                },
                "reachable_missed_events": {
                    "count": len(reachable_lengths),
                    "min": (
                        int(np.min(reachable_lengths)) if reachable_lengths else None
                    ),
                    "median": (
                        float(np.median(reachable_lengths)) if reachable_lengths else None
                    ),
                    "max": (
                        int(np.max(reachable_lengths)) if reachable_lengths else None
                    ),
                },
            },
        },
        "stop_gate": stop_gate,
        "per_sequence": sequence_rows,
        "event_profiles": profile,
        "event_type_dimensions": {
            "stratum": "P5 metadata stratum (e.g. UCR/MULTI/NONUCR)",
            "sequence_event_count_bin": "1, 2-5, >5 events in the sequence",
            "event_length_tercile": (
                "short/middle/long by full P5 event-length tertiles; <= cutpoint goes "
                "in the lower bin"
            ),
        },
    }


def _markdown_report(result: Mapping) -> str:
    summary = result["summary"]
    stops = result["stop_gate"]
    reachable = summary["reachable_missed_events"]
    tier2 = summary["tier2_candidate_event_hit_proportion"]
    oracle = summary["oracle_rerank"]
    b1 = summary["b1_prime_rerank"]

    def fmt(value, digits=4):
        return "NA" if value is None else f"{value:.{digits}f}"

    lines = [
        "# Stage 8 G0′ P5 全池診斷",
        "",
        f"**狀態：** `{result['status']}`  ",
        f"**執行時間（UTC）：** {result['run']['started_utc']} 至 {result['run']['completed_utc']}  ",
        f"**Manifest v2 SHA-256：** `{result['manifest']['sha256']}`",
        "",
        "## A1 §3(a)–(d) 與 §4",
        "",
        "| 診斷 | 結果 |",
        "|---|---:|",
        (
            f"| H0 漏失事件中可由 T2 觸及 | {reachable['raw_numerator']} / "
            f"{reachable['raw_denominator']} = {fmt(reachable['raw_rate'])} raw；"
            f"{fmt(reachable['group_equal_rate'])} 組等權 |"
        ),
        (
            f"| D=48 組等權換算可觸及漏失事件 | "
            f"{fmt(reachable['group_equal_scaled_to_D48'], 3)} |"
        ),
        (
            f"| T2 候選事件命中比例 | {tier2['raw_numerator']} / "
            f"{tier2['raw_denominator']} = {fmt(tier2['raw_rate'])} raw；"
            f"{fmt(tier2['group_equal_rate'])} 組等權 |"
        ),
        (
            f"| Oracle 固定-k 召回增量 | {fmt(oracle['raw_recall_increment'])} raw；"
            f"{fmt(oracle['group_equal_recall_increment'])} 組等權 "
            f"(H0 {fmt(oracle['group_equal_h0_recall'])} → "
            f"{fmt(oracle['group_equal_selected_recall'])}) |"
        ),
        (
            f"| B1′ 固定-k 召回增量 | {fmt(b1['raw_recall_increment'])} raw；"
            f"{fmt(b1['group_equal_recall_increment'])} 組等權 "
            f"(H0 {fmt(b1['group_equal_h0_recall'])} → "
            f"{fmt(b1['group_equal_selected_recall'])}) |"
        ),
        "",
        f"**停止條件：** oracle < .03 = {stops['conditions']['STOP_NO_RECALL_ROOM']}；"
        f"D48 可觸及 < 6 = {stops['conditions']['STOP_TOO_FEW']}；"
        f"B1′ ≥ oracle 的 80% = {stops['conditions']['STOP_NUMERIC_SUFFICIENT']}。",
        (
            f"**判定：** `{stops['decision']}`"
            + (
                f"（觸發：{', '.join(stops['triggered_conditions'])}）"
                if stops["triggered_conditions"]
                else ""
            )
        ),
        "",
        "## A1 §3(e)：可觸及漏失事件類型／長度分布",
        "",
        f"全池事件數 {summary['true_event_count']}；H0 漏失 "
        f"{summary['h0_missed_event_count']}；可觸及 "
        f"{reachable['raw_numerator']}。全池事件長度 tercile cutpoints="
        f"{summary['event_length_distribution']['tercile_cutpoints_points']} 點；"
        f"可觸及漏失長度 min/median/max="
        f"{summary['event_length_distribution']['reachable_missed_events']['min']}/"
        f"{fmt(summary['event_length_distribution']['reachable_missed_events']['median'], 1)}/"
        f"{summary['event_length_distribution']['reachable_missed_events']['max']} 點。",
        "",
        "| 維度 | 類別 | 全部事件 | H0 漏失 | T2 可觸及漏失 | 不可觸及漏失 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dimension, levels in summary["event_type_profiles"].items():
        for level, values in levels.items():
            lines.append(
                f"| {dimension} | {level} | {values['all_events']} | "
                f"{values['h0_missed_events']} | {values['reachable_h0_misses']} | "
                f"{values['unreachable_h0_misses']} |"
            )
    info = result["information_state"]
    lines.extend(
        [
            "",
            "## 執行界線",
            "",
            f"- P5 全池：{result['data']['series']} 序列／{result['data']['groups']} 組；"
            f"讀取 {info['label_files_read']} 個 labels；候選與 B1′ 排序先全池凍結，"
            "再讀 labels。",
            "- 只讀 H0_x30 score 與 Data 原始訊號；未讀 HEADROOM metrics、EDB 或 Stage 7；0 次 VLM 呼叫。",
            "- 本結果是已曝光 DEV 上的描述性分析；不等於 G3 確認性證據。",
            "",
        ]
    )
    return "\n".join(lines)


def _write_json_atomic(path: Path, value) -> str:
    data = json.dumps(
        value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    ).encode("utf-8") + b"\n"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)
    return hashlib.sha256(data).hexdigest()


def run_and_write(args) -> dict:
    def progress(record: Mapping) -> None:
        print(json.dumps(dict(record), sort_keys=True), flush=True)

    result = run_g0_prime(
        headroom_code=args.headroom_code,
        score_dir=args.score_dir,
        data_dir=args.data_dir,
        labels_dir=args.labels_dir,
        manifest_path=args.manifest,
        manifest_sha256=args.manifest_sha256,
        prereg_sha256=args.prereg_sha256,
        prereg_path=args.prereg_file,
        source_commit=args.source_commit,
        settle_seconds=args.settle_seconds,
        progress=progress,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "G0P_REPORT.md"
    json_path = args.output_dir / "G0P_REPORT.json"
    _write_json_atomic(json_path, result)
    report_path.write_text(_markdown_report(result), encoding="utf-8")
    result["report_artifacts"] = {
        "markdown_sha256": _sha256_file(report_path),
        "markdown_path": str(report_path),
        "json_path": str(json_path),
    }
    json_sha = _write_json_atomic(json_path, result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "report": str(report_path),
                "json": str(json_path),
                "json_sha256": json_sha,
                "reachable_missed_events": result["summary"][
                    "reachable_missed_events"
                ]["raw_numerator"],
                "reachable_D48": result["summary"]["reachable_missed_events"][
                    "group_equal_scaled_to_D48"
                ],
                "oracle_gain_group_equal": result["summary"]["oracle_rerank"][
                    "group_equal_recall_increment"
                ],
                "b1_prime_gain_group_equal": result["summary"]["b1_prime_rerank"][
                    "group_equal_recall_increment"
                ],
                "stop_conditions": result["stop_gate"]["triggered_conditions"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--headroom-code",
        type=Path,
        default=Path.home()
        / "geo_pilot/research/core_synthesis_2026_12_02/stage6/agents/S6_HEADROOM",
    )
    parser.add_argument(
        "--score-dir", type=Path, default=Path.home() / "geo_pilot/headroom_a1_full/scores"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home()
        / "geo_pilot/core2612/S4_MAIN/lab_remote/sp/data/tsbadu/TSB-AD-U",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=Path.home() / "geo_pilot/core2612/S5_P4/store/labels",
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--prereg-sha256", required=True)
    parser.add_argument("--prereg-file", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--settle-seconds", type=float, default=3.0)
    args = parser.parse_args()
    run_and_write(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
