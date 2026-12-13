#!/usr/bin/env python3
"""Run the preregistered Stage 8 G0 ledger on the complete P5 DEV pool.

The H0 x30 candidates define the gate. The other HEADROOM arms/statistic are
read only for the label-informed, descriptive HEADROOM-A1 event bridge.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile
from typing import Mapping, Sequence

import numpy as np

from g0_ledger import (
    Candidate,
    ImageObservation,
    build_sequence_ledger,
    classify_h0_missed_events,
    event_spans,
    point_budget_threshold,
    select_fixed_candidates,
)

EXPECTED_SERIES = 511
EXPECTED_GROUPS = 381
ARMS = ("H0", "H-R", "H-Q", "H-RQ")
STATS = ("x30", "k3")
WINDOW = 240
STRIDE = 60
# The frozen renderer's 1024px global PNG reserves 48px left and 18px right;
# labels are measured against its 958px actual signal plotting area.
IMAGE_WIDTH_PX = 958
D_PACKET_COUNT = 48
FP_FRACTION_THRESHOLD = 0.20
ORACLE_FP_D48_THRESHOLD = 6.0
FAMILY_ORDER = (
    "R_can_rescue",
    "Q_can_rescue",
    "only_RQ_can_rescue",
    "budget_or_NMS_failure",
    "no_local_separable_signal",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def _json_bytes(value) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _mean_or_none(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _active_headroom_processes() -> list[int]:
    active = []
    proc = Path("/proc")
    if not proc.is_dir():
        raise RuntimeError("cannot verify HEADROOM process state on this host")
    needles = (
        "headroom_run.py",
        "headroom_eval.py",
        "headroom_preflight.py",
        "headroom_analysis.py",
    )
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                "utf-8", errors="replace"
            )
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if any(needle in command for needle in needles):
            active.append(int(entry.name))
    return sorted(active)


def _score_snapshot(score_dir: Path, expected_series: set[str]) -> dict:
    paths = sorted(score_dir.glob("*.npz"))
    by_series = {path.stem: path for path in paths}
    if set(by_series) != expected_series:
        missing = sorted(expected_series - set(by_series))
        extra = sorted(set(by_series) - expected_series)
        raise RuntimeError(
            f"HEADROOM score set mismatch: {len(missing)} missing, {len(extra)} extra"
        )
    temporary = list(score_dir.glob("*.tmp.npz"))
    if temporary:
        raise RuntimeError(f"HEADROOM score writer left {len(temporary)} temp files")

    required_members = {
        f"{arm}_{stat}.npy" for arm in ARMS for stat in STATS
    } | {"starts.npy", "metadata_json.npy"}
    incomplete = []
    for series, path in by_series.items():
        try:
            with zipfile.ZipFile(path) as archive:
                members = set(archive.namelist())
        except (OSError, zipfile.BadZipFile) as exc:
            raise RuntimeError(f"{series}: invalid HEADROOM score archive") from exc
        if not required_members.issubset(members):
            incomplete.append(series)
    if incomplete:
        raise RuntimeError(f"incomplete HEADROOM score archives: {incomplete[:8]}")

    file_stats = {
        series: (path.stat().st_size, path.stat().st_mtime_ns, path.stat().st_ino)
        for series, path in sorted(by_series.items())
    }
    stat_digest = hashlib.sha256(_json_bytes(file_stats)).hexdigest()
    name_digest = hashlib.sha256("\n".join(sorted(by_series)).encode()).hexdigest()
    return {
        "file_count": len(paths),
        "filename_set_sha256": name_digest,
        "file_stat_receipt_sha256": stat_digest,
        "temporary_file_count": len(temporary),
        "required_score_and_bridge_members_present": True,
        "file_stats_internal": file_stats,
    }


def assert_score_artifacts_stable(
    score_dir: Path, expected_series: set[str], *, settle_seconds: float = 3.0
) -> dict:
    active_before = _active_headroom_processes()
    if active_before:
        raise RuntimeError(f"HEADROOM processes are still active: {active_before}")
    first = _score_snapshot(score_dir, expected_series)
    time.sleep(settle_seconds)
    active_after = _active_headroom_processes()
    second = _score_snapshot(score_dir, expected_series)
    if active_after:
        raise RuntimeError(f"HEADROOM process appeared during check: {active_after}")
    if first["file_stats_internal"] != second["file_stats_internal"]:
        raise RuntimeError("HEADROOM score artifacts changed during stability check")
    second.pop("file_stats_internal")
    return {
        "status": "PASS_COMPLETE_STABLE_READ_ONLY",
        "score_dir": str(score_dir),
        "expected_series_count": len(expected_series),
        "stable_for_seconds": settle_seconds,
        "active_HEADROOM_processes_before": active_before,
        "active_HEADROOM_processes_after": active_after,
        **second,
    }


def _load_metadata_pool(headroom_code: Path) -> list[dict]:
    headroom_dir = headroom_code.resolve()
    stage6_dir = headroom_dir.parents[1]
    geo_dir = stage6_dir / "agents/S6_GEO"
    for folder in (headroom_dir, geo_dir):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    if not (geo_dir / "geo_run.py").is_file():
        raise FileNotFoundError(f"missing P5 metadata reader: {geo_dir / 'geo_run.py'}")
    import geo_run

    pool = geo_run.load_pool()
    return pool[
        ["series", "group_id", "stratum", "T", "n_windows", "crop"]
    ].to_dict(orient="records")


def _verify_frozen_manifest(path: Path, expected_sha256: str) -> dict:
    contents = path.read_bytes()
    actual = hashlib.sha256(contents).hexdigest()
    if actual != expected_sha256:
        raise RuntimeError(
            f"frozen manifest hash mismatch: expected {expected_sha256}, got {actual}"
        )
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if sidecar.is_file() and sidecar.read_text(encoding="utf-8").split()[0] != actual:
        raise RuntimeError("manifest SHA sidecar disagrees with manifest bytes")
    manifest = json.loads(contents)
    if manifest.get("manifest_status") != "FROZEN_CANDIDATE_MANIFEST_READY":
        raise RuntimeError("G0 requires a ready frozen packet manifest")
    packetization = manifest["packetization"]
    if not packetization["call_budget"]["passes"]:
        raise RuntimeError("manifest exceeds its frozen model-call ceiling")
    if len(packetization["packets"]) != 64:
        raise RuntimeError("frozen manifest does not contain 64 packets")
    return {"sha256": actual, "manifest": manifest}


def _candidate_list_sha256(candidates: Sequence[Mapping]) -> str:
    rows = [
        {
            "candidate_id": str(item["candidate_id"]),
            "start": int(item["start"]),
            "end": int(item["end"]),
        }
        for item in candidates
    ]
    return hashlib.sha256(_json_bytes(rows)).hexdigest()


def _manifest_candidate_check(
    manifest: Mapping, candidates_by_series: Mapping[str, Sequence]
) -> dict:
    packets = manifest["packetization"]["packets"]
    checked = 0
    for packet in packets:
        series = packet["series_id"]
        if series not in candidates_by_series:
            raise RuntimeError(f"manifest series missing from P5 pool: {series}")
        start, end = int(packet["segment_start"]), int(packet["segment_end"])
        rows = [
            {
                "candidate_id": item.candidate_id,
                "start": item.start,
                "end": item.end,
            }
            for item in candidates_by_series[series]
            if item.start >= start and item.end <= end
        ]
        if _candidate_list_sha256(rows) != packet["candidate_list_sha256"]:
            raise RuntimeError(
                f"{packet['packet_id']}: H0 candidates disagree with frozen manifest"
            )
        checked += 1
    return {"packets_checked": checked, "all_candidate_hashes_match": True}


def _window_budget(length: int) -> int:
    starts = np.arange(0, length - WINDOW + 1, STRIDE, dtype=np.int64)
    terminal = length - WINDOW
    if not len(starts) or int(starts[-1]) != terminal:
        starts = np.r_[starts, terminal]
    return max(1, int(math.ceil(0.01 * len(starts))))


def _candidate_arm_receipt(
    scores: Sequence[float],
    events: Sequence[tuple[int, int]],
    *,
    candidates: Sequence[Candidate] | None = None,
) -> tuple[list[Candidate], dict, list[dict]]:
    values = np.asarray(scores, dtype=np.float64)
    candidates = (
        list(candidates)
        if candidates is not None
        else select_fixed_candidates(values)
    )
    covered = np.zeros(len(values), dtype=bool)
    for candidate in candidates:
        covered[candidate.start : candidate.end] = True
    budget = _window_budget(len(values))
    candidate_point_total = len(candidates) * WINDOW
    summary = {
        "candidate_budget": budget,
        "selected_candidates": len(candidates),
        "budget_unfilled_after_nms": max(0, budget - len(candidates)),
        "unique_point_coverage": int(covered.sum()),
        "candidate_point_budget": int(candidate_point_total),
        "duplicate_candidate_points": max(0, candidate_point_total - int(covered.sum())),
        "selected_starts": [candidate.start for candidate in candidates],
    }
    event_rows = []
    for event_index, (begin, end) in enumerate(events, start=1):
        hits = [
            (rank, candidate)
            for rank, candidate in enumerate(candidates, start=1)
            if candidate.start < end and candidate.end > begin
        ]
        event_covered = np.zeros(end - begin, dtype=bool)
        intersection_points = 0
        for _rank, candidate in hits:
            left = max(begin, candidate.start)
            right = min(end, candidate.end)
            event_covered[left - begin : right - begin] = True
            intersection_points += right - left
        covered_points = int(event_covered.sum())
        event_rows.append(
            {
                "event_index": event_index,
                "hit": bool(hits),
                "first_hit_rank": hits[0][0] if hits else None,
                "first_hit_candidate_start": hits[0][1].start if hits else None,
                "overlapping_selected_candidates": len(hits),
                "point_coverage": (
                    float(covered_points / (end - begin)) if end > begin else None
                ),
                "covered_event_points": covered_points,
                "duplicate_candidate_points_in_event": max(
                    0, intersection_points - covered_points
                ),
            }
        )
    return candidates, summary, event_rows


def _near_event_points(labels: np.ndarray, radius: int = WINDOW) -> np.ndarray:
    near = np.zeros(len(labels), dtype=bool)
    for start, end in event_spans(labels):
        near[max(0, start - radius) : min(len(labels), end + radius)] = True
    return near


def _group_equal_event_rate(
    rows: Sequence[Mapping], population_key: str, selected_key: str
) -> dict:
    by_group: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    total_population = 0
    total_selected = 0
    for row in rows:
        group = str(row["group_id"])
        series = str(row["series_id"])
        population = float(row[population_key])
        selected = float(row[selected_key])
        by_group[group][series].append((selected, population))
        total_population += int(population)
        total_selected += int(selected)
    group_rates = []
    group_counts_per_series = []
    for series_by_group in by_group.values():
        series_rates = []
        series_counts = []
        for pairs in series_by_group.values():
            denominator = sum(pop for _selected, pop in pairs)
            numerator = sum(selected for selected, _pop in pairs)
            if denominator > 0:
                series_rates.append(numerator / denominator)
            series_counts.append(numerator)
        if series_rates:
            group_rates.append(float(np.mean(series_rates)))
        group_counts_per_series.append(float(np.mean(series_counts)))
    return {
        "groups": len(by_group),
        "population": total_population,
        "selected": total_selected,
        "raw_rate": (
            float(total_selected / total_population) if total_population else None
        ),
        "group_equal_rate": _mean_or_none(group_rates),
        "group_equal_selected_count_per_series": _mean_or_none(
            group_counts_per_series
        ),
    }


def _aggregate_candidate_rows(
    sequence_rows: Sequence[Mapping], *, d_packet_count: int = D_PACKET_COUNT
) -> dict:
    totals = defaultdict(int)
    by_group: dict[str, list[Mapping]] = defaultdict(list)
    for row in sequence_rows:
        by_group[str(row["group_id"])].append(row)
        for key in (
            "candidate_count",
            "unmatched_fp_candidates",
            "matched_candidate_count",
            "wide_boundary_candidates",
            "unmatched_near_240",
            "unmatched_far_240",
            "unmatched_no_labeled_event",
            "event_count",
            "h0_missed_events",
            "small_rendered_events",
            "false_positive_normal_points",
            "false_positive_points_near_240",
            "false_positive_points_outside_240",
        ):
            totals[key] += int(row[key])

    groups = []
    for group_id, rows in sorted(by_group.items()):
        candidates = sum(row["candidate_count"] for row in rows)
        unmatched = sum(row["unmatched_fp_candidates"] for row in rows)
        matched = sum(row["matched_candidate_count"] for row in rows)
        wide = sum(row["wide_boundary_candidates"] for row in rows)
        near = sum(row["unmatched_near_240"] for row in rows)
        far = sum(row["unmatched_far_240"] for row in rows)
        point_fp = sum(row["false_positive_normal_points"] for row in rows)
        point_near = sum(row["false_positive_points_near_240"] for row in rows)
        point_far = sum(row["false_positive_points_outside_240"] for row in rows)
        events = sum(row["event_count"] for row in rows)
        misses = sum(row["h0_missed_events"] for row in rows)
        rendered_events = sum(row["event_count"] for row in rows)
        small = sum(row["small_rendered_events"] for row in rows)
        groups.append(
            {
                "group_id": group_id,
                "strata": sorted({str(row["stratum"]) for row in rows}),
                "sequences": len(rows),
                "candidate_count": candidates,
                "unmatched_fp_candidates": unmatched,
                "unmatched_fp_fraction": unmatched / candidates if candidates else None,
                "unmatched_fp_per_packet": unmatched / len(rows) if rows else None,
                "matched_candidate_count": matched,
                "wide_boundary_candidates": wide,
                "wide_boundary_fraction_of_matched": (
                    wide / matched if matched else None
                ),
                "unmatched_near_240": near,
                "unmatched_far_240": far,
                "unmatched_without_labeled_event": sum(
                    row["unmatched_no_labeled_event"] for row in rows
                ),
                "point_false_positives": point_fp,
                "point_false_positives_near_240": point_near,
                "point_false_positives_outside_240": point_far,
                "event_count": events,
                "h0_missed_events": misses,
                "h0_event_miss_rate": misses / events if events else None,
                "events_below_2px": small,
                "events_below_2px_fraction": (
                    small / rendered_events if rendered_events else None
                ),
            }
        )

    nonempty_groups = [row for row in groups if row["candidate_count"] > 0]
    matched_support_groups = [row for row in groups if row["matched_candidate_count"] > 0]
    near_support_groups = [
        row for row in groups if row["unmatched_near_240"] + row["unmatched_far_240"] > 0
    ]
    point_support_groups = [row for row in groups if row["point_false_positives"] > 0]
    event_support_groups = [row for row in groups if row["event_count"] > 0]
    candidate_total = totals["candidate_count"]
    unmatched_total = totals["unmatched_fp_candidates"]
    matched_total = totals["matched_candidate_count"]
    near_total = totals["unmatched_near_240"]
    far_total = totals["unmatched_far_240"]
    total_events = totals["event_count"]
    small_total = totals["small_rendered_events"]
    point_fp_total = totals["false_positive_normal_points"]

    group_equal_fp_fraction = _mean_or_none(
        [row["unmatched_fp_fraction"] for row in nonempty_groups]
    )
    group_equal_fp_per_packet = _mean_or_none(
        [row["unmatched_fp_per_packet"] for row in groups]
    )
    d48_oracle_estimate = (
        group_equal_fp_per_packet * d_packet_count
        if group_equal_fp_per_packet is not None
        else None
    )
    return {
        "series": len(sequence_rows),
        "groups": len(groups),
        "candidate_count": candidate_total,
        "unmatched_fp_candidates": unmatched_total,
        "unmatched_fp_fraction_raw": (
            unmatched_total / candidate_total if candidate_total else None
        ),
        "unmatched_fp_fraction_group_equal": group_equal_fp_fraction,
        "matched_candidate_count": matched_total,
        "wide_boundary_candidates_off_event_ge_0_50": totals[
            "wide_boundary_candidates"
        ],
        "wide_boundary_fraction_of_matched_raw": (
            totals["wide_boundary_candidates"] / matched_total
            if matched_total
            else None
        ),
        "wide_boundary_fraction_of_matched_group_equal": _mean_or_none(
            [
                row["wide_boundary_fraction_of_matched"]
                for row in matched_support_groups
            ]
        ),
        "unmatched_fp_nearest_event_within_240": near_total,
        "unmatched_fp_nearest_event_outside_240": far_total,
        "unmatched_fp_with_no_labeled_event_in_sequence": totals[
            "unmatched_no_labeled_event"
        ],
        "unmatched_fp_with_nearest_event_within_240_fraction": (
            near_total / (near_total + far_total)
            if near_total + far_total
            else None
        ),
        "unmatched_fp_near_240_fraction_group_equal": _mean_or_none(
            [
                row["unmatched_near_240"]
                / (row["unmatched_near_240"] + row["unmatched_far_240"])
                for row in near_support_groups
            ]
        ),
        "oracle_filter": {
            "rule": "keep every candidate overlapping any labeled event; delete every unmatched candidate as an indivisible interval",
            "removable_fp_candidates": unmatched_total,
            "removable_fp_candidates_group_equal_per_packet": group_equal_fp_per_packet,
            "removable_fp_candidates_scaled_to_D48": d48_oracle_estimate,
            "baseline_hit_events_deleted": 0,
            "group_equal_scaled_to_D48": True,
        },
        "true_event_count": total_events,
        "h0_events_outside_all_candidates": totals["h0_missed_events"],
        "h0_event_recall_raw": (
            1.0 - totals["h0_missed_events"] / total_events if total_events else None
        ),
        "h0_event_recall_group_equal": (
            _mean_or_none(
                [
                    1.0 - row["h0_event_miss_rate"]
                    for row in event_support_groups
                    if row["h0_event_miss_rate"] is not None
                ]
            )
        ),
        "events_below_2_rendered_pixels": small_total,
        "events_below_2_rendered_pixels_fraction": (
            small_total / total_events if total_events else None
        ),
        "events_below_2_rendered_pixels_fraction_group_equal": _mean_or_none(
            [
                row["events_below_2px_fraction"]
                for row in event_support_groups
                if row["events_below_2px_fraction"] is not None
            ]
        ),
        "point_level_h0_fp": {
            "definition": "normal points with H0_x30 >= stable top-1%-point threshold; reported separately from candidate-level G0 gate",
            "normal_fp_points": point_fp_total,
            "within_240_points_of_any_event": totals["false_positive_points_near_240"],
            "outside_240_points_of_any_event": totals[
                "false_positive_points_outside_240"
            ],
            "within_240_fraction_raw": (
                totals["false_positive_points_near_240"] / point_fp_total
                if point_fp_total
                else None
            ),
            "within_240_fraction_group_equal": _mean_or_none(
                [
                    row["point_false_positives_near_240"]
                    / row["point_false_positives"]
                    for row in point_support_groups
                ]
            ),
        },
        "by_group": groups,
    }


def _stop_gate(summary: Mapping) -> dict:
    fp_fraction = summary["unmatched_fp_fraction_group_equal"]
    d48_estimate = summary["oracle_filter"]["removable_fp_candidates_scaled_to_D48"]
    stop_fp_fraction = fp_fraction is not None and fp_fraction < FP_FRACTION_THRESHOLD
    stop_oracle = d48_estimate is not None and d48_estimate < ORACLE_FP_D48_THRESHOLD
    stopped = bool(stop_fp_fraction or stop_oracle)
    return {
        "unmatched_fp_fraction_threshold": FP_FRACTION_THRESHOLD,
        "unmatched_fp_fraction_group_equal": fp_fraction,
        "stop_unmatched_fp_fraction": bool(stop_fp_fraction),
        "oracle_removable_fp_d48_threshold": ORACLE_FP_D48_THRESHOLD,
        "oracle_removable_fp_d48_estimate": d48_estimate,
        "stop_oracle_fp_d48": bool(stop_oracle),
        "stop_no_fp_room": stopped,
        "decision": "STOP_NO_FP_ROOM" if stopped else "G0_GATE_PASSES",
        "note": "either preregistered condition is sufficient to stop before G1",
    }


def _summarize_event_bridge(event_rows: Sequence[Mapping]) -> dict:
    results = {}
    for stat in STATS:
        rows = [row for row in event_rows if row["stat"] == stat]
        arms = {}
        for arm in ARMS:
            group_series: dict[str, dict[str, list[dict]]] = defaultdict(
                lambda: defaultdict(list)
            )
            for row in rows:
                group_series[row["group_id"]][row["series_id"]].append(row)
            group_hit_rates = []
            group_coverage_rates = []
            for series_by_group in group_series.values():
                series_hits = []
                series_coverages = []
                for per_series in series_by_group.values():
                    series_hits.append(
                        float(np.mean([row["arms"][arm]["hit"] for row in per_series]))
                    )
                    series_coverages.append(
                        float(
                            np.mean(
                                [row["arms"][arm]["point_coverage"] for row in per_series]
                            )
                        )
                    )
                group_hit_rates.append(float(np.mean(series_hits)))
                group_coverage_rates.append(float(np.mean(series_coverages)))
            hit_raw = (
                float(np.mean([row["arms"][arm]["hit"] for row in rows]))
                if rows
                else None
            )
            hit_count = sum(bool(row["arms"][arm]["hit"]) for row in rows)
            arms[arm] = {
                "events": len(rows),
                "groups": len(group_series),
                "raw_event_hits": int(hit_count),
                "raw_event_hit_rate": hit_raw,
                "group_equal_event_hit_rate": _mean_or_none(group_hit_rates),
                "raw_mean_event_point_coverage": (
                    float(
                        np.mean([row["arms"][arm]["point_coverage"] for row in rows])
                    )
                    if rows
                    else None
                ),
                "group_equal_mean_event_point_coverage": _mean_or_none(
                    group_coverage_rates
                ),
            }
            if arm != "H0":
                missed = [row for row in rows if not row["arms"]["H0"]["hit"]]
                rescued = [row for row in missed if row["arms"][arm]["hit"]]
                baseline_hits = [row for row in rows if row["arms"]["H0"]["hit"]]
                new_misses = [
                    row for row in baseline_hits if not row["arms"][arm]["hit"]
                ]
                arms[arm]["rescued_h0_misses"] = _event_selection_summary(
                    rescued, missed
                )
                arms[arm]["new_misses_of_h0_hits"] = _event_selection_summary(
                    new_misses, baseline_hits
                )
        h0_missed = [row for row in rows if not row["arms"]["H0"]["hit"]]
        family_table = {}
        for family in FAMILY_ORDER:
            population = h0_missed
            selected = [row for row in population if row["h0_miss_error_family"] == family]
            family_table[family] = _event_selection_summary(selected, population)
        stratified = {}
        for dimension in ("event_count_bin", "event_length_tercile", "hr_remaining_reference_tercile"):
            levels = sorted({str(row[dimension]) for row in h0_missed})
            stratified[dimension] = {}
            for level in levels:
                population = [row for row in h0_missed if str(row[dimension]) == level]
                stratified[dimension][level] = {
                    family: _event_selection_summary(
                        [row for row in population if row["h0_miss_error_family"] == family],
                        population,
                    )
                    for family in FAMILY_ORDER
                }
        results[stat] = {
            "arms": arms,
            "h0_missed_events": len(h0_missed),
            "h0_miss_error_families": family_table,
            "h0_miss_error_families_by_stratum": stratified,
        }
    return results


def _event_selection_summary(selected: Sequence[Mapping], population: Sequence[Mapping]) -> dict:
    population_by_group_series: dict[str, dict[str, list[Mapping]]] = defaultdict(
        lambda: defaultdict(list)
    )
    selected_keys = {
        (row["group_id"], row["series_id"], row["event_index"])
        for row in selected
    }
    group_rates = []
    group_counts_per_series = []
    for row in population:
        population_by_group_series[row["group_id"]][row["series_id"]].append(row)
    for series_by_group in population_by_group_series.values():
        per_series_rates = []
        per_series_counts = []
        for series_id, rows in series_by_group.items():
            count = sum(
                (row["group_id"], series_id, row["event_index"]) in selected_keys
                for row in rows
            )
            per_series_counts.append(float(count))
            per_series_rates.append(count / len(rows) if rows else 0.0)
        if per_series_rates:
            group_rates.append(float(np.mean(per_series_rates)))
            group_counts_per_series.append(float(np.mean(per_series_counts)))
    return {
        "selected_events": len(selected),
        "population_events": len(population),
        "group_equal_event_rate": _mean_or_none(group_rates),
        "group_equal_selected_events_per_series": _mean_or_none(group_counts_per_series),
    }


def _write_json_atomic(path: Path, value) -> str:
    data = json.dumps(
        value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    ).encode("utf-8") + b"\n"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)
    return hashlib.sha256(data).hexdigest()


def _markdown_report(result: Mapping) -> str:
    summary = result["summary"]
    gate = result["stop_gate"]

    def number(value, digits: int = 4) -> str:
        return "NA" if value is None else f"{value:.{digits}f}"

    lines = [
        "# Stage 8 G0 全池錯誤台帳報告",
        "",
        f"**狀態：** `{result['status']}`  ",
        f"**執行時間（UTC）：** {result['run']['started_utc']} 至 {result['run']['completed_utc']}  ",
        f"**凍結 manifest SHA-256：** `{result['manifest']['sha256']}`",
        "",
        "## G0 停止條件",
        "",
        "| 閘門 | 統計量 | 門檻 | 觸發 |",
        "|---|---:|---:|---|",
        f"| 組等權 unmatched FP 候選比例 | {summary['unmatched_fp_fraction_group_equal']:.4f} | < 0.20 | {gate['stop_unmatched_fp_fraction']} |",
        f"| D=48 oracle 可移除 FP 換算 | {summary['oracle_filter']['removable_fp_candidates_scaled_to_D48']:.3f} | < 6 | {gate['stop_oracle_fp_d48']} |",
        "",
        f"**判定：** `{gate['decision']}`。任一條件觸發即不進 G1。",
        "",
        "## H0 x30 候選與誤報摘要",
        "",
        "| 範圍 | 序列／組 | 候選數 | unmatched FP | FP 比例（raw） | FP 比例（組等權） | 命中候選過寬比例（組等權） | 事件未命中 | 事件 <2 px |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    strata = summary["by_stratum"]
    for name in ["ALL", *sorted(key for key in strata if key != "ALL")]:
        item = strata[name]
        lines.append(
            f"| {name} | {item['series']} / {item['groups']} | {item['candidate_count']} | "
            f"{item['unmatched_fp_candidates']} | {number(item['unmatched_fp_fraction_raw'])} | "
            f"{number(item['unmatched_fp_fraction_group_equal'])} | "
            f"{number(item['wide_boundary_fraction_of_matched_group_equal'])} | "
            f"{item['h0_events_outside_all_candidates']} | {item['events_below_2_rendered_pixels']} |"
        )
    lines.extend(
        [
            "",
            f"- Raw unmatched FP candidates / all candidates: {summary['unmatched_fp_candidates']} / {summary['candidate_count']} "
            f"({summary['unmatched_fp_fraction_raw']:.4f}).",
            f"- Oracle filter removes {summary['oracle_filter']['removable_fp_candidates']} unmatched candidate intervals and deletes "
            f"{summary['oracle_filter']['baseline_hit_events_deleted']} baseline-hit events by construction.",
            f"- Unmatched candidate distance: within 240={summary['unmatched_fp_nearest_event_within_240']}, "
            f"outside 240={summary['unmatched_fp_nearest_event_outside_240']}, "
            f"series without labeled events={summary['unmatched_fp_with_no_labeled_event_in_sequence']}.",
            f"- Within-240 share among unmatched FPs (group equal): "
            f"{number(summary['unmatched_fp_near_240_fraction_group_equal'])}; "
            f"oracle D=48 estimate uses group-equal removable FP per sequence "
            f"({number(summary['oracle_filter']['removable_fp_candidates_group_equal_per_packet'], 3)}).",
            f"- H0 x30 leaves {summary['h0_events_outside_all_candidates']} / "
            f"{summary['true_event_count']} events outside every candidate; "
            f"{summary['events_below_2_rendered_pixels']} / {summary['true_event_count']} "
            f"({number(summary['events_below_2_rendered_pixels_fraction'] * 100, 2)}%) "
            "render below 2 px in the global chart.",
            "- Group-equal fractions first compute a within-group sequence mean, then weight each group equally; raw fractions pool candidates/events.",
            "",
            "## 逐組摘要",
            "",
            "| Group | Stratum | 序列 | 候選 | unmatched FP | FP 比例 | 命中候選過寬比例 | FP 距事件 ≤240 / >240 | 事件 | H0 漏失率 | 事件 <2px 比例 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for group in summary["by_group"]:
        lines.append(
            f"| {group['group_id']} | {','.join(group['strata'])} | {group['sequences']} | "
            f"{group['candidate_count']} | {group['unmatched_fp_candidates']} | "
            f"{number(group['unmatched_fp_fraction'])} | "
            f"{number(group['wide_boundary_fraction_of_matched'])} | "
            f"{group['unmatched_near_240']} / {group['unmatched_far_240']} | "
            f"{group['event_count']} | {number(group['h0_event_miss_rate'])} | "
            f"{number(group['events_below_2px_fraction'])} |"
        )
    lines.extend(
        [
            "",
            "## 事件級橋接（描述性、不可部署）",
            "",
            "H0 x30 為 G0 閘門基線；H-R/H-Q/H-RQ 僅用於 HEADROOM-A1 預登記事件橋接。命中率同時列 pooled raw 與組等權，避免事件數高度不均時混讀。",
        ]
    )
    for stat in STATS:
        bridge = result["event_bridge"]["by_stat"][stat]
        lines.extend(
            [
                "",
                f"### {stat}",
                "",
                "| 臂 | 命中事件 / 事件總數 | 命中率（raw） | 命中率（組等權） | 點覆蓋率（組等權） | 救回 H0 漏失 | 新漏失 H0 命中 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm in ARMS:
            data = bridge["arms"][arm]
            rescued = data.get("rescued_h0_misses", {}).get("selected_events", 0)
            new_misses = data.get("new_misses_of_h0_hits", {}).get(
                "selected_events", 0
            )
            lines.append(
                f"| {arm} | {data['raw_event_hits']} / {data['events']} | "
                f"{number(data['raw_event_hit_rate'])} | "
                f"{number(data['group_equal_event_hit_rate'])} | "
                f"{number(data['group_equal_mean_event_point_coverage'])} | "
                f"{rescued} | {new_misses} |"
            )
        families = bridge["h0_miss_error_families"]
        lines.extend(["", f"{stat} H0 漏失互斥錯誤族：", ""])
        for family in FAMILY_ORDER:
            lines.append(
                f"- `{family}`: {families[family]['selected_events']} / "
                f"{families[family]['population_events']} H0 漏失事件."
            )
    info = result["information_state"]
    lines.extend(
        [
            "",
            "## 資訊狀態與界線",
            "",
            f"- 本次標籤讀取：{info['label_files_read']} 個 P5 label `.npy`；時間 {info['label_read_started_utc']} 至 {info['label_read_completed_utc']}；逐檔 SHA-256 manifest digest `{info['label_file_manifest_sha256']}`。",
            f"- HEADROOM 輸入：511 個穩定 score NPZ；讀取 H0/H-R/H-Q/H-RQ 的 x30、k3，`starts`，及 `metadata_json.query_reference_support`（只用於事件分層）；不讀 HEADROOM metrics JSON。",
            f"- HEADROOM preflight `PASS` 欄位於 {info['preflight_status_read_at']} 被讀取；未讀逐序列 parity/VUS 數值。",
            "- 既有的 manifest 前標籤暴露：2026-12-11T15:02:48+08:00，進度列含單序列 `n_events=2`；已由主模型登記於 `INFO_STATE_LEDGER.md`。",
            "- 僅做描述性 DEV G0；未讀 EDB、未讀 Stage 7 輸出、未呼叫 VLM。",
            "- 選窗不讀標籤；標籤只在候選固定後用於事後台帳。oracle filter 不可部署。",
            "",
        ]
    )
    return "\n".join(lines)


def run_g0(
    *,
    headroom_code: Path,
    score_dir: Path,
    labels_dir: Path,
    manifest_path: Path,
    manifest_sha256: str,
    settle_seconds: float = 3.0,
    progress=None,
) -> dict:
    started_utc = _utc_now()
    started_monotonic = time.monotonic()
    manifest_receipt = _verify_frozen_manifest(manifest_path, manifest_sha256)
    manifest = manifest_receipt["manifest"]
    metadata_rows = _load_metadata_pool(headroom_code)
    if len(metadata_rows) != EXPECTED_SERIES:
        raise RuntimeError(f"expected {EXPECTED_SERIES} P5 sequences, got {len(metadata_rows)}")
    expected_series = {str(row["series"]) for row in metadata_rows}
    if len({str(row["group_id"]) for row in metadata_rows}) != EXPECTED_GROUPS:
        raise RuntimeError("P5 metadata group count differs from the frozen 511/381 pool")

    score_receipt = assert_score_artifacts_stable(
        score_dir, expected_series, settle_seconds=settle_seconds
    )
    label_read_started = _utc_now()
    all_sequence_rows = []
    all_event_rows = []
    all_candidate_receipts = []
    label_hashes = {}
    candidates_by_series = {}
    event_lengths = []
    event_hr_reference_means = []
    total = len(metadata_rows)

    for index, item in enumerate(metadata_rows, start=1):
        series = str(item["series"])
        group_id = str(item["group_id"])
        stratum = str(item["stratum"])
        expected_length = int(item["T"])
        score_path = score_dir / f"{series}.npz"
        with np.load(score_path, allow_pickle=False) as stored:
            scores = {
                arm: {
                    stat: np.asarray(stored[f"{arm}_{stat}"], dtype=np.float64)
                    for stat in STATS
                }
                for arm in ARMS
            }
            starts = np.asarray(stored["starts"], dtype=np.int64)
            metadata_json = json.loads(str(stored["metadata_json"].item()))
        if any(
            vector.ndim != 1
            or len(vector) != expected_length
            or not np.isfinite(vector).all()
            for by_stat in scores.values()
            for vector in by_stat.values()
        ):
            raise RuntimeError(f"{series}: HEADROOM point scores are invalid")
        if len(starts) != int(item["n_windows"]):
            raise RuntimeError(f"{series}: score starts differ from frozen P5 metadata")

        # Freeze every score-only candidate set before opening this sequence's
        # label file. Later event annotation consumes these immutable sets.
        preselected = {
            stat: {
                arm: select_fixed_candidates(scores[arm][stat])
                for arm in ARMS
            }
            for stat in STATS
        }
        candidates_by_series[series] = preselected["x30"]["H0"]

        label_path = labels_dir / f"{series}.npy"
        raw_label = label_path.read_bytes()
        label_hashes[series] = hashlib.sha256(raw_label).hexdigest()
        labels = np.asarray(np.load(io.BytesIO(raw_label), allow_pickle=False))
        if bool(item["crop"]):
            labels = labels[:40_000]
        if (
            labels.ndim != 1
            or len(labels) != expected_length
            or not np.isin(labels, (0, 1, False, True)).all()
        ):
            raise RuntimeError(f"{series}: label vector does not match frozen P5 metadata")
        labels = labels.astype(bool)
        events = event_spans(labels)

        x30_scores = {arm: scores[arm]["x30"] for arm in ARMS}
        image = ImageObservation(start=0, end=expected_length, width_px=IMAGE_WIDTH_PX)
        ledger = build_sequence_ledger(
            x30_scores,
            labels,
            candidate_overrides=preselected["x30"],
            image=image,
        )

        h0_candidates = ledger["baseline_candidate_ledger"]
        matched = [row for row in h0_candidates if row["role"] == "event_supporting"]
        unmatched = [row for row in h0_candidates if row["role"] == "unmatched_candidate"]
        no_event = [row for row in unmatched if row["distance_to_nearest_event_points"] is None]
        near_fp = [
            row
            for row in unmatched
            if row["distance_to_nearest_event_points"] is not None
            and row["distance_to_nearest_event_points"] <= WINDOW
        ]
        far_fp = [
            row
            for row in unmatched
            if row["distance_to_nearest_event_points"] is not None
            and row["distance_to_nearest_event_points"] > WINDOW
        ]

        threshold = point_budget_threshold(scores["H0"]["x30"])
        near_points = _near_event_points(labels)
        point_fp = (~labels) & (scores["H0"]["x30"] >= threshold)
        point_fp_near = int(np.count_nonzero(point_fp & near_points))
        point_fp_far = int(np.count_nonzero(point_fp & ~near_points))
        missed = [row for row in ledger["event_bridge"] if not row["h0_hit"]]
        event_rows_by_index = {
            row["event_index"]: row for row in ledger["event_bridge"]
        }
        event_count_bin = (
            "1" if len(events) == 1 else ("2-5" if 2 <= len(events) <= 5 else ">5")
        )
        support_rows = metadata_json.get("query_reference_support", [])
        if support_rows and len(support_rows) != len(starts):
            raise RuntimeError(f"{series}: query reference support does not match starts")
        event_hr_refs = []
        for begin, end in events:
            view_mask = (starts < end) & (starts + WINDOW > begin)
            remaining = [
                int(support_rows[position]["remaining"])
                for position in np.flatnonzero(view_mask)
            ]
            event_hr_refs.append(float(np.mean(remaining)) if remaining else 0.0)
            event_lengths.append(int(end - begin))
            event_hr_reference_means.append(event_hr_refs[-1])

        per_series = {
            "series_id": series,
            "group_id": group_id,
            "stratum": stratum,
            "length": expected_length,
            "crop": bool(item["crop"]),
            "candidate_count": len(h0_candidates),
            "unmatched_fp_candidates": len(unmatched),
            "matched_candidate_count": len(matched),
            "wide_boundary_candidates": sum(
                bool(row["wide_boundary_candidate"]) for row in matched
            ),
            "unmatched_near_240": len(near_fp),
            "unmatched_far_240": len(far_fp),
            "unmatched_no_labeled_event": len(no_event),
            "event_count": len(events),
            "h0_missed_events": len(missed),
            "small_rendered_events": sum(
                bool(row["event_below_2_rendered_pixels"])
                for row in ledger["event_bridge"]
            ),
            "false_positive_normal_points": int(point_fp.sum()),
            "false_positive_points_near_240": point_fp_near,
            "false_positive_points_outside_240": point_fp_far,
            "point_threshold_1pct": threshold,
        }
        all_sequence_rows.append(per_series)
        all_candidate_receipts.append(
            {
                "series_id": series,
                "group_id": group_id,
                "stratum": stratum,
                "candidate_summary": ledger["summary"],
                "candidates": h0_candidates,
                "candidate_sets_x30": ledger["candidates_by_arm"],
            }
        )

        per_stat_arm_details = {}
        miss_family_by_stat = {}
        for stat in STATS:
            per_stat_arm_details[stat] = {}
            candidates_by_arm = {}
            for arm in ARMS:
                arm_candidates, arm_summary, arm_event_rows = _candidate_arm_receipt(
                    scores[arm][stat],
                    events,
                    candidates=preselected[stat][arm],
                )
                per_stat_arm_details[stat][arm] = {
                    "candidates": arm_candidates,
                    "summary": arm_summary,
                    "events": arm_event_rows,
                }
                candidates_by_arm[arm] = arm_candidates
            classified = classify_h0_missed_events(
                events, candidates_by_arm, scores["H0"][stat]
            )
            miss_family_by_stat[stat] = {
                row["event_index"]: row["h0_miss_error_family"]
                for row in classified
            }
        for stat in STATS:
            for event_index, (begin, end) in enumerate(events, start=1):
                base_event = event_rows_by_index[event_index]
                hr_reference_mean = event_hr_refs[event_index - 1]
                all_event_rows.append(
                    {
                        "stat": stat,
                        "series_id": series,
                        "group_id": group_id,
                        "stratum": stratum,
                        "event_index": event_index,
                        "start": int(begin),
                        "end": int(end),
                        "length": int(end - begin),
                        "event_count": len(events),
                        "event_count_bin": event_count_bin,
                        "event_below_2_rendered_pixels": bool(
                            base_event["event_below_2_rendered_pixels"]
                        ),
                        "image_event_width_pixels": base_event[
                            "image_event_width_pixels"
                        ],
                        "h0_miss_error_family": miss_family_by_stat[stat][event_index],
                        "hr_remaining_references_mean": hr_reference_mean,
                        "arms": {
                            arm: per_stat_arm_details[stat][arm]["events"][
                                event_index - 1
                            ]
                            for arm in ARMS
                        },
                    }
                )
        for stat in STATS:
            for arm in ARMS:
                receipt = per_stat_arm_details[stat][arm]
                all_candidate_receipts.append(
                    {
                        "series_id": series,
                        "group_id": group_id,
                        "stratum": stratum,
                        "stat": stat,
                        "arm": arm,
                        "candidate_summary": receipt["summary"],
                        "selected_candidates": [
                            {
                                "candidate_id": candidate.candidate_id,
                                "start": candidate.start,
                                "end": candidate.end,
                                "score": candidate.score,
                            }
                            for candidate in receipt["candidates"]
                        ],
                    }
                )
        if progress is not None and (index % 25 == 0 or index == total):
            progress(
                {
                    "stage": "G0_LABELLED_SERIES_COMPLETE",
                    "completed": index,
                    "of": total,
                    "utc": _utc_now(),
                }
            )

    label_read_completed = _utc_now()
    if _active_headroom_processes():
        raise RuntimeError("a HEADROOM process appeared during G0")
    final_score_snapshot = _score_snapshot(score_dir, expected_series)
    if (
        final_score_snapshot["file_stat_receipt_sha256"]
        != score_receipt["file_stat_receipt_sha256"]
    ):
        raise RuntimeError("HEADROOM score artifacts changed during G0")
    score_receipt["unchanged_after_g0_read"] = True

    # Fixed event strata use the full-pool event distribution, never selected
    # examples or per-sequence labels from model outputs.
    if not event_lengths:
        raise RuntimeError("the full P5 pool unexpectedly contains no labeled events")
    length_q1, length_q2 = np.quantile(event_lengths, [1 / 3, 2 / 3]).tolist()
    hr_q1, hr_q2 = np.quantile(event_hr_reference_means, [1 / 3, 2 / 3]).tolist()
    for row in all_event_rows:
        row["event_length_tercile"] = (
            "short"
            if row["length"] <= length_q1
            else ("middle" if row["length"] <= length_q2 else "long")
        )
        row["hr_remaining_reference_tercile"] = (
            "low"
            if row["hr_remaining_references_mean"] <= hr_q1
            else (
                "middle"
                if row["hr_remaining_references_mean"] <= hr_q2
                else "high"
            )
        )
    manifest_check = _manifest_candidate_check(manifest, candidates_by_series)

    summary = _aggregate_candidate_rows(all_sequence_rows)
    strata_summary = {"ALL": summary}
    for stratum in sorted({str(row["stratum"]) for row in all_sequence_rows}):
        strata_summary[stratum] = _aggregate_candidate_rows(
            [row for row in all_sequence_rows if row["stratum"] == stratum]
        )
    stop_gate = _stop_gate(summary)
    event_bridge = _summarize_event_bridge(all_event_rows)
    by_stratum_event_bridge = {}
    for stratum in sorted({str(row["stratum"]) for row in all_sequence_rows}):
        filtered = [row for row in all_event_rows if row["stratum"] == stratum]
        by_stratum_event_bridge[stratum] = _summarize_event_bridge(filtered)

    completed_utc = _utc_now()
    label_manifest_digest = hashlib.sha256(
        _json_bytes(
            [
                {"series_id": series, "sha256": digest}
                for series, digest in sorted(label_hashes.items())
            ]
        )
    ).hexdigest()
    return {
        "schema": "S8_VLM_G0_FULL_POOL_V1",
        "status": stop_gate["decision"],
        "diagnostic_only": True,
        "run": {
            "started_utc": started_utc,
            "completed_utc": completed_utc,
            "runtime_seconds": round(time.monotonic() - started_monotonic, 3),
            "host_cpu_only": True,
            "gpu_used": False,
        },
        "manifest": {
            "path": str(manifest_path),
            "sha256": manifest_receipt["sha256"],
            "packets": 64,
            "D_packets": 48,
            "C_packets": 16,
            "manifest_H0_candidate_hash_check": manifest_check,
        },
        "data": {
            "source": "HEADROOM-A1 H0 (PCW_x30), P5 full DEV pool",
            "series": len(metadata_rows),
            "groups": len({str(row["group_id"]) for row in metadata_rows}),
            "strata": sorted({str(row["stratum"]) for row in metadata_rows}),
            "primary_candidate_arm": "H0_x30",
            "event_bridge_score_arms": list(ARMS),
            "event_bridge_stats": list(STATS),
            "G0_gate_uses_only_H0_x30": True,
            "labels_used_only_after_selection": True,
            "external_or_EDB_data_used": False,
            "stage7_outputs_used": False,
        },
        "score_artifact_receipt": score_receipt,
        "stop_gate": stop_gate,
        "summary": {
            **summary,
            "by_stratum": strata_summary,
        },
        "event_bridge": {
            "candidate_definition": {
                "window": WINDOW,
                "stride": STRIDE,
                "nms_start_distance": 120,
                "candidate_budget": "ceil(1% of candidate windows)",
                "rank": "1-based rank after greedy NMS in descending candidate score order",
                "duplicate_candidate_points": "selected window length sum less unique time points covered",
                "miss_family_order": list(FAMILY_ORDER),
            },
            "event_length_tercile_cutpoints": [
                float(length_q1),
                float(length_q2),
            ],
            "hr_remaining_reference_tercile_cutpoints": [float(hr_q1), float(hr_q2)],
            "by_stat": event_bridge,
            "by_stratum": by_stratum_event_bridge,
            "h0_miss_error_families_group_equal": {
                stat: event_bridge[stat]["h0_miss_error_families"]
                for stat in STATS
            },
            "events": all_event_rows,
        },
        "per_sequence": all_sequence_rows,
        "candidate_receipts": all_candidate_receipts,
        "information_state": {
            "pre_manifest_partial_label_output_exposure": {
                "time": "2026-12-11T15:02:48+08:00",
                "artifact": "HEADROOM eval_stdout.log progress row",
                "content": "one series n_events=2; previously recorded by principal in INFO_STATE_LEDGER.md",
            },
            "preflight_status_read_at": "2026-12-11T16:57:54+08:00",
            "preflight_artifact": "~/geo_pilot/headroom_a1_full/headroom_preflight.json",
            "preflight_field_read": "top-level status=PASS only; no per-series rows or VUS values viewed",
            "label_read_started_utc": label_read_started,
            "label_read_completed_utc": label_read_completed,
            "label_files_read": len(label_hashes),
            "label_directory": str(labels_dir),
            "label_file_sha256_by_series": label_hashes,
            "label_file_manifest_sha256": label_manifest_digest,
            "score_outputs_read": {
                "archive_count": EXPECTED_SERIES,
                "arrays": [
                    f"{arm}_{stat}" for arm in ARMS for stat in STATS
                ],
                "other_members": [
                    "starts",
                    "metadata_json.query_reference_support",
                ],
                "metadata_json_other_fields_used": False,
                "headroom_metrics_json_read": False,
            },
            "no_EDB_or_Stage7_outputs_read": True,
            "no_model_response_or_VLM_call": True,
        },
    }


def type_candidate(item: Mapping):
    return Candidate(
        candidate_id=str(item["candidate_id"]),
        start=int(item["start"]),
        end=int(item["end"]),
        score=float(item["score"]),
    )


def run_and_write(args) -> dict:
    def log_progress(record: Mapping) -> None:
        print(json.dumps(dict(record), sort_keys=True), flush=True)

    result = run_g0(
        headroom_code=args.headroom_code,
        score_dir=args.score_dir,
        labels_dir=args.labels_dir,
        manifest_path=args.manifest,
        manifest_sha256=args.manifest_sha256,
        settle_seconds=args.settle_seconds,
        progress=log_progress,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "G0_REPORT.json"
    _write_json_atomic(json_path, result)
    markdown = _markdown_report(result)
    report_path = args.output_dir / "G0_REPORT.md"
    temporary = report_path.with_name(report_path.name + ".tmp")
    temporary.write_text(markdown, encoding="utf-8")
    os.replace(temporary, report_path)
    result["report_artifacts"] = {
        "markdown_sha256": _hash_file(report_path),
    }
    _write_json_atomic(json_path, result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "report": str(report_path),
                "json": str(json_path),
                "unmatched_fp_fraction_group_equal": result["summary"][
                    "unmatched_fp_fraction_group_equal"
                ],
                "oracle_fp_d48": result["summary"]["oracle_filter"][
                    "removable_fp_candidates_scaled_to_D48"
                ],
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
        "--score-dir",
        type=Path,
        default=Path.home() / "geo_pilot/headroom_a1_full/scores",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=Path.home() / "geo_pilot/core2612/S5_P4/store/labels",
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--settle-seconds", type=float, default=3.0)
    args = parser.parse_args()
    result = run_and_write(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
