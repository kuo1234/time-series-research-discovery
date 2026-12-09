#!/usr/bin/env python3
"""Freeze W1c natural-event windows and reference-replay assignments."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

WINDOW = 240
STRIDE = 60
W1C_SEED = 20261215
REPLACEMENT_COUNT = 5


def _sha256(values: np.ndarray, dtype: str) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def fixed_view_starts(
    length: int, *, window: int = WINDOW, stride: int = STRIDE
) -> np.ndarray:
    """Fixed stride-60 whole-sequence views, including the terminal window."""
    if length < window or window < 1 or stride < 1:
        raise ValueError("sequence must fit at least one positive-length window")
    starts = np.arange(0, length - window + 1, stride, dtype=np.int64)
    terminal = length - window
    if not len(starts) or starts[-1] != terminal:
        starts = np.r_[starts, terminal]
    return starts


def _event_spans(labels: np.ndarray) -> list[tuple[int, int]]:
    padded = np.r_[False, labels.astype(bool), False].astype(np.int8)
    edges = np.diff(padded)
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _has_other_event(
    labels: np.ndarray, start: int, event_span: tuple[int, int], window: int
) -> bool:
    begin, end = event_span
    local = labels[start : start + window].astype(bool)
    positions = np.arange(start, start + window)
    return bool(np.any(local & ((positions < begin) | (positions >= end))))


def freeze_group_w1c(
    *,
    group_id: str,
    series_id: str,
    values: np.ndarray,
    labels: np.ndarray,
    group_index: int,
    seed: int = W1C_SEED,
    replacements: int = REPLACEMENT_COUNT,
) -> dict:
    """Build score-free W1c manifest rows for every labeled event in a series."""
    data = np.asarray(values, dtype=np.float64)
    y = np.asarray(labels)
    if (
        data.ndim != 1
        or y.ndim != 1
        or y.shape != data.shape
        or len(data) < WINDOW
        or not np.isfinite(data).all()
        or not np.isin(y, (0, 1)).all()
    ):
        raise ValueError("W1c requires matching finite series and binary labels")
    if replacements != REPLACEMENT_COUNT:
        raise ValueError("W1c freezes exactly five reference replacements")
    starts = fixed_view_starts(len(data))
    spans = _event_spans(y)
    normal_starts = [
        int(start)
        for start in starts
        if not y[start : start + WINDOW].any()
    ]
    anomalous_starts = [
        int(start)
        for start in starts
        if y[start : start + WINDOW].any()
    ]
    event_rows = []
    for event_index, (begin, end) in enumerate(spans):
        center = int((begin + end - 1) // 2)
        covering = [
            int(start)
            for start in starts
            if start <= center < start + WINDOW
        ]
        cover_details = [
            {
                "start": view_start,
                "contains_other_event": _has_other_event(
                    y, view_start, (int(begin), int(end)), WINDOW
                ),
            }
            for view_start in covering
        ]
        query_start = min(max(center - WINDOW // 2, 0), len(data) - WINDOW)
        legal_reference_starts = [
            int(start)
            for start in starts
            if abs(int(start) - query_start) >= WINDOW
        ]
        nearest_bank = sorted(
            legal_reference_starts,
            key=lambda view_start: (abs(view_start - query_start), view_start),
        )[:22]
        nearest = nearest_bank[:replacements]
        left_reference_pool = [
            int(start)
            for start in starts
            if start + WINDOW <= query_start
        ]
        left_nearest_bank = sorted(
            left_reference_pool,
            key=lambda view_start: (query_start - view_start, view_start),
        )[:22]
        left_nearest = left_nearest_bank[:replacements]
        normal_pool = [
            start
            for start in normal_starts
            if abs(start - query_start) >= WINDOW
            and start not in set(nearest_bank)
        ]
        other_anomaly_pool = [
            start
            for start in anomalous_starts
            if abs(start - query_start) >= WINDOW
            and start not in set(nearest_bank)
            and _has_other_event(y, start, (int(begin), int(end)), WINDOW)
        ]
        left_normal_pool = [
            start
            for start in normal_starts
            if start + WINDOW <= query_start
            and start not in set(left_nearest_bank)
        ]
        left_anomaly_pool = [
            start
            for start in anomalous_starts
            if start + WINDOW <= query_start
            and start not in set(left_nearest_bank)
            and _has_other_event(y, start, (int(begin), int(end)), WINDOW)
        ]
        enough_nearest = len(nearest) == replacements
        enough_left_nearest = len(left_nearest) == replacements
        enough_normal = len(normal_pool) >= replacements
        enough_other = len(other_anomaly_pool) >= replacements
        enough_left_normal = len(left_normal_pool) >= replacements
        enough_left_other = len(left_anomaly_pool) >= replacements

        def sample(
            pool: Sequence[int],
            available: bool,
            *,
            seed_offset: int = 0,
        ) -> list[int]:
            if not available:
                return []
            local_seed = int(
                seed
                + 1_000_000 * group_index
                + 10 * event_index
                + seed_offset
            )
            rng = np.random.default_rng(local_seed)
            return sorted(
                map(
                    int,
                    rng.choice(
                        np.asarray(sorted(pool), dtype=np.int64),
                        size=replacements,
                        replace=False,
                    ),
                )
            )

        normal_selected = sample(normal_pool, enough_normal)
        anomaly_selected = sample(other_anomaly_pool, enough_other)
        left_normal_selected = sample(
            left_normal_pool,
            enough_left_normal,
            seed_offset=2,
        )
        left_anomaly_selected = sample(
            left_anomaly_pool,
            enough_left_other,
            seed_offset=3,
        )
        event_rows.append(
            {
                "event_index": int(event_index),
                "event_span": [int(begin), int(end)],
                "event_point": center,
                "query_start": int(query_start),
                "covering_views": cover_details,
                "nearest_reference_starts": nearest,
                "left_nearest_reference_starts": left_nearest,
                "random_normal_replacement_starts": normal_selected,
                "other_event_replacement_starts": anomaly_selected,
                "left_random_normal_replacement_starts": left_normal_selected,
                "left_other_event_replacement_starts": left_anomaly_selected,
                "normal_replay_available": bool(
                    enough_nearest and enough_normal
                ),
                "other_event_replay_available": bool(
                    enough_nearest and enough_other
                ),
                "left_normal_replay_available": bool(
                    enough_left_nearest and enough_left_normal
                ),
                "left_other_event_replay_available": bool(
                    enough_left_nearest and enough_left_other
                ),
                "reference_count": replacements,
            }
        )
    return {
        "group_id": str(group_id),
        "series_id": str(series_id),
        "group_index": int(group_index),
        "sequence_length": int(len(data)),
        "window": WINDOW,
        "stride": STRIDE,
        "window_starts": starts.tolist(),
        "event_count": int(len(spans)),
        "events": event_rows,
        "source_data_sha256_le_f64": _sha256(data, "<f8"),
        "source_label_sha256_u8": _sha256(y, "u1"),
    }


def freeze_w1c_manifest(
    materials_csv: Path, data_dir: Path
) -> dict:
    materials = pd.read_csv(materials_csv, dtype=str, keep_default_na=False)
    selected = materials.loc[materials.material_class.eq("MULTI")].copy()
    if len(selected) != 24 or selected.group_id.nunique() != 24:
        raise ValueError("W1c requires the same frozen 24 W1 MULTI groups")
    groups = []
    for group_index, row in enumerate(
        selected.sort_values("group_id", kind="stable").itertuples(index=False)
    ):
        path = data_dir / f"{str(row.series_id).removesuffix('.csv')}.csv"
        frame = pd.read_csv(path, usecols=["Data", "Label"])
        values = frame["Data"].to_numpy(dtype=np.float64)
        labels = frame["Label"].to_numpy(dtype=np.uint8)
        group = freeze_group_w1c(
            group_id=str(row.group_id),
            series_id=str(row.series_id),
            values=values,
            labels=labels,
            group_index=group_index,
        )
        clean_start, clean_end = int(row.interval_start), int(row.interval_end)
        if (
            clean_end - clean_start != 1740
            or np.any(labels[clean_start:clean_end] != 0)
        ):
            raise RuntimeError(f"{row.series_id}: frozen W1 interval is not clean")
        group["w1_clean_interval"] = [clean_start, clean_end]
        if (
            group["source_data_sha256_le_f64"]
            != str(row.source_data_sha256)
            or group["source_label_sha256_u8"]
            != str(row.source_label_sha256)
        ):
            raise RuntimeError(f"{row.series_id}: source changed after W1 freeze")
        groups.append(group)
    return {
        "status": "FROZEN_BEFORE_SCORING",
        "seed": W1C_SEED,
        "window": WINDOW,
        "stride": STRIDE,
        "replacement_count": REPLACEMENT_COUNT,
        "input_material_manifest_sha256": hashlib.sha256(
            materials_csv.read_bytes()
        ).hexdigest(),
        "group_count": len(groups),
        "event_count": int(sum(group["event_count"] for group in groups)),
        "groups_without_events": int(
            sum(group["event_count"] == 0 for group in groups)
        ),
        "groups": groups,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(
            f"refusing to overwrite frozen W1c manifest: {args.output}"
        )
    manifest = freeze_w1c_manifest(args.materials, args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(json.dumps({key: value for key, value in manifest.items() if key != "groups"}, indent=2))


if __name__ == "__main__":
    main()
