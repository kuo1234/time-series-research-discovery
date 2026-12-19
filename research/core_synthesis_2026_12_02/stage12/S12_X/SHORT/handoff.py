#!/usr/bin/env python3
"""Build Review 5/6 SHORT evidence tables from completed E=1 score caches."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
XDIR = HERE.parent
STAGE12 = XDIR.parent
sys.path.insert(0, str(STAGE12.parent / "stage7/agents/S7_P1"))
sys.path.insert(0, str(STAGE12.parent / "stage4/harness"))
sys.path.insert(0, str(XDIR / "lib"))
sys.path.insert(0, str(XDIR / "A"))
sys.path.insert(0, str(HERE))

import run_cpu as cpu
import xlib as L
import s7_p1 as b0

W, STEP, NMS = 240, 60, 120
RUN = "S12-X-SHORT-E1"
REVIEW6_HIT_FIELDS = {
    "B0": "B0",
    "B0max": "B0max",
    "L6": "L6",
    "W6": "W6",
    "B0+W6/mean": "B0+W6/mean",
    "B0+L6/mean": "B0+L6/mean",
}
SYSTEMS = (
    "B0/mean", "B0/window_max",
    "C10/mean", "C10/max", "C20/mean", "C20/max",
    "L6/native", "W6/OM-PERM", "B0+L6/mean", "B0+L6/max",
    "B0+W6/mean", "B0+W6/max",
    "G120/mean", "G120/max", "G60/mean", "G60/max",
)
COLUMN = {
    "B0/mean": "1_original_score_pooling",
    "B0/window_max": "1_original_score_pooling",
    "C10/mean": "additional_registered_CPU_control",
    "C10/max": "additional_registered_CPU_control",
    "C20/mean": "additional_registered_CPU_control",
    "C20/max": "additional_registered_CPU_control",
    "L6/native": "2_same_L6_tokens_different_readout",
    "W6/OM-PERM": "2_same_L6_tokens_different_readout",
    "B0+L6/mean": "2_same_L6_tokens_different_readout",
    "B0+L6/max": "2_same_L6_tokens_different_readout",
    "B0+W6/mean": "2_same_L6_tokens_different_readout",
    "B0+W6/max": "2_same_L6_tokens_different_readout",
    "G120/mean": "3_redraw_fine_scale",
    "G120/max": "3_redraw_fine_scale",
    "G60/mean": "3_redraw_fine_scale",
    "G60/max": "3_redraw_fine_scale",
}


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, data):
    if not data:
        raise ValueError(f"refusing to write empty table: {path}")
    fields = list(dict.fromkeys(k for row in data for k in row))
    with Path(path).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def event_length_bin(length):
    length = int(length)
    if length == 1:
        return "1 點"
    if 2 <= length < 60:
        return "2–59 點"
    if length >= 60:
        return "≥60 點"
    raise ValueError(f"event length must be positive, got {length}")


def input_partitions(alias_rows, key):
    grouped = defaultdict(set)
    for row in alias_rows:
        grouped[row[key]].add(row["id"])
    return {frozenset(ids) for ids in grouped.values()}


def review6_length_rows(alias_rows, results_text, expected_ids, groups):
    by_id = {row["id"]: row for row in alias_rows}
    if (
        len(alias_rows) != 109 or len(by_id) != 109 or set(by_id) != expected_ids
        or any(groups[sid] != row["group"] for sid, row in by_id.items())
    ):
        raise ValueError("Review 6 aliases do not map one-to-one to the E1 IDs/groups")
    for row in alias_rows:
        for field in ("input_sha256", "baseline_sha256", "score_cache_sha256"):
            value = row[field]
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"invalid {field} in Review 6 aliases for {row['id']}")
    input_groups = input_partitions(alias_rows, "input_sha256")
    if (
        len(input_groups) != 78
        or sorted(map(len, input_groups)) != [1] * 47 + [2] * 31
        or input_groups != input_partitions(alias_rows, "baseline_sha256")
        or input_groups != input_partitions(alias_rows, "score_cache_sha256")
    ):
        raise ValueError("Review 6 input/baseline/cache SHA alias partitions disagree")
    for row in alias_rows:
        peers = sorted(input_groups_for_id(alias_rows, row["input_sha256"]) - {row["id"]})
        if row["other_id"] != (peers[0] if peers else "") or len(peers) > 1:
            raise ValueError(f"Review 6 alias peer mismatch for {row['id']}")

    expected_header = [
        "IDs", "/", "waves", "/", "B0", "max", "L6", "W6", "F", "H", "/", "any",
    ]
    parsed = {}
    for line in results_text.splitlines():
        if not line.startswith("length "):
            continue
        parts = line.split()
        if parts[3:15] != expected_header or len(parts[15:]) != 9:
            raise ValueError(f"unrecognized Review 6 length summary: {line}")
        lo, hi = int(parts[1]), parts[2]
        label = "1 點" if (lo, hi) == (1, "2") else (
            "2–59 點" if (lo, hi) == (2, "60") else
            "≥60 點" if (lo, hi) == (60, "inf") else None
        )
        if label is None or label in parsed:
            raise ValueError(f"unexpected/duplicate Review 6 event-length bin: {line}")
        values = list(map(int, parts[15:]))
        parsed[label] = {
            "id_count": values[0],
            "distinct_input_sha256_count": values[1],
            **{
                f"{name}_hits": value
                for name, value in zip(
                    (*REVIEW6_HIT_FIELDS.keys(), "any_of_21_methods"),
                    values[2:],
                )
            },
        }
    if set(parsed) != {"1 點", "2–59 點", "≥60 點"}:
        raise ValueError("Review 6 results are missing event-length bins")

    out = []
    for label, lo, hi in (("1 點", 1, 2), ("2–59 點", 2, 60), ("≥60 點", 60, math.inf)):
        members = [
            row for row in alias_rows
            if lo <= int(row["b"]) - int(row["a"]) < hi
        ]
        summary = parsed[label]
        if (
            len(members) != summary["id_count"]
            or len({row["input_sha256"] for row in members})
            != summary["distinct_input_sha256_count"]
        ):
            raise ValueError(f"Review 6 event-length counts disagree with aliases for {label}")
        for method, alias_field in REVIEW6_HIT_FIELDS.items():
            if sum(int(row[alias_field]) for row in members) != summary[f"{method}_hits"]:
                raise ValueError(f"Review 6 hit count mismatch for {label}/{method}")
        out.append({"event_length_bin": label, **summary})
    return out, by_id


def input_groups_for_id(alias_rows, input_sha):
    return {
        row["id"] for row in alias_rows if row["input_sha256"] == input_sha
    }


def pooling_precision_rows(results_text, p0_tables_text):
    synthetic = {}
    in_section = False
    for line in results_text.splitlines():
        if line == "[synthetic selection precision]":
            in_section = True
            continue
        if in_section and line.startswith("["):
            break
        if in_section and "constant test" in line:
            name, details = line.split(" T=1200, constant test, direct winner, evaluator winner, spread ")
            direct, legacy, spread = details.split()
            synthetic[name] = {
                "scope": "Review 6 Part V synthetic",
                "arm": name,
                "comparisons": 1,
                "direct_start": int(direct),
                "legacy_prefix_start": int(legacy),
                "selected_window_changes": int(direct != legacy),
                "hit_changes": "",
                "legacy_score_spread": spread,
            }
    if set(synthetic) != {"B0", "W6", "B0+W6_mean"}:
        raise ValueError("Review 6 synthetic pooling-selection audit is incomplete")

    marker = "前綴和版（`out_v1_prefixsum/`）對直接平均版："
    line = next((line for line in p0_tables_text.splitlines() if marker in line), "")
    import re
    match = re.search(
        r"(\d+) 個系統×序列中，入選窗清單不同 (\d+) 個，命中不同 (\d+) 個",
        line,
    )
    if not match:
        raise ValueError("P0 tables do not contain the prefix-vs-direct selection audit")
    comparisons, changed, hit_changed = map(int, match.groups())
    if (comparisons, changed, hit_changed) != (2289, 0, 0):
        raise ValueError("P0 prefix-vs-direct selection audit differs from Review 6")
    return list(synthetic.values()) + [{
        "scope": "S12-X P0 E1",
        "arm": "all systems",
        "comparisons": comparisons,
        "direct_start": "",
        "legacy_prefix_start": "",
        "selected_window_changes": changed,
        "hit_changes": hit_changed,
        "legacy_score_spread": "",
    }]


def events_from_labels(y, cut):
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(y[cut:], dtype=bool), False]))
    return [(cut + int(a), cut + int(b)) for a, b in edges.reshape(-1, 2)]


def candidate_ranks(signal, cut, stop, events, pooling="mean"):
    """Return every test candidate, greedy-NMS ranks, and event-to-window traces."""
    signal = np.asarray(signal, dtype=np.float64)
    if stop - cut < W:
        return [], [
            {
                "event_id": event_id,
                "event_start": int(event_start),
                "event_stop": int(event_stop),
                "event_length": int(event_stop - event_start),
                "event_length_bin": event_length_bin(event_stop - event_start),
                "hit": 0,
                "best_event_candidate_index": "",
                "best_event_window_start": "",
                "best_event_rank_before_nms": "",
                "best_event_rank_after_nms": "",
                "best_event_score": "",
                "first_event_rank_after_nms": "",
                "first_event_rank_before_nms": "",
                "first_event_window_start": "",
                "first_event_window_stop": "",
                "first_event_score": "",
                "kth_window_start": "",
                "kth_window_stop": "",
                "kth_score": "",
                "K": 0,
                "n_candidates": 0,
            }
            for event_id, (event_start, event_stop) in enumerate(events, 1)
        ]
    windows = np.lib.stride_tricks.sliding_window_view(signal[cut:stop], W)[::STEP]
    starts = cut + np.arange(len(windows), dtype=np.int64) * STEP
    means = windows.mean(axis=1, dtype=np.float64)
    used = windows.max(axis=1) if pooling == "max" else means
    order = np.lexsort((starts, -used))
    rank_pre = np.empty(len(starts), dtype=np.int64)
    rank_pre[order] = np.arange(1, len(order) + 1)

    available = np.ones(len(starts), dtype=bool)
    rank_after = np.zeros(len(starts), dtype=np.int64)
    blocked_by = np.full(len(starts), -1, dtype=np.int64)
    k = math.ceil(.01 * len(starts))
    survivors = []
    for index in order:
        if not available[index]:
            continue
        survivors.append(int(index))
        rank_after[index] = len(survivors)
        lo = int(np.searchsorted(starts, starts[index] - NMS, side="right"))
        hi = int(np.searchsorted(starts, starts[index] + NMS, side="left"))
        suppressed = np.flatnonzero(available[lo:hi]) + lo
        available[lo:hi] = False
        blocked_by[suppressed] = starts[index]
        blocked_by[index] = -1
    if len(survivors) < k:
        raise ValueError("NMS could not fill the 1% candidate budget")

    selected = set(survivors[:k])
    candidate_rows = []
    for i, start in enumerate(starts):
        candidate_rows.append({
            "candidate_index": int(i),
            "start": int(start),
            "stop": int(start + W),
            "mean_score": float(means[i]),
            "score_used": float(used[i]),
            "score_unit": "point_score_window_max" if pooling == "max" else "point_score_window_mean",
            "valid": 1,
            "rank_before_nms": int(rank_pre[i]),
            "rank_after_nms": int(rank_after[i]) or "",
            "blocked_by_start": int(blocked_by[i]) if blocked_by[i] >= 0 else "",
            "nms_survivor": int(rank_after[i] > 0),
            "selected": int(i in selected),
        })

    event_rows = []
    survivors_array = np.asarray(survivors, dtype=np.int64)
    for event_id, (event_start, event_stop) in enumerate(events, 1):
        overlap = (starts < event_stop) & (starts + W > event_start)
        overlapping = np.flatnonzero(overlap)
        best = int(overlapping[np.argmax(used[overlapping])]) if len(overlapping) else -1
        surviving_hits = [i for i in survivors if overlap[i]]
        first = surviving_hits[0] if surviving_hits else -1
        kth = survivors[k - 1] if len(survivors) >= k else -1
        event_rows.append({
            "event_id": event_id,
            "event_start": int(event_start),
            "event_stop": int(event_stop),
            "event_length": int(event_stop - event_start),
            "event_length_bin": event_length_bin(event_stop - event_start),
            "hit": int(first >= 0 and rank_after[first] <= k),
            "best_event_candidate_index": best if best >= 0 else "",
            "best_event_window_start": int(starts[best]) if best >= 0 else "",
            "best_event_rank_before_nms": int(rank_pre[best]) if best >= 0 else "",
            "best_event_rank_after_nms": int(rank_after[best]) or "" if best >= 0 else "",
            "best_event_score": float(used[best]) if best >= 0 else "",
            "first_event_rank_after_nms": int(rank_after[first]) if first >= 0 else "",
            "first_event_rank_before_nms": int(rank_pre[first]) if first >= 0 else "",
            "first_event_window_start": int(starts[first]) if first >= 0 else "",
            "first_event_window_stop": int(starts[first] + W) if first >= 0 else "",
            "first_event_score": float(used[first]) if first >= 0 else "",
            "kth_window_start": int(starts[kth]) if kth >= 0 else "",
            "kth_window_stop": int(starts[kth] + W) if kth >= 0 else "",
            "kth_score": float(used[kth]) if kth >= 0 else "",
            "K": k,
            "n_candidates": len(starts),
        })
    return candidate_rows, event_rows


def group_equal_recall(events, group_by_series):
    per_series = defaultdict(list)
    for row in events:
        per_series[row["series_sha256"]].append(int(row["hit"]))
    per_group = defaultdict(list)
    for sid, hits in per_series.items():
        per_group[group_by_series[sid]].append(sum(hits) / len(hits))
    return (
        sum(sum(v) / len(v) for v in per_group.values()) / len(per_group)
        if per_group else None
    )


def leave_one_group_out(pair_rows, group_by_series, arm, baseline_arm="B0/window_max"):
    selected = [
        row for row in pair_rows
        if row["arm"] == arm and row["baseline_arm"] == baseline_arm
        and row["comparable"]
    ]
    out = []
    for heldout in sorted(set(group_by_series.values())):
        kept = [r for r in selected if group_by_series[r["series_sha256"]] != heldout]
        base_events = [
            {"series_sha256": r["series_sha256"], "hit": r["baseline_hit"]}
            for r in kept for _ in [0]
        ]
        arm_events = [
            {"series_sha256": r["series_sha256"], "hit": r["arm_hit"]}
            for r in kept
        ]
        base = group_equal_recall(base_events, group_by_series)
        value = group_equal_recall(arm_events, group_by_series)
        out.append({
            "run": RUN,
            "arm": arm,
            "baseline_arm": baseline_arm,
            "heldout_group": heldout,
            "remaining_series": len({r["series_sha256"] for r in kept}),
            "remaining_groups": len({
                group_by_series[r["series_sha256"]] for r in kept
            }),
            "remaining_events": len(kept),
            "baseline_group_equal_recall": base,
            "arm_group_equal_recall": value,
            "delta_recall_pp": (value - base) * 100 if base is not None and value is not None else "",
            "rescued_events": sum(r["status"] == "rescued" for r in kept),
            "lost_events": sum(r["status"] == "lost" for r in kept),
        })
    return out


def definitions(gpu_summary=None, layer_run=None):
    rows_out = []
    weights_sha = (
        (gpu_summary or {}).get("weights_sha256")
        or (layer_run or {}).get("weights_sha256")
        or "see input manifests"
    )
    for arm in SYSTEMS:
        column = COLUMN[arm]
        if arm in ("B0/mean", "B0/window_max"):
            pooling = "240點均值" if arm.endswith("/mean") else "240點最大值"
            detail = "既有 B0 FIX240/L12-P/x30 點分數；只改共同候選窗池化。"
            calibration, extra = "none", 0
        elif arm.startswith(("C10/", "C20/")):
            weight = 0.1 if arm.startswith("C10") else 0.2
            mode = (
                f"校準分數 {1-weight:.0%}/{weight:.0%} B0/rolling-max 均值"
                if arm.endswith("/mean")
                else "校準分數逐點取大；不使用 C10/C20 權重，兩個 max 臂相同"
            )
            pooling = "240點均值"
            detail = f"B0 與 trailing-60 rolling-max 分別以前綴 median/IQR 校準；{mode}。"
            calibration, extra = "training_prefix_median_IQR", 0
        elif arm == "L6/native":
            pooling = "240點均值"
            detail = "W240/S60 同次編碼的 L6 token；官方 PCW + B0 patch-NN x30。"
            calibration, extra = "single_arm; no fusion", 0
        elif arm == "W6/OM-PERM":
            pooling = "240點均值"
            detail = "與 L6/native 相同的 L6 token；15 欄 row-mean + OM-PERM Sinkhorn 欄讀出。"
            calibration, extra = "single_arm; no fusion", 0
        elif arm.startswith("B0+L6/") or arm.startswith("B0+W6/"):
            branch = "L6 native" if "+L6/" in arm else "W6 OM-PERM"
            mode = "校準後 50/50 均值融合" if arm.endswith("/mean") else "校準後逐點取大"
            pooling = "240點均值"
            detail = f"B0 + {branch}；兩支各以測試段 median/IQR 校準，{mode}。"
            calibration, extra = "test_segment_median_IQR", 0
        else:
            width, stride = (120, 30) if arm.startswith("G120") else (60, 15)
            mode = "校準後 50/50 均值融合" if arm.endswith("/mean") else "校準後逐點取大"
            pooling = "240點均值"
            detail = f"B0 + 重繪 W{width}/S{stride} 的 L12-P/x30 分支；各以前綴 median/IQR 校準，{mode}。"
            calibration, extra = "training_prefix_median_IQR", "per-series"
        rows_out.append({
            "run": RUN,
            "arm": arm,
            "review5_column": column,
            "code_sha256": (
                f"handoff.py:{sha_file(HERE / 'handoff.py')};"
                + (
                    f"run_gpu.py:{sha_file(HERE / 'run_gpu.py')};"
                    if arm.startswith(("G120", "G60")) else ""
                )
                + (
                    f"run_layers.py:{sha_file(XDIR / 'LAYER/run_layers.py')};"
                    if "L6" in arm or "W6" in arm else ""
                )
                + f"run_cpu.py:{sha_file(HERE / 'run_cpu.py')};"
                + f"xlib.py:{sha_file(XDIR / 'A/xlib.py')};"
                + f"s7_p1.py:{sha_file(Path(b0.__file__))}"
            ),
            "weights_sha256": weights_sha,
            "render_id": (
                "Agg-240x240; W120/S30" if arm.startswith("G120")
                else "Agg-240x240; W60/S15" if arm.startswith("G60")
                else "Agg-240x240; W240/S60"
            ),
            "layer": (
                "L6 block-6 residual output" if arm == "L6/native"
                else "L6 block-6 residual output; OM-PERM" if arm == "W6/OM-PERM"
                else "L6 block-6 residual output" if arm.startswith("B0+L6/")
                else "L6 block-6 residual output; OM-PERM" if arm.startswith("B0+W6/")
                else "L12-P" if arm.startswith(("B0", "C10", "C20", "G120", "G60"))
                else ""
            ),
            "forward_dtype": "FP32 encoder; FP64 offline score/pooling",
            "cache_dtype": "FP32 score cache; FP64 candidate score",
            "pcw_fit": (
                "official PCW on each branch; reused by its readout/fusions"
                if arm.startswith(("G120", "G60", "L6", "W6", "B0+L6", "B0+W6"))
                else "existing B0 point scores; no PCW refit"
            ),
            "reference_pool": (
                "uniform S7 reference_ids (max 1,500) over full W120/S30 or W60/S15"
                if arm.startswith(("G120", "G60"))
                else "uniform S7 reference_ids (max 1,500) over full W240/S60"
            ),
            "input_and_readout": detail,
            "candidate_window_pooling": pooling,
            "calibration": calibration,
            "render_or_encoder_change": int(arm.startswith(("G120", "G60"))),
            "extra_forward_views_per_1000_points_rule": (
                "actual n_views * 1000 / T" if arm.startswith(("G120", "G60"))
                else extra
            ),
            "shared_or_extra": (
                "新增細尺度圖像前向" if arm.startswith(("G120", "G60"))
                else "重用既有 B0／同窗 token；增量前向 0"
            ),
            "fixed_grid": "W240/S60; NMS=120; K=ceil(1% candidates)",
            "readout_mode": arm.rsplit("/", 1)[-1],
        })
    return rows_out


def robust_test(signal, cut):
    values = np.asarray(signal[cut:], dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values) or np.ptp(values) == 0:
        return None, None, None
    q1, median, q3 = np.quantile(values, [.25, .5, .75])
    iqr = float(q3 - q1)
    if not iqr > 0:
        return None, float(median), iqr
    return (np.asarray(signal, dtype=np.float64) - median) / iqr, float(median), iqr


def prefix_stats(signal, cut):
    values = np.asarray(signal[:cut], dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return None, None
    q1, median, q3 = np.quantile(values, [.25, .5, .75])
    return float(median), float(q3 - q1)


def layer_fusions(base, branch, cut, usable):
    z_base, base_median, base_iqr = robust_test(base, cut)
    z_branch, branch_median, branch_iqr = robust_test(branch, cut)
    fallback = not usable or z_base is None or z_branch is None
    if fallback:
        return {
            "B0+branch/mean": np.asarray(base, dtype=np.float64),
            "B0+branch/max": np.asarray(base, dtype=np.float64),
        }, {
            "fallback": "B0_branch_or_calibration_unusable",
            "b0_median": base_median, "b0_iqr": base_iqr,
            "branch_median": branch_median, "branch_iqr": branch_iqr,
        }
    return {
        "B0+branch/mean": (z_base + z_branch) / 2,
        "B0+branch/max": np.maximum(z_base, z_branch),
    }, {
        "fallback": "",
        "b0_median": base_median, "b0_iqr": base_iqr,
        "branch_median": branch_median, "branch_iqr": branch_iqr,
    }


def build_evidence(args):
    if not (HERE / "REPORT.md").is_file():
        raise ValueError("wait for the official SHORT finalizer REPORT.md before handoff")
    pool = rows(HERE / "pool_E1.csv")
    period = {r["id"]: r for r in rows(HERE / "period_E1.csv")}
    if len(pool) != 109 or len({r["id"] for r in pool}) != 109:
        raise ValueError("expected the fixed 109-row E=1 pool")
    if any(r.get("E") != "1" for r in pool):
        raise ValueError("pool contains a row outside E=1")
    groups = {r["id"]: r["group"] for r in pool}
    ids = set(groups)
    if set(period) != ids or len(set(groups.values())) != 9:
        raise ValueError("E=1 period metadata or source groups are incomplete")
    alias_rows = rows(args.review6_aliases)
    review6_lengths, aliases_by_id = review6_length_rows(
        alias_rows, args.review6_results.read_text(), ids, groups
    )
    pooling_changes = pooling_precision_rows(
        args.review6_results.read_text(), args.p0_tables.read_text()
    )
    series_rows = rows(HERE / "series_results.csv")
    event_rows = rows(HERE / "event_results.csv")
    if len(series_rows) != 109 * 9 or len({r["id"] for r in series_rows}) != 109:
        raise ValueError("CPU/GPU final results are incomplete")
    if {r["id"] for r in series_rows} != ids or any(r["E"] != "1" for r in series_rows):
        raise ValueError("CPU/GPU final results exceed or differ from the E=1 pool")
    if {r["system"] for r in series_rows} != {"B0", *cpu.CPU_ARMS, *cpu.GPU_ARMS}:
        raise ValueError("CPU/GPU results do not contain exactly the registered systems")
    expected_system_keys = {
        (sid, system)
        for sid in ids
        for system in ("B0", *cpu.CPU_ARMS, *cpu.GPU_ARMS)
    }
    if len(series_rows) != len(expected_system_keys) or {
        (r["id"], r["system"]) for r in series_rows
    } != expected_system_keys:
        raise ValueError("CPU/GPU per-series arm rows have missing or duplicate keys")
    if any(
        int(r["T"]) != int(period[r["id"]]["T"])
        or int(r["train_end"]) != int(period[r["id"]]["train_end"])
        or r["group"] != groups[r["id"]]
        for r in series_rows
    ):
        raise ValueError("CPU/GPU result metadata differs from the E=1 manifests")
    if any(r.get("E") != "1" for r in event_rows):
        raise ValueError("CPU/GPU event table contains rows outside E=1")
    gpu_stats = rows(HERE / "gpu_stats.csv")
    gpu_summary = json.loads((HERE / "gpu_summary.json").read_text())
    expected_gpu = {(sid, width) for sid in ids for width in (60, 120)}
    found_gpu = {(r["id"], int(r["W"])) for r in gpu_stats}
    if found_gpu != expected_gpu or len(gpu_stats) != 218:
        raise ValueError("GPU point outputs are incomplete or contain unexpected IDs")
    expected_gpu_systems = {(sid, name) for sid in ids for name in ("G120", "G60")}
    if {
        (r["id"], r["system"]) for r in gpu_stats
    } != expected_gpu_systems or any(
        (r["system"] == "G120") != (int(r["W"]) == 120)
        for r in gpu_stats
    ):
        raise ValueError("GPU stats have missing or mismatched arm keys")
    if gpu_summary.get("processed_series") != 109:
        raise ValueError("GPU summary does not report all 109 E=1 series")
    if (
        gpu_summary.get("n_groups") != 9
        or set(gpu_summary.get("systems", [])) != {"G60", "G120"}
    ):
        raise ValueError("GPU summary is not the complete registered E1 run")
    layer_run_path = args.layer_run
    layer_run = json.loads(layer_run_path.read_text())
    if (
        layer_run.get("n_scored") != 109
        or layer_run.get("n_groups") != 9
        or layer_run.get("n_pool") != 109
    ):
        raise ValueError("LAYER result metadata is incomplete or not E1/109/9")
    if layer_run.get("pool_csv_sha256") != sha_file(layer_run_path.parent / "pool.csv"):
        raise ValueError("LAYER run manifest pool SHA does not match its E1 pool")
    if gpu_summary.get("weights_sha256") != layer_run.get("weights_sha256"):
        raise ValueError("SHORT GPU and LAYER use different model weights")
    layer_code_checks = {
        "runner_sha256": sha_file(layer_run_path.parent / "run_layers.py"),
        "s7_readout_sha256": sha_file(Path(b0.__file__)),
        "xlib_sha256": sha_file(Path(L.__file__)),
        "w6_readout_sha256": sha_file(XDIR / "B/b_run.py"),
    }
    if any(layer_run.get(key) != value for key, value in layer_code_checks.items()):
        raise ValueError("LAYER result code fingerprints do not match the available source")
    if layer_run.get("l12_parity_failures"):
        raise ValueError("LAYER has L12/B0 parity failures; do not interpret its layer arms")
    expected_layer_systems = {
        "B0", "L4", "L6", "L8", "L10", "L12", "M5", "W6",
        *(f"{arm}/{mode}" for arm in
          ("B0+L4", "B0+L6", "B0+L8", "B0+L10", "B0+M5", "B0+W6")
          for mode in ("mean", "max")),
    }
    if set(layer_run.get("systems", [])) != expected_layer_systems:
        raise ValueError("LAYER run manifest does not contain the expected arms")
    layer_metrics = rows(layer_run_path.parent / "system_metrics.csv")
    layer_events = rows(layer_run_path.parent / "events.csv")
    cache_records = {r["id"]: r for r in layer_run.get("cache_records", [])}
    if set(cache_records) != ids or len(layer_metrics) != 109 * 20:
        raise ValueError("LAYER score-cache or per-arm output is incomplete")
    expected_layer_keys = {
        (sid, system) for sid in ids for system in expected_layer_systems
    }
    if len(layer_metrics) != len(expected_layer_keys) or {
        (r["id"], r["system"]) for r in layer_metrics
    } != expected_layer_keys:
        raise ValueError("LAYER per-series arm rows have missing or duplicate keys")
    if any(r["id"] not in ids for r in layer_metrics + layer_events):
        raise ValueError("LAYER outputs contain a series outside E=1")
    if any(
        groups[r["id"]] != r["group_id"]
        for r in layer_metrics + layer_events
    ):
        raise ValueError("LAYER result groups differ from the E1 pool")
    layer_pool = rows(layer_run_path.parent / "pool.csv")
    if (
        {r["id"] for r in layer_pool} != ids
        or any(groups[r["id"]] != r["group_id"] for r in layer_pool)
    ):
        raise ValueError("LAYER pool IDs/groups differ from the E1 SHORT manifest")

    score_metrics = {(r["id"], r["system"]): r for r in series_rows}
    base_rows = {r["id"]: r for r in pool}
    gpu_by_key = {(r["id"], r["system"]): r for r in gpu_stats}
    layer_by_key = {(r["id"], r["system"]): r for r in layer_metrics}
    cpu_event_by_key = {
        (r["id"], r["system"], int(r["event_index"])): r
        for r in event_rows
    }
    layer_event_by_key = {
        (r["id"], r["system"], int(r["event_index"])): r
        for r in layer_events
    }
    layer_root = Path(layer_run["cache_root"])
    args.large_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = args.large_dir / "C_candidates.csv.gz"
    candidate_tmp = args.large_dir / "C_candidates.csv.gz.partial"
    if candidate_path.exists() or candidate_tmp.exists():
        raise FileExistsError(candidate_path)
    candidate_fields = (
            "run", "series_sha256", "input_sha256", "group_id",
            "review5_column", "arm", "arm_status",
        "window_pooling", "candidate_index", "start", "stop", "mean_score",
        "score_used", "score_unit", "valid", "rank_before_nms",
        "rank_after_nms", "blocked_by_start", "nms_survivor", "selected",
    )
    b_table, c_events = [], []
    n_candidate_rows = 0
    group_by_sha, sha_by_id, input_sha_by_id = {}, {}, {}
    event_count_by_sha = {}
    with gzip.open(candidate_tmp, "wt", newline="", compresslevel=6) as compressed:
        writer = csv.DictWriter(compressed, fieldnames=candidate_fields, lineterminator="\n")
        writer.writeheader()
        for sid in sorted(ids):
            meta = period[sid]
            T, cut = int(meta["T"]), int(meta["train_end"])
            if int(next(r["T"] for r in pool if r["id"] == sid)) != T:
                raise ValueError(f"E=1 length mismatch for {sid}")
            series_sha = hashlib.sha256(sid.encode()).hexdigest()
            group = groups[sid]
            group_by_sha[series_sha] = group
            sha_by_id[sid] = series_sha
            raw_key = series_sha[:24]
            raw_path = args.raw / f"{raw_key}.npz"
            with np.load(raw_path, allow_pickle=False) as raw:
                if str(raw["id"].item()) != sid:
                    raise ValueError(f"raw input ID mismatch for E=1 hash={raw_key}")
                x = np.asarray(raw["x"]).reshape(-1).astype(float)
                y = np.asarray(raw["label"]).reshape(-1).astype(bool)
            if len(y) != T or len(x) != T:
                raise ValueError(f"E=1 input/label length mismatch for hash={raw_key}")
            expected_input_sha = hashlib.sha256(
                np.ascontiguousarray(x, dtype=np.float64).tobytes()
            ).hexdigest()
            alias = aliases_by_id[sid]
            if alias["input_sha256"] != expected_input_sha:
                raise ValueError(f"Review 6 raw-input SHA mismatch for {raw_key}")
            stop = T - T % STEP
            candidate_starts = np.arange(
                cut, max(cut, stop - W + 1), STEP, dtype=np.int64
            )
            event_ranges = events_from_labels(y, cut)
            if (
                len(event_ranges) != 1
                or (int(alias["a"]), int(alias["b"])) != event_ranges[0]
            ):
                raise ValueError(f"Review 6 event boundary mismatch for {raw_key}")
            if (
                int(alias["train_end"]) != cut
                or event_length_bin(event_ranges[0][1] - event_ranges[0][0])
                != event_length_bin(int(alias["b"]) - int(alias["a"]))
            ):
                raise ValueError(f"Review 6 cut/event-length mismatch for {raw_key}")
            event_count_by_sha[series_sha] = len(event_ranges)
            base = np.asarray(cpu.load_array(args.scores, sid), dtype=np.float64)
            if len(base) != T or not np.isfinite(base).all():
                raise ValueError(f"E=1 B0 score length/nonfinite mismatch for {raw_key}")
            base_path = next(
                p for p in (
                    args.scores / raw_key / "B0.npy",
                    args.scores / raw_key / "FIX240.npy",
                ) if p.is_file()
            )
            if "".join("1" if r["hit"] else "0" for r in candidate_ranks(
                base, cut, stop, event_ranges, "mean"
            )[1]) != next(r["hits"] for r in pool if r["id"] == sid):
                raise ValueError(f"B0 mean-grid hit replay mismatch for E=1 key={raw_key}")
            cpu_local = cpu.rolling_max(base)
            cpu_signals, cpu_valid = cpu.fuse_pair(
                base, cpu_local, cut, "C", {10: .1, 20: .2}
            )
            layer_record = cache_records[sid]
            input_sha_by_id[sid] = expected_input_sha
            expected_starts = np.arange(0, T - W + 1, STEP, dtype=np.int64)
            expected_starts_sha = hashlib.sha256(expected_starts.tobytes()).hexdigest()
            if int(base_rows[sid]["enc"]) != len(expected_starts):
                raise ValueError(f"E1 B0 encoded-view count mismatch for {raw_key}")
            if (
                layer_record.get("input_sha256") != expected_input_sha
                or layer_record.get("starts_sha256") != expected_starts_sha
                or layer_record.get("baseline_sha256") != sha_file(base_path)
            ):
                raise ValueError(f"LAYER input/window/B0 fingerprint mismatch for {raw_key}")
            layer_path = layer_root / layer_record["score_cache"]
            if sha_file(layer_path) != layer_record["score_cache_sha256"]:
                raise ValueError(f"LAYER score-cache SHA mismatch for {raw_key}")
            with np.load(layer_path, allow_pickle=False) as layer_cache:
                if not np.array_equal(np.asarray(layer_cache["B0"]), base.astype(np.float32)):
                    raise ValueError(f"LAYER B0 cache differs from source B0 for {raw_key}")
                l6 = np.asarray(layer_cache["L6"], dtype=np.float64)
                w6 = np.asarray(layer_cache["W6"], dtype=np.float64)
            if (
                l6.shape != (T,) or w6.shape != (T,)
                or not np.isfinite(l6).all() or not np.isfinite(w6).all()
            ):
                raise ValueError(f"L6/W6 score-cache shape or finiteness mismatch for {raw_key}")
            l6_metric = layer_by_key[(sid, "L6")]
            w6_metric = layer_by_key[(sid, "W6")]
            l6_ok = l6_metric.get("branch_usable") == "1"
            w6_ok = w6_metric.get("branch_usable") == "1"
            l6_fused, l6_cal = layer_fusions(base, l6, cut, l6_ok)
            w6_fused, w6_cal = layer_fusions(base, w6, cut, w6_ok)
            signals = {
                "B0/mean": (base, "mean", "complete", "none"),
                "B0/window_max": (base, "max", "complete", "none"),
            }
            for arm, signal in cpu_signals.items():
                signals[arm] = (
                    signal, "mean", "complete" if cpu_valid else "fallback_B0",
                    "training_prefix_median_IQR",
                )
            signals["L6/native"] = (
                l6, "mean", "complete" if l6_ok else "unusable_reference",
                "single_arm; no fusion",
            )
            signals["W6/OM-PERM"] = (
                w6, "mean", "complete" if w6_ok else "unusable_reference",
                "single_arm; no fusion",
            )
            signals["B0+L6/mean"] = (
                l6_fused["B0+branch/mean"], "mean",
                "fallback_B0" if l6_cal["fallback"] else "complete",
                "test_segment_median_IQR",
            )
            signals["B0+L6/max"] = (
                l6_fused["B0+branch/max"], "mean",
                "fallback_B0" if l6_cal["fallback"] else "complete",
                "test_segment_median_IQR",
            )
            signals["B0+W6/mean"] = (
                w6_fused["B0+branch/mean"], "mean",
                "fallback_B0" if w6_cal["fallback"] else "complete",
                "test_segment_median_IQR",
            )
            signals["B0+W6/max"] = (
                w6_fused["B0+branch/max"], "mean",
                "fallback_B0" if w6_cal["fallback"] else "complete",
                "test_segment_median_IQR",
            )
            gpu_points_by_name = {}
            for name, width in (("G120", 120), ("G60", 60)):
                points, gm = cpu.gpu_branch(args.gpu_points, sid, raw_key, name, T)
                gpu_points_by_name[name] = points
                if width <= T:
                    on, extra = L.grid(T, width, width // 4, 0)
                    expected_gpu_starts = np.union1d(on, extra)
                else:
                    expected_gpu_starts = np.empty(0, dtype=np.int64)
                if gm is None or gm.get("starts_sha256") != hashlib.sha256(
                    expected_gpu_starts.astype(np.int64, copy=False).tobytes()
                ).hexdigest():
                    raise ValueError(f"GPU render-window fingerprint mismatch for {raw_key}/{name}")
                stats_row = gpu_by_key[(sid, name)]
                if any(
                    str(stats_row[key]) != str(gm[key])
                    for key in ("points_sha256", "starts_sha256", "n_views", "usable_ref")
                ) or gm.get("weights_sha256") != gpu_summary.get("weights_sha256"):
                    raise ValueError(f"GPU stats/point provenance mismatch for {raw_key}/{name}")
                usable = points is not None and gm.get("usable_ref") == 1
                if usable:
                    fused, valid = cpu.fuse_pair(base, points, cut, name, {"": .5})
                    for arm, signal in fused.items():
                        signals[arm] = (
                            signal, "mean",
                            "complete" if valid else "fallback_B0",
                            "training_prefix_median_IQR",
                        )
                else:
                    for mode in ("mean", "max"):
                        signals[f"{name}/{mode}"] = (
                            base, "mean", "fallback_B0", "training_prefix_median_IQR",
                        )

            for arm in SYSTEMS:
                signal, pooling, status, calibration = signals[arm]
                candidates, event_trace = candidate_ranks(
                    signal, cut, stop, event_ranges, pooling
                )
                valid = int(status != "unusable_reference")
                if arm.startswith(("G120", "G60")):
                    width_stride = (120, 30) if arm.startswith("G120") else (60, 15)
                    on, extra = L.grid(T, width_stride[0], width_stride[1], 0)
                    encoded_starts = np.union1d(on, extra)
                    ref_indices = b0.reference_ids(len(on))
                    ref_starts = on[ref_indices]
                else:
                    encoded_starts = np.arange(0, T - W + 1, STEP, dtype=np.int64)
                    ref_indices = b0.reference_ids(len(encoded_starts))
                    ref_starts = encoded_starts[ref_indices]
                starts_sha = hashlib.sha256(candidate_starts.tobytes()).hexdigest()
                refs_sha = hashlib.sha256(
                    np.asarray(ref_starts, dtype=np.int64).tobytes()
                ).hexdigest()
                valid_sha = hashlib.sha256(
                    np.ascontiguousarray(np.isfinite(signal), dtype=np.uint8).tobytes()
                ).hexdigest()
                for row in candidates:
                    writer.writerow({
                        "run": RUN,
                        "series_sha256": series_sha,
                        "input_sha256": expected_input_sha,
                        "group_id": group,
                        "review5_column": COLUMN[arm],
                        "arm": arm,
                        "arm_status": status,
                        "window_pooling": pooling,
                        **row,
                        "valid": valid,
                    })
                n_candidate_rows += len(candidates)
                metric_arm = arm
                metric_row = score_metrics.get((sid, metric_arm))
                layer_system = {
                    "L6/native": "L6", "W6/OM-PERM": "W6",
                    "B0+L6/mean": "B0+L6/mean", "B0+L6/max": "B0+L6/max",
                    "B0+W6/mean": "B0+W6/mean", "B0+W6/max": "B0+W6/max",
                }.get(arm)
                if layer_system:
                    metric_row = layer_by_key[(sid, layer_system)]
                elif arm.startswith("B0/"):
                    metric_row = score_metrics[(sid, "B0")]
                if arm == "L6/native":
                    cal_info = {}
                elif arm == "W6/OM-PERM":
                    cal_info = {}
                elif arm.startswith("B0+L6/"):
                    cal_info = l6_cal
                elif arm.startswith("B0+W6/"):
                    cal_info = w6_cal
                elif arm.startswith("B0/"):
                    cal_info = {}
                else:
                    branch_name = arm.split("/", 1)[0]
                    branch = (
                        cpu_local if branch_name in ("C10", "C20")
                        else base if branch_name == "B0"
                        else None
                    )
                    if branch_name in ("G120", "G60"):
                        gm_row = gpu_by_key[(sid, branch_name)]
                        branch = gpu_points_by_name[branch_name]
                    if branch is not None:
                        bmed, biqr = prefix_stats(base, cut)
                        cmed, ciqr = prefix_stats(branch, cut)
                        cal_info = {
                            "b0_median": bmed if bmed is not None else "",
                            "b0_iqr": biqr if biqr is not None else "",
                            "branch_median": cmed if cmed is not None else "",
                            "branch_iqr": ciqr if ciqr is not None else "",
                        }
                    else:
                        cal_info = {}
                if metric_row is None:
                    raise ValueError(f"missing per-series metrics for {raw_key}/{arm}")

                event_by_index = {int(r["event_id"]): r for r in event_trace}
                official_events = event_ranges
                if arm in ("B0/mean", "B0/window_max", *cpu.CPU_ARMS,
                           "G120/mean", "G120/max", "G60/mean", "G60/max"):
                    source_arm = "B0" if arm.startswith("B0/") else arm
                    for ix, (begin, end) in enumerate(official_events, 1):
                        saved = cpu_event_by_key.get((sid, source_arm, ix))
                        if saved is not None and (
                            int(saved["start"]) != begin or int(saved["end"]) != end
                        ):
                            raise ValueError(f"stored CPU/GPU event boundary mismatch for {raw_key}/{arm}")
                        if saved is not None and arm != "B0/window_max" and int(saved["system_hit"]) != event_by_index[ix]["hit"]:
                            raise ValueError(f"candidate replay mismatch for {raw_key}/{arm}")
                elif layer_system:
                    for ix, (begin, end) in enumerate(official_events, 1):
                        saved = layer_event_by_key.get((sid, layer_system, ix))
                        if saved is not None:
                            if (
                                int(saved["event_start_test"]) + cut != begin
                                or int(saved["event_end_test"]) + cut != end
                            ):
                                raise ValueError(f"stored LAYER event boundary mismatch for {raw_key}/{arm}")
                            if int(saved["system_hit"]) != event_by_index[ix]["hit"]:
                                raise ValueError(f"LAYER candidate replay mismatch for {raw_key}/{arm}")

                for trace in event_trace:
                    event_row = {
                        "run": RUN,
                        "series_sha256": series_sha,
                        "input_sha256": expected_input_sha, "group_id": group,
                        "review5_column": COLUMN[arm], "arm": arm,
                        "arm_status": status, "valid": valid, **trace,
                    }
                    c_events.append(event_row)

                selected_rows = [r for r in candidates if r["selected"]]
                fully_normal = sum(
                    not any(r["start"] < end and r["stop"] > begin
                            for begin, end in official_events)
                    for r in selected_rows
                )
                if calibration == "training_prefix_median_IQR":
                    p99 = float(np.quantile(np.asarray(signal[:cut])[np.isfinite(signal[:cut])], .99))
                    normal_mask = ~y[cut:]
                    over = normal_mask & (np.asarray(signal[cut:], dtype=np.float64) > p99)
                    over_points = int(over.sum())
                    over_runs = int(np.sum(over & ~np.r_[False, over[:-1]]))
                    calibration_scope = "training_prefix"
                elif layer_system:
                    p99 = float(np.quantile(np.asarray(signal[cut:])[np.isfinite(signal[cut:])], .99))
                    over_points = int(metric_row.get("p99_false_points", 0))
                    over_runs = int(metric_row.get("p99_false_segments", 0))
                    calibration_scope = "test_segment"
                else:
                    p99 = float(np.quantile(np.asarray(base[:cut]), .99))
                    normal_mask = ~y[cut:]
                    over = normal_mask & (base[cut:] > p99)
                    over_points = int(over.sum())
                    over_runs = int(np.sum(over & ~np.r_[False, over[:-1]]))
                    calibration_scope = "training_prefix"
                gpu_name = arm.split("/", 1)[0] if arm.startswith(("G120", "G60")) else None
                gm_row = gpu_by_key.get((sid, gpu_name), {}) if gpu_name else {}
                metric_value = lambda key: metric_row.get(key, "") if metric_row else ""
                b_table.append({
                    "run": RUN,
                    "series_sha256": series_sha,
                    "input_sha256": expected_input_sha,
                    "group_id": group,
                    "review5_column": COLUMN[arm],
                    "arm": arm,
                    "status": status,
                    "reason": (
                        "reference or calibration branch unavailable; predeclared B0 fallback"
                        if status == "fallback_B0"
                        else "fewer than 3 legal references for a test query"
                        if status == "unusable_reference"
                        else ""
                    ),
                    "T": T, "train_end": cut, "right": stop,
                    "n_candidates": len(candidates),
                    "K": math.ceil(.01 * len(candidates)) if candidates else 0,
                    "starts_sha256": starts_sha,
                    "refs_sha256": refs_sha,
                    "valid_mask_sha256": valid_sha,
                    "reference_count": len(ref_starts),
                    "prefix_n": cut,
                    "event_count": len(event_ranges),
                    "event_hits": sum(int(r["hit"]) for r in event_trace),
                    "event_recall": (
                        sum(int(r["hit"]) for r in event_trace) / len(event_trace)
                        if event_trace else ""
                    ),
                    "AP": metric_value("AP") if "AP" in metric_row else metric_value("ap"),
                    "VUS_PR": metric_value("VUS_PR") if "VUS_PR" in metric_row else metric_value("vus_pr"),
                    "fully_normal_selected": fully_normal,
                    "selected_windows": len(selected_rows),
                    "normal_points": int((~y[cut:]).sum()),
                    "p99_scope": calibration_scope,
                    "p99_threshold": p99,
                    "p99_over_normal_points": over_points,
                    "p99_over_normal_runs": over_runs,
                    "b0_calibration_median": cal_info.get("b0_median", ""),
                    "b0_calibration_iqr": cal_info.get("b0_iqr", ""),
                    "branch_calibration_median": cal_info.get("branch_median", ""),
                    "branch_calibration_iqr": cal_info.get("branch_iqr", ""),
                    "branch_calibration_scale": (
                        1 / cal_info["branch_iqr"]
                        if cal_info.get("branch_iqr") else ""
                    ),
                    "calibration_note": calibration,
                    "n_encode": int(base_rows[sid]["enc"]) + int(gm_row.get("n_views", 0)),
                    "n_encode_extra": int(gm_row.get("n_views", 0)),
                    "n_forward_batches_extra": math.ceil(int(gm_row.get("n_views", 0)) / 32),
                    "new_image_forwards_per_1000_points": (
                        int(gm_row.get("n_views", 0)) * 1000 / T
                    ),
                    "new_forward_batches_per_1000_points": (
                        math.ceil(int(gm_row.get("n_views", 0)) / 32) * 1000 / T
                    ),
                    "encode_seconds": gm_row.get("encode_seconds", 0),
                    "readout_seconds": (
                        metric_value("readout_seconds") if layer_system
                        else float(gm_row.get("pcw_seconds", 0) or 0)
                        + float(gm_row.get("knn_seconds", 0) or 0)
                    ),
                    "l6_layer_shared_views": int(layer_record.get("n_views", 0)) if layer_system else 0,
                    "l6_layer_shared_views_per_1000_points": (
                        int(layer_record.get("n_views", 0)) * 1000 / T
                        if layer_system else 0
                    ),
                    "l6_layer_encode_seconds_shared": (
                        metric_value("encode_seconds_shared") if layer_system else 0
                    ),
                    "peak_gpu_reserved_bytes": (
                        int(gm_row.get("peak_reserved_bytes", 0)) if gpu_name
                        else int(metric_value("peak_gpu_reserved_bytes") or 0)
                        if layer_system else 0
                    ),
                    "points_score_sha256": gm_row.get("points_sha256", ""),
                    "source_score_artifact_sha256": (
                        gm_row.get("points_sha256", "") if gpu_name
                        else layer_record["score_cache_sha256"] if layer_system
                        else sha_file(base_path)
                    ),
                    "candidate_signal_f64_sha256": hashlib.sha256(
                        np.ascontiguousarray(signal, dtype=np.float64).tobytes()
                    ).hexdigest(),
                })

    # Every result is paired to the baseline that changes only the window pool.
    event_lookup = {
        (r["series_sha256"], r["event_id"], r["arm"]): r for r in c_events
    }
    expected_cpu_event_keys = {
        (sid, system, event_id)
        for sid in ids
        for system in cpu.CPU_ARMS + cpu.GPU_ARMS
        for event_id in range(1, event_count_by_sha[sha_by_id[sid]] + 1)
    }
    if len(event_rows) != len(expected_cpu_event_keys) or {
        (r["id"], r["system"], int(r["event_index"])) for r in event_rows
    } != expected_cpu_event_keys:
        raise ValueError("CPU/GPU per-event rows have missing or duplicate E1 keys")
    if any(groups[r["id"]] != r["group"] for r in event_rows):
        raise ValueError("CPU/GPU event groups differ from the E1 pool")
    expected_layer_event_keys = {
        (sid, system, event_id)
        for sid in ids
        for system in expected_layer_systems - {"B0"}
        for event_id in range(1, event_count_by_sha[sha_by_id[sid]] + 1)
    }
    if len(layer_events) != len(expected_layer_event_keys) or {
        (r["id"], r["system"], int(r["event_index"])) for r in layer_events
    } != expected_layer_event_keys:
        raise ValueError("LAYER per-event rows have missing or duplicate E1 keys")
    comparisons = [
        (arm, "B0/window_max", "review5_arm_vs_pool_max")
        for arm in SYSTEMS if arm != "B0/window_max"
    ]
    comparisons.append(("W6/OM-PERM", "L6/native", "same_L6_tokens_readout"))
    pairs = []
    for arm, baseline_arm, comparison in comparisons:
        for sid in sorted(ids):
            series_sha = sha_by_id[sid]
            n_events = event_count_by_sha[series_sha]
            for event_id in range(1, n_events + 1):
                base_row = event_lookup[(series_sha, event_id, baseline_arm)]
                arm_row = event_lookup[(series_sha, event_id, arm)]
                comparable = int(base_row["valid"]) == 1 and int(arm_row["valid"]) == 1
                base_hit, arm_hit = int(base_row["hit"]), int(arm_row["hit"])
                status = (
                    "not_comparable" if not comparable else
                    "retained" if base_hit and arm_hit else
                    "rescued" if arm_hit else
                    "lost" if base_hit else "still_missed"
                )
                pairs.append({
                    "run": RUN, "comparison": comparison, "arm": arm,
                    "baseline_arm": baseline_arm,
                    "series_sha256": series_sha, "group_id": groups[sid],
                    "input_sha256": input_sha_by_id[sid],
                    "event_id": event_id, "event_count": n_events,
                    "baseline_hit": base_hit, "arm_hit": arm_hit,
                    "status": status, "comparable": comparable,
                })

    loso = []
    for arm in SYSTEMS:
        if arm != "B0/window_max":
            loso.extend(leave_one_group_out(pairs, group_by_sha, arm))
    loso.extend(leave_one_group_out(
        pairs, group_by_sha, "W6/OM-PERM", baseline_arm="L6/native"
    ))

    os.link(candidate_tmp, candidate_path)
    candidate_tmp.unlink()
    return {
        "pool": pool, "groups": groups, "group_by_sha": group_by_sha,
        "series": b_table, "events": c_events, "pairs": pairs, "loso": loso,
        "input_aliases": alias_rows, "review6_lengths": review6_lengths,
        "pooling_changes": pooling_changes, "input_sha_by_id": input_sha_by_id,
        "review6_sources": {
            "review6_aliases.csv": args.review6_aliases,
            "review6_results.txt": args.review6_results,
            "CODEX_STAGE12_REVIEW6.md": args.review6_report,
            "P0_tables.md": args.p0_tables,
            "P0_p0_analyze.py": args.p0_analyzer,
            "PartV_run_part_v.py": args.partv_run,
            "PartV_eval_part_v.py": args.partv_eval,
            "PartV_test_eval_part_v.py": args.partv_test,
        },
        "candidate_path": candidate_path, "candidate_rows": n_candidate_rows,
        "gpu_summary": gpu_summary,
        "layer_run": layer_run, "series_rows": series_rows,
        "event_rows": event_rows, "gpu_stats": gpu_stats,
    }


def self_test():
    assert event_length_bin(1) == "1 點"
    assert event_length_bin(2) == "2–59 點"
    assert event_length_bin(59) == "2–59 點"
    assert event_length_bin(60) == "≥60 點"
    signal = np.zeros(720, dtype=float)
    signal[300:304] = 4
    signal[420:425] = 3
    cand, ev = candidate_ranks(signal, 0, 720, [(300, 304), (420, 425)])
    assert len(cand) == 9 and ev[0]["hit"] == 1 and ev[0]["K"] == 1
    assert all(r["rank_before_nms"] for r in cand)
    assert len({r["candidate_index"] for r in cand}) == len(cand)
    assert [r["start"] for r in cand if r["selected"]] == cpu.select(signal)
    max_candidates, _ = candidate_ranks(signal, 0, 720, [], "max")
    assert max_candidates[5]["score_used"] == float(signal[300:540].max())
    no_candidates, short_event = candidate_ranks(np.zeros(100), 0, 100, [(20, 24)])
    assert no_candidates == [] and len(short_event) == 1 and short_event[0]["hit"] == 0
    assert short_event[0]["event_length"] == 4
    assert short_event[0]["event_length_bin"] == "2–59 點"
    assert events_from_labels([0, 1, 1, 0, 0, 1, 0], 0) == [(1, 3), (5, 6)]
    top = np.zeros(1200)
    top[:10] = 100
    _, late_event = candidate_ranks(top, 0, len(top), [(600, 605)])
    assert late_event[0]["first_event_rank_after_nms"] > late_event[0]["K"]
    assert late_event[0]["hit"] == 0
    base = np.arange(1000, dtype=float)
    branch = base * 2 + 5
    fused, info = layer_fusions(base, branch, 200, True)
    assert not info["fallback"] and len(fused["B0+branch/mean"]) == len(base)
    fallback, info = layer_fusions(base, np.ones_like(base), 200, True)
    assert info["fallback"] and np.array_equal(fallback["B0+branch/mean"], base)
    assert prefix_stats(np.full_like(base, np.nan), 200) == (None, None)
    c_fused, _ = cpu.fuse_pair(base, branch, 200, "C", {10: .1, 20: .2})
    assert np.array_equal(c_fused["C10/max"], c_fused["C20/max"])
    assert len(definitions()) == len(SYSTEMS)
    assert all(
        {"run", "arm", "review5_column", "code_sha256", "candidate_window_pooling"}
        <= set(row)
        for row in definitions()
    )
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "SHORT"
        large = Path(tmp) / "private"
        output.mkdir()
        large.mkdir()
        sentinel = output / "handoff_index.json"
        sentinel.write_text("preserve")
        try:
            preflight_outputs(output, large)
        except FileExistsError:
            pass
        else:
            raise AssertionError("preflight accepted an existing output")
        assert sentinel.read_text() == "preserve"
    print("SHORT handoff ranking checks passed")


def markdown_report(data, artifacts):
    summaries = []
    loso_by_arm = defaultdict(list)
    for row in data["loso"]:
        if row["baseline_arm"] == "B0/window_max" and row["delta_recall_pp"] != "":
            loso_by_arm[row["arm"]].append(float(row["delta_recall_pp"]))
    for arm in SYSTEMS:
        if arm == "B0/window_max":
            continue
        all_pairs = [
            r for r in data["pairs"]
            if r["arm"] == arm and r["baseline_arm"] == "B0/window_max"
        ]
        paired = [r for r in all_pairs if r["comparable"]]
        not_comparable = len(all_pairs) - len(paired)
        if not paired:
            summaries.append(
                f"|{COLUMN[arm]}|{arm}|—|—|—|—|—|0/{not_comparable}|—|"
            )
            continue
        base_recall = group_equal_recall(
            [{"series_sha256": r["series_sha256"], "hit": r["baseline_hit"]} for r in paired],
            data["group_by_sha"],
        )
        arm_recall = group_equal_recall(
            [{"series_sha256": r["series_sha256"], "hit": r["arm_hit"]} for r in paired],
            data["group_by_sha"],
        )
        rescue = sum(r["status"] == "rescued" for r in paired)
        loss = sum(r["status"] == "lost" for r in paired)
        rescue_groups = len({r["group_id"] for r in paired if r["status"] == "rescued"})
        loss_groups = len({r["group_id"] for r in paired if r["status"] == "lost"})
        loo = loso_by_arm.get(arm, [])
        summaries.append(
            f"|{COLUMN[arm]}|{arm}|{base_recall*100:.3f}%|{arm_recall*100:.3f}%|"
            f"{(arm_recall-base_recall)*100:+.3f} pp|{rescue}/{rescue_groups}|"
            f"{loss}/{loss_groups}|{len(paired)}/{not_comparable}|"
            f"{min(loo):+.3f}…{max(loo):+.3f} pp|"
        )
    readout_pairs = [
        r for r in data["pairs"]
        if r["comparison"] == "same_L6_tokens_readout" and r["comparable"]
    ]
    if readout_pairs:
        l6_trace = {
            (r["series_sha256"], r["event_id"]): r
            for r in data["events"] if r["arm"] == "L6/native" and r["valid"]
        }
        w6_trace = {
            (r["series_sha256"], r["event_id"]): r
            for r in data["events"] if r["arm"] == "W6/OM-PERM" and r["valid"]
        }
        l6rec = group_equal_recall(list(l6_trace.values()), data["group_by_sha"])
        w6rec = group_equal_recall(list(w6_trace.values()), data["group_by_sha"])
        readout_note = (
            f"L6 native vs W6 OM-PERM used the same L6 tokens: "
            f"recall {l6rec*100:.3f}% → {w6rec*100:.3f}%; "
            f"event exchanges relative to L6: "
            f"{sum(r['status']=='rescued' for r in readout_pairs)} rescued, "
            f"{sum(r['status']=='lost' for r in readout_pairs)} lost."
        )
    else:
        readout_note = "L6/W6 same-token paired readout results were unavailable."

    review6_length_table = "\n".join(
        "|{event_length_bin}|{id_count}|{distinct_input_sha256_count}|{B0_hits}|"
        "{B0max_hits}|{L6_hits}|{W6_hits}|{B0+W6/mean_hits}|{B0+L6/mean_hits}|"
        "{any_of_21_methods_hits}|".format(**row)
        for row in data["review6_lengths"]
    )
    pooling_table = "\n".join(
        "|{scope}|{arm}|{comparisons}|{legacy_prefix_start}|{direct_start}|"
        "{selected_window_changes}|{hit_changes}|{legacy_score_spread}|".format(**row)
        for row in data["pooling_changes"]
    )
    files = "\n".join(
        f"- `{name}` — `{info['path']}`; {info['bytes']:,} bytes; SHA-256 `{info['sha256']}`"
        for name, info in artifacts["files"].items()
    )
    return f"""# SHORT｜Review 5 三分解與交接資料

## 範圍與限制

所有帶標籤輸出只使用 `pool_E1.csv` 的 109 條 E=1 序列、9 個來源組及合成自測。未讀、未計算 E=0 命中。此前置讀取曾預覽 `series.csv` 前幾列部分 E=0 命中欄的限制，仍適用；因此結果不是完全盲態、也不是未曝光驗證。

依第五次審查 §4.4，三欄分解如下：

1. **原分數只改池化：** 同一 B0 FIX240 點分數，以 240 點均值對照 240 點窗內 max；未改模型或編碼。
2. **同 token 換讀出：** W240/S60 同次輸入的 L6 token，對照官方 B0 patch 讀出（L6/native）與 OM-PERM 欄讀出（W6）。同時列出 B0+L6、B0+W6 固定 mean/max 融合。
3. **重新繪圖（細尺度）：** G120 W120/S30、G60 W60/S15；前向影像數及每千原始點數在 B 表列明。

原先預登記的 C10/C20 trailing-60 rolling-max 支路另外完整列為 CPU 對照，不硬塞進上述三類。C10/max 與 C20/max 都是同一個逐點 max、沒有使用 10%／20% 權重，屬預期重複對照。B0/window_max 是逐件配對基準。表中補回／流失為事件數／涉及來源組數；留一來源組為描述性敏感度，移除該組後在其餘組重新等權計算，不重擬合任何模型或權重。每臂×留出組的完整值見 `handoff_loso.csv`。

{readout_note}

## Review 6 補充：事件長度與輸入去重

|事件長度|E1 ID／事件數|不同輸入 SHA|B0|B0max|L6|W6|B0+W6 平均|B0+L6 平均|21 種方法至少一法命中|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{review6_length_table}

此表引用 Review 6 已核對的 E1/P0 結果；「至少一法命中」是 21 種方法的聯集，不是部署方法成績。109 個 ID 保留為逐件列；依原始輸入連續 float64 的完整 SHA-256 去重後是 78 份輸入（47 份單例、31 組雙 ID）。同一輸入的兩個 ID 可能有不同切點，因此不合併 B/C 列；交叉表見 `handoff_input_aliases.csv`，B/C/配對表均另附 `input_sha256`。

## 窗均值精度與選窗差異

SHORT handoff 本身已用 float64 逐窗直接平均；它沒有用前綴和相減，因此本臂不需要由舊 prefix 實作改選窗。Part V runner 原本使用 float64 前綴和相減，已改為逐窗 float64 直接平均；Review 6 的常數尾段合成反例中，B0 維持 600，W6 與 B0+W6 平均都由舊結果 900 改為直接平均的 600。P0 E1 的既存逐窗重播比較為 2,289 個系統×序列中 0 個入選窗清單改變、0 個命中改變。合成差異不是實際 Part V 成績錯誤證據。細項見 `handoff_pooling_precision.csv`。

## 各臂相對 B0 窗內 max

|分解欄|臂|B0 窗內 max 召回|臂召回|組等權召回差|補回/組|流失/組|可比/不可比事件|留一組差值範圍|
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(summaries)}

## 可重建資料

- **A 表**：每臂設定，`handoff_A_arms.csv`。
- **B 表**：109 序列 × 每臂結果、校準、成本，`handoff_B_series_arm.csv`。
- **C 表**：逐事件排名及第一個事件窗／第 K 窗，`handoff_C_events.csv`；全部候選窗均分、池化分數、索引、NMS 前後排名及抑制者另存為 kuo 私有工作目錄的 gzip CSV，不放 repository。
- **逐件配對**：`handoff_pairs.csv`；留一來源組表 `handoff_loso.csv`。
- **Review 6 補充**：`handoff_review6_event_lengths.csv`、109 列輸入 SHA 對照 `handoff_input_aliases.csv`、選窗精度差異 `handoff_pooling_precision.csv`。
- 檔案 SHA、位元組數、資料列數及路徑統一記於 `handoff_index.json` 和 `handoff_SHA256SUMS.txt`。

{files}

## 判讀

窗內 max 只改 B0 的候選排序與告警名單，不改點分數；因此 B0 mean/max 的 AP、VUS-PR 與點級 p99 數值相同。G120/G60 的新增視窗與編碼時間是實際細尺度前向成本；L6/W6 讀出使用同一批 W240 L6 token，不額外增加此對照內的圖像前向。所有數字限於已曝光 E1 探索池。
"""


def output_names():
    return (
        "handoff_A_arms.csv", "handoff_B_series_arm.csv",
        "handoff_C_events.csv", "handoff_pairs.csv", "handoff_loso.csv",
        "handoff_review6_event_lengths.csv", "handoff_input_aliases.csv",
        "handoff_pooling_precision.csv", "HANDOFF.md",
        "handoff_index.json", "handoff_SHA256SUMS.txt",
    )


def preflight_outputs(output_dir, large_dir, check_candidate=True):
    conflicts = [
        output_dir / name for name in output_names()
        if (output_dir / name).exists() or (output_dir / name).is_symlink()
    ]
    if check_candidate:
        candidate = large_dir / "C_candidates.csv.gz"
        partial = large_dir / "C_candidates.csv.gz.partial"
        conflicts.extend(
            path for path in (candidate, partial)
            if path.exists() or path.is_symlink()
        )
    if conflicts:
        raise FileExistsError(
            "refusing to overwrite existing handoff outputs: "
            + ", ".join(map(str, conflicts))
        )


def check_ready(args):
    required = (
        HERE / "REPORT.md", HERE / "pool_E1.csv", HERE / "period_E1.csv",
        HERE / "taxonomy_E1.csv", HERE / "series_results.csv",
        HERE / "event_results.csv", HERE / "gpu_stats.csv",
        HERE / "gpu_summary.json", args.layer_run, args.review6_aliases,
        args.review6_results, args.review6_report, args.p0_tables,
        args.p0_analyzer, args.partv_run, args.partv_eval, args.partv_test,
    )
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing read-only handoff inputs: " + ", ".join(map(str, missing)))
    if not (args.scores.is_dir() and args.raw.is_dir() and args.gpu_points.is_dir()):
        raise FileNotFoundError("missing score/raw/GPU point input directory")
    if args.large_dir.resolve().is_relative_to(args.output_dir.resolve()):
        raise ValueError("large candidate table must stay outside the repository")
    owner = args.large_dir.parent / ".short_gpu_owner"
    if not owner.is_file() or owner.read_text().strip() != "S12-X-SHORT":
        raise ValueError(f"large output directory is not the owned SHORT work area: {owner}")
    pool = rows(HERE / "pool_E1.csv")
    groups = {row["id"]: row["group"] for row in pool}
    review6_length_rows(
        rows(args.review6_aliases), args.review6_results.read_text(),
        set(groups), groups,
    )
    pooling_precision_rows(args.review6_results.read_text(), args.p0_tables.read_text())
    preflight_outputs(args.output_dir, args.large_dir)
    print("read-only handoff check passed; all output paths are absent")


def write_artifacts(data, output_dir, small_limit=5 * 2**20):
    preflight_outputs(output_dir, data["candidate_path"].parent, check_candidate=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    small = {
        "handoff_A_arms.csv": definitions(data["gpu_summary"], data["layer_run"]),
        "handoff_B_series_arm.csv": data["series"],
        "handoff_C_events.csv": data["events"],
        "handoff_pairs.csv": data["pairs"],
        "handoff_loso.csv": data["loso"],
        "handoff_review6_event_lengths.csv": data["review6_lengths"],
        "handoff_input_aliases.csv": data["input_aliases"],
        "handoff_pooling_precision.csv": data["pooling_changes"],
    }
    for name, content in small.items():
        target = output_dir / name
        if target.exists():
            raise FileExistsError(target)
        write_csv(target, content)
        if target.stat().st_size >= small_limit:
            target.unlink()
            raise ValueError(f"{name} exceeds 5 MiB; move it to kuo and keep only its index/SHA")

    c_path = data["candidate_path"]
    c_info = {
        "path": str(c_path),
        "bytes": c_path.stat().st_size,
        "sha256": sha_file(c_path),
        "rows": data["candidate_rows"],
        "format": "gzip CSV; UTF-8; exact float64 repr",
    }
    files = {}
    for name in (*small.keys(), "HANDOFF.md", "C_candidates.csv.gz"):
        if name == "C_candidates.csv.gz":
            files[name] = c_info
        elif name == "HANDOFF.md":
            continue
        else:
            path = output_dir / name
            files[name] = {
                "path": str(path.relative_to(output_dir)),
                "bytes": path.stat().st_size,
                "sha256": sha_file(path),
                "rows": len(small[name]),
            }
    source_report = output_dir / "REPORT.md"
    if source_report.stat().st_size >= small_limit:
        raise ValueError("REPORT.md exceeds 5 MiB; do not copy a large file into the repo")
    files["REPORT.md"] = {
        "path": source_report.name,
        "bytes": source_report.stat().st_size,
        "sha256": sha_file(source_report),
    }
    inputs = {
        name: {"bytes": (HERE / name).stat().st_size, "sha256": sha_file(HERE / name)}
        for name in ("pool_E1.csv", "period_E1.csv", "taxonomy_E1.csv")
    }
    inputs.update({
        name: {"bytes": path.stat().st_size, "sha256": sha_file(path)}
        for name, path in data["review6_sources"].items()
    })
    input_sha_counts = defaultdict(int)
    for value in data["input_sha_by_id"].values():
        input_sha_counts[value] += 1
    index = {
        "scope": "E=1 only; 109 IDs; 78 distinct input SHA-256; 9 source groups",
        "read_limit_disclosure": "Earlier preview of a few E=0 hit fields was not computed or used; not fully blind.",
        "input_sha_dedup": {
            "ids": len(data["input_sha_by_id"]),
            "distinct_inputs": len(input_sha_counts),
            "multiplicity": {
                "singletons": sum(count == 1 for count in input_sha_counts.values()),
                "two_id_aliases": sum(count == 2 for count in input_sha_counts.values()),
            },
            "id_level_rows_preserved": True,
            "input_weighting_rule": "for input-weighted metrics, average IDs sharing input_sha256, then average distinct inputs",
        },
        "method": {
            "W": W, "stride": STEP, "NMS_distance": NMS,
            "K": "ceil(1% * candidate windows)",
            "candidate_origin": "absolute train_end, complete windows only, end at floor(T/60)*60",
            "window_mean": "float64 direct per-window mean; no prefix-sum subtraction",
            "pool_max_arm": "B0 point scores unchanged; max over each 240-point candidate window",
            "readout_pair": "L6/native and W6/OM-PERM use same W240/S60 L6 token cache",
        },
        "event_length_bins": {
            "definitions": ["1 point", "2–59 points", ">=60 points"],
            "source": "Review 6 E1/P0 saved audit; ID counts and input SHA counts cross-checked to aliases CSV",
        },
        "pooling_precision_audit": {
            "short_handoff": "already direct float64; no prefix-sum selection change to apply",
            "part_v_synthetic": "Review 6 constant-tail/tie probe; see handoff_pooling_precision.csv",
            "p0_e1": "see handoff_pooling_precision.csv",
        },
        "inputs_E1_only": inputs,
        "files": files,
        "forward_cost": {
            "unit": "new rendered input images/views per 1000 raw series points; batch size 32",
            "fine_scale": "computed from actual GPU metadata n_views * 1000 / T",
            "first_two_columns": "incremental image views 0; reuse B0/same-window tokens",
        },
    }
    report = markdown_report(data, {"files": files})
    report_path = output_dir / "HANDOFF.md"
    with report_path.open("x") as f:
        f.write(report)
    files["HANDOFF.md"] = {
        "path": report_path.name, "bytes": report_path.stat().st_size,
        "sha256": sha_file(report_path),
    }
    index["files"] = files
    index_path = output_dir / "handoff_index.json"
    with index_path.open("x") as f:
        f.write(json.dumps(index, ensure_ascii=False, indent=2) + "\n")
    sum_path = output_dir / "handoff_SHA256SUMS.txt"
    lines = [f"{info['sha256']}  {info['path']}" for info in files.values()]
    lines.append(f"{sha_file(index_path)}  handoff_index.json")
    with sum_path.open("x") as f:
        f.write("\n".join(lines) + "\n")
    return index


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--self-test", action="store_true")
    modes.add_argument(
        "--check", action="store_true",
        help="read-only preflight; refuse to run if any output target exists",
    )
    parser.add_argument(
        "--scores", type=Path,
        default=Path.home() / "core2612/S7/out/S7_A3_G1_PILOT025_20261210/scores",
    )
    parser.add_argument(
        "--raw", type=Path,
        default=Path.home() / "core2612/S4_BENCH/data/series",
    )
    parser.add_argument(
        "--gpu-points", type=Path,
        default=Path.home() / "short_gpu_20261217/points",
    )
    parser.add_argument(
        "--layer-run", type=Path, default=XDIR / "LAYER/run.json",
    )
    parser.add_argument(
        "--large-dir", type=Path,
        default=Path.home() / "short_gpu_20261217/handoff",
    )
    parser.add_argument("--output-dir", type=Path, default=HERE)
    review_dir = STAGE12 / "reviews"
    partv_dir = STAGE12 / "S12_FUSE/V"
    p0_dir = XDIR / "P0"
    parser.add_argument("--review6-aliases", type=Path, default=review_dir / "pr123_review6_aliases.csv")
    parser.add_argument("--review6-results", type=Path, default=review_dir / "pr123_review6_results.txt")
    parser.add_argument("--review6-report", type=Path, default=review_dir / "CODEX_STAGE12_REVIEW6.md")
    parser.add_argument("--p0-tables", type=Path, default=p0_dir / "tables.md")
    parser.add_argument("--p0-analyzer", type=Path, default=p0_dir / "p0_analyze.py")
    parser.add_argument("--partv-run", type=Path, default=partv_dir / "run_part_v.py")
    parser.add_argument("--partv-eval", type=Path, default=partv_dir / "eval_part_v.py")
    parser.add_argument("--partv-test", type=Path, default=partv_dir / "test_eval_part_v.py")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.check:
        check_ready(args)
        return
    check_ready(args)
    data = build_evidence(args)
    index = write_artifacts(data, args.output_dir)
    print(json.dumps({
        "series": 109,
        "distinct_inputs": 78,
        "source_groups": 9,
        "candidate_rows": data["candidate_rows"],
        "candidate_file": index["files"]["C_candidates.csv.gz"],
        "event_length_table": str(args.output_dir / "handoff_review6_event_lengths.csv"),
        "input_aliases": str(args.output_dir / "handoff_input_aliases.csv"),
        "pooling_precision": str(args.output_dir / "handoff_pooling_precision.csv"),
        "report": str(args.output_dir / "HANDOFF.md"),
        "index": str(args.output_dir / "handoff_index.json"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
