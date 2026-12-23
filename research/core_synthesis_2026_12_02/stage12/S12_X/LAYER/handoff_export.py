#!/usr/bin/env python3
"""Export the completed E1 LAYER run in the PR #123 P0 handoff format.

Large candidate arrays and per-window records stay in kuo's home directory.
The repository receives only the resulting index/SHA manifest and this exporter.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

BASE_ARMS = ("B0", "L4", "L6", "L8", "L10", "L12", "M5", "W6")
FUSIONS = {
    **{f"B0+L{k}": f"L{k}" for k in (4, 6, 8, 10)},
    "B0+M5": "M5",
    "B0+W6": "W6",
}
SYSTEMS = BASE_ARMS + tuple(
    f"{arm}/{mode}" for arm in FUSIONS for mode in ("mean", "max")
)
WINDOW, STEP, NMS_DISTANCE, MAX_REFS = 240, 60, 120, 1500


def candidate_score_unit(arm):
    if arm == "B0_window_max":
        return "window max of official aligned B0 point anomaly score"
    if arm == "W6":
        return "window mean of official aligned L6 OM-PERM point anomaly score"
    if arm in FUSIONS:
        return "window mean of pointwise test-segment median/IQR calibrated fusion"
    if arm.rsplit("/", 1)[0] in FUSIONS:
        return f"window mean of pointwise test-segment calibrated {arm.rsplit('/', 1)[1]} fusion"
    return "window mean of official aligned PCW x30 point anomaly score"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def series_key(series_id):
    return hashlib.sha256(series_id.encode("utf-8")).hexdigest()


def starts_for(length):
    return np.arange(0, int(length) - WINDOW + 1, STEP, dtype=np.int64)


def reference_ids(n_views):
    if n_views < 1:
        return np.empty(0, dtype=np.int64)
    if n_views <= MAX_REFS:
        return np.arange(n_views, dtype=np.int64)
    return np.unique(np.linspace(0, n_views - 1, MAX_REFS, dtype=np.int64))


def robust_test_segment(signal, cut):
    values = np.asarray(signal[cut:], dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values) or np.ptp(values) == 0:
        return None, {"n": len(values), "reason": "constant_or_empty"}
    q25, median, q75 = np.quantile(values, (0.25, 0.5, 0.75))
    iqr = float(q75 - q25)
    if iqr == 0:
        return None, {"n": len(values), "reason": "zero_iqr"}
    return (np.asarray(signal, dtype=np.float64) - median) / iqr, {
        "n": len(values),
        "median": float(median),
        "iqr": iqr,
        "scale": iqr,
        "p99": float(np.quantile(values, 0.99)),
        "reason": "ok",
    }


def point_systems(scores, cut, usable):
    points = {arm: np.asarray(scores[arm], dtype=np.float64) for arm in BASE_ARMS}
    calibrated, metadata = {}, {}
    for name, branch in FUSIONS.items():
        base_z, base_meta = robust_test_segment(points["B0"], cut)
        branch_z, branch_meta = robust_test_segment(points[branch], cut)
        if not usable.get(branch, False) or base_z is None or branch_z is None:
            calibrated[name + "/mean"] = points["B0"].copy()
            calibrated[name + "/max"] = points["B0"].copy()
            fallback = "B0"
        else:
            calibrated[name + "/mean"] = (base_z + branch_z) / 2
            calibrated[name + "/max"] = np.maximum(base_z, branch_z)
            fallback = ""
        metadata[name] = {
            "b0": base_meta,
            "second": branch_meta,
            "fallback": fallback,
        }
    return {**points, **calibrated}, metadata


def candidate_means(signal, cut, right):
    stop = int(right) - int(cut)
    if stop < WINDOW:
        return np.empty(0, dtype=np.float64)
    values = np.asarray(signal[cut:cut + stop], dtype=np.float64)
    return np.lib.stride_tricks.sliding_window_view(values, WINDOW)[::STEP].mean(axis=1)


def candidate_maxima(signal, cut, right):
    stop = int(right) - int(cut)
    if stop < WINDOW:
        return np.empty(0, dtype=np.float64)
    values = np.asarray(signal[cut:cut + stop], dtype=np.float64)
    return np.lib.stride_tricks.sliding_window_view(values, WINDOW)[::STEP].max(axis=1)


def rank_nms(scores, starts, budget, nms_distance=NMS_DISTANCE):
    """Return full pre-NMS order, all NMS survivors, first blocker and top-K."""
    scores = np.asarray(scores, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.int64)
    order = np.lexsort((starts, -scores))
    rank_before = np.empty(len(order), dtype=np.int64)
    rank_before[order] = np.arange(1, len(order) + 1)
    keep_rank = np.zeros(len(order), dtype=np.int64)
    blocked_by = np.full(len(order), -1, dtype=np.int64)
    kept = []
    for candidate in order:
        blockers = [
            other for other in (candidate - 1, candidate + 1)
            if 0 <= other < len(starts)
            and keep_rank[other] > 0
            and abs(int(starts[candidate]) - int(starts[other])) < nms_distance
        ]
        if blockers:
            blocker = min(blockers, key=lambda i: keep_rank[i])
            blocked_by[candidate] = starts[blocker]
            continue
        kept.append(int(candidate))
        keep_rank[candidate] = len(kept)
    selected = np.zeros(len(scores), dtype=bool)
    selected[kept[:budget]] = True
    return order, rank_before, keep_rank, blocked_by, selected


def events_from_labels(labels, offset):
    labels = np.asarray(labels, dtype=bool).reshape(-1)
    edges = np.diff(np.r_[False, labels, False].astype(np.int8))
    return [
        (int(offset + a), int(offset + b))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    ]


def candidate_hits(starts, selected, events):
    starts = np.asarray(starts, dtype=np.int64)[np.asarray(selected, dtype=bool)]
    if not events:
        return np.zeros(0, dtype=bool)
    edges = np.asarray(events, dtype=np.int64)
    return (
        (starts[:, None] < edges[None, :, 1])
        & (starts[:, None] + WINDOW > edges[None, :, 0])
    ).any(axis=0)


def arm_settings(run):
    run_id = run["version"] + "-" + str(run.get("runner_sha256", ""))[:12]
    render_id = (
        "Agg 240x240; whole-series preprocess; lw1; marker * .1; "
        "x=[s,s+W-1]; W240/S60"
    )
    rows = []
    for arm in BASE_ARMS:
        if arm == "B0":
            layer, hook, ln_post, readout = (
                "12", "S7 stored B0 points (no new hook)", "yes; encoder-returned patch P",
                "official B0 PCW patch NN x30",
            )
            fit = "pre-existing S7 fit; full W240 encoding reference geometry"
            refs = "S7 reference_ids(n_views), max 1500; legal |start_q-start_r|>=240"
        elif arm == "W6":
            layer, hook, ln_post, readout = (
                "6", "model.model.visual.transformer.resblocks[5]", "no; raw residual stream",
                "L6 row-mean columns + OM-PERM Sinkhorn (epsilon=.05×matrix median, 50 iterations)",
            )
            fit = "independent official PCW fit over all W240 views of this series"
            refs = "same S7 reference_ids and legal W240 geometry as L6"
        elif arm == "M5":
            layer, hook, ln_post, readout = (
                "4,6,8,10,12", "resblocks[3,5,7,9] outputs + encoder return[2]",
                "L4-L10 no; L12 yes", "official B0 patch NN x30 on elementwise five-layer token mean",
            )
            fit = "independent official PCW fit over all W240 views after FP32 token mean"
            refs = "S7 reference_ids(n_views), max 1500; legal |start_q-start_r|>=240"
        elif arm == "L12":
            layer, hook, ln_post, readout = (
                "12", "encode_image(...)[2]", "yes; OpenCLIP ln_post applied",
                "official B0 patch NN x30",
            )
            fit = "independent official PCW fit over all W240 views"
            refs = "S7 reference_ids(n_views), max 1500; legal |start_q-start_r|>=240"
        else:
            block = int(arm[1:])
            layer, hook, ln_post, readout = (
                str(block), f"model.model.visual.transformer.resblocks[{block - 1}]",
                "no; raw residual stream", "official B0 patch NN x30",
            )
            fit = "independent official PCW fit over all W240 views"
            refs = "S7 reference_ids(n_views), max 1500; legal |start_q-start_r|>=240"
        if arm == "B0":
            pooling = "stored S7 patch NN top-30%; official point stitching/alignment"
        elif arm == "W6":
            pooling = "15x15 patch features row-mean into 15 columns; OM-PERM selected column costs"
        elif arm == "M5":
            pooling = "elementwise FP32 token mean before independently fitted PCW; official point stitching"
        else:
            pooling = "15x15 patch NN top-30%; official point stitching/alignment"
        rows.append({
            "run": run_id, "arm": arm, "code_sha": run["runner_sha256"],
            "s7_readout_sha256": run.get("s7_readout_sha256", ""),
            "s4_harness_sha256": run.get("s4_harness_sha256", ""),
            "encoder_loader_sha256": run.get("encoder_loader_sha256", ""),
            "xlib_sha256": run.get("xlib_sha256", ""),
            "w6_readout_sha256": run.get("w6_readout_sha256", ""),
            "weights_sha256": run["weights_sha256"], "render_id": render_id,
            "model": run.get("source_encoder", ""),
            "layer": layer, "hook": hook, "ln_post": ln_post, "drop_cls": "yes",
            "forward_dtype": "FP32", "cache_dtype": "point scores FP32; candidate means FP64",
            "pcw_fit": fit, "reference_pool": refs, "readout": readout,
            "pool": pooling,
            "calibration": "none (single branch); fusion baseline and branch each test-segment median/IQR",
            "mode": "single", "extra_forwards": 0,
            "W": WINDOW, "S": STEP, "batch_size": 32, "max_references": MAX_REFS,
            "input_preprocess": "pinned S4 whole-series preprocessing; 240x240 Agg render",
            "seed": "none set; no stochastic sampling; reference indices deterministic",
            "python": run.get("python", "").splitlines()[0] if run.get("python") else "",
            "numpy": run.get("numpy", ""),
            "tf32": "OpenCLIP forward default; S7 kNN explicitly allow_tf32=False",
            "torch": run.get("torch", ""), "cuda_device": run.get("cuda_device", ""),
            "memory_fraction_outer": run.get("cuda_fraction", ""),
            "memory_fraction_effective": 0.08,
        })
    for fusion, branch in FUSIONS.items():
        for mode in ("mean", "max"):
            branch_layer = {
                "L4": "4", "L6": "6", "L8": "8", "L10": "10",
                "M5": "4,6,8,10,12", "W6": "6",
            }[branch]
            branch_ln = {
                "L4": "no; raw residual stream", "L6": "no; raw residual stream",
                "L8": "no; raw residual stream", "L10": "no; raw residual stream",
                "M5": "L4-L10 no; L12 yes", "W6": "no; raw residual stream",
            }[branch]
            rows.append({
                "run": run_id, "arm": fusion + "/" + mode,
                "code_sha": run["runner_sha256"], "weights_sha256": run["weights_sha256"],
                "s7_readout_sha256": run.get("s7_readout_sha256", ""),
                "s4_harness_sha256": run.get("s4_harness_sha256", ""),
                "encoder_loader_sha256": run.get("encoder_loader_sha256", ""),
                "xlib_sha256": run.get("xlib_sha256", ""),
                "w6_readout_sha256": run.get("w6_readout_sha256", ""),
                "render_id": render_id, "layer": f"12+{branch_layer}",
                "model": run.get("source_encoder", ""),
                "hook": f"B0 stored S7 points + shared-forward {branch} output",
                "ln_post": f"B0 yes; second branch {branch_ln}",
                "drop_cls": "yes", "forward_dtype": "FP32",
                "cache_dtype": "point scores FP32; candidate means FP64",
                "pcw_fit": "B0 existing fit; branch independently fit over all W240 views",
                "reference_pool": "same S7 reference IDs; branch-specific legal ref mask",
                "readout": "pointwise robust-calibrated B0 + branch",
                "pool": f"pointwise robust-calibrated B0 {mode} {branch} before candidate mean",
                "calibration": "each branch separately median/IQR on full test segment; unavailable branch -> B0",
                "mode": mode, "extra_forwards": 0, "W": WINDOW, "S": STEP,
                "batch_size": 32, "max_references": MAX_REFS,
                "input_preprocess": "pinned S4 whole-series preprocessing; 240x240 Agg render",
                "seed": "none set; no stochastic sampling; reference indices deterministic",
                "python": run.get("python", "").splitlines()[0] if run.get("python") else "",
                "numpy": run.get("numpy", ""),
                "tf32": "OpenCLIP forward default; S7 kNN explicitly allow_tf32=False",
                "torch": run.get("torch", ""), "cuda_device": run.get("cuda_device", ""),
                "memory_fraction_outer": run.get("cuda_fraction", ""),
                "memory_fraction_effective": 0.08,
            })
    return rows


def _quantile_summary(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0, "median": "", "iqr": "", "p99": ""}
    q25, median, q75 = np.quantile(values, (0.25, 0.5, 0.75))
    return {
        "n": len(values), "median": float(median),
        "iqr": float(q75 - q25), "p99": float(np.quantile(values, 0.99)),
    }


def _write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _load_series(data_dir, series_id):
    path = Path(data_dir) / (series_key(series_id)[:24] + ".npz")
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["id"].item()) != series_id:
            raise ValueError(f"series key collision or wrong source file: {series_id}")
        return archive["x"].reshape(-1), archive["label"].reshape(-1)


def _read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def _write_gzip_csv(path, fieldnames):
    stream = gzip.open(path, "wt", newline="", encoding="utf-8", compresslevel=6)
    writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    return stream, writer


def requested_comparators(arm):
    comparators = ["B0_window_max"]
    if arm not in ("L12", "W6"):
        comparators.append("L12")
    if arm != "W6":
        comparators.append("W6")
    return comparators


def export(layer_dir, cache_dir, data_dir, out_dir, exit_status=None, repo_index_path=None):
    layer_dir, cache_dir, out_dir = map(Path, (layer_dir, cache_dir, out_dir))
    run_path = layer_dir / "run.json"
    if not run_path.is_file():
        raise FileNotFoundError(f"completed run metadata is missing: {run_path}")
    if exit_status is not None and Path(exit_status).read_text().strip() != "0":
        raise RuntimeError("LAYER runner exit status is not zero")
    run = json.loads(run_path.read_text())
    pool = _read_csv(layer_dir / "pool.csv")
    if (
        len(pool) != 109
        or len({r["id"] for r in pool}) != 109
        or len({r["group_id"] for r in pool}) != 9
        or run.get("n_pool") != 109
        or run.get("n_groups") != 9
    ):
        raise ValueError("handoff requires the frozen 109-series / 9-group E1 pool")
    pool_by_id = {r["id"]: r for r in pool}
    if run.get("pool_csv_sha256") != sha256_file(layer_dir / "pool.csv"):
        raise ValueError("run.json pool SHA differs from the frozen E1 allowlist")
    if run.get("n_scored") != 109 or len(run.get("cache_records", [])) != 109:
        raise ValueError("LAYER run is incomplete; refuse to export a partial handoff")
    pool_ids = {r["id"] for r in pool}
    metric_rows = _read_csv(layer_dir / "system_metrics.csv")
    expected_metric_keys = {(sid, arm) for sid in pool_ids for arm in SYSTEMS}
    metric_keys = {(r["id"], r["system"]) for r in metric_rows}
    if len(metric_rows) != len(expected_metric_keys) or metric_keys != expected_metric_keys:
        raise ValueError("system_metrics.csv is not a complete, unique E1 series × arm grid")
    metrics = {(r["id"], r["system"]): r for r in metric_rows}
    event_csv = _read_csv(layer_dir / "events.csv")
    if any(r["id"] not in pool_ids for r in event_csv):
        raise ValueError("events.csv contains an ID outside the E1-only pool")
    old_hits = {
        (r["id"], r["system"], int(r["event_index"]) - 1): bool(int(r["system_hit"]))
        for r in event_csv
    }
    expected_event_keys = {
        (sid, arm, event_index)
        for sid in pool_ids
        for arm in SYSTEMS if arm != "B0"
        for event_index in range(int(metrics[(sid, "B0")]["n_events"]))
    }
    if len(event_csv) != len(expected_event_keys) or set(old_hits) != expected_event_keys:
        raise ValueError("events.csv is not a complete, unique E1 event × arm grid")
    old_bounds = {}
    for event in event_csv:
        key = (event["id"], int(event["event_index"]) - 1)
        cut = int(pool_by_id[event["id"]]["train_end"])
        bounds = (
            cut + int(event["event_start_test"]),
            cut + int(event["event_end_test"]),
        )
        if key in old_bounds and old_bounds[key] != bounds:
            raise ValueError(f"event boundaries disagree across arms: {key}")
        old_bounds[key] = bounds
    cache_record_by_id = {r["id"]: r for r in run["cache_records"]}
    if len(cache_record_by_id) != 109 or set(cache_record_by_id) != pool_ids:
        raise ValueError("run.json cache records are not a unique E1-only series list")

    out_dir.mkdir(parents=True, exist_ok=True)
    a_rows = arm_settings(run)
    _write_csv(out_dir / "A_arms.csv", a_rows)
    b_rows = []
    group_pairs = defaultdict(list)
    binary_path = out_dir / "candidate_scores.f64le.bin"
    candidate_path = out_dir / "candidate_records.csv.gz"
    event_path = out_dir / "event_candidates.csv.gz"
    candidate_fields = (
        "run", "series_sha256", "arm", "start", "stop", "score",
        "score_unit", "valid", "rank_before_nms", "rank_after_nms",
        "blocked_by_start", "selected",
    )
    event_fields = (
        "run", "series_sha256", "group_id", "arm", "event_id", "event_start",
        "event_stop", "hit", "first_event_rank", "first_event_window",
        "best_event_rank_before_nms", "best_event_window_before_nms",
        "first_event_rank_after_nms", "first_event_window_after_nms",
        "kth_window", "kth_score",
    )
    pair_event_fields = (
        "run", "series_sha256", "group_id", "arm", "comparator", "event_id",
        "event_start", "event_stop", "arm_hit", "comparator_hit", "status",
    )
    pair_event_stream = gzip.open(
        out_dir / "paired_event_details.csv.gz", "wt", newline="",
        encoding="utf-8", compresslevel=6,
    )
    pair_event_writer = csv.DictWriter(
        pair_event_stream, fieldnames=pair_event_fields, lineterminator="\n"
    )
    pair_event_writer.writeheader()
    candidate_stream, candidate_writer = _write_gzip_csv(candidate_path, candidate_fields)
    event_stream, event_writer = _write_gzip_csv(event_path, event_fields)
    binary_offset = 0
    score_index = []
    run_id = run["version"] + "-" + str(run.get("runner_sha256", ""))[:12]

    try:
        with binary_path.open("wb") as binary:
            for row in pool:
                sid, group = row["id"], row["group_id"]
                sid_hash = series_key(sid)
                cut, length = int(row["train_end"]), int(row["T"])
                right = length // STEP * STEP
                encode_starts = starts_for(length)
                eval_starts = (
                    cut + np.arange(0, max(0, right - cut - WINDOW + 1), STEP, dtype=np.int64)
                    if right - cut >= WINDOW else np.empty(0, dtype=np.int64)
                )
                # The stop-based construction above excludes no final full window:
                # its start is <= right-WINDOW.
                n_views = len(encode_starts)
                refs = reference_ids(n_views)
                ref_starts = encode_starts[refs]
                query_test = encode_starts + WINDOW > cut
                encoded_test_starts = encode_starts[query_test]
                encoded_legal_counts = (
                    np.abs(ref_starts[None, :] - encoded_test_starts[:, None]) >= WINDOW
                ).sum(1)
                valid_mask = encoded_legal_counts >= 3
                starts_hash = sha256_bytes(np.ascontiguousarray(eval_starts, dtype="<i8").tobytes())
                refs_hash = sha256_bytes(np.ascontiguousarray(refs, dtype="<i8").tobytes())
                ref_starts_hash = sha256_bytes(np.ascontiguousarray(ref_starts, dtype="<i8").tobytes())
                valid_hash = sha256_bytes(np.ascontiguousarray(valid_mask, dtype=np.uint8).tobytes())

                data_path = cache_dir / f"{hashlib.sha256(sid.encode()).hexdigest()[:24]}.npz"
                meta_path = data_path.with_suffix(".json")
                if not data_path.is_file() or not meta_path.is_file():
                    raise FileNotFoundError(f"missing completed score cache: {sid_hash}")
                meta = json.loads(meta_path.read_text())
                fingerprint = meta.get("fingerprint", {})
                expected_fingerprint = {
                    "version": run.get("version"),
                    "id": sid,
                    "W": WINDOW,
                    "encoder": run.get("source_encoder"),
                    "weights_sha256": run.get("weights_sha256"),
                    "runner_sha256": run.get("runner_sha256"),
                    "s7_readout_sha256": run.get("s7_readout_sha256"),
                    "s4_harness_sha256": run.get("s4_harness_sha256"),
                    "encoder_loader_sha256": run.get("encoder_loader_sha256"),
                    "xlib_sha256": run.get("xlib_sha256"),
                    "a_run_contract_sha256": run.get("a_run_contract_sha256"),
                    "w6_readout_sha256": run.get("w6_readout_sha256"),
                    "layers": list(run.get("layers", ())),
                    "dtype": run.get("dtype"),
                    "token_shape_per_view": [225, 896],
                    "render": "Agg 240x240; whole-series preprocess; lw1; marker * .1; x=[s,s+W-1]",
                    "batch_size": 32,
                }
                if (
                    fingerprint.get("id") != sid
                    or fingerprint.get("version") != run.get("version")
                    or fingerprint.get("runner_sha256") != run.get("runner_sha256")
                    or fingerprint.get("weights_sha256") != run.get("weights_sha256")
                    or fingerprint.get("W") != WINDOW
                    or fingerprint.get("dtype") != "float32"
                    or any(fingerprint.get(key) != value for key, value in expected_fingerprint.items())
                ):
                    raise ValueError(f"cache fingerprint mismatch for {sid_hash}")
                with np.load(data_path, allow_pickle=False) as archive:
                    if set(archive.files) != set(BASE_ARMS):
                        raise ValueError(f"unexpected cache arms for {sid_hash}")
                    raw_scores = {arm: archive[arm].copy() for arm in BASE_ARMS}
                if any(
                    values.shape != (length,)
                    or values.dtype != np.float32
                    or not np.isfinite(values).all()
                    for values in raw_scores.values()
                ):
                    raise ValueError(f"invalid cached point scores for {sid_hash}")
                if meta.get("scores_sha256") != sha256_file(data_path):
                    raise ValueError(f"score-cache SHA mismatch for {sid_hash}")
                if meta.get("baseline_sha256") != cache_record_by_id[sid][
                    "baseline_sha256"
                ]:
                    raise ValueError(f"B0 source SHA mismatch for {sid_hash}")
                if not np.array_equal(raw_scores["B0"], raw_scores["L12"]) and bool(
                    meta["timing_seconds"]["L12"].get("parity_ok")
                ):
                    raise ValueError(f"L12/B0 parity metadata failed for {sid_hash}")
                l12_error = float(np.max(np.abs(raw_scores["B0"] - raw_scores["L12"])))
                l12_meta = meta["timing_seconds"]["L12"]
                if (
                    not np.isclose(l12_error, float(l12_meta["b0_store_max_abs"]), rtol=0, atol=0)
                    or bool(l12_meta["parity_ok"]) != bool(cache_record_by_id[sid]["l12_parity_ok"])
                    or not np.isclose(
                        l12_error, float(cache_record_by_id[sid]["l12_b0_max_abs"]),
                        rtol=0, atol=0,
                    )
                ):
                    raise ValueError(f"L12 parity record mismatch: {sid_hash}")
                source_x, labels = _load_series(data_dir, sid)
                if len(source_x) != length or len(labels) != length:
                    raise ValueError(f"source series length mismatch for {sid_hash}")
                input_digest = sha256_bytes(
                    np.ascontiguousarray(source_x, dtype=np.float64).tobytes()
                )
                if meta["fingerprint"].get("input_sha256") != input_digest:
                    raise ValueError(f"input SHA mismatch for {sid_hash}")
                if sha256_bytes(encode_starts.tobytes()) != meta["fingerprint"].get(
                    "starts_sha256"
                ):
                    raise ValueError(f"encoded starts SHA mismatch for {sid_hash}")

                timing = meta["timing_seconds"]
                n_invalid_encoded_test = int(np.sum(~valid_mask))
                for arm in ("L4", "L6", "L8", "L10", "M5"):
                    arm_timing = timing[arm]
                    if (
                        int(arm_timing["legal_test_lt3"]) != n_invalid_encoded_test
                        or bool(arm_timing["usable_ref"]) != (n_invalid_encoded_test == 0)
                    ):
                        raise ValueError(f"reference valid-mask mismatch: {sid_hash}/{arm}")
                branch_usable = {
                    arm: bool(timing.get(arm, {}).get("usable_ref", False))
                    for arm in ("L4", "L6", "L8", "L10", "M5")
                }
                branch_usable["W6"] = branch_usable["L6"]
                branch_usable["L12"] = bool(timing.get("L12", {}).get("parity_ok", False))
                branch_usable["B0"] = True
                systems, calibration = point_systems(raw_scores, cut, branch_usable)
                recorded_calibration = cache_record_by_id[sid].get("calibration", {})
                for name, values in calibration.items():
                    recorded = recorded_calibration.get(name)
                    if not recorded or recorded.get("fallback", "") != values["fallback"]:
                        raise ValueError(f"fusion fallback metadata mismatch: {sid_hash}/{name}")
                    for side, key in (("b0", "b0"), ("second", "second")):
                        actual, expected = values[key], recorded.get(side, {})
                        for stat in ("median", "iqr"):
                            if stat in actual and not np.isclose(
                                actual[stat], float(expected.get(stat, float("nan"))),
                                rtol=1e-12, atol=1e-12,
                            ):
                                raise ValueError(
                                    f"fusion calibration mismatch: {sid_hash}/{name}/{side}/{stat}"
                                )
                events = events_from_labels(labels[cut:], cut)
                if len(events) != int(metrics[(sid, "B0")]["n_events"]):
                    raise ValueError(f"event count mismatch against run metrics: {sid_hash}")
                if any(old_bounds.get((sid, i)) != bounds for i, bounds in enumerate(events)):
                    raise ValueError(f"event boundaries differ from existing results: {sid_hash}")

                arm_candidate = {}
                arm_selected = {}
                arm_valid = {}
                arm_stats = {}
                for arm in SYSTEMS:
                    signal = systems[arm]
                    means = candidate_means(signal, cut, right)
                    if len(means) != len(eval_starts):
                        raise AssertionError(f"candidate count mismatch: {sid_hash}/{arm}")
                    n_eval = len(means)
                    budget = math.ceil(n_eval / 100)
                    order, before, after, blocked, selected = rank_nms(means, eval_starts, budget)
                    recorded_k = int(metrics[(sid, arm)]["selected_windows"])
                    if int(selected.sum()) != recorded_k:
                        raise ValueError(f"selected K mismatch: {sid_hash}/{arm}")
                    if arm == "B0":
                        valid = np.ones(n_eval, dtype=bool)
                    elif arm.rsplit("/", 1)[0] in FUSIONS:
                        valid = np.ones(n_eval, dtype=bool)  # unavailable branch falls back to B0
                    elif arm == "L12":
                        valid = np.full(n_eval, branch_usable["L12"], dtype=bool)
                    elif arm == "W6":
                        valid = np.full(n_eval, branch_usable["L6"], dtype=bool)
                    else:
                        valid = np.full(n_eval, branch_usable[arm], dtype=bool)
                    arm_candidate[arm] = means
                    arm_selected[arm] = selected
                    arm_valid[arm] = valid
                    arm_stats[arm] = (order, before, after, blocked, budget)

                max_means = candidate_maxima(systems["B0"], cut, right)
                max_budget = math.ceil(len(max_means) / 100)
                max_nms = rank_nms(max_means, eval_starts, max_budget)
                arm_candidate["B0_window_max"] = max_means
                arm_selected["B0_window_max"] = max_nms[4]
                arm_valid["B0_window_max"] = np.ones(len(max_means), dtype=bool)
                arm_stats["B0_window_max"] = (*max_nms[:4], max_budget)

                for arm, means in arm_candidate.items():
                    data = np.ascontiguousarray(means, dtype="<f8").tobytes()
                    binary.write(data)
                    score_index.append({
                        "series_sha256": sid_hash, "arm": arm,
                        "offset_bytes": binary_offset, "length_bytes": len(data),
                        "n": len(means), "dtype": "<f8", "shape": [len(means)],
                        "score_sha256": sha256_bytes(data), "starts_sha256": starts_hash,
                        "score_unit": candidate_score_unit(arm),
                        "first_start": int(eval_starts[0]) if len(eval_starts) else "",
                        "step": STEP, "window": WINDOW,
                    })
                    binary_offset += len(data)
                    order, before, after, blocked, budget = arm_stats[arm]
                    candidate_writer.writerows({
                        "run": run_id, "series_sha256": sid_hash, "arm": arm,
                        "start": int(eval_starts[i]), "stop": int(eval_starts[i] + WINDOW),
                        "score": float(means[i]), "score_unit": candidate_score_unit(arm),
                        "valid": int(arm_valid[arm][i]),
                        "rank_before_nms": int(before[i]),
                        "rank_after_nms": int(after[i]) if after[i] else "",
                        "blocked_by_start": int(blocked[i]) if blocked[i] >= 0 else "",
                        "selected": int(arm_selected[arm][i]),
                    } for i in range(len(means)))

                    hits = candidate_hits(eval_starts, arm_selected[arm], events)
                    kth_candidates = (
                        np.flatnonzero(after == budget) if budget else np.empty(0, dtype=int)
                    )
                    kth_start = int(eval_starts[kth_candidates[0]]) if len(kth_candidates) else ""
                    kth_score = float(means[kth_candidates[0]]) if len(kth_candidates) else ""
                    for event_index, (event_start, event_stop) in enumerate(events):
                        overlap = (
                            (eval_starts < event_stop)
                            & (eval_starts + WINDOW > event_start)
                        )
                        overlap_ids = np.flatnonzero(overlap)
                        best_before_id = (
                            int(overlap_ids[np.argmin(before[overlap_ids])])
                            if len(overlap_ids) else None
                        )
                        survivor_ids = overlap_ids[after[overlap_ids] > 0] if len(overlap_ids) else np.empty(0, dtype=int)
                        first_survivor = (
                            int(survivor_ids[np.argmin(after[survivor_ids])])
                            if len(survivor_ids) else None
                        )
                        event_writer.writerow({
                            "run": run_id, "series_sha256": sid_hash,
                            "group_id": group, "arm": arm, "event_id": event_index + 1,
                            "event_start": event_start, "event_stop": event_stop,
                            "hit": int(hits[event_index]),
                            "first_event_rank": int(before[best_before_id])
                            if best_before_id is not None else "",
                            "first_event_window": int(eval_starts[best_before_id])
                            if best_before_id is not None else "",
                            "best_event_rank_before_nms": int(before[best_before_id])
                            if best_before_id is not None else "",
                            "best_event_window_before_nms": int(eval_starts[best_before_id])
                            if best_before_id is not None else "",
                            "first_event_rank_after_nms": int(after[first_survivor])
                            if first_survivor is not None else "",
                            "first_event_window_after_nms": int(eval_starts[first_survivor])
                            if first_survivor is not None else "",
                            "kth_window": kth_start, "kth_score": kth_score,
                        })
                        if arm not in ("B0", "B0_window_max"):
                            key = (sid, arm, event_index)
                            expected_hit = old_hits.get(key)
                            if expected_hit is None or expected_hit != bool(hits[event_index]):
                                raise ValueError(
                                    f"replayed event hit differs from run: {sid_hash}/{arm}/{event_index + 1}"
                                )
                    if arm != "B0_window_max":
                        metric = metrics[(sid, arm)]
                        prefix_summary = _quantile_summary(systems[arm][:cut])
                        test_summary = _quantile_summary(systems[arm][cut:])
                        usable = bool(metric["usable_ref"])
                        branch_ok = bool(metric["branch_usable"])
                        status = "complete" if usable else "complete_unusable_ref_or_parity"
                        reason = str(metric.get("calibration_fallback", ""))
                        if arm == "L12" and not branch_usable["L12"]:
                            reason = "L12_not_bitwise_equal_to_B0"
                        elif not branch_ok and not reason:
                            reason = "one_or_more_test_queries_have_fewer_than_3_legal_refs"
                        b_rows.append({
                            "run": run_id, "series_sha256": sid_hash, "group_id": group,
                            "arm": arm, "status": status, "reason": reason,
                            "branch_usable": int(branch_ok),
                            "T": length, "train_end": cut, "right": right,
                            "n_encode": n_views, "n_eval": n_eval, "K": budget,
                            "encode_starts_sha256": meta["fingerprint"]["starts_sha256"],
                            "starts_sha256": starts_hash, "refs_sha256": refs_hash,
                            "ref_starts_sha256": ref_starts_hash,
                            "valid_mask_sha256": valid_hash, "reference_count": len(refs),
                            "test_query_lt3_refs": int(np.sum(~valid_mask)),
                            "valid_mask_scope": "encoded query windows with start+240>train_end",
                            "prefix_n": prefix_summary["n"],
                            "prefix_median": prefix_summary["median"],
                            "prefix_iqr": prefix_summary["iqr"],
                            "prefix_scale": prefix_summary["iqr"],
                            "prefix_p99": prefix_summary["p99"],
                            "calibration_scope": "test_segment",
                            "calibration_n": test_summary["n"],
                            "calibration_median": test_summary["median"],
                            "calibration_iqr": test_summary["iqr"],
                            "calibration_scale": test_summary["iqr"],
                            "calibration_p99": test_summary["p99"],
                            "AP": metric["ap"], "VUS_PR": metric["vus_pr"],
                            "normal_points": metric["normal_points"],
                            "fp_points": metric["p99_false_points"],
                            "fp_runs": metric["p99_false_segments"],
                            "normal_selected": metric["fully_normal_windows"],
                            "selected_K": metric["selected_windows"],
                            "seconds": metric["readout_seconds"],
                            "shared_encode_seconds": metric["encode_seconds_shared"],
                            "peak_bytes": metric["peak_gpu_allocated_bytes"],
                            "peak_reserved_bytes": metric["peak_gpu_reserved_bytes"],
                            "l12_b0_max_abs": meta["timing_seconds"]["L12"]["b0_store_max_abs"],
                            "l12_parity_ok": int(branch_usable["L12"]),
                            "score_unit": candidate_score_unit(arm),
                        })

                for arm in ("L4", "L6", "L8", "L10", "L12", "M5", "W6"):
                    for comparator in requested_comparators(arm):
                        if arm == comparator:
                            continue
                        if (
                            not bool(metrics[(sid, arm)]["branch_usable"])
                            or (
                                comparator != "B0_window_max"
                                and not bool(metrics[(sid, comparator)]["branch_usable"])
                            )
                        ):
                            continue
                        arm_hits = candidate_hits(eval_starts, arm_selected[arm], events)
                        base_hits = candidate_hits(eval_starts, arm_selected[comparator], events)
                        statuses = []
                        for event_index, (event_start, event_stop) in enumerate(events):
                            a_hit, b_hit = bool(arm_hits[event_index]), bool(base_hits[event_index])
                            state = (
                                "retained" if a_hit and b_hit else
                                "recovered" if a_hit and not b_hit else
                                "lost" if not a_hit and b_hit else "still_missed"
                            )
                            statuses.append((event_index, a_hit, b_hit, state))
                            pair_event_writer.writerow({
                                "run": run_id, "series_sha256": sid_hash, "group_id": group,
                                "arm": arm, "comparator": comparator,
                                "event_id": event_index + 1,
                                "event_start": event_start, "event_stop": event_stop,
                                "arm_hit": int(a_hit), "comparator_hit": int(b_hit),
                                "status": state,
                            })
                        group_pairs[(arm, comparator, group)].append({
                            "series": sid, "event_count": len(events), "statuses": statuses,
                        })
    finally:
        candidate_stream.close()
        event_stream.close()
        pair_event_stream.close()

    _write_csv(out_dir / "B_series_arms.csv", b_rows)
    pair_group_rows, loo_rows = [], []
    for arm in ("L4", "L6", "L8", "L10", "L12", "M5", "W6"):
        for comparator in requested_comparators(arm):
            for group in sorted({r["group_id"] for r in pool}):
                group_pairs.setdefault((arm, comparator, group), [])
    arms_comparators = sorted({(arm, comp) for arm, comp, _group in group_pairs})
    for arm, comparator in arms_comparators:
        per_group = {}
        for group in sorted({g for a, c, g in group_pairs if a == arm and c == comparator}):
            entries = group_pairs[(arm, comparator, group)]
            all_status = [s for entry in entries for s in entry["statuses"]]
            recovered = sum(state == "recovered" for _, _, _, state in all_status)
            lost = sum(state == "lost" for _, _, _, state in all_status)
            retained = sum(state == "retained" for _, _, _, state in all_status)
            missed = sum(state == "still_missed" for _, _, _, state in all_status)
            event_count = len(all_status)
            series_deltas = [
                delta / len(entry["statuses"])
                for entry in entries
                if entry["statuses"]
                for delta in [
                    sum(state == "recovered" for _, _, _, state in entry["statuses"])
                    - sum(state == "lost" for _, _, _, state in entry["statuses"])
                ]
            ]
            delta = float(np.mean(series_deltas)) if series_deltas else ""
            per_group[group] = {
                "event_count": event_count, "recovered": recovered, "lost": lost,
                "retained": retained, "still_missed": missed, "delta": delta,
            }
            pair_group_rows.append({
                "run": run_id, "arm": arm, "comparator": comparator,
                "group_id": group, "series_count": len(entries),
                "event_series_count": len(series_deltas), **per_group[group],
            })
        groups = sorted(per_group)
        for held_out in ("", *groups):
            kept = [g for g in groups if g != held_out]
            values = [per_group[g]["delta"] for g in kept if per_group[g]["event_count"]]
            delta = float(np.mean(values)) if values else ""
            loo_rows.append({
                "run": run_id, "arm": arm, "comparator": comparator,
                "held_out_group_id": held_out or "NONE",
                "groups_included": len(values),
                "events_included": sum(per_group[g]["event_count"] for g in kept),
                "recovered_events": sum(per_group[g]["recovered"] for g in kept),
                "lost_events": sum(per_group[g]["lost"] for g in kept),
                "delta_event_recall_group_equal": delta,
            })
    _write_csv(out_dir / "paired_group_results.csv", pair_group_rows)
    _write_csv(out_dir / "leave_one_group_out.csv", loo_rows)

    binary_digest = sha256_file(binary_path)
    candidate_index_path = out_dir / "candidate_scores.index.json"
    candidate_index = {
        "format": "concatenated little-endian float64 arrays",
        "data_file": binary_path.name, "data_bytes": binary_path.stat().st_size,
        "data_sha256": binary_digest, "record_count": len(score_index),
        "records": score_index,
    }
    candidate_index_path.write_text(json.dumps(candidate_index, indent=2, sort_keys=True) + "\n")

    files = {}
    for name in (
        "A_arms.csv", "B_series_arms.csv", "candidate_scores.f64le.bin",
        "candidate_scores.index.json", "candidate_records.csv.gz",
        "event_candidates.csv.gz", "paired_event_details.csv.gz",
        "paired_group_results.csv", "leave_one_group_out.csv",
    ):
        path = out_dir / name
        files[name] = {
            "path": str(path), "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    index = {
        "schema": "PR123-VIT-P0-HANDOFF-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run": run_id, "runner_exit_status": 0,
        "pool_count": len(pool), "group_count": len({r["group_id"] for r in pool}),
        "only_pool": "pool.csv, verified 109 E==1 IDs / 9 groups",
        "pool_csv_sha256": sha256_file(layer_dir / "pool.csv"),
        "run_json_sha256": sha256_file(run_path),
        "candidate_score_dtype": "<f8",
        "candidate_score_semantics": (
            "all eval-window scores before NMS; each record declares its score_unit; "
            "B0_window_max is an additional comparator using max over the same B0 points"
        ),
        "candidate_grid": "absolute starts train_end+60*j; W=240; stop=floor(T/60)*60",
        "reference_validity": "B valid_mask_sha256 hashes encoded query-window legal-ref counts >=3 where start+240>train_end; candidate valid records whole-arm usability",
        "candidate_nms": "score descending, earlier absolute start breaks ties, suppress distance <120; full survivor ranks retained",
        "calibration": "fusions use each branch's test-segment median/IQR; B0 fallback on unusable branch/calibration",
        "pairing": {
            "comparators": [
                "B0_window_max", "L12 same x30 readout when available",
                "W6 = L6 OM-PERM unrestricted-position readout"
            ],
            "loo": "drop each source group and recompute equal-group mean of per-group event-recall deltas",
            "paired_outputs": "single layer/readout branches L4/L6/L8/L10/L12/M5/W6; fused systems remain in A/B/C",
            "not_available": "L12 OM-PERM was not run; no missing layer/readout combination was recomputed",
        },
        "files": files,
    }
    index_path = out_dir / "handoff_index.json"
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    append_report(layer_dir, out_dir, index, pair_group_rows, loo_rows)
    report_path = layer_dir / "REPORT.md"
    index["report"] = {
        "path": str(report_path), "bytes": report_path.stat().st_size,
        "sha256": sha256_file(report_path),
    }
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    write_repo_index(
        index_path, index,
        Path(repo_index_path) if repo_index_path else layer_dir / "HANDOFF_INDEX.md",
    )
    return index


def write_repo_index(index_path, index, repo_index):
    lines = [
        "# PR #123 P0 LAYER handoff — index and SHA only",
        "",
        f"- Run: `{index['run']}`",
        f"- Scope: {index['pool_count']} E1 series / {index['group_count']} source groups only.",
        f"- Large artifacts remain on kuo: `{Path(index_path).parent}`.",
        f"- Full manifest: `{Path(index_path)}` ({Path(index_path).stat().st_size:,} bytes, "
        f"SHA-256 `{sha256_file(index_path)}`).",
        f"- Complete report: `{index['report']['path']}` "
        f"({index['report']['bytes']:,} bytes, SHA-256 `{index['report']['sha256']}`).",
        "",
        "|Artifact|Bytes|SHA-256|kuo path|",
        "|---|---:|---|---|",
    ]
    for name, record in index["files"].items():
        lines.append(
            f"| `{name}` | {record['bytes']:,} | `{record['sha256']}` | `{record['path']}` |"
        )
    lines.extend([
        "",
        "Candidate arrays use little-endian float64; offsets, shapes, per-array hashes, "
        "candidate starts, NMS ranks, event ranks, paired results, and leave-one-group-out "
        "rows are specified in `handoff_index.json` and its referenced files. "
        "No E0, EDB, CONFIRM, raw tokens, or model weights are included.",
        "",
    ])
    repo_index.write_text("\n".join(lines))


def append_report(layer_dir, out_dir, index, group_rows, loo_rows):
    report_path = Path(layer_dir) / "REPORT.md"
    report = report_path.read_text() if report_path.exists() else "# LAYER\n"
    marker = "\n## P0 逐層歸因交接（PR #123）\n"
    if marker in report:
        report = report.split(marker, 1)[0]
    pair_count = len({(r["arm"], r["comparator"]) for r in group_rows})
    groups_by_pair = defaultdict(list)
    for row in group_rows:
        groups_by_pair[(row["arm"], row["comparator"])].append(row)
    loo_by_pair = defaultdict(list)
    for row in loo_rows:
        loo_by_pair[(row["arm"], row["comparator"])].append(row)
    lines = [
        marker.rstrip(), "",
        f"依 `VIT_P0_HANDOFF.md` 輸出 A/B/C 表及逐件配對；僅包含 E1 109 條／9 個來源組。"
        f"全候選均分與排序明細存於 kuo 個人目錄 `{out_dir}`，repo 僅提交索引與 SHA。",
        "",
        "### 交付物",
        "",
        "|檔案|位元組|SHA-256|用途|",
        "|---|---:|---|---|",
    ]
    descriptions = {
        "A_arms.csv": "A 表：各臂設定",
        "B_series_arms.csv": "B 表：逐序列逐臂設定、校準、指標與正常負擔",
        "candidate_scores.f64le.bin": "C 全候選窗分數（二進位）",
        "candidate_scores.index.json": "C 分數陣列 offset/shape/dtype/逐陣列 SHA 索引",
        "candidate_records.csv.gz": "C 全候選窗均分、NMS 前後排名、抑制者與入選旗標",
        "event_candidates.csv.gz": "C 逐事件重疊窗排名、首個 NMS 候選與第 K 窗",
        "paired_event_details.csv.gz": "逐事件 comparator 配對命中分類",
        "paired_group_results.csv": "arm×comparator×來源組的救回／流失",
        "leave_one_group_out.csv": "每次留一來源組後的配對召回差",
    }
    for name, record in index["files"].items():
        lines.append(
            f"| `{name}` | {record['bytes']:,} | `{record['sha256']}` | "
            f"{descriptions.get(name, '整體交接索引')} |"
        )
    lines.extend([
        "",
        "### 逐件配對結果摘要",
        "",
        "下表為各 layer/readout 相對比較臂的救回／流失事件數；Δ 是序列內事件召回差、先序列等權再來源組等權。留一組範圍為每次移除一個來源組後 Δ 的最小至最大值；完整逐組結果見 CSV。",
        "",
        "|layer/readout|比較臂|有事件組數|共同事件數|補回|流失|Δ 事件召回|留一組 Δ 範圍|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for pair in sorted(groups_by_pair):
        arm, comparator = pair
        groups = groups_by_pair[pair]
        valid_groups = [r for r in groups if int(r["event_count"]) > 0]
        deltas = [float(r["delta"]) for r in valid_groups if r["delta"] != ""]
        loo = [
            float(r["delta_event_recall_group_equal"])
            for r in loo_by_pair[pair]
            if r["held_out_group_id"] != "NONE"
            and r["delta_event_recall_group_equal"] != ""
        ]
        delta_text = f"{100 * sum(deltas) / len(deltas):.2f} pp" if deltas else "—"
        loo_text = (
            f"{100 * min(loo):.2f} to {100 * max(loo):.2f} pp" if loo else "—"
        )
        lines.append(
            f"| {arm} | {comparator} | {len(valid_groups)} | "
            f"{sum(int(r['event_count']) for r in groups)} | "
            f"{sum(int(r['recovered']) for r in groups)} | "
            f"{sum(int(r['lost']) for r in groups)} | {delta_text} | {loo_text} |"
        )
    lines.extend([
        "",
        f"共輸出 **{pair_count} 個可配對的 layer/readout×comparator 組合**。配對臂為 L4/L6/L8/L10/L12/M5 的 x30 讀出及 W6 OM-PERM；比較基準是 "
        "B0 同點分數改用窗內 max、末層 L12 同 x30 讀出（有現成臂時）、以及 L6 不限位置 OM-PERM；"
        "未做的 L12 OM-PERM 明列缺格，沒有重跑補格。",
        "",
        "### 方法與邊界",
        "",
        "- A 表的 hook 索引採 0 起算：L6 是 `resblocks[5]`。L4/L6/L8/L10 取 block 輸出、未套 `ln_post`、去 CLS；L12 取 encoder `encode_image(...)[2]`，已套 `ln_post` 並去 CLS。M5 是五層 FP32 token 逐元素平均後獨立 PCW。W6 是 L6 PCW 後按既有 OM-PERM 欄讀出。",
        "- 顯存比例：runner 外層先設 0.25，但實際匯入的 `encode_s7_tokens.load_encoder` 又設為 0.08；故有效 per-process 上限為 **0.08**（≤0.25）。OpenCLIP 前向沿預設 TF32 設定；S7 CUDA kNN 明確設 `allow_tf32=False`。",
        "- B 表同時列 training-prefix 的 median/IQR/p99（純交接描述）與實際 calibration segment 的 median/IQR/p99；本實驗融合依凍結 Part L 僅用測試段校準，並以該測試段 p99 定義正常點超標。兩者不混稱。",
        "- B 的 `valid_mask_sha256` 是 encoded query windows 中 `start+240>train_end` 且合法參考數≥3 的遮罩 SHA；C 的 `valid` 則是逐窗所在 layer/readout 是否依該序列整體可用規則有效。候選格與 encoder 格原點不同，starts SHA 分開記。",
        "- C 的候選起點是絕對位置 `train_end + 60*j`，最後完整窗右界不超過 `floor(T/60)*60`。平分同分以早起點優先；`first_event_rank/window` 是 NMS 前最高分的事件重疊窗，另列其 NMS 後首個倖存事件窗；第 K 窗是 NMS 後名額邊界。全部 survivor rank 與 blocker 均輸出，`selected=1` 表示 rank≤K。",
        "- 排名陣列保存所有 20 個實際評分系統及額外 `B0_window_max`；candidate score 二進位為 little-endian float64，壓縮 CSV 為逐窗稽核層。所有大檔均留在 kuo。",
        "- 逐件配對只用共同可用事件；leave-one-group-out 先算每序列事件召回差、序列內等權，再對剩餘來源組等權。這是 E1 探索穩健度描述，不是確認性區間。",
        "- AP/VUS-PR、正常點負擔與讀出時間沿用逐序列結果；無事件序列保留正常負擔。所有來源均受 E1 pool allowlist 限制，未讀取 E0、EDB 或 CONFIRM。",
        "",
        "完整 A/B/C 欄位定義與程式版本在 `handoff_index.json`；所有檔案 SHA 和大小在 repo 的 `HANDOFF_INDEX.md` 與 `handoff_index.json`。",
    ])
    report_path.write_text(report.rstrip() + "\n\n" + "\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path,
                        default=Path.home() / "layer_cache_s12_layer")
    parser.add_argument("--data-dir", type=Path,
                        default=Path.home() / "core2612/S4_BENCH/data/series")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--exit-status", type=Path)
    parser.add_argument("--repo-index-path", type=Path)
    args = parser.parse_args()
    index = export(
        args.layer_dir, args.cache_dir, args.data_dir, args.out_dir,
        exit_status=args.exit_status, repo_index_path=args.repo_index_path,
    )
    print(json.dumps({
        "out_dir": str(args.out_dir), "pool_count": index["pool_count"],
        "group_count": index["group_count"], "file_count": len(index["files"]),
        "candidate_score_sha256": index["files"]["candidate_scores.f64le.bin"]["sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
