"""LUNA8 coarse-view scorer/evaluator. Writes only under the supplied work dir."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE12 = HERE.parents[1]
REPO = Path(os.environ.get("TSRD_REPO", Path.home() / "tsrd-core")).resolve()
V_DIR = REPO / "research/core_synthesis_2026_12_02/stage12/S12_FUSE/V"
sys.path.insert(0, str(V_DIR))
import run_part_v as base  # noqa: E402

WINDOW, EVAL_STRIDE = 240, 60
ARMS = (("S240_S120", 240, 120), ("W480_S120", 480, 120))
GPU_FRACTION = 0.25
BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 202712161000, 10_000
G2_GROUP_ID = "G7f61bb3c10e6"
BOOTSTRAP_INDEX_CACHE = {}
BOOTSTRAP_GROUPS_SHA = {}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(tmp, path)


def view_starts(length, width, stride):
    if length < width:
        raise ValueError(f"series shorter than view width {width}: T={length}")
    starts = np.arange(0, length - width + 1, stride, dtype=np.int64)
    if starts[-1] != length - width:
        starts = np.r_[starts, length - width]
    if len(np.unique(starts)) != len(starts):
        raise RuntimeError("duplicate rendered view start")
    return starts


def candidate_starts(cut, length):
    right = length // EVAL_STRIDE * EVAL_STRIDE
    return np.arange(cut, right - WINDOW + 1, EVAL_STRIDE, dtype=np.int64)


def map_grids_to_points(grids, starts, length, width, s4, torch):
    """Official interpolation/view reduction, then explicit actual-start overlap mean."""
    import torch.nn.functional as F

    acc = np.zeros(length, dtype=np.float64)
    count = np.zeros(length, dtype=np.int32)
    with torch.no_grad():
        for j in range(0, len(grids), 128):
            block = np.ascontiguousarray(grids[j:j + 128], dtype=np.float32)
            g = torch.as_tensor(block, device="cuda").reshape(-1, 1, 15, 15)
            image = F.interpolate(g, size=(width, width), mode="bilinear").squeeze(1)
            vectors = s4.view_reduce(image, torch, F).cpu().numpy()
            for vector, start in zip(vectors, starts[j:j + len(vectors)]):
                stop = int(start) + width
                acc[start:stop] += vector.astype(np.float64, copy=False)
                count[start:stop] += 1
    points = np.full(length, np.nan, dtype=np.float64)
    covered = count > 0
    points[covered] = acc[covered] / count[covered]
    if not covered.all() or not np.isfinite(points).all():
        raise RuntimeError(f"W{width} view grid does not finitely cover all raw points")
    torch.cuda.synchronize()
    return points.astype(np.float32), covered


def score_scale(row, x, preprocess, model, torch, b0, L, s4, width, stride):
    sid, length = row["id"], row["T"]
    starts = view_starts(length, width, stride)
    refs = b0.reference_ids(len(starts))
    if not len(refs):
        raise RuntimeError(f"{sid}: no reference views at W{width}/S{stride}")
    host_need, scratch_need, _ = base.memory_requirements(len(starts), x.nbytes)
    base.wait_for_resources(sid, host_need, scratch_need, torch)
    z = np.asarray(preprocess(x), dtype=np.float64)
    tokens = np.empty((len(starts), 225, 896), dtype=np.float32)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    gpu_started = torch.cuda.Event(enable_timing=True)
    gpu_finished = torch.cuda.Event(enable_timing=True)
    gpu_started.record()
    for j, images in L.render(z, width, starts):
        with torch.no_grad():
            out = model.encode_image(torch.from_numpy(images).cuda(), 16, use_mask=False)[2]
        tokens[j:j + len(images)] = out.squeeze(2).float().cpu().numpy()
    del z
    harness = Path(s4.__file__).parent
    with tempfile.TemporaryDirectory(prefix="luna8-pcw-", dir="/dev/shm") as scratch:
        features = b0.fit_pcw_official(
            tokens, harness_dir=harness, scratch_dir=Path(scratch)
        )
        del tokens
        grids, legal = L.knn_unrestricted(features, starts, refs, width, b0)
        valid_views = legal > 0
        if not valid_views.any():
            raise RuntimeError(f"{sid}: W{width} has no query view with legal references")
        points, covered = map_grids_to_points(
            grids[valid_views], starts[valid_views], length, width, s4, torch
        )
    gpu_finished.record()
    torch.cuda.synchronize()
    return points, {
        "width": width,
        "stride": stride,
        "length": length,
        "n_views": len(starts),
        "starts_sha256": sha_bytes(starts.tobytes()),
        "n_references": len(refs),
        "legal_reference_min_all_queries": int(legal.min()),
        "legal_reference_min_scored_queries": int(legal[valid_views].min()),
        "legal_reference_max": int(legal.max()),
        "legal_reference_counts_sha256": sha_bytes(legal.astype(np.int64).tobytes()),
        "zero_legal_query_views": int(np.count_nonzero(legal == 0)),
        "scored_query_views": int(valid_views.sum()),
        "covered_points": int(covered.sum()),
        "coverage_mask_sha256": sha_bytes(covered.astype(np.uint8).tobytes()),
        "finite_points": int(np.isfinite(points).sum()),
        "points_sha256": sha_bytes(points.tobytes()),
        "cuda_stream_seconds": gpu_started.elapsed_time(gpu_finished) / 1000,
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_process_rss_bytes": int(
            __import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss
            * 1024
        ),
    }


def load_partv_b0(sid, L):
    key = L.key(sid)
    path = V_DIR / "out/full/scores" / f"{key}.npz"
    with np.load(path, allow_pickle=False) as z:
        if str(z["id"].item()) != sid:
            raise RuntimeError(f"Part V score ID mismatch: {sid}")
        values = np.asarray(z["L12_B0"])
    if values.ndim != 1 or not np.isfinite(values).all():
        raise RuntimeError(f"invalid Part V B0 scores: {sid}")
    release_path = L.STORE / key / "B0.npy"
    if not release_path.is_file():
        raise FileNotFoundError(f"missing read-only S7 B0 release: {sid}")
    release = np.load(release_path, mmap_mode="r", allow_pickle=False)
    if values.shape != release.shape or values.dtype != np.float32 or not np.array_equal(values, release):
        raise RuntimeError(f"Part V B0 does not exactly match read-only S7 B0: {sid}")
    return values, sha256(path)


def b0_smoke(rows, torch, enc, s4, b0, L, b_run, cost, model, preprocess):
    selected = [rows[0], rows[len(rows) // 2], rows[-1]]
    results = []
    for i, row in enumerate(selected, 1):
        sid = row["id"]
        x, x_sha = base.load_x_only(L, sid)
        n_views = max(0, (row["T"] - WINDOW) // EVAL_STRIDE + 1)
        host_need, scratch_need, _ = base.memory_requirements(n_views, x.nbytes)
        base.wait_for_resources(sid, host_need, scratch_need, torch)
        fresh, timing = base.score_one(
            row, x, x_sha, model, preprocess, torch, b0, L, b_run, cost
        )
        stored, stored_sha = load_partv_b0(sid, L)
        fresh_b0 = np.asarray(fresh["L12_B0"], dtype=np.float32)
        if fresh_b0.shape != stored.shape or not np.array_equal(fresh_b0, stored):
            finite = np.isfinite(fresh_b0) & np.isfinite(stored)
            diff = float(np.max(np.abs(fresh_b0[finite] - stored[finite]))) if finite.any() else math.inf
            raise RuntimeError(f"{sid}: B0 smoke mismatch vs Part V; max_abs_diff={diff}")
        results.append({
            "id": sid,
            "x_sha256": x_sha,
            "partv_npz_sha256": stored_sha,
            "b0_points_sha256": sha_bytes(fresh_b0.tobytes()),
            "b0_exact_match": True,
            "b0_same_shape": fresh_b0.shape == stored.shape,
            "b0_same_finite_mask": np.array_equal(np.isfinite(fresh_b0), np.isfinite(stored)),
            "b0_finite_points": int(np.isfinite(fresh_b0).sum()),
            "b0_length": int(fresh_b0.size),
            "b0_max_abs_diff": 0.0,
            "b0_timing": timing,
        })
        print(f"SMOKE_B0_PASS {i}/3 {sid}", flush=True)
    return selected, results


def run_smoke(out, rows, runtime):
    torch, enc, s4, b0, L, b_run, cost, model, preprocess = runtime
    smoke_rows, b0_results = b0_smoke(
        rows, torch, enc, s4, b0, L, b_run, cost, model, preprocess
    )
    new_results = []
    for i, row in enumerate(smoke_rows, 1):
        x, x_sha = base.load_x_only(L, row["id"])
        for arm, width, stride in ARMS:
            points, meta = score_scale(
                row, x, preprocess, model, torch, b0, L, s4, width, stride
            )
            selected = base.select_windows(points, row["train_end"], row["T"])
            if not len(selected) or not np.isfinite(points).all():
                raise RuntimeError(f"{row['id']}/{arm}: invalid score/candidate coverage")
            candidate_count = len(candidate_starts(row["train_end"], row["T"]))
            expected_k = (candidate_count + 99) // 100
            if len(selected) != expected_k:
                raise RuntimeError(f"{row['id']}/{arm}: candidate budget not filled")
            new_results.append({
                "id": row["id"],
                "arm": arm,
                "x_sha256": x_sha,
                "T": row["T"],
                "train_end": row["train_end"],
                "candidate_windows": candidate_count,
                "all_candidate_windows_finite": bool(np.isfinite(points).all()),
                "K": expected_k,
                "selected_windows": len(selected),
                **meta,
            })
            print(f"SMOKE_{arm}_PASS {i}/3 {row['id']}", flush=True)
    result = {
        "phase": "complete",
        "runner_sha256": sha256(__file__),
        "plan_sha256": sha256(HERE / "PLAN.md"),
        "weights_sha256": s4.WEIGHTS_SHA256,
        "run_identity": run_identity(rows, s4.WEIGHTS_SHA256, enc, s4, b0, L, b_run),
        "partv_runner_sha256": sha256(base.__file__),
        "selected_ids": [r["id"] for r in smoke_rows],
        "b0": b0_results,
        "new_arms": new_results,
        "all_checks_passed": True,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    atomic_json(out / "smoke_status.json", result)
    return result


def run_identity(rows, weights_sha, enc, s4, b0, L, b_run):
    return {
        "cohort_ids_sha256": sha_bytes("\n".join(r["id"] for r in rows).encode()),
        "cohort_count": len(rows),
        "weights_sha256": weights_sha,
        "gpu_memory_fraction": GPU_FRACTION,
        "dtype": "float32",
        "arms": [{"name": a, "width": w, "stride": s} for a, w, s in ARMS],
        "candidate_grid": {"width": WINDOW, "stride": EVAL_STRIDE, "nms": 120, "budget": "ceil(n/100)"},
        "source_sha256": {
            "runner.py": sha256(__file__),
            "PLAN.md": sha256(HERE / "PLAN.md"),
            "tables.py": sha256(HERE / "tables.py"),
            "run_part_v.py": sha256(base.__file__),
            "eval_part_v.py": sha256(V_DIR / "eval_part_v.py"),
            "cost_trial.py": sha256(V_DIR / "cost_trial.py"),
            "encoder.py": sha256(enc.__file__),
            "s4_vit4ts.py": sha256(s4.__file__),
            "s4_metrics.py": sha256(Path(s4.__file__).with_name("s4_metrics.py")),
            "s7_p1.py": sha256(b0.__file__),
            "b_run.py": sha256(b_run.__file__),
            "metadata.csv": sha256(base.METADATA),
            "evaluation_metadata.csv": sha256(base.EVAL_METADATA),
            "xlib.py": sha256(L.__file__),
        },
    }


def valid_score(path, sidecar, row, identity, x_sha, baseline_sha):
    try:
        meta = json.loads(sidecar.read_text())
        if (
            meta.get("run_identity") != identity
            or meta.get("id") != row["id"]
            or meta.get("T") != row["T"]
            or meta.get("train_end") != row["train_end"]
            or meta.get("x_sha256") != x_sha
            or meta.get("baseline_sha256") != baseline_sha
            or meta.get("npz_sha256") != sha256(path)
        ):
            return False
        with np.load(path, allow_pickle=False) as z:
            if str(z["id"].item()) != row["id"]:
                return False
            for arm, width, stride in ARMS:
                a = z[arm]
                timing = meta["arms"][arm]
                starts = view_starts(row["T"], width, stride)
                if (
                    a.shape != (row["T"],)
                    or a.dtype != np.float32
                    or not np.isfinite(a).all()
                    or timing["length"] != row["T"]
                    or timing["width"] != width
                    or timing["stride"] != stride
                    or timing["n_views"] != len(starts)
                    or timing["starts_sha256"] != sha_bytes(starts.tobytes())
                    or timing["n_references"] <= 0
                    or timing["scored_query_views"] <= 0
                    or timing["scored_query_views"] + timing["zero_legal_query_views"] != timing["n_views"]
                    or not 0 <= timing["zero_legal_query_views"] <= timing["n_views"]
                    or timing["legal_reference_min_scored_queries"] <= 0
                    or timing["legal_reference_max"] < timing["legal_reference_min_scored_queries"]
                    or (timing["zero_legal_query_views"] > 0 and timing["legal_reference_min_all_queries"] != 0)
                    or (timing["zero_legal_query_views"] == 0 and timing["legal_reference_min_all_queries"] <= 0)
                    or timing["covered_points"] != row["T"]
                    or timing["finite_points"] != row["T"]
                    or timing["coverage_mask_sha256"] != sha_bytes(np.ones(row["T"], dtype=np.uint8).tobytes())
                    or len(timing["legal_reference_counts_sha256"]) != 64
                    or len(timing["points_sha256"]) != 64
                ):
                    return False
                if sha_bytes(a.tobytes()) != timing["points_sha256"]:
                    return False
        return True
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def save_score(path, sidecar, row, points, timing, identity, x_sha, baseline_sha):
    tmp = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
    np.savez(tmp, id=np.asarray(row["id"]), **points)
    os.replace(tmp, path)
    meta = {
        "id": row["id"], "T": row["T"], "train_end": row["train_end"],
        "run_identity": identity, "x_sha256": x_sha,
        "baseline_sha256": baseline_sha,
        "arms": timing,
        "npz_sha256": sha256(path),
    }
    atomic_json(sidecar, meta)


def bootstrap(groups):
    keys = sorted(groups)
    if not keys:
        return {"mean": None, "lower": None, "upper": None, "groups": 0}
    values = np.asarray([np.mean(groups[k]) for k in keys], dtype=np.float64)
    groups_sha = sha_bytes("\n".join(keys).encode())
    old_sha = BOOTSTRAP_GROUPS_SHA.setdefault(len(keys), groups_sha)
    if old_sha != groups_sha:
        raise RuntimeError(f"bootstrap group order changed at n={len(keys)}")
    indices = BOOTSTRAP_INDEX_CACHE.get(len(keys))
    if indices is None:
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        indices = rng.integers(len(keys), size=(BOOTSTRAP_DRAWS, len(keys)))
        BOOTSTRAP_INDEX_CACHE[len(keys)] = indices
    draws = values[indices].mean(1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"mean": float(values.mean()), "lower": float(lo), "upper": float(hi), "groups": len(keys)}


def write_bootstrap_indices(out):
    files = {}
    for groups, indices in sorted(BOOTSTRAP_INDEX_CACHE.items()):
        if groups > np.iinfo(np.uint16).max:
            raise RuntimeError("bootstrap group count exceeds uint16 index capacity")
        name = f"bootstrap_indices_n{groups}.u16le"
        path = out / name
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(indices.astype("<u2", copy=False).tobytes(order="C"))
        os.replace(tmp, path)
        files[str(groups)] = {
            "file": name, "sha256": sha256(path), "groups": groups,
            "groups_sha256": BOOTSTRAP_GROUPS_SHA[groups],
            "draws": BOOTSTRAP_DRAWS, "dtype": "uint16-le-row-major",
        }
    return files


def to_pp(result):
    return {
        key: (value * 100 if key in {"mean", "lower", "upper"} and value is not None else value)
        for key, value in result.items()
    }


def evaluate_full(out, rows, identity, status, L, telemetry, process_peak_rss_bytes):
    # This is the only function that reads labels; caller gates it on all verified scores.
    import s4_metrics

    score_dir = out / "scores"
    metadata = {}
    with base.EVAL_METADATA.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["id", "group_id", "T", "train_end", "stratum"]:
            raise RuntimeError("evaluation metadata schema mismatch")
        metadata = {r["id"]: r for r in reader}
    if (len(metadata) != 450 or set(metadata) != {r["id"] for r in rows}
            or len({r["group_id"] for r in metadata.values()}) != 217
            or len({r["stratum"] for r in metadata.values()}) != 3):
        raise RuntimeError("E0 evaluation metadata does not match cohort")
    for row in rows:
        m = metadata[row["id"]]
        if (int(m["T"]), int(m["train_end"])) != (row["T"], row["train_end"]):
            raise RuntimeError(f"E0 metadata length/cut mismatch: {row['id']}")

    status.update(phase="evaluation", labels_loaded=True, evaluation_started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    atomic_json(out / "status.json", status)
    metrics = []
    event_rows = []
    for i, row in enumerate(rows, 1):
        sid, cut, length = row["id"], row["train_end"], row["T"]
        key = L.key(sid)
        path, sidecar = score_dir / f"{key}.npz", score_dir / f"{key}.json"
        x, x_sha = base.load_x_only(L, sid)
        baseline_path = V_DIR / "out/full/scores" / f"{key}.npz"
        baseline_sha = sha256(baseline_path)
        if not valid_score(path, sidecar, row, identity, x_sha, baseline_sha):
            raise RuntimeError(f"refusing unverified score before labels: {sid}")
        with np.load(path, allow_pickle=False) as z:
            scores = {a: z[a].astype(np.float64) for a, _, _ in ARMS}
        b0, _ = load_partv_b0(sid, L)
        scores["B0"] = b0.astype(np.float64)
        with np.load(L.DATA / "S4_BENCH/data/series" / f"{key}.npz", allow_pickle=False) as z:
            if str(z["id"].item()) != sid or len(z["label"]) != length:
                raise RuntimeError(f"label source mismatch: {sid}")
            y = z["label"].reshape(-1)[cut:].astype(np.uint8)
        events = s4_metrics.events_from_label(y)
        candidates = candidate_starts(cut, length)
        budget = (len(candidates) + 99) // 100
        arm_hits = {}
        for arm in ("B0", *(a for a, _, _ in ARMS)):
            selected = base.select_windows(scores[arm], cut, length)
            if len(selected) != budget:
                raise RuntimeError(f"{sid}/{arm}: selected {len(selected)} but K={budget}")
            hit = base.window_event_hits(selected, cut, events)
            recall = float(hit.mean()) if len(events) else None
            arm_hits[arm] = hit
            metrics.append({
                "id": sid, "group": metadata[sid]["group_id"],
                "stratum": metadata[sid]["stratum"], "input_sha256": x_sha,
                "system": arm, "events": len(events), "event_hits": int(hit.sum()),
                "event_recall": "" if recall is None else recall,
                "candidate_windows": len(candidates), "K": budget,
                "selected_windows": len(selected),
            })
        if events:
            for j, event in enumerate(events):
                event_rows.append({
                    "id": sid, "group": metadata[sid]["group_id"],
                    "event_index": j, "start": int(event[0]), "end": int(event[1]),
                    **{arm: int(hit[j]) for arm, hit in arm_hits.items()},
                })
        if i == 1 or i % 25 == 0 or i == len(rows):
            print(f"LABEL_EVAL_PROGRESS {i}/450", flush=True)

    by = {(r["id"], r["system"]): r for r in metrics}
    groups = sorted({m["group"] for m in metrics if m["system"] == "B0" and m["events"]})
    summary = {"data_status": "已曝光資料上的探索",
               "arms": {}, "paired_vs_B0": {}, "bootstrap_seed": BOOTSTRAP_SEED,
               "bootstrap_draws": BOOTSTRAP_DRAWS, "labels_loaded_after_all_scores": True,
               "arm_telemetry": telemetry,
               "process_peak_rss_bytes": process_peak_rss_bytes}
    for arm, _, _ in (("S240_S120", 240, 120), ("W480_S120", 480, 120)):
        arm_group, delta_group = defaultdict(list), defaultdict(list)
        id_deltas, sha_group, arm_sha_group = [], defaultdict(list), defaultdict(list)
        stratum_deltas = defaultdict(dict)
        for row in rows:
            sid, info = row["id"], metadata[row["id"]]
            a, b = by[sid, arm], by[sid, "B0"]
            if not a["events"]:
                continue
            av, bv = float(a["event_recall"]), float(b["event_recall"])
            delta_group[info["group_id"]].append(av - bv)
            arm_group[info["group_id"]].append(av)
            id_deltas.append(av - bv)
            sha_group.setdefault(a["input_sha256"], []).append(av - bv)
            arm_sha_group[a["input_sha256"]].append(av)
            stratum_deltas[info["stratum"]].setdefault(info["group_id"], []).append(av - bv)
        grouped_delta = {g: float(np.mean(v)) for g, v in delta_group.items()}
        sha_deltas = [float(np.mean(v)) for v in sha_group.values()]
        summary["arms"][arm] = {
            "group_equal_recall": bootstrap(arm_group),
            "id_equal_recall": float(np.mean([float(by[r["id"], arm]["event_recall"]) for r in rows if by[r["id"], arm]["events"]])),
            "input_sha_equal_recall": float(np.mean([np.mean(v) for v in arm_sha_group.values()])),
        }
        without_g2 = {g: value for g, value in grouped_delta.items() if g != G2_GROUP_ID}
        summary["paired_vs_B0"][arm] = {
            "group_equal_difference_pp": to_pp(bootstrap(grouped_delta)),
            "id_equal_difference_pp": float(np.mean(id_deltas) * 100),
            "input_sha_equal_difference_pp": float(np.mean(sha_deltas) * 100),
            "strata_group_equal_difference": {
                stratum: float(np.mean([np.mean(v) for v in values.values()]) * 100)
                for stratum, values in stratum_deltas.items()
            },
            "excluding_g2": {
                "group_id": G2_GROUP_ID,
                "present_in_E0": G2_GROUP_ID in {m["group_id"] for m in metadata.values()},
                "group_equal_difference_pp": to_pp(bootstrap(without_g2)),
            },
        }
    same_view_delta = defaultdict(list)
    for row in rows:
        sid = row["id"]
        if by[sid, "W480_S120"]["events"]:
            same_view_delta[metadata[sid]["group_id"]].append(
                float(by[sid, "W480_S120"]["event_recall"])
                - float(by[sid, "S240_S120"]["event_recall"])
            )
    summary["same_view_count_diagnostic_pp"] = to_pp(bootstrap(
        {g: float(np.mean(v)) for g, v in same_view_delta.items()}
    ))
    primary = summary["paired_vs_B0"]["W480_S120"]
    summary["decision"] = (
        "continue_exploration"
        if primary["group_equal_difference_pp"]["mean"] is not None
        and primary["group_equal_difference_pp"]["mean"] >= 2
        and primary["group_equal_difference_pp"]["lower"] > 0
        and all(value > -2 for value in primary["strata_group_equal_difference"].values())
        else "lower_priority"
    )
    summary["series_count"] = len(rows)
    summary["eventful_series"] = sum(m["system"] == "B0" and m["events"] > 0 for m in metrics)
    summary["group_count"] = len(groups)
    summary["written_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    process_peak_rss_bytes = max(
        process_peak_rss_bytes,
        int(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss * 1024),
    )
    summary["process_peak_rss_bytes"] = process_peak_rss_bytes
    summary["bootstrap_index_files"] = write_bootstrap_indices(out)
    write_csv(out / "series_metrics.csv", metrics)
    write_csv(out / "event_hits.csv", event_rows)
    atomic_json(out / "summary.json", summary)
    import tables
    tables.write(out)
    if not tables.check(out):
        raise RuntimeError("reconstructed LUNA8 tables do not match")
    status.update(phase="complete", evaluation_completed_at=summary["written_at"],
                  outputs={name: sha256(out / name) for name in
                           ("scores_manifest.csv", "series_metrics.csv", "event_hits.csv",
                            "summary.json", "tables.md", *(
                                item["file"] for item in summary["bootstrap_index_files"].values()
                            ))})
    atomic_json(out / "status.json", status)
    print("ALL_DONE", flush=True)
    return summary


def write_csv(path, rows):
    fields = list(rows[0]) if rows else []
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def run_full(out, rows, runtime, smoke):
    torch, enc, s4, b0, L, _b_run, _cost, model, preprocess = runtime
    out.mkdir(parents=True, exist_ok=True)
    score_dir = out / "scores"
    score_dir.mkdir(exist_ok=True)
    identity = run_identity(rows, s4.WEIGHTS_SHA256, enc, s4, b0, L, _b_run)
    status_path = out / "status.json"
    status = {
        "phase": "scoring", "run_identity": identity, "cohort": rows,
        "labels_loaded": False, "scoring_completed": 0,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "smoke_runner_sha256": smoke["runner_sha256"],
    }
    if status_path.exists():
        old = json.loads(status_path.read_text())
        if old.get("phase") != "starting":
            if old.get("run_identity") != identity or old.get("cohort") != rows:
                raise RuntimeError("full-run identity/cohort mismatch; refusing resume")
            if old.get("labels_loaded") or old.get("phase") == "complete":
                raise RuntimeError("full-run output already opened labels; refusing rerun")
            status = old
    atomic_json(status_path, status)
    for i, row in enumerate(rows, 1):
        sid, key = row["id"], L.key(row["id"])
        x, x_sha = base.load_x_only(L, sid)
        baseline_path = V_DIR / "out/full/scores" / f"{key}.npz"
        if not baseline_path.is_file():
            raise FileNotFoundError(f"missing immutable Part V score: {sid}")
        baseline_sha = sha256(baseline_path)
        path, sidecar = score_dir / f"{key}.npz", score_dir / f"{key}.json"
        if path.exists() or sidecar.exists():
            if not valid_score(path, sidecar, row, identity, x_sha, baseline_sha):
                raise RuntimeError(f"stale or invalid partial score refused: {sid}")
            print(f"SKIP {i}/450 {sid} verified", flush=True)
            status["scoring_completed"] = i
            atomic_json(status_path, status)
            continue
        pts, timing = {}, {}
        for arm, width, stride in ARMS:
            pts[arm], timing[arm] = score_scale(
                row, x, preprocess, model, torch, b0, L, s4, width, stride
            )
        del x
        save_score(path, sidecar, row, pts, timing, identity, x_sha, baseline_sha)
        if not valid_score(path, sidecar, row, identity, x_sha, baseline_sha):
            raise RuntimeError(f"new score failed fingerprint verification: {sid}")
        status["scoring_completed"] = i
        status["last_completed_id"] = sid
        status["last_completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        atomic_json(status_path, status)
        print(f"SCORED {i}/450 {sid}", flush=True)
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    # Re-verify the entire cohort and all baselines before the one label-open gate.
    telemetry = {
        arm: {
            "total_views": 0,
            "scored_query_views": 0,
            "zero_legal_query_views": 0,
            "series_with_zero_legal_views": 0,
            "cuda_stream_seconds": 0.0,
            "scoring_wall_seconds": 0.0,
            "max_peak_cuda_allocated_bytes": 0,
        }
        for arm, _, _ in ARMS
    }
    manifest_rows = []
    process_peak_rss_bytes = 0
    for i, row in enumerate(rows, 1):
        sid, key = row["id"], L.key(row["id"])
        x, x_sha = base.load_x_only(L, sid)
        baseline_path = V_DIR / "out/full/scores" / f"{key}.npz"
        score_path, sidecar = score_dir / f"{key}.npz", score_dir / f"{key}.json"
        if not valid_score(score_path, sidecar,
                           row, identity, x_sha, sha256(baseline_path)):
            raise RuntimeError(f"cohort verification failed before labels: {sid}")
        baseline, _ = load_partv_b0(sid, L)
        candidates = candidate_starts(row["train_end"], row["T"])
        budget = (len(candidates) + 99) // 100
        if not len(candidates) or not budget:
            raise RuntimeError(f"{sid}: empty Part V candidate grid before labels")
        with np.load(score_path, allow_pickle=False) as z:
            all_scores = {arm: z[arm] for arm, _, _ in ARMS}
        for arm, values in (("B0", baseline), *all_scores.items()):
            selected = base.select_windows(values, row["train_end"], row["T"])
            if len(selected) != budget:
                raise RuntimeError(f"{sid}/{arm}: candidate K mismatch before labels")
        meta = json.loads(sidecar.read_text())
        for arm, _, _ in ARMS:
            timing = meta["arms"][arm]
            stats = telemetry[arm]
            stats["total_views"] += timing["n_views"]
            stats["scored_query_views"] += timing["scored_query_views"]
            stats["zero_legal_query_views"] += timing["zero_legal_query_views"]
            stats["series_with_zero_legal_views"] += timing["zero_legal_query_views"] > 0
            stats["cuda_stream_seconds"] += timing["cuda_stream_seconds"]
            stats["scoring_wall_seconds"] += timing["elapsed_seconds"]
            stats["max_peak_cuda_allocated_bytes"] = max(
                stats["max_peak_cuda_allocated_bytes"], timing["peak_cuda_allocated_bytes"]
            )
            process_peak_rss_bytes = max(
                process_peak_rss_bytes, timing["peak_process_rss_bytes"]
            )
        manifest_rows.append({
            "id": sid, "T": row["T"], "train_end": row["train_end"],
            "x_sha256": x_sha, "baseline_npz_sha256": sha256(baseline_path),
            "new_score_npz_sha256": sha256(score_path),
            "sidecar_sha256": sha256(sidecar),
        })
        del x
    write_csv(out / "scores_manifest.csv", manifest_rows)
    status["scoring_completed"] = len(rows)
    status["scoring_status"] = "complete"
    status["score_manifest_sha256"] = sha256(out / "scores_manifest.csv")
    status["arm_telemetry"] = telemetry
    atomic_json(status_path, status)
    print("ALL_450_NEW_SCORES_VERIFIED; opening E0 labels", flush=True)
    return evaluate_full(
        out, rows, identity, status, L, telemetry, process_peak_rss_bytes
    )


def setup_runtime():
    torch, enc, s4, b0, L, b_run, cost = base.load_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    enc.MEMORY_FRACTION = GPU_FRACTION
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    free, _ = torch.cuda.mem_get_info()
    if free < 6 * base.GIB:
        raise RuntimeError(f"GPU free memory below 6 GiB: {free}")
    encoder_args = base.SimpleNamespace(
        harness_dir=Path(s4.__file__).parent,
        expected_commit="0be0fc5",
        upstream_src=L.DATA / "S4_BENCH/code/upstream/src",
        weights=Path.home() / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt",
    )
    _, _, _, model, preprocess, *_ = enc.load_encoder(encoder_args)
    model.eval()
    return torch, enc, s4, b0, L, b_run, cost, model, preprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--work", type=Path, default=Path.home() / "explore_2612/S12_LUNA8")
    args = parser.parse_args()
    work = args.work.expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    out = work / ("smoke" if args.mode == "smoke" else "full")
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "status.json"
    rows = base.metadata_rows()
    if len(rows) != 450:
        raise RuntimeError("expected exactly the frozen 450-ID E0 cohort")
    status = {"phase": "starting", "mode": args.mode, "runner_sha256": sha256(__file__),
              "labels_loaded": False, "cohort_count": len(rows),
              "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    atomic_json(status_path, status)
    try:
        runtime = setup_runtime()
        if args.mode == "smoke":
            result = run_smoke(out, rows, runtime)
            status.update(result)
            atomic_json(status_path, status)
        else:
            smoke = json.loads((work / "smoke/smoke_status.json").read_text())
            identity = run_identity(
                rows, runtime[2].WEIGHTS_SHA256, runtime[1], runtime[2],
                runtime[3], runtime[4], runtime[5],
            )
            if (smoke.get("phase") != "complete" or smoke.get("all_checks_passed") is not True
                    or smoke.get("runner_sha256") != sha256(__file__)
                    or smoke.get("plan_sha256") != sha256(HERE / "PLAN.md")
                    or smoke.get("weights_sha256") != runtime[2].WEIGHTS_SHA256
                    or smoke.get("run_identity") != identity
                    or len(smoke.get("selected_ids", [])) != 3):
                raise RuntimeError("valid 3-ID smoke proof for this exact runner is required")
            result = run_full(out, rows, runtime, smoke)
            status = json.loads(status_path.read_text())
        print(json.dumps(result if isinstance(result, dict) else {"result": str(result)}, sort_keys=True))
    except Exception as exc:
        current = json.loads(status_path.read_text()) if status_path.exists() else status
        current.update(phase="error", error=f"{type(exc).__name__}: {exc}",
                       failed_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        atomic_json(status_path, current)
        raise


if __name__ == "__main__":
    main()
