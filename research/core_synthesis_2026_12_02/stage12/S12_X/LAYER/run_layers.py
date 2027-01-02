#!/usr/bin/env python3
"""FP32, one-forward-per-series middle-layer readout experiment; run on kuo."""
import argparse
import csv
import gc
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import xlib as L
import s4_vit4ts as s4
import s7_p1 as b0
import encode_s7_tokens as enc
import a_run
from a_run import ENCODER, WEIGHTS
from make_pool import build as build_pool

HERE = Path(__file__).resolve().parent
X = L.X
HARNESS = Path(s4.__file__).resolve().parent
LAYERS = (4, 6, 8, 10, 12)
SINGLE_SYSTEMS = tuple(f"L{k}" for k in LAYERS)
SYSTEMS = ("B0",) + SINGLE_SYSTEMS + ("M5", "W6")
FUSIONS = {
    **{f"B0+L{k}": f"L{k}" for k in (4, 6, 8, 10)},
    "B0+M5": "M5",
    "B0+W6": "W6",
}
MODES = ("mean", "max")
VERSION = "S12-X-LAYER-FP32-v1"
W, STEP = 240, 60
CACHE = Path.home() / "layer_cache_s12_layer"
CACHE_LIMIT = 80 * 1024**3
LAYER_WEIGHTS = 896


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def pool_rows():
    path = HERE / "pool.csv"
    if not path.exists():
        build_pool()
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 109 or len({r["group_id"] for r in rows}) != 9:
        raise ValueError("pool.csv must contain the preregistered 109 E==1 IDs / 9 groups")
    return rows


def starts_for(T):
    return np.arange(0, T - W + 1, STEP, dtype=np.int64)


def fingerprint(row, x, starts):
    raw = np.ascontiguousarray(x, dtype=np.float64)
    return {
        "version": VERSION,
        "id": row["id"],
        "W": W,
        "starts_sha256": sha_bytes(starts.tobytes()),
        "input_sha256": sha_bytes(raw.tobytes()),
        "encoder": ENCODER,
        "weights_sha256": WEIGHTS,
        "runner_sha256": L.sha_file(Path(__file__)),
        "s7_readout_sha256": L.sha_file(Path(b0.__file__)),
        "s4_harness_sha256": L.sha_file(Path(s4.__file__)),
        "encoder_loader_sha256": L.sha_file(Path(enc.__file__)),
        "xlib_sha256": L.sha_file(Path(L.__file__)),
        "a_run_contract_sha256": L.sha_file(Path(a_run.__file__)),
        "w6_readout_sha256": L.sha_file(X / "B/b_run.py"),
        "layers": list(LAYERS),
        "dtype": "float32",
        "token_shape_per_view": [225, LAYER_WEIGHTS],
        "render": "Agg 240x240; whole-series preprocess; lw1; marker * .1; x=[s,s+W-1]",
        "batch_size": 32,
    }


def cache_paths(sid):
    key = L.key(sid)
    return CACHE / f"{key}.npz", CACHE / f"{key}.json"


def cache_valid(row, x, starts):
    data_path, meta_path = cache_paths(row["id"])
    if not data_path.exists() or not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text())
        if meta.get("fingerprint") != fingerprint(row, x, starts):
            return False
        baseline_path = L.STORE / L.key(row["id"]) / "B0.npy"
        if meta.get("baseline_sha256") != L.sha_file(baseline_path):
            return False
        if meta.get("scores_sha256") != L.sha_file(data_path):
            return False
        with np.load(data_path, allow_pickle=False) as f:
            if set(f.files) != {"B0", "L4", "L6", "L8", "L10", "L12", "M5", "W6"}:
                return False
            if any(f[k].shape != (len(x),) or f[k].dtype != np.float32 for k in f.files):
                return False
            if any(not np.isfinite(f[k]).all() for k in f.files):
                return False
        return True
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def save_cache(row, x, starts, scores, timing, baseline_sha):
    CACHE.mkdir(parents=True, exist_ok=True)
    data_path, meta_path = cache_paths(row["id"])
    used = sum(p.stat().st_size for p in CACHE.rglob("*") if p.is_file())
    if used >= CACHE_LIMIT:
        raise RuntimeError(f"score cache already exceeds 80 GB: {used} bytes")
    tmp = data_path.with_name(data_path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **scores)
    if used + tmp.stat().st_size > CACHE_LIMIT:
        tmp.unlink()
        raise RuntimeError("score cache would exceed 80 GB")
    tmp.replace(data_path)
    meta = {
        "fingerprint": fingerprint(row, x, starts),
        "baseline_sha256": baseline_sha,
        "scores_sha256": L.sha_file(data_path),
        "scores_bytes": data_path.stat().st_size,
        "n_views": int(len(starts)),
        "timing_seconds": timing,
    }
    temp_meta = meta_path.with_suffix(".tmp")
    temp_meta.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    temp_meta.replace(meta_path)


def batch_first(tokens, batch):
    if tokens.ndim != 3:
        raise ValueError(f"expected 3D transformer output, got {tuple(tokens.shape)}")
    if tokens.shape[0] == 226:
        tokens = tokens.transpose(0, 1)
    if tokens.shape[0] != batch or tokens.shape[1] != 226 or tokens.shape[2] != LAYER_WEIGHTS:
        raise ValueError(f"unexpected token shape {tuple(tokens.shape)}")
    return tokens[:, 1:, :]


@torch.no_grad()
def encode_layers(model, preprocess, row, x, starts):
    T = len(x)
    required = len(starts) * 225 * LAYER_WEIGHTS * 4 * (len(LAYERS) + 1)
    available = memory_available_bytes()
    if available is not None and available < required + 6 * 1024**3:
        raise RuntimeError(
            f"{row['id']}: need {required / 1024**3:.1f} GiB host RAM plus 6 GiB reserve"
        )
    z = np.asarray(preprocess(x), dtype=np.float64)
    if len(z.reshape(-1)) != T:
        raise ValueError("preprocess changed series length")
    raw = {
        k: np.empty((len(starts), 225, LAYER_WEIGHTS), dtype=np.float32)
        for k in LAYERS
    }
    captured = {}
    hooks = []

    def hook_for(k):
        def capture(_module, _inputs, output):
            captured[k] = output.detach()
        return capture

    for k in LAYERS[:-1]:
        block = model.model.visual.transformer.resblocks[k - 1]
        hooks.append(block.register_forward_hook(hook_for(k)))

    t0 = time.monotonic()
    try:
        # Same W240/S60 membership and batch order as the official A0 encoder.
        for j, images in L.render(z, W, starts):
            captured.clear()
            out = model.encode_image(torch.from_numpy(images).cuda(), 16, use_mask=False)[2]
            count = len(images)
            for k in LAYERS[:-1]:
                if k not in captured:
                    raise RuntimeError(f"missing transformer block {k} hook")
                raw[k][j:j + count] = batch_first(captured[k], count).float().cpu().numpy()
            raw[12][j:j + count] = out.squeeze(2).float().cpu().numpy()
            captured.clear()
            del out
        torch.cuda.synchronize()
    finally:
        for hook in hooks:
            hook.remove()
        captured.clear()
    return raw, time.monotonic() - t0


def official_points(grids, starts, T):
    b0.W = W
    return b0.patch_grids_to_official_points(
        grids, starts, T, HARNESS, device="cuda"
    ).astype(np.float32, copy=False)


@torch.no_grad()
def om_perm_grid(feats, starts, refs):
    """W6 OM-PERM readout, matching B/b_run.py v2's row-mean column costs."""
    sys.path.insert(0, str(X / "B"))
    import b_run

    n, _, d = feats.shape
    colf = np.empty((n, 15, d), dtype=np.float32)
    for i in range(0, n, 256):
        colf[i:i + 256] = np.asarray(feats[i:i + 256], dtype=np.float32).reshape(
            -1, 15, 15, d
        ).mean(1)
    bank = L.normalize(torch.as_tensor(np.ascontiguousarray(colf[refs]), device="cuda"))
    sr = torch.as_tensor(starts[refs], device="cuda")
    grid = np.empty((n, 225), dtype=np.float32)
    col_ids = torch.arange(225, device="cuda") % 15
    for q0 in range(0, n, L.QB):
        ids = np.arange(q0, min(q0 + L.QB, n))
        qc = L.normalize(torch.as_tensor(np.ascontiguousarray(colf[ids]), device="cuda"))
        D = (0.5 * (1 - torch.einsum("qjd,rkd->qrjk", qc, bank))).contiguous()
        Q, R = D.shape[:2]
        c = b_run.sinkhorn_cost(D.reshape(-1, 15, 15)).reshape(Q, R, 15)
        legal = torch.as_tensor(
            np.abs(starts[refs][None, :] - starts[ids][:, None]) >= W,
            dtype=torch.bool, device="cuda",
        )
        whole = torch.where(legal, c.mean(-1), torch.inf)
        count = legal.sum(-1)
        k = torch.ceil(count.float() * 0.30).long().clamp(min=1)
        order = whole.argsort(-1)
        rank = order.argsort(-1)
        selected = (rank < k[:, None]) & legal
        cols = torch.where(selected[..., None], c, 0).sum(1)
        cols = cols / selected.sum(1).clamp(min=1)[:, None]
        grid[ids] = cols[:, col_ids].cpu().numpy()
        del D, c, whole, order, rank, selected, cols, qc
    return grid


def readout(raw, starts, refs, T, cut, with_perm=False):
    scratch_root = CACHE / "pcw_tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    result = {}
    with tempfile.TemporaryDirectory(prefix="layer-pcw-", dir=scratch_root) as td:
        t0 = time.monotonic()
        feats = b0.fit_pcw_official(
            raw, harness_dir=HARNESS, scratch_dir=Path(td)
        )
        pcw_sec = time.monotonic() - t0
        t0 = time.monotonic()
        grids, nlegal = L.knn_unrestricted(feats, starts, refs, W, b0)
        knn_sec = time.monotonic() - t0
        result["B0"] = official_points(grids, starts, T)
        qtest = starts + W > cut
        times = {"pcw_seconds": pcw_sec, "b0_readout_seconds": knn_sec}
        if with_perm:
            t0 = time.monotonic()
            pgrid = om_perm_grid(feats, starts, refs)
            result["W6"] = official_points(pgrid, starts, T)
            times["om_perm_seconds"] = time.monotonic() - t0
        result["legal_min"] = int(nlegal.min())
        result["legal_zero"] = int((nlegal == 0).sum())
        result["legal_test_lt3"] = int((nlegal[qtest] < 3).sum())
        result["usable_ref"] = bool(not np.any(nlegal[qtest] < 3))
        del feats, grids, nlegal
    return result, times


def process_one(model, preprocess, row, x):
    sid, T, cut = row["id"], int(row["T"]), int(row["train_end"])
    if len(x) != T:
        raise ValueError(f"{sid}: expected T={T}, got {len(x)}")
    starts = starts_for(T)
    raw, encode_sec = encode_layers(model, preprocess, row, x, starts)
    baseline_path = L.STORE / L.key(sid) / "B0.npy"
    baseline = np.asarray(np.load(baseline_path, allow_pickle=False), dtype=np.float32)
    if baseline.shape != (T,):
        raise ValueError(f"{sid}: B0 shape {baseline.shape} != {(T,)}")
    baseline_sha = L.sha_file(baseline_path)
    refs = b0.reference_ids(len(starts))
    if not len(refs):
        raise ValueError(f"{sid}: no B0 reference windows")

    scores = {"B0": baseline}
    timing = {"encode_seconds": encode_sec, "shared_forward_views": int(len(starts))}
    layer_raw = {}
    for k in LAYERS:
        layer_raw[k] = raw[k]
        result, elapsed = readout(
            raw[k], starts, refs, T, cut, with_perm=(k == 6)
        )
        name = f"L{k}"
        points = result["B0"]
        timing[name] = {
            **elapsed,
            "legal_min": result["legal_min"],
            "legal_zero": result["legal_zero"],
            "legal_test_lt3": result["legal_test_lt3"],
            "usable_ref": result["usable_ref"],
        }
        scores[name] = points
        if k == 6:
            scores["W6"] = result["W6"]
            timing["W6"] = {"om_perm_seconds": elapsed["om_perm_seconds"]}
        if k == 12:
            error = float(np.max(np.abs(points - baseline)))
            timing["L12"]["b0_store_max_abs"] = error
            timing["L12"]["parity_ok"] = bool(
                error == 0.0 and np.array_equal(points, baseline)
            )
        del result, points
        gc.collect()

    mean_raw = layer_raw[4].copy()
    for k in LAYERS[1:]:
        np.add(mean_raw, layer_raw[k], out=mean_raw)
    mean_raw *= np.float32(1.0 / len(LAYERS))
    result, elapsed = readout(mean_raw, starts, refs, T, cut)
    scores["M5"] = result["B0"]
    timing["M5"] = {
        **elapsed,
        "legal_min": result["legal_min"],
        "legal_zero": result["legal_zero"],
        "legal_test_lt3": result["legal_test_lt3"],
        "usable_ref": result["usable_ref"],
    }
    del result, mean_raw, layer_raw, raw
    gc.collect()
    return x, starts, scores, timing, baseline_sha


def memory_available_bytes():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def load_model():
    if memory_available_bytes() is not None and memory_available_bytes() < 6 * 1024**3:
        raise RuntimeError("MemAvailable is below 6 GiB")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.set_per_process_memory_fraction(0.25)
    args = SimpleNamespace(
        harness_dir=HARNESS,
        expected_commit="0be0fc5",
        upstream_src=L.DATA / "S4_BENCH/code/upstream/src",
        weights=Path.home() / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt",
    )
    _, _, _, model, preprocess, *_ = enc.load_encoder(args)
    if s4.WEIGHTS_SHA256 != WEIGHTS:
        raise RuntimeError(f"unexpected model weights: {s4.WEIGHTS_SHA256}")
    return model, preprocess


def robust_test_segment(signal, cut):
    p = np.asarray(signal[cut:], dtype=np.float64)
    p = p[np.isfinite(p)]
    if not len(p) or np.ptp(p) == 0:
        return None, "constant_or_empty"
    q1, med, q3 = np.quantile(p, [0.25, 0.50, 0.75])
    iqr = float(q3 - q1)
    if not iqr > 0:
        return None, "zero_iqr"
    return (np.asarray(signal, dtype=np.float64) - med) / iqr, {
        "median": float(med), "iqr": iqr, "reason": "ok",
    }


def make_system_scores(scores, cut, usable_ref):
    systems = {k: np.asarray(scores[k], dtype=np.float64) for k in SYSTEMS}
    calibration = {}
    fused = {}
    for name, second in FUSIONS.items():
        zb, ib = robust_test_segment(systems["B0"], cut)
        zs, isec = robust_test_segment(systems[second], cut)
        if not usable_ref.get(second, False) or zb is None or zs is None:
            fused[name + "/mean"] = systems["B0"].copy()
            fused[name + "/max"] = systems["B0"].copy()
            fallback = "B0_branch_or_calibration_unusable"
        else:
            fused[name + "/mean"] = (zb + zs) / 2
            fused[name + "/max"] = np.maximum(zb, zs)
            fallback = ""
        calibration[name] = {
            "b0": ib if isinstance(ib, dict) else {"reason": ib},
            "second": isec if isinstance(isec, dict) else {"reason": isec},
            "fallback": fallback,
        }
    return {**systems, **fused}, calibration


def count_segments(mask):
    mask = np.asarray(mask, dtype=bool)
    return int(mask[0]) + int(np.sum(mask[1:] & ~mask[:-1])) if len(mask) else 0


def select_candidates(signal):
    """S12-FUSE/L common.select: mean windows, earlier tie, greedy NMS, ceil 1%."""
    windows = np.lib.stride_tricks.sliding_window_view(np.asarray(signal), W)[::STEP]
    scores = windows.mean(axis=1)
    starts = np.arange(len(scores), dtype=np.int64) * STEP
    budget = math.ceil(len(starts) * 0.01)
    selected = []
    for i in np.lexsort((starts, -scores)):
        if all(abs(starts[i] - old) >= 120 for old in selected):
            selected.append(int(starts[i]))
            if len(selected) == budget:
                return selected
    raise ValueError("NMS could not fill the fixed alert budget")


def readout_cost(system, timing):
    if system == "B0":
        return 0.0
    branch = FUSIONS.get(system.rsplit("/", 1)[0], system)
    if branch == "W6":
        return float(
            timing.get("L6", {}).get("pcw_seconds", 0.0)
            + timing.get("W6", {}).get("om_perm_seconds", 0.0)
        )
    return float(
        timing.get(branch, {}).get("pcw_seconds", 0.0)
        + timing.get(branch, {}).get("b0_readout_seconds", 0.0)
    )


def evaluate_one(row, x, y, scores, timing, s4_metrics):
    sid, cut, T = row["id"], int(row["train_end"]), len(y)
    stop_abs = T // STEP * STEP
    test_y = np.asarray(y[cut:], dtype=np.uint8)
    test_x = np.asarray(x[cut:], dtype=np.float64)
    events = s4_metrics.events_from_label(test_y)
    usable_ref = {
        k: bool(timing.get(k, {}).get("usable_ref", False))
        for k in ("L4", "L6", "L8", "L10", "M5")
    }
    usable_ref["W6"] = usable_ref["L6"]
    usable_ref["B0"] = True
    usable_ref["L12"] = bool(timing.get("L12", {}).get("parity_ok", False))
    systems, calibration = make_system_scores(scores, cut, usable_ref)
    per_system = {}
    branch_usable_by_system = {}
    selected_by_system = {}
    metrics_by_method = {}
    if np.any(test_y):
        metric_row = SimpleNamespace(
            id=sid, dataset=sid.split("::", 1)[0], family=row["stratum"], train_end=0,
        )
        official = s4_metrics.evaluate_one(
            metric_row, test_y, test_x,
            {k: v[cut:] for k, v in systems.items()},
        )
        for item in official:
            if item.get("scope") == "whole_series" and item.get("metric") in ("AUC-PR", "VUS-PR"):
                metrics_by_method.setdefault(item["method"], {})[item["metric"]] = item["value"]

    for system, signal in systems.items():
        test_signal = signal[cut:]
        stop = stop_abs - cut
        if stop < W:
            selected = np.zeros(0, dtype=np.int64)
        else:
            selected = np.asarray(select_candidates(test_signal[:stop]), dtype=np.int64)
        selected_by_system[system] = selected
        if len(events):
            event_array = np.asarray(events, dtype=np.int64)
            hit_matrix = (
                (selected[:, None] < event_array[None, :, 1])
                & (selected[:, None] + W > event_array[None, :, 0])
            )
        else:
            hit_matrix = np.zeros((len(selected), 0), dtype=bool)
        event_hit = hit_matrix.any(axis=0)
        normal_windows = int((~hit_matrix.any(axis=1)).sum())

        calibration_segment = signal[cut:]
        calibration_segment = calibration_segment[np.isfinite(calibration_segment)]
        tau = (
            float(np.quantile(calibration_segment, 0.99))
            if len(calibration_segment) else float("nan")
        )
        normal_points = test_y == 0
        false_points = (test_signal > tau) & normal_points if math.isfinite(tau) else np.zeros(len(test_y), bool)
        fp_segments = count_segments(false_points)
        event_count = len(events)
        sys_metrics = metrics_by_method.get(system, {})
        fused_name = system.rsplit("/", 1)[0]
        is_fusion = fused_name in FUSIONS
        if system == "B0":
            branch_usable = True
        elif system == "L12":
            branch_usable = usable_ref["L12"]
        elif fused_name in FUSIONS:
            branch_usable = usable_ref[FUSIONS[fused_name]]
        else:
            branch_usable = bool(usable_ref.get(system, False))
        branch_usable_by_system[system] = branch_usable
        per_system[system] = {
            "usable_ref": int(system == "B0" or is_fusion or branch_usable),
            "branch_usable": int(branch_usable),
            "n_events": event_count,
            "event_hits": int(event_hit.sum()),
            "event_recall": float(event_hit.mean()) if event_count else "",
            "ap": sys_metrics.get("AUC-PR", ""),
            "vus_pr": sys_metrics.get("VUS-PR", ""),
            "selected_windows": int(len(selected)),
            "fully_normal_windows": normal_windows,
            "normal_points": int(normal_points.sum()),
            "p99_false_points": int(false_points.sum()),
            "p99_false_segments": fp_segments,
            "p99_tau": tau,
            "readout_seconds": readout_cost(system, timing),
            "calibration_fallback": calibration.get(
                system.rsplit("/", 1)[0], {}
            ).get("fallback", ""),
        }

    event_rows = []
    base_hits = {
        system: {
            ev_i: bool((
                (selected_by_system[system] < b)
                & (selected_by_system[system] + W > a)
            ).any())
            for ev_i, (a, b) in enumerate(events)
        }
        for system in selected_by_system
    }
    for system, hits in base_hits.items():
        if system == "B0":
            continue
        second_name = FUSIONS.get(system.split("/", 1)[0])
        for ev_i, (a, b) in enumerate(events):
            base_hit = base_hits["B0"][ev_i]
            system_hit = hits[ev_i]
            second_hit = (
                base_hits[second_name][ev_i]
                and bool(usable_ref.get(second_name, False))
                if second_name else system_hit
            )
            if base_hit and system_hit:
                status = "retained"
            elif not base_hit and system_hit:
                status = "recovered"
            elif base_hit and not system_hit:
                status = "lost"
            else:
                status = "still_missed"
            event_rows.append({
                "id": sid, "group_id": row["group_id"], "system": system,
                "event_index": ev_i + 1, "event_start_test": a, "event_end_test": b,
                "b0_hit": int(base_hit), "second_single_hit": int(second_hit),
                "system_hit": int(system_hit), "status": status,
                "fusion_only": int(not base_hit and not second_hit and system_hit),
                "branch_usable": int(
                    usable_ref.get(second_name, False)
                    if second_name else branch_usable_by_system[system]
                ),
            })

    output_rows = []
    n_views = (T - W) // STEP + 1
    for system, m in per_system.items():
        output_rows.append({
            "id": sid, "group_id": row["group_id"], "system": system,
            **m, "encoded_views_shared": n_views,
            "views_per_1000_full_points": n_views * 1000 / T,
            "incremental_encode_views": 0,
            "encode_seconds_shared": float(timing.get("encode_seconds", 0.0)),
            "peak_gpu_allocated_bytes": int(timing.get("peak_gpu_allocated_bytes", 0)),
            "peak_gpu_reserved_bytes": int(timing.get("peak_gpu_reserved_bytes", 0)),
            "l12_b0_max_abs": float(timing.get("L12", {}).get("b0_store_max_abs", 0.0)),
            "l12_parity_ok": int(bool(timing.get("L12", {}).get("parity_ok", False))),
            "score_cache_version": VERSION,
        })
    return output_rows, event_rows, calibration


def write_csv(path, rows):
    if not rows and path.name == "events.csv":
        fields = (
            "id", "group_id", "system", "event_index", "event_start_test",
            "event_end_test", "b0_hit", "second_single_hit", "system_hit",
            "status", "fusion_only", "branch_usable",
        )
    elif not rows:
        raise ValueError(f"no rows to write: {path}")
    else:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="engineering smoke subset; do not use for final report")
    parser.add_argument("--ids", nargs="*", default=[])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    rows = pool_rows()
    if args.ids:
        wanted = set(args.ids)
        rows = [r for r in rows if r["id"] in wanted]
        if len(rows) != len(wanted):
            raise ValueError("requested ID is not in E==1 pool")
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("empty selection")

    CACHE.mkdir(parents=True, exist_ok=True)
    # Build raw input fingerprints before loading the model; completed series can resume.
    pending = []
    for row in rows:
        x, _ = L.load(row["id"])
        starts = starts_for(int(row["T"]))
        if args.force or not cache_valid(row, x, starts):
            pending.append(row)
        del x
    if pending:
        model, preprocess = load_model()
        for row in pending:
            sid = row["id"]
            x, _ = L.load(sid)
            starts = starts_for(int(row["T"]))
            print(time.strftime("%T"), "encode", sid, "T", len(x), "views", len(starts), flush=True)
            torch.cuda.reset_peak_memory_stats()
            x, starts, scores, timing, baseline_sha = process_one(model, preprocess, row, x)
            timing["peak_gpu_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
            timing["peak_gpu_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
            save_cache(row, x, starts, scores, timing, baseline_sha)
            print(time.strftime("%T"), "cached", sid, f"{timing['encode_seconds']:.1f}s", flush=True)
            del scores
            gc.collect()
        del model, preprocess
        torch.cuda.empty_cache()

    sys.path.insert(0, str(L.DATA / "S4_BENCH/code/harness"))
    import s4_metrics

    system_rows, event_rows, cache_rows = [], [], []
    for row in rows:
        sid, T, cut = row["id"], int(row["T"]), int(row["train_end"])
        x, y = L.load(sid)
        starts = starts_for(T)
        if not cache_valid(row, x, starts):
            raise RuntimeError(f"invalid/missing score cache for {sid}")
        data_path, meta_path = cache_paths(sid)
        meta = json.loads(meta_path.read_text())
        with np.load(data_path, allow_pickle=False) as f:
            scores = {k: f[k].copy() for k in f.files}
        base_path = L.STORE / L.key(sid) / "B0.npy"
        if L.sha_file(base_path) != meta["baseline_sha256"]:
            raise RuntimeError(f"B0 source changed for {sid}")
        # Equality is asserted during readout; keep a separate check on cached values.
        if not np.array_equal(scores["B0"], np.asarray(np.load(base_path), dtype=np.float32)):
            raise RuntimeError(f"cached B0 source mismatch for {sid}")
        out, events, calibration = evaluate_one(
            row, x, y, scores, meta["timing_seconds"], s4_metrics
        )
        system_rows.extend(out)
        event_rows.extend(events)
        cache_rows.append({
            "id": sid, "score_cache": data_path.name,
            "score_cache_sha256": meta["scores_sha256"],
            "input_sha256": meta["fingerprint"]["input_sha256"],
            "starts_sha256": meta["fingerprint"]["starts_sha256"],
            "baseline_sha256": meta["baseline_sha256"],
            "n_views": meta["n_views"],
            "l12_parity_ok": bool(meta["timing_seconds"]["L12"]["parity_ok"]),
            "l12_b0_max_abs": meta["timing_seconds"]["L12"]["b0_store_max_abs"],
            "calibration": calibration,
        })
        print(time.strftime("%T"), "evaluated", sid, flush=True)

    write_csv(HERE / "system_metrics.csv", system_rows)
    write_csv(HERE / "events.csv", event_rows)
    run = {
        "version": VERSION,
        "pool_csv_sha256": L.sha_file(HERE / "pool.csv"),
        "n_pool": 109,
        "n_scored": len(rows),
        "n_groups": len({r["group_id"] for r in rows}),
        "l12_parity_failures": [
            r["id"] for r in cache_rows if not r["l12_parity_ok"]
        ],
        "layers": list(LAYERS),
        "dtype": "float32",
        "W": W,
        "S": STEP,
        "ref_rule": "S7 reference_ids; legal abs(start_q-start_r)>=240",
        "pcw": "official S4 center_positions + fit_zca, independently per representation",
        "om_perm": "S12-X B v2 Sinkhorn epsilon=.05*matrix median, 50 iterations",
        "systems": list(SYSTEMS) + [f"{a}/{m}" for a in FUSIONS for m in MODES],
        "source_encoder": ENCODER,
        "weights_sha256": WEIGHTS,
        "runner_sha256": L.sha_file(Path(__file__)),
        "s7_readout_sha256": L.sha_file(Path(b0.__file__)),
        "s4_harness_sha256": L.sha_file(Path(s4.__file__)),
        "encoder_loader_sha256": L.sha_file(Path(enc.__file__)),
        "xlib_sha256": L.sha_file(Path(L.__file__)),
        "a_run_contract_sha256": L.sha_file(Path(a_run.__file__)),
        "w6_readout_sha256": L.sha_file(X / "B/b_run.py"),
        "python": sys.version,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
        "cuda_fraction": 0.25,
        "cuda_total_bytes": int(torch.cuda.get_device_properties(0).total_memory),
        "s4_metric_packages": s4_metrics.package_versions(),
        "cache_root": str(CACHE),
        "cache_records": cache_rows,
    }
    (HERE / "run.json").write_text(json.dumps(run, indent=2, sort_keys=True) + "\n")
    subprocess = __import__("subprocess")
    subprocess.run([sys.executable, str(HERE / "reproduce_tables.py")], check=True)
    print("DONE", f"series={len(rows)}", f"systems={len(system_rows)}", flush=True)


if __name__ == "__main__":
    main()
