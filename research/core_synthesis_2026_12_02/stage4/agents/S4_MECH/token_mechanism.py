#!/usr/bin/env python3
"""Mechanism diagnostics on already-cached exposed UCR / DEV-A layer-12 tokens.

This script deliberately refuses a cache miss: it never encodes images.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
STAGE4 = HERE.parents[1]
ROOT = Path("/Users/kuo/Desktop/code/tsrd-core")
MAIN = STAGE4 / "agents/S4_MAIN"
SP = Path("/private/tmp/claude-501/-Users-kuo-Desktop-code-time-series-research-discovery/5fb41114-37c0-41ee-8ecd-4fa51445ddbd/scratchpad")
sys.path.insert(0, str(MAIN))
import lab  # noqa: E402
from e1_scale_align import NAMES as PROTO_NAMES  # noqa: E402
from e4_axis_debias import knn_cross  # noqa: E402

SEED = 202712060602
SIDE, D, STRIDE, WIN = 15, 896, 60, 240


def pair_selection(starts, cap=200_000, seed=0):
    specs, total, offset = [], 0, 0
    starts = np.asarray(starts)
    for j in (1, 2, 3):
        shift = j * STRIDE / 16.0
        i0, frac = int(np.floor(shift)), shift - np.floor(shift)
        cmax = SIDE - 1 - i0 - (1 if frac > 0 else 0)
        cols = np.arange(cmax + 1)
        pairs = np.flatnonzero(starts[j:] - starts[:-j] == j * STRIDE)
        count = len(pairs) * SIDE * len(cols)
        if count:
            specs.append((j, i0, frac, cols, pairs, count, offset))
            total += count
            offset += count
    selected = (
        np.sort(np.random.default_rng(seed).choice(total, cap, replace=False))
        if total > cap else np.arange(total, dtype=np.int64)
    )
    return specs, selected, total


def pair_batches(record, posmean, specs, selected, batch_size=8192):
    z = record["tok"].reshape(-1, SIDE, SIDE, D)
    starts, y = record["starts"], record["y"]
    view_event = np.asarray([bool(y[s:s + WIN].any()) for s in starts])
    dark = 1.0 - record["imgs"].astype(np.float64).reshape(
        len(starts), SIDE, 16, SIDE, 16
    ).mean((2, 4)) / 255.0
    for j, i0, frac, cols, pairs, count, offset in specs:
        lo = np.searchsorted(selected, offset, side="left")
        hi = np.searchsorted(selected, offset + count, side="left")
        seg = selected[lo:hi] - offset
        width = len(cols)
        for begin in range(0, len(seg), batch_size):
            flat = seg[begin:begin + batch_size]
            pi = flat // (SIDE * width)
            rem = flat % (SIDE * width)
            row, ci = rem // width, rem % width
            wi, c = pairs[pi], cols[ci]
            c0 = c + i0
            a = np.asarray(z[wi + j, row, c], dtype=np.float64)
            b0 = np.asarray(z[wi, row, c0], dtype=np.float64)
            if frac:
                b1 = np.asarray(z[wi, row, c0 + 1], dtype=np.float64)
                b = (1.0 - frac) * b0 + frac * b1
                mb = ((1.0 - frac) * posmean[row, c0] +
                      frac * posmean[row, c0 + 1]) if posmean is not None else None
                db = ((1.0 - frac) * dark[wi, row, c0] +
                      frac * dark[wi, row, c0 + 1])
            else:
                b, mb = b0, posmean[row, c0] if posmean is not None else None
                db = dark[wi, row, c0]
            delta = a - b
            delta_pc = (delta - (posmean[row, c] - mb)) if posmean is not None else None
            yield {
                "delta": delta, "delta_pc": delta_pc, "darkdiff": np.abs(dark[wi + j, row, c] - db),
                "context": view_event[wi] | view_event[wi + j],
            }


def nuisance_covariance(record, posmean):
    specs, selected, available = pair_selection(record["starts"])
    raw_sum = np.zeros((D, D), dtype=np.float64)
    pc_sum = np.zeros((D, D), dtype=np.float64)
    used = 0
    for batch in pair_batches(record, posmean, specs, selected):
        raw_sum += batch["delta"].T @ batch["delta"]
        pc_sum += batch["delta_pc"].T @ batch["delta_pc"]
        used += len(batch["delta"])
    return raw_sum / (2 * used), pc_sum / (2 * used), used, available, specs, selected


def invsqrt(cov, shrink=0.1):
    d = cov.shape[0]
    shrunk = (1 - shrink) * cov
    shrunk.flat[::d + 1] += shrink * np.trace(cov) / d
    eig, vec = np.linalg.eigh(shrunk)
    return (vec * np.maximum(eig, max(1e-12, float(eig[-1]) * 1e-12)) ** -0.5) @ vec.T


def fit_zca_stream(z, posmean=None, shrink=0.1, block_views=16):
    n = len(z)
    mean_sum = np.zeros(D, dtype=np.float64)
    for i in range(0, n, block_views):
        block = np.asarray(z[i:i + block_views], dtype=np.float64)
        if posmean is not None:
            block -= posmean[None, ...]
        mean_sum += block.sum(axis=(0, 1, 2))
    mean = mean_sum / (n * SIDE * SIDE)
    cov_sum = np.zeros((D, D), dtype=np.float64)
    for i in range(0, n, block_views):
        block = np.asarray(z[i:i + block_views], dtype=np.float64)
        if posmean is not None:
            block -= posmean[None, ...]
        x = block.reshape(-1, D) - mean
        cov_sum += x.T @ x
    cov = cov_sum / (n * SIDE * SIDE)
    return mean, invsqrt(cov, shrink)


def apply_to_selected(z, indices, method, posmean, state):
    x = np.asarray(z[indices], dtype=np.float64)
    if method == "X12":
        return x.reshape(len(indices), SIDE * SIDE, D).astype(np.float32)
    if method == "W12":
        mean, matrix = state["W"]
        return ((x.reshape(-1, D) - mean) @ matrix).reshape(len(indices), SIDE * SIDE, D).astype(np.float32)
    if method == "PW12":
        mean, matrix = state["PW"]
        x -= posmean[None, ...]
        return ((x.reshape(-1, D) - mean) @ matrix).reshape(len(indices), SIDE * SIDE, D).astype(np.float32)
    if method == "NWP12":
        x -= posmean[None, ...]
        return (x.reshape(-1, D) @ state["NWP"]).reshape(len(indices), SIDE * SIDE, D).astype(np.float32)
    raise ValueError(method)


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_record(name: str, layers: tuple[int, ...]):
    x, y, tr = lab.load_tsbad(name)
    z = lab.own(x)
    starts = lab.starts_of(len(x), WIN, STRIDE)
    imgs = np.stack([lab.draw(z[s:s + WIN]) for s in starts]).astype(np.uint8)
    key = lab._sha(imgs)[:24] + "_" + "-".join(map(str, layers))
    path = lab.CACHE / f"tok_{key}.npz"
    if not path.is_file():
        return None, {"series": name, "layers": list(layers), "cache": str(path), "status": "MISSING"}
    with np.load(path, allow_pickle=False) as npz:
        tok = np.asarray(npz["L12"], dtype=np.float32)
    if tok.shape != (len(starts), SIDE * SIDE, D):
        raise ValueError(f"{name}: bad cache token shape {tok.shape}")
    return {
        "name": name, "x": x, "y": np.asarray(y, bool), "starts": starts,
        "imgs": imgs, "tok": tok, "train_end": int(tr),
        "group": "PROTO-12" if name in PROTO_NAMES else "DEV-A-UCR-linked",
        "token_sha256": hashlib.sha256(np.ascontiguousarray(tok).view(np.uint8)).hexdigest(),
        "image_sha256": lab._sha(imgs),
    }, {"series": name, "layers": list(layers), "cache": str(path), "status": "HIT"}


def cov_decomposition(record):
    z = record["tok"].reshape(-1, SIDE, SIDE, D)
    n = len(z)
    pos = z.mean(axis=0, dtype=np.float64)
    global_mean = z.mean(axis=(0, 1, 2), dtype=np.float64)
    posc = pos - global_mean
    cov_pos = posc.reshape(-1, D).T @ posc.reshape(-1, D) / (SIDE * SIDE)
    resid_sum = np.zeros((D, D), dtype=np.float64)
    for i in range(0, n, 16):
        x = np.asarray(z[i:i + 16], dtype=np.float64) - pos[None, ...]
        x = x.reshape(-1, D)
        resid_sum += x.T @ x
    cov_resid = resid_sum / (n * SIDE * SIDE)
    cov_total = cov_pos + cov_resid

    row = pos.mean(axis=1) - global_mean
    col = pos.mean(axis=0) - global_mean
    row_grid = np.broadcast_to(row[:, None, :], pos.shape)
    col_grid = np.broadcast_to(col[None, :, :], pos.shape)
    interaction = pos - global_mean - row_grid - col_grid
    row_trace = float(np.square(row_grid).sum() / (SIDE * SIDE))
    col_trace = float(np.square(col_grid).sum() / (SIDE * SIDE))
    interaction_trace = float(np.square(interaction).sum() / (SIDE * SIDE))

    raw_n, cov_n_pc, pair_count, available, specs, selected = nuisance_covariance(record, pos)
    evals, evecs = np.linalg.eigh(raw_n)
    order = np.argsort(evals)[::-1]
    topvec = evecs[:, order[:5]]
    dark = 1.0 - record["imgs"].astype(np.float64).reshape(
        n, SIDE, 16, SIDE, 16
    ).mean((2, 4)) / 255.0
    n_token = n * SIDE * SIDE
    score_sum, score_sq, score_dark = np.zeros(5), np.zeros(5), np.zeros(5)
    dark_sum = dark_sq = 0.0
    for i in range(0, n, 16):
        x = np.asarray(z[i:i + 16], dtype=np.float64).reshape(-1, D) - global_mean
        p = x @ topvec
        d = dark[i:i + 16].reshape(-1)
        score_sum += p.sum(axis=0)
        score_sq += np.square(p).sum(axis=0)
        score_dark += p.T @ d
        dark_sum += d.sum()
        dark_sq += np.square(d).sum()
    score_var = np.maximum(score_sq / n_token - np.square(score_sum / n_token), 1e-15)
    dark_var = max(dark_sq / n_token - (dark_sum / n_token) ** 2, 1e-15)
    r_dark = (score_dark / n_token - score_sum / n_token * dark_sum / n_token) / np.sqrt(score_var * dark_var)

    delta_proj, dark_diff, contexts = [], [], []
    for b in pair_batches(record, pos, specs, selected):
        delta_proj.append(b["delta"] @ topvec)
        dark_diff.append(b["darkdiff"])
        contexts.append(b["context"])
    delta_proj = np.concatenate(delta_proj)
    dark_diff = np.concatenate(dark_diff)
    context = np.concatenate(contexts)
    top_rows = []
    for rank, idx in enumerate(order[:5]):
        p = delta_proj[:, rank]
        pos_projection = posc.reshape(-1, D) @ topvec[:, rank]
        event_energy = float(np.mean(p[context] ** 2)) if context.any() else np.nan
        normal_energy = float(np.mean(p[~context] ** 2)) if (~context).any() else np.nan
        top_rows.append({
            "series": record["name"], "group": record["group"], "rank": rank + 1,
            "eigenvalue": float(evals[idx]),
            "eigenvalue_share": float(evals[idx] / max(evals.sum(), 1e-15)),
            "cumulative_top5_share": float(evals[order[:rank + 1]].sum() / max(evals.sum(), 1e-15)),
            "position_mean_variance_share": float(np.square(pos_projection).mean() / score_var[rank]),
            "token_projection_darkness_pearson": float(r_dark[rank]),
            "abs_delta_projection_darkness_difference_spearman": float(
                spearmanr(np.abs(p), dark_diff).statistic
            ),
            "event_context_delta_energy_ratio": event_energy / normal_energy if normal_energy > 0 else np.nan,
            "event_context_pairs": int(context.sum()), "total_delta_pairs": int(len(context)),
        })
    trace_total, trace_pos = float(np.trace(cov_total)), float(np.trace(cov_pos))
    trace_resid, trace_rawn, trace_npc = float(np.trace(cov_resid)), float(np.trace(raw_n)), float(np.trace(cov_n_pc))
    summary = {
        "series": record["name"], "group": record["group"], "T": len(record["x"]),
        "n_views": n, "nuisance_pair_count": pair_count, "nuisance_pair_available_count": available,
        "token_covariance_trace_reconstructed": trace_total, "position_mean_trace": trace_pos,
        "position_variance_share": trace_pos / trace_total if trace_total else np.nan,
        "row_effect_trace": row_trace, "row_effect_share_total": row_trace / trace_total,
        "column_effect_trace": col_trace, "column_effect_share_total": col_trace / trace_total,
        "position_interaction_trace": interaction_trace,
        "position_interaction_share_total": interaction_trace / trace_total,
        "within_position_residual_trace": trace_resid, "raw_sigmaN_trace": trace_rawn,
        "raw_sigmaN_share_total": trace_rawn / trace_total if trace_total else np.nan,
        "position_corrected_sigmaN_trace": trace_npc,
        "position_corrected_sigmaN_share_residual": trace_npc / trace_resid if trace_resid else np.nan,
        "residual_content_trace_proxy": trace_resid - trace_npc,
        "residual_content_share_total_proxy": (trace_resid - trace_npc) / trace_total if trace_total else np.nan,
        "token_sha256": record["token_sha256"],
    }
    state = {"posmean": pos, "raw_n": raw_n, "NWP": invsqrt(raw_n, .1)}
    return summary, top_rows, state


def patch_labels(record):
    n = len(record["starts"])
    labels = np.zeros((n, SIDE * SIDE), dtype=bool)
    for i, start in enumerate(record["starts"]):
        for c in range(SIDE):
            a, b = int(start + c * 16), int(start + (c + 1) * 16)
            hit = bool(record["y"][a:min(b, len(record["y"]))].any())
            if hit:
                labels[i, c::SIDE] = True
    return labels


def patch_nn(record, state):
    """Label-aware diagnostic only; uniform query/reference subsampling."""
    import torch
    n = len(record["starts"])
    ref_idx = np.arange(n) if n <= 400 else np.unique(np.linspace(0, n - 1, 400).round().astype(int))
    qry_idx = np.arange(n) if n <= 128 else np.unique(np.linspace(0, n - 1, 128).round().astype(int))
    qstarts, rstarts = record["starts"][qry_idx], record["starts"][ref_idx]
    excl = np.abs(qstarts[:, None] - rstarts[None, :]) < WIN
    masks = patch_labels(record)[qry_idx]
    z = record["tok"].reshape(-1, SIDE, SIDE, D)
    state["W"] = fit_zca_stream(z, None, .1)
    state["PW"] = fit_zca_stream(z, state["posmean"], .1)
    names = ("X12", "W12", "PW12", "NWP12")
    out, mps_knn_seconds = [], 0.0
    for method in names:
        q = apply_to_selected(z, qry_idx, method, state["posmean"], state)
        r = apply_to_selected(z, ref_idx, method, state["posmean"], state)
        use_mps = torch.backends.mps.is_available()
        if use_mps:
            torch.mps.synchronize()
        t0 = time.perf_counter()
        distances = knn_cross(q, r, excl, k=3)
        if use_mps:
            torch.mps.synchronize()
            mps_knn_seconds += time.perf_counter() - t0
        pos, neg = distances[masks], distances[~masks]
        if len(pos) == 0 or len(neg) == 0:
            continue
        med_neg, med_pos = float(np.median(neg)), float(np.median(pos))
        mad_neg = 1.4826 * float(np.median(np.abs(neg - med_neg)))
        scale = mad_neg if mad_neg > 1e-12 else float(np.std(neg) + 1e-12)
        from sklearn.metrics import average_precision_score
        out.append({
            "series": record["name"], "group": record["group"], "method": method,
            "n_query_views": len(qry_idx), "n_reference_views": len(ref_idx),
            "n_anomaly_patches": int(len(pos)), "n_normal_patches": int(len(neg)),
            "normal_nn_median": med_neg, "normal_nn_iqr": float(np.quantile(neg, .75) - np.quantile(neg, .25)),
            "anomaly_nn_median": med_pos, "anomaly_nn_iqr": float(np.quantile(pos, .75) - np.quantile(pos, .25)),
            "anomaly_vs_normal_robust_z": (med_pos - med_neg) / scale,
            "patch_ap": float(average_precision_score(masks.ravel().astype(int), distances.ravel())),
            "token_sha256": record["token_sha256"],
        })
    return out, mps_knn_seconds


def main():
    cache_status, specs = [], [(name, (6, 9, 12)) for name in PROTO_NAMES]
    dev = pd.read_csv(MAIN / "e5_deva_sample.csv")
    dev = dev[dev["family"] == "UCR-linked-source"]
    for name in dev["series"].str.replace(".csv", "", regex=False):
        if name in PROTO_NAMES:
            continue
        specs.append((name, (12,)))
    decomp_rows, direction_rows, patch_rows = [], [], []
    mps_knn_seconds = 0.0
    patch_wall_seconds = 0.0
    import gc
    import torch
    for i, (name, layers) in enumerate(specs, 1):
        record, status = cache_record(name, layers)
        cache_status.append(status)
        if record is None:
            print(f"{i}/{len(specs)} MISSING {name}", flush=True)
            continue
        t0 = time.time()
        decomp, directions, state = cov_decomposition(record)
        decomp_rows.append(decomp)
        direction_rows.extend(directions)
        t1 = time.time()
        patch_t0 = time.time()
        rows, gpu_seconds = patch_nn(record, state)
        patch_rows.extend(rows)
        patch_wall_seconds += time.time() - patch_t0
        mps_knn_seconds += gpu_seconds
        try:
            torch.mps.synchronize()
            torch.mps.empty_cache()
        except Exception:
            pass
        print(f"{i}/{len(specs)} {record['group']} {record['name']} "
              f"views={len(record['starts'])} patch_wall={time.time()-patch_t0:.2f} "
              f"mps_knn={gpu_seconds:.2f}", flush=True)
        del record, state
        gc.collect()
    pd.DataFrame(cache_status).to_csv(HERE / "token_cache_audit.csv", index=False)
    pd.DataFrame(decomp_rows).to_csv(HERE / "covariance_decomposition.csv", index=False)
    pd.DataFrame(direction_rows).to_csv(HERE / "nuisance_direction_diagnostics.csv", index=False)
    patch = pd.DataFrame(patch_rows)
    patch.to_csv(HERE / "patch_distance_contrast.csv", index=False)
    if not patch.empty:
        (patch.groupby(["group", "method"])[[
            "normal_nn_median", "anomaly_nn_median", "anomaly_vs_normal_robust_z", "patch_ap"
        ]].agg(["mean", "median", "count"]).reset_index()
         .to_csv(HERE / "patch_distance_summary.csv", index=False))
    run = {
        "seed": SEED, "n_records": len(decomp_rows),
        "proto_count": sum(r["group"] == "PROTO-12" for r in decomp_rows),
        "dev_a_ucr_linked_count": sum(r["group"] == "DEV-A-UCR-linked" for r in decomp_rows),
        "cached_token_mps_knn_seconds": mps_knn_seconds,
        "patch_scoring_wall_seconds": patch_wall_seconds,
        "script_sha256": sha256(Path(__file__)),
        "cache_misses": [x["series"] for x in cache_status if x["status"] != "HIT"],
        "encode_forwards": 0,
        "methods": ["X12", "W12", "PW12", "NWP12"],
        "nuisance_fit": "same-content j=1,2,3 interpolated pairs; deterministic RNG seed 0; 200k cap; lambda=.1",
        "covariance_component_note": "SigmaN after position removal and residual-content trace are operational proxies, not an orthogonal causal variance decomposition",
        "patch_label_rule": "positive if the 16-point temporal span of a P patch column intersects any DEV annotation",
        "query_sample_cap": 128, "reference_sample_cap": 400,
    }
    (HERE / "token_mechanism_metadata.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run), flush=True)


if __name__ == "__main__":
    main()
