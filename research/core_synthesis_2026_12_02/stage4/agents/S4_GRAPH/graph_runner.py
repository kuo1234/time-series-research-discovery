"""S4_GRAPH: cached-token window-similarity graph pilot and toy control.

All graph distances use every window as a graph node.  No encoder call is
permitted: this script loads the layer-12 npz directly and skips cache misses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
MAIN = Path.home() / "core2612/S4_MAIN/lab_remote/code"
if str(MAIN) not in sys.path:
    sys.path.insert(0, str(MAIN))
import lab  # noqa: E402
from e8_pw_design import pw  # noqa: E402

RNG_BOOT = 202712070402
K_GRAPH = 10
PPR_RESTART = 0.15
COARSE_GRID = 5
POOL_FACTOR = 3
PATCH_TOP = 3
W, STRIDE = 240, 60
SRC_TOY = [
    ("253_SVDB_id_17_Medical_tr_17803_1st_17903", 17803, 202712070201),
    ("237_SVDB_id_1_Medical_tr_11587_1st_11687", 11587, 202712070202),
    ("172_MITDB_id_3_Medical_tr_27274_1st_27374", 27274, 202712070203),
]


def sha256_bytes(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def cached_layer12(imgs: np.ndarray) -> tuple[np.ndarray | None, str, str]:
    """Return cached L12 tokens only.  Never call lab.tokens (which can encode)."""
    image_hash = sha256_bytes(imgs)
    key = image_hash[:24] + "_12"
    path = lab.CACHE / f"tok_{key}.npz"
    if not path.exists():
        return None, image_hash, str(path)
    with np.load(path) as z:
        if "L12" not in z.files:
            return None, image_hash, str(path)
        tok = z["L12"].astype(np.float32)
    if tok.shape != (len(imgs), 225, 896):
        raise ValueError(f"unexpected cached L12 shape {tok.shape} at {path}")
    return tok, image_hash, str(path)


def directed_oe_window_distance(z: np.ndarray, block: int = 8) -> np.ndarray:
    """Top-3 coarse-patch best-cross-position cosine distance, per ordered pair.

    z is normalized per pooled patch.  For query window i and reference window
    j, each query patch takes its minimum distance to any patch in j; the worst
    3/25 query-patch distances are averaged.  The 5x5 token grid comes from
    non-overlapping 3x3 average pooling of the cached 15x15 L12 grid.
    """
    n, p, d = z.shape
    flat_ref = z.reshape(n * p, d)
    out = np.empty((n, n), dtype=np.float32)
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        q = z[i0:i1].reshape((i1 - i0) * p, d)
        sims = q @ flat_ref.T
        sims = sims.reshape(i1 - i0, p, n, p).max(axis=3)
        dist = 0.5 * (1.0 - sims)
        out[i0:i1] = np.partition(dist, p - PATCH_TOP, axis=1)[:, -PATCH_TOP:, :].mean(axis=1)
    return out


def stitch_window_scores(win_score: np.ndarray, starts: np.ndarray, T: int) -> np.ndarray:
    out = np.zeros(T, dtype=np.float64)
    count = np.zeros(T, dtype=np.float64)
    for val, start in zip(win_score, starts):
        a = int(start)
        out[a:a + W] += float(val)
        count[a:a + W] += 1.0
    count[count == 0] = 1.0
    return out / count


def graph_scores(tok: np.ndarray, starts: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Build mutual-10NN graph and return PPR, component-size, bottleneck scores."""
    n = len(starts)
    # Fixed coarse pooling lowers the all-pairs set-distance cost without any
    # learned projection or additional encoder forward.
    pooled = tok.reshape(n, 15, 15, tok.shape[-1]).reshape(
        n, COARSE_GRID, POOL_FACTOR, COARSE_GRID, POOL_FACTOR, tok.shape[-1]
    ).mean(axis=(2, 4))
    norm = pooled / np.maximum(np.linalg.norm(pooled, axis=-1, keepdims=True), 1e-12)
    norm = norm.reshape(n, COARSE_GRID ** 2, tok.shape[-1])
    dist = directed_oe_window_distance(norm)
    dist = (dist + dist.T) * 0.5
    eligible = np.abs(starts[:, None] - starts[None, :]) >= W
    np.fill_diagonal(eligible, False)
    dist[~eligible] = np.inf

    neighbors = np.zeros((n, n), dtype=bool)
    sigma = np.full(n, 1e-6, dtype=np.float64)
    for i in range(n):
        ids = np.flatnonzero(eligible[i])
        if len(ids) == 0:
            continue
        order = ids[np.argsort(dist[i, ids], kind="stable")]
        k_i = min(K_GRAPH, len(order))
        neighbors[i, order[:k_i]] = True
        sigma[i] = max(float(dist[i, order[k_i - 1]]), 1e-6)

    mutual = neighbors & neighbors.T
    ii, jj = np.where(np.triu(mutual, 1))
    norm_cost = (dist[ii, jj].astype(np.float64) ** 2) / (sigma[ii] * sigma[jj])
    weights = np.exp(-np.minimum(norm_cost, 700.0))
    adj = sparse.csr_matrix((np.r_[weights, weights],
                             (np.r_[ii, jj], np.r_[jj, ii])), shape=(n, n))
    ncomp, labels = connected_components(adj, directed=False, return_labels=True)
    components = [np.flatnonzero(labels == c) for c in range(ncomp)]
    degree = np.asarray(adj.sum(axis=1)).ravel()
    source = min(components, key=lambda c: (-len(c), -float(degree[c].sum()), int(c.min())))
    is_source = np.zeros(n, dtype=bool)
    is_source[source] = True

    # PPR from a uniform personalization distribution over the largest component.
    teleport = is_source.astype(np.float64) / len(source)
    row_sum = degree.astype(np.float64)
    inv = np.divide(1.0, row_sum, out=np.zeros_like(row_sum), where=row_sum > 0)
    transition = sparse.diags(inv) @ adj
    ppr = teleport.copy()
    for _ in range(1000):
        dangling = float(ppr[row_sum == 0].sum())
        p_new = PPR_RESTART * teleport + (1.0 - PPR_RESTART) * (
            transition.T @ ppr + dangling * teleport
        )
        if np.abs(p_new - ppr).sum() < 1e-10:
            ppr = p_new
            break
        ppr = p_new
    ppr_score = -np.log(ppr + 1e-12)

    comp_size = np.bincount(labels, minlength=ncomp)
    size_score = -np.log(comp_size[labels].astype(np.float64) / max(n, 1))

    # Multi-source minimax path: minimize the maximum normalized edge cost.
    # All source-component nodes have distance zero.  Unreachable nodes are
    # assigned max(finite)+1, so the score remains finite for VUS-PR.
    try:
        from scipy.sparse.csgraph import dijkstra
        cost_adj = sparse.csr_matrix((np.r_[norm_cost, norm_cost],
                                      (np.r_[ii, jj], np.r_[jj, ii])), shape=(n, n))
        bottleneck = np.full(n, np.inf, dtype=np.float64)
        bottleneck[source] = 0.0
        # Widest-path formulation on edge capacity exp(-cost), transformed to
        # minimax costs; a deterministic heap implementation handles multiple roots.
        import heapq
        heap = [(0.0, int(s)) for s in source]
        heapq.heapify(heap)
        indptr, indices, edgecosts = cost_adj.indptr, cost_adj.indices, cost_adj.data
        while heap:
            cur, u = heapq.heappop(heap)
            if cur > bottleneck[u]:
                continue
            for q in range(indptr[u], indptr[u + 1]):
                v = int(indices[q])
                cand = max(cur, float(edgecosts[q]))
                if cand < bottleneck[v]:
                    bottleneck[v] = cand
                    heapq.heappush(heap, (cand, v))
        finite = np.isfinite(bottleneck)
        max_finite = float(bottleneck[finite].max()) if finite.any() else 0.0
        bottleneck[~finite] = max_finite + 1.0
    except Exception:
        raise

    stats = {
        "n_windows": int(n), "n_edges": int(len(ii)), "n_components": int(ncomp),
        "source_size": int(len(source)), "source_first_window": int(source.min()),
        "ppr_iterations_bound": 1000, "median_sigma": float(np.median(sigma)),
        "disconnected_fraction": float(np.mean(~is_source) if ncomp > 1 else 0.0),
        "coarse_grid": COARSE_GRID,
    }
    return {"PPR": ppr_score, "COMP": size_score, "BOTTLENECK": bottleneck}, stats


def metric_task(args):
    score, label = args
    return lab.metrics(score, label)


def make_toy_inputs():
    for name, cut, seed in SRC_TOY:
        x, y, _ = lab.load_tsbad(name)
        x, y = x[:cut], y[:cut]
        if len(x) < 10000 or np.asarray(y).any():
            raise ValueError(f"toy source precondition failed: {name}")
        base = x[:10000].astype(float).copy()
        scale = float(np.std(base))
        rng = np.random.default_rng(seed)
        pat = np.convolve(rng.normal(size=60), np.ones(7) / 7, mode="same")
        pat -= pat.mean()
        pat *= (3.0 * scale) / (np.std(pat) + 1e-12)
        for variant, inject in (("none", ()), ("single", (5700,)),
                               ("repeat5", (3300, 4500, 5700, 6900, 8100))):
            xx, yy = base.copy(), np.zeros(10000, dtype=int)
            for s in inject:
                xx[s:s + 60] += pat
                yy[s:s + 60] = 1
            yield name, variant, xx, yy


def render(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    starts = lab.starts_of(len(x), W, STRIDE)
    z = lab.own(x)
    imgs = np.stack([lab.draw(z[a:a + W]) for a in starts]).astype(np.uint8)
    return imgs, np.asarray(starts, dtype=np.int64)


def run_one(name: str, group: str, stratum: str, crop: bool, label: np.ndarray,
            x: np.ndarray, output_dir: Path, pool) -> dict:
    t0 = time.time()
    imgs, starts = render(x)
    tok, img_sha, cache_path = cached_layer12(imgs)
    row = {
        "series": name, "group": group, "stratum": stratum, "T": len(x),
        "n_windows": len(starts), "crop": bool(crop), "image_sha256": img_sha,
        "cache_path": cache_path, "status": "ok",
    }
    if tok is None:
        row.update(status="missing_cached_L12", elapsed_sec=round(time.time() - t0, 3))
        return row
    row["token_sha256"] = sha256_bytes(tok)
    row["token_shape"] = json.dumps(list(tok.shape))
    scores_to_metric: dict[str, np.ndarray] = {}
    arrays: dict[str, np.ndarray] = {"starts": starts}
    for space, space_tok in (("RAW", tok), ("PCW", pw(tok, .1))):
        g_scores, gstats = graph_scores(space_tok, starts)
        row.update({f"{space}_{k}": v for k, v in gstats.items()})
        for key, win in g_scores.items():
            point = stitch_window_scores(win, starts, len(x))
            name_key = f"{space}_{key}"
            arrays[name_key] = win.astype(np.float32)
            arrays[f"point_{name_key}"] = point.astype(np.float32)
            if label.any():
                scores_to_metric[name_key] = point
    if label.any():
        keys = list(scores_to_metric)
        values = pool.map(metric_task, [(scores_to_metric[k], label) for k in keys])
        for key, m in zip(keys, values):
            row[f"{key}|VUS_PR"] = m["VUS_PR"]
            row[f"{key}|AUC_PR"] = m["AUC_PR"]
            row[f"{key}|top1"] = m["top1"]
    np.savez_compressed(output_dir / f"{name}.npz", **arrays)
    row.update(elapsed_sec=round(time.time() - t0, 3), status="ok")
    return row


def run_pilot(out: Path, max_workers: int):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    sample_path = out / "pilot_sample.csv"
    sample = pd.read_csv(sample_path)
    if len(sample) > 40 or sample.group.nunique() != len(sample):
        raise ValueError("pilot sample must contain <=40 unique groups")
    output_dir = out / "pilot_arrays"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out / "pilot_rows.csv"
    done = set()
    rows = []
    if rows_path.exists():
        old = pd.read_csv(rows_path)
        rows = old.to_dict("records")
        done = set(old.series.astype(str))

    # Only three total CPU workers (parent plus at most two metric workers).
    pool = ProcessPoolExecutor(max_workers=max_workers, mp_context=mp.get_context("spawn"))
    try:
        for _, r in sample.iterrows():
            name = str(r["name"])
            if name in done:
                continue
            x, y, _ = lab.load_tsbad(name)
            if bool(r["crop"]):
                x, y = x[:40000], y[:40000]
            result = run_one(name, str(r["group"]), str(r["stratum"]), bool(r["crop"]),
                             np.asarray(y, dtype=int), np.asarray(x, dtype=float), output_dir, pool)
            rows.append(result)
            pd.DataFrame(rows).to_csv(rows_path, index=False)
            print(json.dumps({k: result.get(k) for k in
                              ("series", "stratum", "status", "RAW_PPR|VUS_PR", "elapsed_sec")},
                             ensure_ascii=False), flush=True)
    finally:
        pool.shutdown(wait=True)


def run_toys(out: Path, max_workers: int):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    output_dir = out / "toy_arrays"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out / "toy_rows.csv"
    rows = []
    pool = ProcessPoolExecutor(max_workers=max_workers, mp_context=mp.get_context("spawn"))
    try:
        for name, variant, x, y in make_toy_inputs():
            imgs, starts = render(x)
            tok, img_sha, cache_path = cached_layer12(imgs)
            row = {"series": name, "variant": variant, "image_sha256": img_sha,
                   "cache_path": cache_path, "status": "ok"}
            if tok is None:
                row["status"] = "missing_cached_L12"
                rows.append(row)
                continue
            row["token_sha256"] = sha256_bytes(tok)
            arrays: dict[str, np.ndarray] = {"starts": starts}
            metrics_to_run = {}
            for space, space_tok in (("RAW", tok), ("PCW", pw(tok, .1))):
                g_scores, gstats = graph_scores(space_tok, starts)
                row.update({f"{space}_{k}": v for k, v in gstats.items()})
                for key, win in g_scores.items():
                    point = stitch_window_scores(win, starts, len(x))
                    k = f"{space}_{key}"
                    arrays[k] = win.astype(np.float32)
                    arrays[f"point_{k}"] = point.astype(np.float32)
                    if y.any():
                        metrics_to_run[k] = point
            if y.any():
                keys = list(metrics_to_run)
                vals = pool.map(metric_task, [(metrics_to_run[k], y) for k in keys])
                for k, m in zip(keys, vals):
                    row[f"{k}|VUS_PR"] = m["VUS_PR"]
                    row[f"{k}|AUC_PR"] = m["AUC_PR"]
                    row[f"{k}|top1"] = m["top1"]
            np.savez_compressed(output_dir / f"{name}__{variant}.npz", **arrays)
            rows.append(row)
            pd.DataFrame(rows).to_csv(rows_path, index=False)
            print(json.dumps({k: row.get(k) for k in
                              ("series", "variant", "status", "RAW_PPR|VUS_PR")},
                             ensure_ascii=False), flush=True)
    finally:
        pool.shutdown(wait=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pilot", "toy"), required=True)
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--metric-workers", type=int, default=2)
    args = ap.parse_args()
    if args.metric_workers not in (1, 2):
        raise ValueError("parent + metric workers must not exceed 3 processes")
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {
        "agent": "S4_GRAPH", "mode": args.mode, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": __import__("scipy").__version__, "torch": __import__("torch").__version__,
        "device": "cpu", "n_forward": 0, "gpu_seconds": 0.0,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "k_graph": K_GRAPH, "ppr_restart": PPR_RESTART, "metric_workers": args.metric_workers,
        "coarse_grid": COARSE_GRID, "pool_factor": POOL_FACTOR,
        "top_patch_fraction": PATCH_TOP / (COARSE_GRID ** 2),
    }
    (args.out / f"{args.mode}_run_metadata.json").write_text(json.dumps(meta, indent=2))
    if args.mode == "pilot":
        run_pilot(args.out, args.metric_workers)
    else:
        run_toys(args.out, args.metric_workers)
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (args.out / f"{args.mode}_run_metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
