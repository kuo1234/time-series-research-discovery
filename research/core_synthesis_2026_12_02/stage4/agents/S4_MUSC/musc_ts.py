#!/usr/bin/env python3
"""MuSc LNAMD/RsCIN time-series ports on the frozen DEV-A E20 list.

No encoder call is permitted: tokens are loaded by their exact renderer hash from
the existing layer-12 cache. CPU by default; see PREREG_S4_MUSC.md.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lab  # noqa: E402
from e8_pw_design import pw  # noqa: E402

R_MAX = 400
WINDOW = 240
STRIDE = 60
GRID = 15
RADIUS = (1, 3, 5)
STATS = ("k3", "x30")
K_RSCIN = (2, 3)
SEED = 202712071604


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def sha256_scores(scores: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key in sorted(scores):
        digest.update(key.encode("utf-8"))
        digest.update(np.ascontiguousarray(scores[key]).view(np.uint8))
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cached_layer12(imgs: np.ndarray) -> np.ndarray:
    """Read only a pre-existing exact-image cache; never calls lab.tokens/encoder."""
    key = sha256_array(imgs)[:24]
    cache = Path(os.environ["S4LAB_CACHE"])
    path = cache / f"tok_{key}_12.npz"
    if not path.is_file():
        raise FileNotFoundError(f"missing precomputed layer-12 token cache: {path}")
    with np.load(path) as z:
        key_name = "L12" if "L12" in z.files else "12"
        if key_name not in z.files:
            raise KeyError(f"{path}: expected L12; found {z.files}")
        tokens = z[key_name]
    if tokens.shape != (len(imgs), GRID * GRID, 896):
        raise ValueError(f"unexpected token shape {tokens.shape}, expected [n,225,896]")
    return tokens.astype(np.float32, copy=False)


def lnamd_embed(tokens: np.ndarray, r: int, torch, device: str, chunk_size: int | None = None):
    """Official LNAMD single-layer path: per-window LayerNorm, local patchify,
    PatchCore MeanMapper adaptive pooling to D, and L2 normalization.
    """
    import torch.nn.functional as F

    n, p, d = tokens.shape
    if p != GRID * GRID:
        raise ValueError(f"expected 15x15 patch grid, got {p}")
    if chunk_size is None:
        # An all-windows r=5 CUDA unfold can exceed 12 GiB for a long series.
        # Chunking is exact because LNAMD's normalization/patchification is
        # independent per window.
        chunk_size = 16 if device == "cuda" else n
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    outputs = []
    for start in range(0, n, chunk_size):
        count = min(chunk_size, n - start)
        x = torch.from_numpy(np.asarray(tokens[start:start + count], dtype=np.float32)).to(device)
        x = x.reshape(count, GRID, GRID, d).permute(0, 3, 1, 2).contiguous()
        # Official LNAMD uses LayerNorm([C,H,W]) independently for each image.
        x = F.layer_norm(x, (d, GRID, GRID))
        if r == 1:
            desc = x.permute(0, 2, 3, 1).reshape(count, p, d)
        else:
            # Mirrors PatchMaker: Unfold(r, stride=1, padding=(r-1)//2),
            # then flatten channel x neighborhood and MeanMapper back to D.
            u = F.unfold(x, kernel_size=r, stride=1, padding=(r - 1) // 2)
            u = u.transpose(1, 2).contiguous().reshape(count * p, 1, d * r * r)
            desc = F.adaptive_avg_pool1d(u, d).reshape(count, p, d)
        outputs.append(F.normalize(desc, dim=-1).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def ref_indices(n: int) -> np.ndarray:
    if n <= R_MAX:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, R_MAX).round().astype(int))


def oe_stats(
    zq: np.ndarray, zr: np.ndarray, allowed: np.ndarray, torch,
    device: str, batch_size: int,
):
    """OEWK per-reference-window cross-patch min; return k3 and exact ceil(.3m) IA."""
    import torch.nn.functional as F

    q = F.normalize(torch.from_numpy(np.asarray(zq, np.float32)).to(device), dim=-1)
    r = F.normalize(torch.from_numpy(np.asarray(zr, np.float32)).to(device), dim=-1)
    n, p, d = q.shape
    m = r.shape[0]
    flat = r.reshape(m * p, d)
    allow = torch.from_numpy(np.asarray(allowed, dtype=bool)).to(device)
    k3_out, x30_out = [], []
    for a in range(0, n, batch_size):
        qb = q[a:a + batch_size]
        b = len(qb)
        # [query patch, reference patch] -> [batch, query patch, ref window, ref patch]
        sim = (qb.reshape(-1, d) @ flat.T).reshape(b, p, m, p).amax(dim=3)
        mask = allow[a:a + b]
        dist = 0.5 * (1.0 - sim)
        dist = dist.masked_fill(~mask[:, None, :], float("inf"))
        srt = torch.sort(dist, dim=2).values
        valid_n = mask.sum(dim=1).long()
        k3 = valid_n.clamp(min=1, max=3)
        k30 = ((3 * valid_n + 9) // 10).clamp(min=1)  # integer ceil(0.30*m)
        ix3 = (k3 - 1)[:, None, None].expand(-1, p, 1)
        k3_out.append(torch.gather(srt, 2, ix3).squeeze(2).cpu())
        idx = torch.arange(m, device=device)[None, None, :]
        valid_sorted = torch.where(torch.isinf(srt), torch.zeros_like(srt), srt)
        x30 = (valid_sorted * (idx < k30[:, None, None]).float()).sum(dim=2)
        x30_out.append((x30 / k30[:, None].float()).cpu())
    return {
        "k3": torch.cat(k3_out, dim=0).numpy(),
        "x30": torch.cat(x30_out, dim=0).numpy(),
    }


def rescore_rscin(grid: np.ndarray, image_features: np.ndarray, starts: np.ndarray):
    """MuSc RsCIN with k={2,3}; excludes self and temporally overlapping windows."""
    safe_grid = np.nan_to_num(np.asarray(grid, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    c = safe_grid.max(axis=1)
    lo, hi = float(c.min()), float(c.max())
    c = (c - lo) / (hi - lo + 1e-12)
    f = np.asarray(image_features, np.float32)
    f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
    sim = f @ f.T
    valid = np.abs(starts[:, None] - starts[None, :]) >= WINDOW
    np.fill_diagonal(valid, False)
    result = np.empty_like(c)
    fallback = 0
    neg_weight_sums = 0
    for i in range(len(c)):
        candidates = np.flatnonzero(valid[i])
        if not len(candidates):
            result[i] = c[i]
            fallback += 1
            continue
        rank = candidates[np.argsort(-sim[i, candidates], kind="stable")]
        terms = [float(c[i])]
        for k in K_RSCIN:
            nn = rank[:min(k, len(rank))]
            w = sim[i, nn]
            denom = float(w.sum())
            if abs(denom) < 1e-8:
                terms.append(float(c[i]))
                fallback += 1
            else:
                if denom < 0:
                    neg_weight_sums += 1
                terms.append(float(np.dot(w, c[nn]) / denom))
        result[i] = sum(terms) / 3.0
    return result, {"rscin_fallbacks": fallback, "rscin_negative_weight_sums": neg_weight_sums}


def broadcast_stitch(view_scores: np.ndarray, starts: np.ndarray, length: int) -> np.ndarray:
    out = np.zeros(length, dtype=np.float64)
    count = np.zeros(length, dtype=np.float64)
    for score, start in zip(view_scores, starts):
        out[start:start + WINDOW] += float(score)
        count[start:start + WINDOW] += 1.0
    count[count == 0] = 1.0
    return out / count


def _metric_worker(args):
    """Unpack one (score, label) pair for ProcessPoolExecutor.map."""
    score, label = args
    return lab.metrics(score, label)


def cache_and_features(name: str, crop: bool):
    x, y, _train_end = lab.load_tsbad(name)
    if crop:
        x, y = x[:40000], y[:40000]
    if int(y.sum()) == 0:
        return None
    length = len(x)
    z = lab.own(x)
    starts = lab.starts_of(length, WINDOW, STRIDE)
    imgs = np.stack([lab.draw(z[s:s + WINDOW]) for s in starts]).astype(np.uint8)
    tokens = cached_layer12(imgs)
    ref = ref_indices(len(starts))
    allowed = np.abs(starts[:, None] - starts[ref][None, :]) >= WINDOW
    return y, length, starts, ref, allowed, tokens


def get_group_controls():
    """Read-only baseline controls, when complete, for an exact cache parity audit."""
    root = Path(os.environ.get("S4_MUSC_E20_DIR", str(HERE)))
    paths = sorted(root.glob("e20_s*.csv"))
    if not paths:
        return None
    d = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True).drop_duplicates("series")
    return d.set_index("series")


def run_one(
    row: pd.Series, torch, metric_pool, save_scores: bool, tag: str,
    device: str, distance_batch_size: int,
):
    name = str(row["name"])
    pack = cache_and_features(name, bool(row["crop"]))
    if pack is None:
        return None
    y, length, starts, ref, allowed, tok = pack
    all_scores: dict[str, np.ndarray] = {}
    input_sha = sha256_array(tok)
    telemetry = {"series": name, "T": length, "n_windows": len(starts), "n_refs": len(ref),
                 "inputs_sha256": input_sha, "device": device}
    gpu_seconds = 0.0

    def record_rscin_diagnostics(prefix: str, diag: dict):
        for key, value in diag.items():
            telemetry[f"{prefix}|{key}"] = value

    for space in ("RAW", "PCW"):
        geometry = tok if space == "RAW" else pw(tok, 0.1)
        # RsCIN image-level representation parallels the original class token:
        # spatial mean of patch tokens, followed by cosine normalization.
        image_features = geometry.mean(axis=1)

        # Existing OEWK anchors, needed both for RsCIN and E20 parity.
        t0 = time.perf_counter()
        base = oe_stats(geometry, geometry[ref], allowed, torch, device, distance_batch_size)
        if device == "cuda":
            torch.cuda.synchronize()
            gpu_seconds += time.perf_counter() - t0
        for stat in STATS:
            key = f"{space}_OEWK_{stat}"
            all_scores[key] = lab.readout(base[stat], starts, length, WINDOW)
            c_key = f"{space}_RsCIN_{stat}"
            view_c, diag = rescore_rscin(base[stat], image_features, starts)
            all_scores[c_key] = broadcast_stitch(view_c, starts, length)
            record_rscin_diagnostics(c_key, diag)

        scale_scores = {stat: [] for stat in STATS}
        for radius in RADIUS:
            t0 = time.perf_counter()
            emb = lnamd_embed(geometry, radius, torch, device)
            curr = oe_stats(emb, emb[ref], allowed, torch, device, distance_batch_size)
            if device == "cuda":
                torch.cuda.synchronize()
                gpu_seconds += time.perf_counter() - t0
            for stat in STATS:
                scale_scores[stat].append(curr[stat])
                key = f"{space}_LNAMD_r{radius}_{stat}"
                all_scores[key] = lab.readout(curr[stat], starts, length, WINDOW)

        for stat in STATS:
            merged = np.mean(np.stack(scale_scores[stat], axis=0), axis=0)
            key = f"{space}_LNAMD_mean135_{stat}"
            all_scores[key] = lab.readout(merged, starts, length, WINDOW)
            view_c, diag = rescore_rscin(merged, image_features, starts)
            c_key = f"{space}_LNAMD_mean135_RsCIN_{stat}"
            all_scores[c_key] = broadcast_stitch(view_c, starts, length)
            record_rscin_diagnostics(c_key, diag)

    # Metrics are deliberately moved to worker processes; launch wrappers set
    # worker/torch/BLAS limits to stay within the declared CPU budget.
    names = list(all_scores)
    output_sha = sha256_scores(all_scores)
    if save_scores:
        score_dir = HERE / "scores" / tag
        score_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        np.savez_compressed(score_dir / f"{safe}.npz", **all_scores)
    metric_rows = metric_pool.map(_metric_worker, [(all_scores[k], y) for k in names])
    out = dict(telemetry)
    out["gpu_seconds"] = float(gpu_seconds)
    out["outputs_sha256"] = output_sha
    for key, metric in zip(names, metric_rows):
        for metric_name in ("VUS_PR", "AUC_PR"):
            out[f"{key}|{metric_name}"] = float(metric[metric_name])

    ledger = Path(os.environ["S4LAB_LEDGER"])
    ledger.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "agent": "S4_MUSC",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": f"MuSc LNAMD/RsCIN TS {tag}: {name}",
        "n_forward": 0,
        "gpu_seconds": float(gpu_seconds),
        "device": device,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs_sha256": input_sha,
        "outputs_sha256": output_sha,
        "status": "ok",
    }
    with ledger.open("a") as fh:
        fh.write(json.dumps(entry) + "\n")

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0, help="inclusive list index")
    ap.add_argument("--end", type=int, default=None, help="exclusive list index")
    ap.add_argument("--list-file", default="e20_list.csv", help="frozen list CSV relative to this directory")
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--save-scores", action="store_true")
    args = ap.parse_args()

    import torch
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    device = os.environ.get("S4LAB_DEVICE", "cpu")
    if device not in ("cpu", "cuda"):
        raise RuntimeError(f"unsupported S4LAB_DEVICE={device}")
    if device == "cuda":
        lock = os.environ.get("S4_MUSC_GPU_LOCK")
        if not lock or not Path(lock).is_dir():
            raise RuntimeError("CUDA requires a held S4_MUSC_GPU_LOCK (slot4/slot5)")
        if not torch.cuda.is_available():
            raise RuntimeError("S4LAB_DEVICE=cuda but CUDA is unavailable")
        torch.cuda.set_per_process_memory_fraction(0.08)
        # Point-score readout and metrics stay on CPU; only batched patch matching
        # and LNAMD descriptors use the bounded CUDA process.
        lab.DEVICE = "cpu"
    torch.set_num_threads(int(os.environ.get("S4_MUSC_TORCH_THREADS", "2")))
    torch.set_num_interop_threads(1)
    list_path = Path(args.list_file)
    if not list_path.is_absolute():
        list_path = HERE / list_path
    lst = pd.read_csv(list_path)
    hi = len(lst) if args.end is None else min(args.end, len(lst))
    subset = lst.iloc[args.start:hi]
    versions = {}
    for package in ("torch", "numpy", "pandas", "scipy", "scikit-learn"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    source_hashes = {}
    for name, path in (
        ("musc_ts.py", Path(__file__)),
        ("lab.py", Path(lab.__file__)),
        ("e8_pw_design.py", HERE / "e8_pw_design.py"),
        ("e3_whiten_mech.py", HERE / "e3_whiten_mech.py"),
        ("e4_axis_debias.py", HERE / "e4_axis_debias.py"),
    ):
        if path.is_file():
            source_hashes[name] = sha256_file(path)
    for module in ("i96_core", "tsbad_basic_metrics_v1_5"):
        spec = importlib.util.find_spec(module)
        if spec is not None and spec.origin and Path(spec.origin).is_file():
            source_hashes[f"{module}.py"] = sha256_file(Path(spec.origin))
    run_metadata = {
        "tag": args.tag,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": versions,
        "source_sha256": source_hashes,
        "list_file": str(list_path),
        "list_sha256": sha256_file(list_path),
        "range": [args.start, hi],
        "device": device,
        "cuda_device": torch.cuda.get_device_name() if device == "cuda" else None,
        "torch_threads": torch.get_num_threads(),
        "metric_workers": int(os.environ.get("S4_METRIC_WORKERS", "2")),
        "distance_batch_size": int(os.environ.get("S4_MUSC_DISTANCE_BATCH", "1")),
        "n_forward": 0,
    }
    (HERE / f"musc_metadata_{args.tag}.json").write_text(
        json.dumps(run_metadata, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({"metadata": run_metadata}, ensure_ascii=False), flush=True)
    out_path = HERE / f"musc_ts_{args.tag}.csv"
    done = set()
    has_valid_csv = False
    if out_path.exists() and out_path.stat().st_size > 0:
        try:
            previous = pd.read_csv(out_path)
            if "series" in previous.columns:
                done = set(previous["series"].astype(str))
                has_valid_csv = True
        except pd.errors.EmptyDataError:
            pass
    subset = subset[~subset.name.astype(str).isin(done)]
    print(json.dumps({"rows": len(subset), "range": [args.start, hi], "tag": args.tag,
                      "device": device, "torch_threads": torch.get_num_threads(),
                      "metric_workers": int(os.environ.get("S4_METRIC_WORKERS", "2")),
                      "distance_batch_size": int(os.environ.get("S4_MUSC_DISTANCE_BATCH", "1"))}), flush=True)
    mode = "a" if has_valid_csv else "w"
    write_header = not has_valid_csv
    with ProcessPoolExecutor(
        max_workers=int(os.environ.get("S4_METRIC_WORKERS", "2")),
        mp_context=mp.get_context("spawn"),
    ) as pool, out_path.open(mode) as out_f:
        for _, row in subset.iterrows():
            t0 = time.perf_counter()
            result = run_one(
                row, torch, pool, args.save_scores, args.tag, device,
                int(os.environ.get("S4_MUSC_DISTANCE_BATCH", "1")),
            )
            if result is None:
                continue
            result["group"] = str(row["group"])
            result["stratum"] = str(row["stratum"])
            result["elapsed_sec"] = time.perf_counter() - t0
            pd.DataFrame([result]).to_csv(out_f, header=write_header, index=False)
            out_f.flush()
            write_header = False
            print(json.dumps({"series": result["series"], "elapsed_sec": round(result["elapsed_sec"], 1),
                              "RAW_LNAMD_mean135_x30": round(result["RAW_LNAMD_mean135_x30|VUS_PR"], 4),
                              "PCW_LNAMD_mean135_x30": round(result["PCW_LNAMD_mean135_x30|VUS_PR"], 4)}), flush=True)


if __name__ == "__main__":
    main()
