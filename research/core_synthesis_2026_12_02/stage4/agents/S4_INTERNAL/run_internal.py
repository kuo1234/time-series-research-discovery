#!/usr/bin/env python3
"""S4_INTERNAL frozen-ViT internal-signal pilot and E21A-style toy control.

Run on kuo with S4LAB_DEVICE=cpu unless a GPU slot has been explicitly acquired.
All window arrays are written remotely; this script reads DEV-A only.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve()
AGENT = Path.home() / "core2612/S4_INTERNAL"
LAB_CODE = Path.home() / "core2612/S4_MAIN/lab_remote/code"
sys.path.insert(0, str(LAB_CODE))
import lab  # noqa: E402

SEED = 202712070401
R = 400
W, S = 240, 60
SIGNALS = ("trajectory", "attention_entropy", "high_norm")
METRIC_WORKERS = int(os.environ.get("S4_METRIC_WORKERS", "2"))
OUT = AGENT / "out"
ARR = OUT / "pilot_arrays"
TOY_ARR = OUT / "toy_arrays"
CODE_SHA = hashlib.sha256(CODE.read_bytes()).hexdigest()


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def prepare_model():
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if os.environ.get("S4LAB_DEVICE") == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.08)
    enc = lab.enc()
    enc.bs = 4
    return enc, torch


def internal_forward(enc, torch, imgs: np.ndarray, bs: int = 4):
    """Return post-ln patch states at layers 4/8/12 and layer-12 patch-query entropy."""
    F = torch.nn.functional
    v = enc.visual
    transformer = v.transformer
    batch_first = getattr(transformer, "batch_first", True)
    states = {4: [], 8: [], 12: []}
    entropies = []
    started = time.perf_counter()
    with torch.inference_mode():
        for off in range(0, len(imgs), bs):
            batch = np.ascontiguousarray(imgs[off : off + bs])
            x = (
                torch.from_numpy(batch)
                .to(enc.device)
                .float()
                .div_(255.0)
                .unsqueeze(1)
                .expand(-1, 3, -1, -1)
            )
            x = F.conv2d(x, v.conv1.weight, v.conv1.bias, stride=(16, 16))
            cols = x.shape[-1]
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            cls = v.class_embedding.to(x.dtype).reshape(1, 1, -1).expand(x.shape[0], -1, -1)
            x = v.ln_pre(torch.cat([cls, x], 1) + enc._posemb(cols).to(x.dtype))
            if not batch_first:
                x = x.transpose(0, 1)
            for li, block in enumerate(transformer.resblocks, start=1):
                if li == 12:
                    attn = block.attn
                    qkv = F.linear(block.ln_1(x), attn.in_proj_weight, attn.in_proj_bias)
                    q, k, _ = qkv.chunk(3, dim=-1)
                    nhead = attn.num_heads
                    dhead = q.shape[-1] // nhead
                    if batch_first:
                        q = q.reshape(q.shape[0], q.shape[1], nhead, dhead).transpose(1, 2)
                        k = k.reshape(k.shape[0], k.shape[1], nhead, dhead).transpose(1, 2)
                    else:
                        q = q.reshape(q.shape[0], q.shape[1], nhead, dhead).permute(1, 2, 0, 3)
                        k = k.reshape(k.shape[0], k.shape[1], nhead, dhead).permute(1, 2, 0, 3)
                    logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dhead)
                    probs = torch.softmax(logits, dim=-1)[..., 1:, 1:]
                    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
                    entropy = entropy.mean(dim=1) / math.log(225)
                x = block(x)
                if li in states:
                    y = x if batch_first else x.transpose(0, 1)
                    z = v.ln_post(y)[:, 1:].reshape(y.shape[0], 225, -1)
                    states[li].append(z.float().cpu().numpy())
                if li == 12:
                    entropies.append(entropy.float().cpu().numpy())
    elapsed = time.perf_counter() - started
    return (
        {li: np.concatenate(chunks, axis=0).astype(np.float32) for li, chunks in states.items()},
        np.concatenate(entropies, axis=0).astype(np.float32),
        elapsed,
    )


def empirical_rank_grid(values: np.ndarray, ref_idx: np.ndarray, upper_only: bool) -> np.ndarray:
    """Per-patch leave-one-out mid-rank against <=400 uniform reference windows."""
    values = np.asarray(values, dtype=np.float32)
    ref_idx = np.asarray(ref_idx, dtype=np.int64)
    n, p = values.shape
    ref = values[ref_idx]
    out = np.empty_like(values, dtype=np.float32)
    ref_membership = np.zeros(n, dtype=bool)
    ref_membership[ref_idx] = True
    for j in range(p):
        sorted_ref = np.sort(ref[:, j])
        left = np.searchsorted(sorted_ref, values[:, j], side="left")
        right = np.searchsorted(sorted_ref, values[:, j], side="right")
        eq = right - left
        denom = np.full(n, len(ref_idx), dtype=np.float32)
        included = ref_membership
        eq = eq.astype(np.float32) - included.astype(np.float32)
        denom[included] -= 1
        midrank = (left + 0.5 * eq) / np.maximum(denom, 1)
        if upper_only:
            out[:, j] = midrank
        else:
            out[:, j] = 2.0 * np.abs(midrank - 0.5)
    return np.clip(out, 0.0, 1.0)


def derive_grids(states: dict[int, np.ndarray], entropy: np.ndarray, ref_idx: np.ndarray):
    z4, z8, z12 = (states[k] for k in (4, 8, 12))
    z4 = z4 / np.maximum(np.linalg.norm(z4, axis=-1, keepdims=True), 1e-12)
    z8 = z8 / np.maximum(np.linalg.norm(z8, axis=-1, keepdims=True), 1e-12)
    z12n = z12 / np.maximum(np.linalg.norm(z12, axis=-1, keepdims=True), 1e-12)
    d1, d2 = z8 - z4, z12n - z8
    denom = np.linalg.norm(d1, axis=-1) * np.linalg.norm(d2, axis=-1)
    cos = np.sum(d1 * d2, axis=-1) / np.maximum(denom, 1e-12)
    curve = np.where(denom > 1e-10, 1.0 - np.clip(cos, -1, 1), 0.0)
    log_norm = np.log(np.maximum(np.linalg.norm(z12, axis=-1), 1e-12))
    return {
        "trajectory": empirical_rank_grid(curve, ref_idx, upper_only=False),
        "attention_entropy": empirical_rank_grid(entropy, ref_idx, upper_only=False),
        "high_norm": empirical_rank_grid(log_norm, ref_idx, upper_only=True),
    }, {"trajectory_raw": curve, "attention_entropy_raw": entropy, "log_norm_raw": log_norm}


def encode_score(
    x: np.ndarray,
    y: np.ndarray,
    purpose: str,
    name: str,
    array_dir: Path,
    metric_pool: ProcessPoolExecutor,
):
    t0 = time.perf_counter()
    T = len(x)
    starts = lab.starts_of(T, W, S)
    z = lab.own(x)
    imgs = np.stack([lab.draw(z[a : a + W]) for a in starts]).astype(np.uint8)
    enc, torch = prepare_model()
    device = str(enc.device)
    gpu_start = gpu_end = None
    if device.startswith("cuda"):
        torch.cuda.synchronize(enc.device)
        gpu_start = torch.cuda.Event(enable_timing=True)
        gpu_end = torch.cuda.Event(enable_timing=True)
        gpu_start.record()
    states, entropy, encode_seconds = internal_forward(enc, torch, imgs)
    gpu_seconds = 0.0
    if gpu_end is not None:
        gpu_end.record()
        gpu_end.synchronize()
        gpu_seconds = float(gpu_start.elapsed_time(gpu_end)) / 1000.0
    ledger = {
        "agent": "S4_INTERNAL",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": purpose,
        "n_forward": int(len(imgs)),
        "gpu_seconds": round(gpu_seconds, 3),
        "cpu_seconds": round(encode_seconds, 3) if device == "cpu" else 0.0,
        "encode_wall_seconds": round(encode_seconds, 3),
        "device": device,
        "code_sha256": CODE_SHA,
        "inputs_sha256": sha(imgs),
        "status": "ok",
    }
    ledger_path = Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a") as f:
        f.write(json.dumps(ledger) + "\n")
    ref_n = min(R, len(starts))
    ref_idx = np.unique(np.linspace(0, len(starts) - 1, ref_n).round().astype(np.int64))
    grids, raw = derive_grids(states, entropy, ref_idx)
    point_scores = {
        f"INTERNAL_{signal}": lab.readout(grid, starts, T, W)
        for signal, grid in grids.items()
    }
    y = np.asarray(y, dtype=np.int8)
    if y.any():
        keys = list(point_scores)
        values = metric_pool.map(
            metric_worker, [(point_scores[key], y) for key in keys]
        )
        metrics = dict(zip(keys, values))
    else:
        metrics = {}
    array_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        array_dir / f"{name}.npz",
        starts=starts,
        ref_idx=ref_idx,
        **{f"grid_{k}": v.astype(np.float16) for k, v in grids.items()},
        **{f"raw_{k}": v.astype(np.float16) for k, v in raw.items()},
        **{f"point_{k}": v.astype(np.float32) for k, v in point_scores.items()},
    )
    meta = {
        "n_windows": len(starts),
        "n_ref": len(ref_idx),
        "n_forward": len(imgs),
        "encode_cpu_seconds": round(encode_seconds, 3) if device == "cpu" else 0.0,
        "encode_wall_seconds": round(encode_seconds, 3),
        "total_cpu_seconds": round(time.perf_counter() - t0, 3),
        "image_sha256": ledger["inputs_sha256"],
        "metrics": metrics,
    }
    return point_scores, grids, raw, meta


def metric_worker(args):
    score, y = args
    return lab.metrics(np.asarray(score), np.asarray(y))


def run_pilot(limit: int | None):
    sample_path = AGENT / "pilot_sample.csv"
    sample = pd.read_csv(sample_path)
    if limit is not None:
        sample = sample.iloc[:limit]
    result_path = OUT / "pilot_results.jsonl"
    done = set()
    if result_path.exists():
        done = {json.loads(line)["series"] for line in result_path.read_text().splitlines() if line.strip()}
    pending = sample[~sample.name.isin(done)]
    print(f"pilot rows={len(sample)} pending={len(pending)}", flush=True)
    baseline_files = sorted(LAB_CODE.glob("e20_s*.csv"), key=lambda p: ("r" not in p.stem, p.name))
    baseline = pd.concat(
        [pd.read_csv(path) for path in baseline_files],
        ignore_index=True,
    ).drop_duplicates("series", keep="first")
    baseline = baseline.set_index("series")
    with ProcessPoolExecutor(max_workers=METRIC_WORKERS, mp_context=mp.get_context("spawn")) as metric_pool:
        for _, row in pending.iterrows():
            name = row["name"]
            x, y, _ = lab.load_tsbad(name)
            if bool(row["crop"]):
                x, y = x[:40000], y[:40000]
            assert y.any(), f"DEV-A series has no positive labels: {name}"
            point_scores, _, _, meta = encode_score(
                x, y, f"pilot:{name}", name, ARR, metric_pool
            )
            base = baseline.loc[name]
            item = {
                "series": name,
                "group": row["group"],
                "stratum": row["stratum"],
                "crop": bool(row["crop"]),
                "T": len(x),
                "n_windows": meta["n_windows"],
                "n_ref": meta["n_ref"],
                "n_forward": meta["n_forward"],
                "encode_cpu_seconds": meta["encode_cpu_seconds"],
            }
            for key, metrics in meta["metrics"].items():
                for metric, value in metrics.items():
                    item[f"{key}|{metric}"] = float(value)
            for key in ("RAW_k3|VUS_PR", "RAW_x30|VUS_PR", "PCW_k3|VUS_PR"):
                item[key] = float(base[key])
            item["inputs_sha256"] = meta["image_sha256"]
            with result_path.open("a") as f:
                f.write(json.dumps(item) + "\n")
            print(json.dumps({
                "series": name,
                "stratum": row["stratum"],
                "n_forward": meta["n_forward"],
                "INTERNAL_trajectory|VUS_PR": item.get("INTERNAL_trajectory|VUS_PR"),
                "RAW_k3|VUS_PR": item["RAW_k3|VUS_PR"],
            }), flush=True)


def run_toys():
    toy_path = OUT / "toy_results.jsonl"
    toy_sources = [
        ("253_SVDB_id_17_Medical_tr_17803_1st_17903", 17803, 202712070201),
        ("237_SVDB_id_1_Medical_tr_11587_1st_11687", 11587, 202712070202),
        ("172_MITDB_id_3_Medical_tr_27274_1st_27374", 27274, 202712070203),
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=METRIC_WORKERS, mp_context=mp.get_context("spawn")) as metric_pool:
        for name, cut, seed in toy_sources:
            x, y, _ = lab.load_tsbad(name)
            x, y = x[:cut], y[:cut]
            assert len(x) >= 10000 and not y.any(), name
            base = x[:10000].astype(float).copy()
            scale = float(np.std(base))
            rng = np.random.default_rng(seed)
            pattern = np.convolve(rng.normal(size=60), np.ones(7) / 7, mode="same")
            pattern -= pattern.mean()
            pattern *= (3.0 * scale) / (np.std(pattern) + 1e-12)
            for variant, starts in (
                ("none", ()),
                ("single", (5700,)),
                ("repeat5", (3300, 4500, 5700, 6900, 8100)),
            ):
                xx, yy = base.copy(), np.zeros(10000, dtype=np.int8)
                for start in starts:
                    xx[start : start + 60] += pattern
                    yy[start : start + 60] = 1
                key = f"{name}__{variant}"
                scores, _, _, meta = encode_score(
                    xx, yy, f"toy:{key}", key, TOY_ARR, metric_pool
                )
                row = {"source": name, "variant": variant, "seed": seed,
                       "n_forward": meta["n_forward"], "n_ref": meta["n_ref"]}
                for metric_name, metrics in meta["metrics"].items():
                    for metric, value in metrics.items():
                        row[f"{metric_name}|{metric}"] = float(value)
                for signal, point in scores.items():
                    row[f"{signal}|mean_score"] = float(np.mean(point))
                    row[f"{signal}|max_score"] = float(np.max(point))
                rows.append(row)
                print(json.dumps({
                    "source": name, "variant": variant, "n_forward": meta["n_forward"],
                    "trajectory_VUS_PR": row.get("INTERNAL_trajectory|VUS_PR"),
                }), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "toy_results.csv", index=False)
    toy_path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-limit", type=int, default=None)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--toys-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ARR.mkdir(parents=True, exist_ok=True)
    TOY_ARR.mkdir(parents=True, exist_ok=True)
    if not args.toys_only:
        run_pilot(args.pilot_limit)
    if not args.pilot_only:
        run_toys()


if __name__ == "__main__":
    main()
