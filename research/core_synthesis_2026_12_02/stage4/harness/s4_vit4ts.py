#!/usr/bin/env python3
"""Remote CUDA ViT4TS Stage 4 encoder, readout, and memory-arm scorer.

All arms reuse one forward pass per rendered view. OEWK is exact through 1,500
views, then uses 1,500 deterministic, label-free, uniformly spaced references.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import traceback
import tempfile
import time
import uuid
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from s4_nuisance import fit_nuisance_covariance, transform_tokens

W, STEP, SIDE, PATCH = 240, 60, 15, 16
SEED = 202712060001
EXPECTED_COMMIT = "0be0fc5"
WEIGHTS_SHA256 = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
RARITY_FRACTIONS = (0.05, 0.10, 0.30)
DEFAULT_HOME = Path.home()
OUT = DEFAULT_HOME / "core2612/S4_BENCH/out/vit4ts"
REMOTE_LEDGER = DEFAULT_HOME / "core2612/S4_LEDGER/stage4_ledger.jsonl"
LOCAL_PENDING = DEFAULT_HOME / "core2612/S4_BENCH/out/ledger_local_pending.jsonl"
NEW_MEMORY_FRACTION = 0.08
TF32_REFINEMENT_MARGIN = 0.01
# Main-model authorization 2026-12-06: the Owner set no encode ceiling; the
# former 800,000 limit was a main-model quota. Raise it for the requested full
# DEV run after confirmation, while retaining a cumulative ledger guard.
S4_BENCH_CUMULATIVE_FORWARD_CAP = 1_200_000
S4_BENCH_FORWARD_CAP_AUTHORIZATION = {
    "cap": S4_BENCH_CUMULATIVE_FORWARD_CAP,
    "authorized_date": "2026-12-06",
    "authorized_by": "main model",
    "reason": (
        "Owner set no encode cap; 800,000 was the main-model quota. "
        "Raised to accommodate the requested DEV full run after confirmation."
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def array_sha256(a: np.ndarray) -> str:
    h = hashlib.sha256()
    a = np.asarray(a)
    if a.ndim == 0:
        h.update(np.ascontiguousarray(a).view(np.uint8))
    else:
        for i in range(0, a.shape[0], 64):
            h.update(np.ascontiguousarray(a[i:i + 64]).view(np.uint8))
    return h.hexdigest()


def source_sha(src: Path) -> str:
    files = [src / "models/model_utils.py", src / "models/clip_vision.py",
             src / "preprocessing/preprocess.py", src / "preprocessing/draw_image.py"]
    payload = {str(p.relative_to(src)): sha256_file(p) for p in files}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def package_versions() -> dict[str, str]:
    out = {}
    for name in ("torch", "open_clip_torch", "numpy", "scipy", "pandas", "matplotlib", "Pillow"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not-installed"
    return out


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def own_ledger_forwards() -> int:
    if not REMOTE_LEDGER.exists():
        return 0
    total = 0
    with REMOTE_LEDGER.open() as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("agent") == "S4_BENCH" and row.get("status") in ("ok", "failed"):
                total += int(row.get("n_forward", 0))
    return total


def parse_free_available_gib(output: str) -> int:
    """Read Linux `free -g`'s Mem: available column."""
    for line in output.splitlines():
        fields = line.split()
        if fields and fields[0] == "Mem:" and len(fields) >= 7:
            return int(fields[6])
    raise RuntimeError("could not parse `free -g` Mem: available value")


def host_available_gib() -> int:
    output = subprocess.check_output(["free", "-g"], text=True)
    return parse_free_available_gib(output)


def runtime_policy_snapshot(
    gpu_output: str | None = None,
    ps_output: str | None = None,
    proc_root: Path = Path("/proc"),
    current_pid: int | None = None,
) -> dict:
    """Apply the owner-updated GPU limits, reverting if a vLLM process returns."""
    if gpu_output is None:
        gpu_output = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            text=True,
        )
    if ps_output is None:
        ps_output = subprocess.check_output(["ps", "-eo", "pid=,comm=,args="], text=True)
    current_pid = os.getpid() if current_pid is None else int(current_pid)

    gpu_pids: set[int] = set()
    s4_gpu_pids: set[int] = set()
    vllm_present = False
    for line in gpu_output.splitlines():
        parts = [part.strip() for part in line.split(",", 1)]
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        pid, process_name = int(parts[0]), parts[1].lower()
        try:
            command = (proc_root / str(pid) / "cmdline").read_bytes().replace(
                b"\0", b" "
            ).decode(errors="replace").lower()
        except OSError:
            command = ""
        if "vllm" in process_name or "vllm" in command:
            vllm_present = True
        is_auxiliary_gpu_service = (
            "vllm" in process_name or "mps-server" in process_name
        )
        if pid != current_pid and not is_auxiliary_gpu_service:
            gpu_pids.add(pid)
        if (
            pid != current_pid
            and not is_auxiliary_gpu_service
            and "/core2612/s4_" in command
            and "python" in command
        ):
            s4_gpu_pids.add(pid)

    s4_bench_pids: set[int] = set()
    for line in ps_output.splitlines():
        fields = line.strip().split(maxsplit=2)
        if len(fields) != 3 or not fields[0].isdigit() or int(fields[0]) == current_pid:
            continue
        command = fields[2]
        if (
            Path(fields[1]).name.startswith("python")
            and "/core2612/S4_BENCH/" in command
            and any(f"/{name}.py" in command for name in (
                "s4_vit4ts", "s4_confirm_run", "s4_baselines", "s4_metrics",
            ))
        ):
            s4_bench_pids.add(int(fields[0]))

    if vllm_present:
        policy = {
            "name": "legacy_vllm_present",
            "min_available_gib": 10,
            "max_total_gpu_processes": None,
            "max_s4_gpu_processes": 3,
            "max_s4_bench_processes": 2,
            "memory_fraction": 0.05,
        }
    else:
        policy = {
            "name": "owner_updated_vllm_released",
            "min_available_gib": 20,
            "max_total_gpu_processes": 6,
            "max_s4_gpu_processes": 6,
            "max_s4_bench_processes": 4,
            "memory_fraction": NEW_MEMORY_FRACTION,
        }
    return {
        **policy,
        "vllm_present": vllm_present,
        "total_gpu_processes_before_start": len(gpu_pids),
        "s4_gpu_processes_before_start": len(s4_gpu_pids),
        "s4_bench_processes_before_start": len(s4_bench_pids),
    }


def validate_runtime_start(policy: dict, available_gib: int) -> None:
    if available_gib < int(policy["min_available_gib"]):
        raise RuntimeError(
            f"host available memory is {available_gib} GiB "
            f"(<{policy['min_available_gib']} GiB); do not start"
        )
    if (
        policy["max_total_gpu_processes"] is not None
        and policy["total_gpu_processes_before_start"] >= policy["max_total_gpu_processes"]
    ):
        raise RuntimeError(
            "refusing to exceed the total GPU process limit: "
            f"{policy['total_gpu_processes_before_start']} processes are active"
        )
    if policy["s4_gpu_processes_before_start"] >= policy["max_s4_gpu_processes"]:
        raise RuntimeError(
            f"refusing to exceed the {policy['max_s4_gpu_processes']}-process S4 GPU limit"
        )
    if policy["s4_bench_processes_before_start"] >= policy["max_s4_bench_processes"]:
        raise RuntimeError(
            "refusing to exceed the S4_BENCH process limit: "
            f"{policy['s4_bench_processes_before_start']} runners are active"
        )


def scoring_blocks_for_policy(
    policy: dict, query_batch: int, ref_batch: int,
) -> tuple[int, int]:
    """Use conservative pre-release chunks if the legacy vLLM policy returns."""
    if policy["name"] == "legacy_vllm_present":
        return min(int(query_batch), 32), min(int(ref_batch), 320)
    return int(query_batch), int(ref_batch)


def views_for_length(length: int) -> int:
    return max(0, (int(length) - W) // STEP + 1)


def load_source(src: Path, expected: str):
    marker = src.parent / "UPSTREAM_COMMIT"
    if marker.exists():
        head = marker.read_text().strip()
    else:
        import subprocess
        head = subprocess.check_output(["git", "-C", str(src.parent), "rev-parse", "HEAD"],
                                       text=True).strip()
    if not head.startswith(expected):
        raise RuntimeError(f"upstream checkout is {head}, not {expected}; use an immutable {expected} source tree")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    import models.model_utils as mu
    from models.clip_vision import CLIP_AD
    from preprocessing.preprocess import preprocess_time_series
    from preprocessing.draw_image import draw_image
    return mu, CLIP_AD, preprocess_time_series, draw_image, head


def render_views(x: np.ndarray, preprocess, draw_image, marker_size: float,
                 scratch_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Render upstream-equivalent 240x240 line views without PNG round trips.

    The upstream helper creates and closes a Matplotlib figure per view, encodes
    every figure as PNG, then decodes it with PIL.  Reusing the same Agg canvas
    and reading its RGB buffer is pixel-identical for this pinned render
    contract, while avoiding the PNG/PIL work and most figure setup overhead.
    """
    z = np.asarray(preprocess(np.asarray(x, dtype=float)), dtype=np.float64)
    starts = np.arange(0, len(z) - W + 1, STEP, dtype=np.int64)
    if len(starts) == 0:
        return z, np.empty((0, 3, W, W), dtype=np.float32)
    shape = (len(starts), 3, W, W)
    if len(starts) > 512:
        scratch_dir.mkdir(parents=True, exist_ok=True)
        views = np.lib.format.open_memmap(scratch_dir / "render_float32.npy", mode="w+",
                                          dtype=np.float32, shape=shape)
    else:
        views = np.empty(shape, dtype=np.float32)
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(W / 100, W / 100), dpi=100)
    ax = plt.gca()
    try:
        for i, s in enumerate(starts):
            ax.clear()
            ax.plot(
                np.arange(s, s + W, dtype=np.float64), z[s:s + W],
                linestyle="-", linewidth=1, marker="*", markersize=float(marker_size),
                color="black",
            )
            ax.set_ylim((0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            fig.subplots_adjust(
                top=1, bottom=0, right=1, left=0, hspace=0, wspace=0
            )
            ax.margins(0, 0)
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
            if rgba.shape != (W, W, 4):
                raise RuntimeError(f"unexpected upstream canvas shape: {rgba.shape}")
            views[i] = np.moveaxis(rgba[..., :3], -1, 0).astype(np.float32) / 255.0
    finally:
        plt.close(fig)
    if isinstance(views, np.memmap):
        views.flush()
    return z, views


def fixed_harmonic(mu, similarity, mask):
    """Upstream harmonic aggregation with only isin(idx+1) -> isin(idx)."""
    import torch
    sim = similarity.double()
    membership = harmonic_membership(mask, sim.device)
    members = membership.sum(dim=1).to(sim.dtype)
    harmonic_sum = sim.reciprocal() @ membership.T.to(sim.dtype)
    return (members / harmonic_sum).view(sim.shape[0], SIDE, SIDE)


def harmonic_membership(mask, device):
    """Boolean output-patch × input-token membership used by fixed readout."""
    import torch
    mask_rows = mask.T.long().to(device)
    indices = torch.arange(SIDE * SIDE, device=device)[:, None, None]
    return (indices == mask_rows[None, :, :]).any(dim=-1)


def torch_isin(idx, masks):
    import torch
    return torch.tensor([bool(torch.isin(torch.tensor(idx, device=masks.device), row)) for row in masks],
                        device=masks.device)


def harmonic_orig(mu, score_size, similarity, mask):
    return mu.harmonic_aggregation(score_size, similarity, mask)


def view_reduce(anomaly_map, torch, F):
    """Exact upstream aggregate_anomaly_map: mean of top ceil(15*.25)=4 rows per column."""
    k = max(1, int(math.ceil(anomaly_map.shape[-2] * 0.25)))
    return torch.topk(anomaly_map, k, dim=-2).values.mean(dim=-2)


def stitch_vectors(vectors: np.ndarray, starts: np.ndarray, T: int) -> np.ndarray:
    covered = int(starts[-1] + W) if len(starts) else 0
    out, count = np.zeros(covered), np.zeros(covered)
    for v, s in zip(vectors, starts):
        out[s:s + W] += v
        count[s:s + W] += 1
    if covered:
        out /= np.maximum(count, 1)
    return out


def align_upstream(mu, scores: np.ndarray, T: int, n_windows: int) -> np.ndarray:
    # align_anomaly_vector was added after the pinned 0be0fc5 source. This is
    # the exact historical E-EXPAND evaluator contract: stretch the stitched
    # span to the covered sample count, then slope-extrapolate uncovered tail.
    covered = W + (n_windows - 1) * STEP
    v = np.asarray(scores, dtype=np.float64)
    if len(v) == 0:
        return np.zeros(T, dtype=np.float64)
    interp = np.interp(np.linspace(0, len(v) - 1, covered), np.arange(len(v)), v)
    if covered < T:
        slope = float(interp[-1] - interp[-2]) if covered > 1 else 0.0
        interp = np.r_[interp, interp[-1] + slope * np.arange(1, T - covered + 1)]
    return interp[:T]


def encode(model, imgs: np.ndarray, batch_size: int, token_dir: Path | None = None):
    import torch
    n = len(imgs)
    tokens = {"L": [], "M": [], "P": []}
    if token_dir is not None:
        token_dir.mkdir(parents=True, exist_ok=True)
        tokens = {
            "L": np.lib.format.open_memmap(token_dir / "L.npy", mode="w+", dtype=np.float32,
                                           shape=(n, 169, 896)),
            "M": np.lib.format.open_memmap(token_dir / "M.npy", mode="w+", dtype=np.float32,
                                           shape=(n, 196, 896)),
            "P": np.lib.format.open_memmap(token_dir / "P.npy", mode="w+", dtype=np.float32,
                                           shape=(n, 225, 896)),
        }
    masks = None
    with torch.no_grad():
        for i in range(0, len(imgs), batch_size):
            pix = np.asarray(imgs[i:i + batch_size], dtype=np.float32)
            batch = torch.from_numpy(np.ascontiguousarray(pix)).to("cuda", dtype=torch.float32)
            L, M, P, _, Lmask, Mmask = model.encode_image(batch, PATCH)
            if token_dir is None:
                tokens["L"].append(L.detach())
                tokens["M"].append(M.detach())
                tokens["P"].append(P.squeeze(2).detach())
            else:
                tokens["L"][i:i + len(batch)] = L.detach().float().cpu().numpy()
                tokens["M"][i:i + len(batch)] = M.detach().float().cpu().numpy()
                tokens["P"][i:i + len(batch)] = P.squeeze(2).detach().float().cpu().numpy()
            masks = (Lmask, Mmask)
    torch.cuda.synchronize()
    if token_dir is None:
        tokens = {k: torch.cat(v, dim=0) for k, v in tokens.items()}
    else:
        for arr in tokens.values():
            arr.flush()
    return tokens, masks


def median_memory(mu, tokens: dict[str, object], key: str, device: str = "cuda") -> dict[str, object]:
    # Upstream few_shot computes this same median for every query. Caching it once
    # is algebraically identical and is the verified E-EXPAND optimization.
    import torch
    out = {}
    for k in ("L", "M", "P"):
        if torch.is_tensor(tokens[k]):
            median = torch.median(tokens[k], dim=0).values.unsqueeze(0)
        else:
            src = tokens[k]
            n, count, dim = src.shape
            median = np.empty((1, count, dim), dtype=np.float32)
            lower_mid = (n - 1) // 2
            for pos in range(count):
                # torch.median returns the lower middle value for even n;
                # np.median would average the middle pair and violate parity.
                col = np.asarray(src[:, pos, :])
                median[0, pos, :] = np.partition(col, lower_mid, axis=0)[lower_mid]
            median = torch.from_numpy(median).to(device)
        out[k] = median
    return {key: out}


def score_m0(mu, tokens, masks, key, batch_size, device="cuda", fixed_only=False):
    import torch
    import torch.nn.functional as F
    n = tokens["P"].shape[0]
    mem = median_memory(mu, tokens, key, device=device)
    arm_names = ("FIXED",) if fixed_only else ("ORIG", "FIXED")
    layer_grids = {k: [] for k in arm_names}
    vectors = {k: [] for k in arm_names}
    p_vectors = []
    lmask, mmask = masks
    with torch.no_grad():
        for i in range(0, n, batch_size):
            b = min(batch_size, n - i)
            cur = {
                k: torch.from_numpy(np.array(tokens[k][i:i + b], dtype=np.float32, copy=True)).to(device)
                for k in ("L", "M", "P")
            }
            ml = mu.few_shot({key: mem[key]["L"]}, cur["L"], [key] * b)
            mm = mu.few_shot({key: mem[key]["M"]}, cur["M"], [key] * b)
            mp = mu.few_shot({key: mem[key]["P"]}, cur["P"], [key] * b)
            pg = mp.reshape(b, SIDE, SIDE).to(device)
            lg_fix = fixed_harmonic(mu, ml, lmask).to(device)
            mg_fix = fixed_harmonic(mu, mm, mmask).to(device)
            arm_values = [("FIXED", lg_fix, mg_fix)]
            if not fixed_only:
                lg_orig = harmonic_orig(mu, (b, SIDE, SIDE), ml, lmask).to(device)
                mg_orig = harmonic_orig(mu, (b, SIDE, SIDE), mm, mmask).to(device)
                arm_values.insert(0, ("ORIG", lg_orig, mg_orig))
            for arm, lg, mg in arm_values:
                fused = torch.nan_to_num((lg + mg + pg) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
                image = F.interpolate(fused.unsqueeze(1), size=(W, W), mode="bilinear").squeeze(1)
                pimage = F.interpolate(pg.unsqueeze(1), size=(W, W), mode="bilinear").squeeze(1)
                layer_grids[arm].append((lg.detach(), mg.detach(), pg.detach()))
                vectors[arm].append(view_reduce(image, torch, F).cpu().numpy())
                if arm == "FIXED":
                    p_vectors.append(view_reduce(pimage, torch, F).cpu().numpy())
    # Distance grids are preserved for the fixed anchor (L/M/P) and ORIG changes only harmonic mask.
    grid_out = {}
    for arm, chunks in layer_grids.items():
        grid_out[arm] = {k: torch.cat([c[j] for c in chunks], dim=0).reshape(n, SIDE, SIDE).cpu().numpy()
                         for j, k in enumerate(("L", "M", "P"))}
    score_views = {k: np.concatenate(v) for k, v in vectors.items()}
    score_views["PONLY"] = np.concatenate(p_vectors)
    return {
        "score_views": score_views,
        "grid": grid_out,
    }


def tf32_refinement_candidate_mask(
    approx_distances, overlap_mask, ks, margin: float, xs=(),
):
    """Select references that might enter an exact k or proportional prefix."""
    import torch

    valid = ~overlap_mask
    valid_count = valid.sum(dim=1)
    distances = approx_distances.masked_fill(overlap_mask[:, None, :], float("inf"))
    needed = torch.full_like(
        valid_count, min(max(int(k) for k in ks), approx_distances.shape[-1])
    )
    for x in xs:
        if not 0.0 < float(x) <= 1.0:
            raise ValueError(f"rarity fraction must be in (0,1], got {x}")
        needed = torch.maximum(
            needed,
            torch.ceil(valid_count.float() * float(x)).long().clamp(
                min=1, max=approx_distances.shape[-1]
            ),
        )
    max_k = int(needed.max().item())
    approximate_order = torch.topk(
        distances, k=max_k, dim=-1, largest=False, sorted=True,
    ).values
    rank = (needed.clamp(min=1, max=max_k) - 1)[:, None, None]
    cutoff = approximate_order.gather(
        -1, rank.expand(-1, approx_distances.shape[1], 1)
    )
    return (
        valid[:, None, :]
        & (valid_count[:, None, None] > 0)
        & (distances <= cutoff + float(margin))
    )


def proportional_top_counts(valid_count, x: float, reference_count: int):
    """Per-query ceil(X*m_q), with m_q>=1 and a safe no-reference fallback."""
    import torch

    x = float(x)
    if not 0.0 < x <= 1.0:
        raise ValueError(f"rarity fraction must be in (0,1], got {x}")
    if reference_count < 1:
        raise ValueError("reference_count must be positive")
    return torch.ceil(valid_count.float() * x).long().clamp(
        min=1, max=reference_count
    )


def proportional_rarity_means(sorted_distances, valid_count, xs, reference_count):
    """Mean of the smallest ceil(X*m_q) finite per-window distances."""
    import torch

    safe_distances = torch.where(
        torch.isfinite(sorted_distances),
        sorted_distances,
        torch.zeros_like(sorted_distances),
    )
    prefix = torch.cumsum(safe_distances, dim=-1)
    scores = {}
    for x in xs:
        key = f"x{int(round(float(x) * 100)):02d}"
        counts = proportional_top_counts(valid_count, x, reference_count)
        indices = (counts - 1).clamp(max=prefix.shape[-1] - 1)
        sums = prefix.gather(
            -1, indices[:, None, None].expand(-1, prefix.shape[1], 1)
        ).squeeze(-1)
        means = sums / counts[:, None].to(sums.dtype)
        scores[key] = torch.where(
            valid_count[:, None] > 0, means, torch.zeros_like(means)
        )
    return scores


def disjoint_knn_many(tokens, starts, ref_ids, ks, query_batch, ref_batch,
                      *, allow_tf32=False, refine_tf32=False,
                      xs=(),
                      tf32_refine_margin=TF32_REFINEMENT_MARGIN,
                      refine_pair_batch=256,
                      device="cuda"):
    """Compute k-NN and proportional-rarity scores from one distance matrix.

    For each query block, materialize [query, query_patch, reference] minimum
    cosine distances, exclude overlapping references, then derive every order
    statistic and smallest-X%-mean score from that same matrix. The much larger
    patch-pair GEMM is bounded by the configured query/reference blocks.
    """
    import torch

    n, patches, dim = tokens.shape
    ref_ids = np.asarray(ref_ids, dtype=np.int64)
    if len(ref_ids) == 0:
        raise ValueError("OEWK requires at least one reference view")
    if query_batch < 1 or ref_batch < 1:
        raise ValueError("query_batch and ref_batch must be positive")
    ks = tuple(sorted(set(int(k) for k in ks)))
    if not ks or ks[0] < 1:
        raise ValueError("ks must contain positive order statistics")
    xs = tuple(sorted(set(float(x) for x in xs)))
    if any(not 0.0 < x <= 1.0 for x in xs):
        raise ValueError(f"rarity fractions must be in (0,1], got {xs}")
    x_keys = {
        x: f"x{int(round(x * 100)):02d}" for x in xs
    }
    if len(set(x_keys.values())) != len(x_keys):
        raise ValueError(f"rarity fractions map to duplicate arm keys: {xs}")

    # Normalize in place to keep the resident reference copy within the
    # per-process allocation budget.
    ref_np = np.array(tokens[ref_ids], dtype=np.float32, copy=True)
    ref_z = torch.from_numpy(ref_np).to(device)
    del ref_np
    ref_z.div_(ref_z.norm(dim=-1, keepdim=True).clamp_min(1e-12))
    starts_t = torch.as_tensor(starts, device=device, dtype=torch.long)
    ref_starts = starts_t[torch.as_tensor(ref_ids, device=device, dtype=torch.long)]
    result = {
        k: torch.zeros((n, patches), dtype=torch.float32, device=device)
        for k in ks
    }
    result.update({
        key: torch.zeros((n, patches), dtype=torch.float32, device=device)
        for key in x_keys.values()
    })
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32 or refine_tf32)
    try:
        for q0 in range(0, n, query_batch):
            q1 = min(n, q0 + query_batch)
            q_np = np.array(tokens[q0:q1], dtype=np.float32, copy=True)
            q_z = torch.from_numpy(q_np).to(device)
            del q_np
            q_z.div_(q_z.norm(dim=-1, keepdim=True).clamp_min(1e-12))
            q_flat = q_z.reshape(-1, dim)
            block_distances = torch.empty(
                (q1 - q0, patches, len(ref_ids)),
                dtype=torch.float32, device=device,
            )
            for r0 in range(0, len(ref_ids), ref_batch):
                r1 = min(len(ref_ids), r0 + ref_batch)
                r_z = ref_z[r0:r1]
                # The product has shape [Q*P, R*P], then reshape to
                # [Q, query-patch, R, reference-patch]. Reduce only reference
                # patches: retain one distance per query patch and ref view.
                sim = (q_flat @ r_z.reshape(-1, dim).T).reshape(
                    q1 - q0, patches, r1 - r0, patches
                )
                best = sim.amax(dim=-1)
                block_distances[:, :, r0:r1] = 0.5 * (1.0 - best)
                del sim, best
            query_starts = starts_t[q0:q1]
            overlap = (query_starts[:, None] - ref_starts[None, :]).abs() < W
            if refine_tf32:
                candidates = tf32_refinement_candidate_mask(
                    block_distances, overlap, ks, tf32_refine_margin, xs=xs,
                )
                q_idx, p_idx, r_idx = torch.where(candidates)
                if q_idx.numel():
                    # TF32 only proposes candidates; exact returned distances
                    # are recomputed with IEEE FP32 before rank selection.
                    torch.backends.cuda.matmul.allow_tf32 = False
                    exact_parts = []
                    with torch.no_grad():
                        for c0 in range(0, q_idx.numel(), refine_pair_batch):
                            c1 = min(q_idx.numel(), c0 + refine_pair_batch)
                            query = q_z[q_idx[c0:c1], p_idx[c0:c1]]
                            references = ref_z[r_idx[c0:c1]]
                            exact_sim = torch.bmm(
                                query.unsqueeze(1), references.transpose(1, 2),
                            ).squeeze(1)
                            exact_parts.append(exact_sim.amax(dim=-1))
                    exact_max = torch.cat(exact_parts)
                    block_distances[q_idx, p_idx, r_idx] = 0.5 * (1.0 - exact_max)
                    torch.backends.cuda.matmul.allow_tf32 = True
                    del candidates, q_idx, p_idx, r_idx, exact_parts, exact_max
            block_distances.masked_fill_(overlap[:, None, :], float("inf"))
            valid_count = (~overlap).sum(dim=1)
            max_selected = min(max(ks), len(ref_ids))
            for x in xs:
                max_selected = max(
                    max_selected,
                    min(len(ref_ids), math.ceil(x * len(ref_ids))),
                )
            order = torch.topk(
                block_distances, k=max_selected, dim=-1,
                largest=False, sorted=True,
            ).values
            for k in ks:
                rank = (valid_count.clamp(min=1, max=k) - 1)[:, None, None]
                rank = rank.expand(-1, patches, 1)
                selected = order.gather(-1, rank).squeeze(-1)
                selected = torch.where(
                    valid_count[:, None] > 0, selected, torch.zeros_like(selected)
                )
                result[k][q0:q1] = selected
            if xs:
                rarity_scores = proportional_rarity_means(
                    order, valid_count, xs, len(ref_ids)
                )
                for x, key in x_keys.items():
                    result[key][q0:q1] = rarity_scores[key]
                del rarity_scores
            del block_distances, overlap, valid_count, order
            del q_z, q_flat
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    del ref_z
    return result


def score_memory_geometry(tokens, masks, starts, refs, query_batch, ref_batch,
                          *, ks=(3,), allow_tf32=False, refine_tf32=False,
                          xs=(),
                          scales=("L", "M", "P"),
                          readouts=("LMP", "PONLY"), device="cuda",
                          interpolation_batch=128):
    """Compute each scale's distance matrix once, reusing it for k and X stats."""
    import torch
    import torch.nn.functional as F
    n = len(starts)
    refs = np.asarray(refs, dtype=np.int64)
    ks = tuple(sorted(set(int(k) for k in ks)))
    if not ks or ks[0] < 1:
        raise ValueError("ks must contain positive order statistics")
    scales = tuple(scales)
    readouts = tuple(readouts)
    if interpolation_batch < 1:
        raise ValueError("interpolation_batch must be positive")
    if not scales or not set(scales).issubset({"L", "M", "P"}):
        raise ValueError(f"invalid token scales: {scales}")
    if not readouts or not set(readouts).issubset({"LMP", "PONLY"}):
        raise ValueError(f"invalid readouts: {readouts}")
    if "LMP" in readouts and not {"L", "M", "P"}.issubset(scales):
        raise ValueError("LMP readout requires L, M, and P scales")
    if "PONLY" in readouts and "P" not in scales:
        raise ValueError("PONLY readout requires the P scale")

    xs = tuple(sorted(set(float(x) for x in xs)))
    x_keys = {x: f"x{int(round(x * 100)):02d}" for x in xs}
    stats = (*ks, *x_keys.values())
    per_stat_grids = {stat: {} for stat in stats}

    for name in scales:
        selected_by_stat = disjoint_knn_many(
            tokens[name], starts, refs, ks, query_batch, ref_batch,
            allow_tf32=allow_tf32, refine_tf32=refine_tf32,
            xs=xs, device=device,
        )
        for stat in stats:
            selected = selected_by_stat[stat]
            if name == "L":
                grid = fixed_harmonic_from_distance(selected, masks[0])
            elif name == "M":
                grid = fixed_harmonic_from_distance(selected, masks[1])
            else:
                grid = selected.reshape(n, SIDE, SIDE)
            per_stat_grids[stat][name] = grid
        del selected_by_stat

    result = {}
    for stat, grids in per_stat_grids.items():
        vecs = {}
        values_by_readout = {}
        if "LMP" in readouts:
            values_by_readout["LMP"] = torch.nan_to_num(
                (grids["L"] + grids["M"] + grids["P"]) / 3.0,
                nan=0.0, posinf=0.0, neginf=0.0,
            )
        if "PONLY" in readouts:
            values_by_readout["PONLY"] = grids["P"]
        for name, values in values_by_readout.items():
            vectors = np.empty((n, W), dtype=np.float32)
            for q0 in range(0, n, interpolation_batch):
                q1 = min(n, q0 + interpolation_batch)
                img = F.interpolate(
                    values[q0:q1].unsqueeze(1), size=(W, W), mode="bilinear"
                ).squeeze(1)
                vectors[q0:q1] = view_reduce(img, torch, F).cpu().numpy()
            vecs[name] = vectors
        result[stat] = (grids, vecs)
    return result


def score_memory_arm(tokens, masks, starts, T, k, refs, batch_size, ref_batch,
                     device="cuda", allow_tf32=False):
    """Compatibility wrapper for callers needing only one order statistic."""
    return score_memory_geometry(
        tokens, masks, starts, refs, batch_size, ref_batch,
        ks=(k,), allow_tf32=allow_tf32, device=device,
    )[k]


def arm_profile_flags(arm_profile: str) -> tuple[bool, bool]:
    """Return (prereg_subset, include_proportional_rarity) for a run profile."""
    supported = {
        "all", "prereg", "prereg_plus_rarity", "all_plus_rarity", "dev_core",
    }
    if arm_profile not in supported:
        raise ValueError(f"unknown arm profile: {arm_profile}")
    return (
        arm_profile in {"prereg", "prereg_plus_rarity"},
        arm_profile in {"prereg_plus_rarity", "all_plus_rarity"},
    )


def center_positions(tokens: np.ndarray, path: Path, batch_views: int = 16) -> np.memmap:
    """Subtract each patch position's sequence-wide mean token."""
    n, positions, dim = tokens.shape
    sums = np.zeros((positions, dim), dtype=np.float64)
    for i in range(0, n, batch_views):
        sums += np.asarray(tokens[i:i + batch_views], dtype=np.float64).sum(axis=0)
    mean = (sums / n).astype(np.float32)
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                    shape=(n, positions, dim))
    for i in range(0, n, batch_views):
        j = min(n, i + batch_views)
        out[i:j] = np.asarray(tokens[i:j], dtype=np.float32) - mean[None, :, :]
    out.flush()
    return out


def pool_tokens_from_positions(tokens: np.ndarray, mask, path: Path,
                               batch_views: int = 8) -> np.memmap:
    """Apply the pinned upstream linear mean-pooling mask to P-scale tokens."""
    n, _, dim = tokens.shape
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    # Upstream mask is [patches_per_group, number_of_groups].
    indices = np.asarray(mask, dtype=np.int64).T
    if indices.ndim != 2 or np.any(indices < 0) or np.any(indices >= tokens.shape[1]):
        raise ValueError("invalid upstream multi-scale token mask")
    out = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=(n, indices.shape[0], dim)
    )
    for i in range(0, n, batch_views):
        j = min(n, i + batch_views)
        block = np.asarray(tokens[i:j], dtype=np.float32)
        # This is the same mean over each mask's P-token indices as
        # clip_vision.multi_scale_aggregation.pool_tokens.
        out[i:j] = block[:, indices, :].mean(axis=2, dtype=np.float32)
    out.flush()
    return out


def fit_zca(tokens: np.ndarray, path: Path, batch_views: int = 8,
            shrinkage: float = 0.1, device: str = "cuda") -> tuple[np.memmap, dict]:
    """Fit global-token ZCA with streaming population covariance and apply it."""
    import torch

    n, positions, dim = tokens.shape
    rows = n * positions
    pos_sum = torch.zeros((positions, dim), dtype=torch.float64, device=device)
    with torch.no_grad():
        for i in range(0, n, batch_views):
            block = torch.from_numpy(
                np.array(tokens[i:i + batch_views], dtype=np.float32, copy=True)
            ).to(device, dtype=torch.float64)
            pos_sum += block.sum(dim=0)
    mean = pos_sum.sum(dim=0) / rows

    covariance = torch.zeros((dim, dim), dtype=torch.float64, device=device)
    with torch.no_grad():
        for i in range(0, n, batch_views):
            block = torch.from_numpy(
                np.array(tokens[i:i + batch_views], dtype=np.float32, copy=True)
            ).to(device, dtype=torch.float64).reshape(-1, dim)
            centered = block - mean
            covariance.addmm_(centered.T, centered)
    covariance /= rows
    trace = torch.trace(covariance)
    raw_eigenvalues = torch.linalg.eigvalsh(covariance)
    shrunk = (1.0 - shrinkage) * covariance
    shrunk.diagonal().add_(shrinkage * trace / dim)
    eigenvalues, eigenvectors = torch.linalg.eigh(shrunk)
    # Degenerate constant-token sequences remain zero after centering; the
    # floor prevents an undefined inverse square root without amplifying them.
    floor = max(1e-12, float(eigenvalues[-1].item()) * 1e-8)
    inv_sqrt = (eigenvectors * eigenvalues.clamp_min(floor).rsqrt().unsqueeze(0)) @ eigenvectors.T

    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                    shape=(n, positions, dim))
    with torch.no_grad():
        for i in range(0, n, batch_views):
            j = min(n, i + batch_views)
            block = torch.from_numpy(
                np.array(tokens[i:j], dtype=np.float32, copy=True)
            ).to(device, dtype=torch.float64).reshape(-1, dim)
            transformed = ((block - mean) @ inv_sqrt).to(dtype=torch.float32)
            out[i:j] = transformed.reshape(j - i, positions, dim).cpu().numpy()
    out.flush()

    raw_trace = float(trace.item())
    pos_mean = pos_sum / n
    global_mean = mean
    between_position = n * ((pos_mean - global_mean).square().sum()).item()
    total_variance = rows * raw_trace
    pos_var_share = between_position / total_variance if total_variance > 0 else 0.0
    top8_share = (raw_eigenvalues[-8:].sum().item() / raw_trace) if raw_trace > 0 else 0.0
    stats = {
        "mean": mean.cpu().numpy(),
        "position_mean": pos_mean.cpu().numpy(),
        "raw_covariance_trace": raw_trace,
        "pca_top8_variance_ratio": float(top8_share),
        "pos_var_share": float(pos_var_share),
        "shrinkage": float(shrinkage),
        "covariance_convention": "population over all view-position token rows",
        "inverse_sqrt_eigenvalue_floor": float(floor),
    }
    return out, stats


def random_pair_cosine(tokens: np.ndarray, seed: int, n_pairs: int = 8192) -> float:
    n, positions, dim = tokens.shape
    total = n * positions
    if total < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    left = rng.integers(0, total, size=n_pairs, dtype=np.int64)
    right = rng.integers(0, total - 1, size=n_pairs, dtype=np.int64)
    right += right >= left
    li, lp = left // positions, left % positions
    ri, rp = right // positions, right % positions
    a = np.asarray(tokens[li, lp], dtype=np.float64)
    b = np.asarray(tokens[ri, rp], dtype=np.float64)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cosine = np.divide(np.einsum("ij,ij->i", a, b), denom,
                       out=np.zeros(n_pairs, dtype=np.float64), where=denom > 0)
    return float(np.mean(cosine))


def fixed_harmonic_from_distance(dissim, mask):
    import torch
    sim = dissim.double()
    membership = harmonic_membership(mask, sim.device)
    members = membership.sum(dim=1).to(sim.dtype)
    denom = sim.reciprocal() @ membership.T.to(sim.dtype)
    return (members / denom).view(sim.shape[0], SIDE, SIDE)


def load_series(
    path: Path, *, include_all: bool = True, metadata: dict | None = None
) -> dict:
    with np.load(path, allow_pickle=False) as z:
        if include_all:
            return {k: z[k] for k in z.files}
        # DEV scoring only needs numeric values and label-free provenance.
        # In particular, do not materialize the sealed label or event metadata.
        required = {"id", "x", "sha256", "z_sha256"}
        missing = required.difference(z.files)
        if missing:
            raise ValueError(f"{path}: missing required label-free fields {sorted(missing)}")
        out = {key: z[key] for key in required}
        if "input_file_sha256" in z.files:
            out["input_file_sha256"] = z["input_file_sha256"]
    out["meta"] = dict(metadata or {})
    return out


def score_dev_core(
    rec, args, mu, upstream_head, *, sid, ds, T, starts, refs, policy,
    n, img_hash, toks, masks, m0, scratch, mark_stage,
    series_started_at, batch_start,
):
    """Score the reduced DEV core profile with exactly two P-scale pair matrices."""
    import torch

    query_batch, ref_batch = args.query_batch, args.ref_batch
    mark_stage("OEWK_raw_P_k3_x30")
    raw_results = score_memory_geometry(
        toks, masks, starts, refs, query_batch, ref_batch,
        ks=(3,), xs=(0.30,), allow_tf32=args.tf32,
        refine_tf32=getattr(args, "tf32_refine", False),
        scales=("P",), readouts=("PONLY",),
    )

    mark_stage("center_positions_PCW_P")
    centered_p = center_positions(
        toks["P"], scratch / "PC_P.npy",
        batch_views=int(getattr(args, "token_batch_views", 8)),
    )
    mark_stage("fit_ZCA_PCW_P")
    pcw_p, _pcw_stats = fit_zca(
        centered_p, scratch / "PCW_P.npy",
        batch_views=int(getattr(args, "token_batch_views", 8)),
        shrinkage=0.1,
    )
    del centered_p
    mark_stage("OEWK_PCW_P_k3_x30")
    pcw_results = score_memory_geometry(
        {"P": pcw_p}, masks, starts, refs, query_batch, ref_batch,
        ks=(3,), xs=(0.30,), allow_tf32=args.tf32,
        refine_tf32=getattr(args, "tf32_refine", False),
        scales=("P",), readouts=("PONLY",),
    )
    del pcw_p

    mark_stage("finalize_outputs")
    torch.cuda.synchronize()
    gpu_seconds = time.perf_counter() - batch_start
    cuda_peak_allocated_bytes = int(torch.cuda.max_memory_allocated())
    cuda_peak_reserved_bytes = int(torch.cuda.max_memory_reserved())

    scores = {}
    view_vectors = {}
    grids = {}
    raw = m0["score_views"]["FIXED"]
    scores["FIXED"] = align_upstream(
        mu, stitch_vectors(raw, starts, T), T, n
    )
    view_vectors["FIXED"] = raw.astype(np.float16)
    for part, grid in m0["grid"]["FIXED"].items():
        grids[f"FIXED_{part}"] = grid.astype(np.float16)
    raw_p = m0["score_views"]["PONLY"]
    scores["FIXED_PONLY"] = align_upstream(
        mu, stitch_vectors(raw_p, starts, T), T, n
    )
    view_vectors["FIXED_PONLY"] = raw_p.astype(np.float16)

    geometry_arms = {}
    for result, name_map, geometry in (
        (
            raw_results,
            {3: "AP_k3_ovl", "x30": "AP_x30_ovl"},
            "raw layer-12 P-token cosine-distance geometry",
        ),
        (
            pcw_results,
            {3: "AP_k3_ovl_PCW", "x30": "AP_x30_ovl_PCW"},
            "per-position centered P tokens followed by global P-scale ZCA "
            "(shrinkage lambda=0.1)",
        ),
    ):
        for statistic, arm in name_map.items():
            arm_grids, readouts = result[statistic]
            raw = readouts["PONLY"]
            scores[f"{arm}_PONLY"] = align_upstream(
                mu, stitch_vectors(raw, starts, T), T, n
            )
            view_vectors[f"{arm}_PONLY"] = raw.astype(np.float16)
            for scale, grid in arm_grids.items():
                grids[f"{arm}_{scale}"] = grid.cpu().numpy().astype(np.float16)
            geometry_arms[arm] = {
                "geometry": geometry,
                "readout": "PONLY",
                "statistic": (
                    "third-smallest allowed reference distance"
                    if statistic == 3 else
                    "mean of the smallest ceil(0.30*m_q) allowed reference distances"
                ),
                "distance_matrix_reuse": (
                    "k=3 and x30 are reduced from one P-scale query-patch/"
                    "reference-window matrix per geometry"
                ),
            }
    expected_score_names = {
        "FIXED", "FIXED_PONLY",
        "AP_k3_ovl_PONLY", "AP_x30_ovl_PONLY",
        "AP_k3_ovl_PCW_PONLY", "AP_x30_ovl_PCW_PONLY",
    }
    if set(scores) != expected_score_names:
        raise RuntimeError(f"dev_core produced unexpected score keys: {sorted(scores)}")
    bad_scores = [name for name, value in scores.items()
                  if not np.isfinite(value).all()]
    if bad_scores:
        raise FloatingPointError(
            f"non-finite dev_core scores for {sid}: {bad_scores}"
        )

    token_saved = ds == "UCR-Archive-2021" and T <= 30000
    arrays = {
        f"score_{name}": np.asarray(value, dtype=np.float32)
        for name, value in scores.items()
    }
    arrays.update({f"view_{name}": value for name, value in view_vectors.items()})
    arrays.update({f"grid_{name}": value for name, value in grids.items()})
    if token_saved:
        arrays["token12"] = np.asarray(toks["P"], dtype=np.float16).reshape(
            n, SIDE, SIDE, -1
        )

    input_file_sha = rec.get("input_file_sha256")
    meta = {
        "id": sid,
        "dataset": ds,
        "source_file": str(rec["meta"].get("source_file", "")),
        "raw_sha256": str(
            rec["sha256"].item() if hasattr(rec["sha256"], "item") else rec["sha256"]
        ),
        "z_sha256": str(
            rec["z_sha256"].item()
            if hasattr(rec["z_sha256"], "item") else rec["z_sha256"]
        ),
        "input_file_sha256": (
            str(input_file_sha.item())
            if hasattr(input_file_sha, "item") else input_file_sha
        ),
        "render_settings": {
            "window": W,
            "stride": STEP,
            "canvas": [W, W],
            "dpi": 100,
            "marker": "*",
            "marker_size": args.marker_size,
            "linewidth": 1,
            "color": "black",
            "ylim": [0, 1],
            "normalization": (
                "upstream preprocess_time_series: full-series scipy detrend + minmax"
            ),
            "tail": (
                "upstream align_anomaly_vector linear interpolation + slope extrapolation"
            ),
            "n_views": n,
            "view_starts": starts.tolist(),
            "image_sha256": img_hash,
            "memory_policy": policy,
            "exact_max_windows": args.exact_max_windows,
            "sample_refs": args.sample_refs,
            "reference_ids": refs.tolist(),
            "OEWK_k": [3],
            "OEWK_X": [0.30],
            "geometry_scales": ["P"],
            "reference_rule": (
                "all views when n_views <= 1500; otherwise 1500 unique indices "
                "from np.linspace(0, n_views-1, 1500, dtype=int64)"
            ),
        },
        "upstream_commit": upstream_head,
        "code_sha256": args.code_sha256,
        "code_dependencies_sha256": args.code_dependencies_sha256,
        "weights_sha256": args.weights_sha256,
        "package_versions": args.package_versions,
        "token12_saved": token_saved,
        "forward_count": n,
        "gpu_seconds": gpu_seconds,
        "scoring_blocks": {
            "image_batch_size": args.batch_size,
            "query_batch": query_batch,
            "reference_batch": ref_batch,
        },
        "arm_profile": "dev_core",
        "dev_core_computation": {
            "all_pairs_distance_matrices": 2,
            "geometries": [
                "raw layer-12 P",
                "per-position centered and P-scale ZCA (lambda=0.1)",
            ],
            "statistics_from_each_matrix": ["k3", "x30"],
            "readout": "PONLY",
            "reference_policy": policy,
        },
        "score_readouts": {name: ["PONLY"] for name in geometry_arms},
        "scoring_matmul": (
            "tf32_screen_ieee_fp32_refinement"
            if getattr(args, "tf32_refine", False)
            else "tf32" if args.tf32 else "ieee_fp32"
        ),
        "tf32_enabled_for_scoring_only": bool(
            args.tf32 or getattr(args, "tf32_refine", False)
        ),
        "tf32_coarse_fp32_refinement": bool(
            getattr(args, "tf32_refine", False)
        ),
        "tf32_refinement_candidate_margin": (
            TF32_REFINEMENT_MARGIN
            if getattr(args, "tf32_refine", False) else None
        ),
        "memory_fraction": getattr(args, "memory_fraction", NEW_MEMORY_FRACTION),
        "gpu_runtime_policy": getattr(args, "runtime_policy", {}),
        "host_available_gib_at_start": getattr(args, "host_available_gib", None),
        "cuda_peak_allocated_bytes": cuda_peak_allocated_bytes,
        "cuda_peak_reserved_bytes": cuda_peak_reserved_bytes,
        "geometry_arms": geometry_arms,
        "diagnostics_layer12_P": {
            "status": "not_computed_in_dev_core_profile"
        },
        "metrics_computed": False,
        "labels_read": False,
        "sealed_paths_read": False,
    }
    arrays["meta_json"] = np.asarray(json.dumps(meta, sort_keys=True))
    target = args.out_dir / hashlib.sha256(sid.encode()).hexdigest()[:24] / "vit4ts.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **arrays)
    output_sha256 = sha256_file(target)
    mark_stage("complete")
    return {
        "id": sid,
        "dataset": ds,
        "status": "ok",
        "path": str(target),
        "output_sha256": output_sha256,
        "n_forward": n,
        "gpu_seconds": gpu_seconds,
        "series_wall_seconds": time.perf_counter() - series_started_at,
        "stage_seconds": dict(args._stage_seconds),
        "cuda_peak_allocated_bytes": cuda_peak_allocated_bytes,
        "cuda_peak_reserved_bytes": cuda_peak_reserved_bytes,
        "n_views": n,
        "memory_policy": policy,
    }


def score_one(rec: dict, args, mu, model, preprocess, draw_image, upstream_head: str) -> dict:
    import torch
    torch.cuda.reset_peak_memory_stats()
    args._stage_seconds = {}
    args._active_stage = None
    args._stage_started_at = time.perf_counter()
    args._score_wall_started_at = None

    def mark_stage(stage: str) -> None:
        now = time.perf_counter()
        previous = getattr(args, "_active_stage", None)
        previous_start = getattr(args, "_stage_started_at", None)
        if previous and previous_start is not None:
            args._stage_seconds[previous] = (
                args._stage_seconds.get(previous, 0.0) + now - previous_start
            )
        args._active_stage = stage
        args._stage_started_at = now

    mark_stage("prepare_series")
    series_started_at = time.perf_counter()
    x = np.asarray(rec["x"], dtype=np.float64)
    sid = str(rec["id"])
    ds = str(rec["meta"].get("source_dataset", "unknown"))
    T = len(x)
    target = args.out_dir / hashlib.sha256(sid.encode()).hexdigest()[:24] / "vit4ts.npz"
    if target.exists() and not args.overwrite:
        return {"id": sid, "status": "skipped_existing", "path": str(target), "n_forward": 0}
    starts = np.arange(0, T - W + 1, STEP, dtype=np.int64)
    if len(starts) == 0:
        raise ValueError(f"series shorter than one 240-point window: {sid}")
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="series-", dir=args.scratch_dir) as scratch_name:
        scratch = Path(scratch_name)
        render_dir, token_dir = scratch / "render", scratch / "tokens"
        mark_stage("render_views")
        z, imgs = render_views(x, preprocess, draw_image, args.marker_size, render_dir)
        n = len(imgs)
        img_hash = array_sha256(imgs)
        batch_start = time.perf_counter()
        args._score_wall_started_at = batch_start
        mark_stage("image_encode")
        toks, masks = encode(model, imgs, args.batch_size, token_dir)
        mark_stage("M0_score")
        m0 = score_m0(
            mu, toks, masks, Path(sid).name, args.batch_size,
            fixed_only=getattr(args, "arms", "all") == "dev_core",
        )

        refs_exact = np.arange(n, dtype=np.int64)
        arm_profile = getattr(args, "arms", "all")
        prereg_arms, rarity_arms = arm_profile_flags(arm_profile)
        if n <= args.exact_max_windows:
            refs = refs_exact
            policy = "exact_all_refs"
        else:
            refs = np.unique(np.linspace(0, n - 1, min(args.sample_refs, n), dtype=np.int64))
            policy = f"uniform_{len(refs)}_refs"
        if arm_profile == "dev_core":
            return score_dev_core(
                rec, args, mu, upstream_head,
                sid=sid, ds=ds, T=T, starts=starts, refs=refs, policy=policy,
                n=n, img_hash=img_hash, toks=toks, masks=masks, m0=m0,
                scratch=scratch, mark_stage=mark_stage,
                series_started_at=series_started_at, batch_start=batch_start,
            )
        quantify = (
            not prereg_arms
            and
            args.quantify_approx
            and n > args.exact_max_windows
            and n <= args.profile_max_windows
            and (
                sid in args._approx_quantify_ids
                if args._approx_quantify_ids is not None
                else getattr(args, "_approx_quantified_count", 0) < 5
            )
        )
        primary_refs = refs
        vit_arms = {}
        auxiliary_scores = {}
        approx_err = None
        mark_stage("OEWK_native_k3" if prereg_arms else "OEWK_native_k1_k3")
        native_results = score_memory_geometry(
            toks, masks, starts, primary_refs, args.query_batch, args.ref_batch,
            ks=(3,) if prereg_arms else (1, 3), allow_tf32=args.tf32,
            refine_tf32=getattr(args, "tf32_refine", False),
            xs=RARITY_FRACTIONS if rarity_arms else (),
        )
        for k in ((3,) if prereg_arms else (3, 1)):
            grid, vec = native_results[k]
            vit_arms[f"AP_k{k}_ovl"] = (grid, vec)
        if rarity_arms:
            for fraction in RARITY_FRACTIONS:
                key = f"x{int(round(fraction * 100)):02d}"
                vit_arms[f"AP_{key}_ovl"] = native_results[key]
        if quantify:
            mark_stage("OEWK_exact_reference_quantification")
            exact_native = score_memory_geometry(
                toks, masks, starts, refs_exact, args.query_batch, args.ref_batch,
                ks=(3,), allow_tf32=args.tf32,
            )[3][1]
            approx_vec = native_results[3][1]
            exact_vec = exact_native["LMP"]
            exact_p_vec = exact_native["PONLY"]
            exact_points = align_upstream(
                mu, stitch_vectors(exact_vec, starts, T), T, n
            )
            approx_points = align_upstream(
                mu, stitch_vectors(approx_vec["LMP"], starts, T), T, n
            )
            exact_p_points = align_upstream(
                mu, stitch_vectors(exact_p_vec, starts, T), T, n
            )
            approx_p_points = align_upstream(
                mu, stitch_vectors(approx_vec["PONLY"], starts, T), T, n
            )
            auxiliary_scores["AP_k3_ovl_EXACT_REFERENCE"] = exact_points
            auxiliary_scores["AP_k3_ovl_EXACT_REFERENCE_PONLY"] = exact_p_points
            approx_err = {
                "n_views": n, "n_refs": len(refs),
                "score_mae": float(np.mean(np.abs(exact_vec - approx_vec["LMP"]))),
                "score_rmse": float(np.sqrt(np.mean((exact_vec - approx_vec["LMP"]) ** 2))),
                "score_max_abs": float(np.max(np.abs(exact_vec - approx_vec["LMP"]))),
                "score_corr": float(np.corrcoef(exact_vec, approx_vec["LMP"])[0, 1]),
                "point_mae": float(np.mean(np.abs(exact_points - approx_points))),
                "point_max_abs": float(np.max(np.abs(exact_points - approx_points))),
                "PONLY": {
                    "score_mae": float(np.mean(np.abs(exact_p_vec - approx_vec["PONLY"]))),
                    "score_rmse": float(np.sqrt(np.mean(
                        (exact_p_vec - approx_vec["PONLY"]) ** 2
                    ))),
                    "score_max_abs": float(np.max(
                        np.abs(exact_p_vec - approx_vec["PONLY"])
                    )),
                    "point_mae": float(np.mean(np.abs(
                        exact_p_points - approx_p_points
                    ))),
                    "point_max_abs": float(np.max(
                        np.abs(exact_p_points - approx_p_points
                    ))),
                },
                "comparison_method": "AP_k3_ovl LMP; labels are not read by the runner",
            }
            args._approx_quantified_count = getattr(args, "_approx_quantified_count", 0) + 1
            del exact_native, exact_vec, exact_p_vec, exact_points, exact_p_points

        # Independent per-scale geometries are required because the upstream
        # L/M harmonic aggregation is nonlinear and cannot be reconstructed
        # from transformed P tokens.
        token_batch_views = int(getattr(args, "token_batch_views", 8))
        pc_p = center_positions(
            toks["P"], scratch / "PC_P.npy", batch_views=token_batch_views
        )
        pc_tokens = {
            "P": pc_p,
            "L": pool_tokens_from_positions(
                pc_p, masks[0], scratch / "PC_L.npy", batch_views=token_batch_views
            ),
            "M": pool_tokens_from_positions(
                pc_p, masks[1], scratch / "PC_M.npy", batch_views=token_batch_views
            ),
        }
        for name in ("L", "M", "P"):
            if pc_tokens[name].shape != toks[name].shape:
                raise RuntimeError(
                    f"centered {name} token shape {pc_tokens[name].shape} "
                    f"does not match encoded shape {toks[name].shape}"
                )
        pcw_tokens = {}
        pcw_stats = {}
        for name in ("L", "M", "P"):
            mark_stage(f"fit_ZCA_PCW_{name}")
            pcw_tokens[name], pcw_stats[name] = fit_zca(
                pc_tokens[name], scratch / f"PCW_{name}.npy",
                batch_views=token_batch_views, shrinkage=0.1,
            )
        mark_stage("OEWK_PCW_k3")
        pcw_results = score_memory_geometry(
            pcw_tokens, masks, starts, primary_refs, args.query_batch, args.ref_batch,
            ks=(3,), allow_tf32=args.tf32,
            refine_tf32=getattr(args, "tf32_refine", False),
            xs=RARITY_FRACTIONS if rarity_arms else (),
        )
        grid, vec = pcw_results[3]
        vit_arms["AP_k3_ovl_PCW"] = (grid, vec)
        if rarity_arms:
            for fraction in RARITY_FRACTIONS:
                key = f"x{int(round(fraction * 100)):02d}"
                vit_arms[f"AP_{key}_ovl_PCW"] = pcw_results[key]
        del pcw_results
        del pcw_tokens

        whitened = {}
        zca_stats = {}
        whiten_scales = ("P",) if prereg_arms else ("L", "M", "P")
        for name in whiten_scales:
            mark_stage(f"fit_ZCA_W_{name}")
            whitened[name], zca_stats[name] = fit_zca(
                toks[name], scratch / f"W_{name}.npy",
                batch_views=token_batch_views, shrinkage=0.1,
            )
        mark_stage("OEWK_W_k3")
        grid, vec = score_memory_geometry(
            whitened, masks, starts, primary_refs, args.query_batch, args.ref_batch,
            ks=(3,), allow_tf32=args.tf32,
            refine_tf32=getattr(args, "tf32_refine", False),
            scales=whiten_scales,
            readouts=("PONLY",) if prereg_arms else ("LMP", "PONLY"),
        )[3]
        vit_arms["AP_k3_ovl_W"] = (grid, vec)
        del whitened

        if prereg_arms:
            mark_stage("OEWK_PC_k3_PONLY")
            grid, vec = score_memory_geometry(
                {"P": pc_p}, masks, starts, primary_refs,
                args.query_batch, args.ref_batch, ks=(3,),
                allow_tf32=args.tf32,
                refine_tf32=getattr(args, "tf32_refine", False),
                scales=("P",), readouts=("PONLY",),
            )[3]
            vit_arms["AP_k3_ovl_PC"] = (grid, vec)
            del pc_tokens, pc_p
        else:
            mark_stage("OEWK_PC_k1_k3")
            pc_results = score_memory_geometry(
                pc_tokens, masks, starts, primary_refs, args.query_batch, args.ref_batch,
                ks=(1, 3), allow_tf32=args.tf32,
                refine_tf32=getattr(args, "tf32_refine", False),
            )
            for k in (3, 1):
                vit_arms[f"AP_k{k}_ovl_PC"] = pc_results[k]
            del pc_tokens, pc_results, pc_p

        nuisance_stats = None
        if not prereg_arms:
            mark_stage("fit_nuisance_covariance")
            nuisance_cov, nuisance_inv_sqrt, nuisance_global_mean, nuisance_stats = (
                fit_nuisance_covariance(
                    toks["P"], starts, stride=STEP,
                    batch_pairs=int(getattr(args, "nuisance_batch_pairs", 8_192)),
                    device="cuda",
                )
            )
            for arm, center in (("AP_k3_ovl_NWP", "position"),
                                ("AP_k3_ovl_NW", "global")):
                mark_stage(f"transform_{arm}")
                p_tokens = transform_tokens(
                    toks["P"], nuisance_inv_sqrt, scratch / f"{arm}_P.npy",
                    center=center, global_mean=nuisance_global_mean,
                    batch_views=token_batch_views,
                )
                arm_tokens = {
                    "P": p_tokens,
                    "L": pool_tokens_from_positions(
                        p_tokens, masks[0], scratch / f"{arm}_L.npy",
                        batch_views=token_batch_views,
                    ),
                    "M": pool_tokens_from_positions(
                        p_tokens, masks[1], scratch / f"{arm}_M.npy",
                        batch_views=token_batch_views,
                    ),
                }
                mark_stage(f"OEWK_{arm}")
                grid, vec = score_memory_geometry(
                    arm_tokens, masks, starts, primary_refs,
                    args.query_batch, args.ref_batch, ks=(3,),
                    allow_tf32=args.tf32,
                    refine_tf32=getattr(args, "tf32_refine", False),
                )[3]
                vit_arms[arm] = (grid, vec)
                del arm_tokens, p_tokens
            del nuisance_cov, nuisance_inv_sqrt
        mark_stage("finalize_outputs")
        torch.cuda.synchronize()
        gpu_seconds = time.perf_counter() - batch_start
        cuda_peak_allocated_bytes = int(torch.cuda.max_memory_allocated())
        cuda_peak_reserved_bytes = int(torch.cuda.max_memory_reserved())

        scores, view_vectors, grids = {}, {}, {}
        for arm in ("ORIG", "FIXED"):
            raw = m0["score_views"][arm]
            scores[arm] = align_upstream(mu, stitch_vectors(raw, starts, T), T, n)
            view_vectors[arm] = raw.astype(np.float16)
            for part, g in m0["grid"][arm].items():
                grids[f"{arm}_{part}"] = g.astype(np.float16)
        raw_p = m0["score_views"]["PONLY"]
        p_points = align_upstream(mu, stitch_vectors(raw_p, starts, T), T, n)
        if not prereg_arms:
            scores["PONLY"] = p_points
            view_vectors["PONLY"] = raw_p.astype(np.float16)
        # The P-only readout is identical for ORIG and FIXED: both differ only
        # in the L/M harmonic masks. Save explicit arm/readout keys as well as
        # the historical PONLY alias.
        for arm in ("ORIG", "FIXED"):
            scores[f"{arm}_PONLY"] = p_points
            view_vectors[f"{arm}_PONLY"] = raw_p.astype(np.float16)
        for armname, (gg, vv) in vit_arms.items():
            for readout, raw in vv.items():
                suffix = "" if readout == "LMP" else "_PONLY"
                scores[f"{armname}{suffix}"] = align_upstream(
                    mu, stitch_vectors(raw, starts, T), T, n
                )
                view_vectors[f"{armname}{suffix}"] = raw.astype(np.float16)
            for part, g in gg.items():
                grids[f"{armname}_{part}"] = g.cpu().numpy().astype(np.float16)
        scores.update(auxiliary_scores)
        bad_scores = [
            name for name, value in scores.items()
            if name.startswith("AP_") and not np.isfinite(value).all()
        ]
        if bad_scores:
            raise FloatingPointError(f"non-finite OEWK scores for {sid}: {bad_scores}")

        token_saved = (ds == "UCR-Archive-2021" and T <= 30000)
        arrays = {f"score_{k}": np.asarray(v, dtype=np.float32) for k, v in scores.items()}
        arrays.update({f"view_{k}": v for k, v in view_vectors.items()})
        arrays.update({f"grid_{k}": v for k, v in grids.items()})
        if token_saved:
            arrays["token12"] = np.asarray(toks["P"], dtype=np.float16).reshape(
                n, SIDE, SIDE, -1
            )

        # The requested diagnostics are based on untransformed layer-12 P.
        p_stats = zca_stats["P"]
        diag_seed = int.from_bytes(hashlib.sha256(sid.encode()).digest()[:4], "little")
        diagnostics = {
            "pos_var_share": p_stats["pos_var_share"],
            "pca_top8_variance_ratio": p_stats["pca_top8_variance_ratio"],
            "random_token_pair_mean_cosine": random_pair_cosine(toks["P"], diag_seed),
            "random_token_pair_count": 8192,
            "random_token_pair_seed": diag_seed,
        }
        if nuisance_stats is not None:
            diagnostics.update({
                "nuis_trace_ratio": nuisance_stats["nuis_trace_ratio"],
                "nuisance_pair_count": nuisance_stats["nuisance_pair_count"],
                "nuisance_pair_available_count": (
                    nuisance_stats["nuisance_pair_available_count"]
                ),
            })
        if not all(np.isfinite(v) for v in diagnostics.values()):
            raise FloatingPointError(f"non-finite layer-12 token diagnostics for {sid}")
        if not (-1e-7 <= diagnostics["pos_var_share"] <= 1.0000001
                and -1e-7 <= diagnostics["pca_top8_variance_ratio"] <= 1.0000001
                and -1.000001 <= diagnostics["random_token_pair_mean_cosine"] <= 1.000001):
            raise FloatingPointError(f"out-of-range layer-12 token diagnostics for {sid}: {diagnostics}")
        for name, value in diagnostics.items():
            arrays[f"diagnostic_{name}"] = np.asarray(value)
        geometric_arms = {
            "AP_k3_ovl_PC": {
                "geometry": (
                    "per-position centering on P; P-only readout"
                    if prereg_arms
                    else "per-position centering on P, then pinned upstream mean pooling to L/M"
                ),
                "center_scope": "all windows of the current sequence; per P patch position",
            },
            "AP_k1_ovl_PC": {
                "geometry": "per-position centering on P, then pinned upstream mean pooling to L/M",
                "center_scope": "all windows of the current sequence; per P patch position",
            },
            "AP_k3_ovl_W": {
                "geometry": (
                    "global ZCA on P only for P-only readout"
                    if prereg_arms else "global ZCA independently for L/M/P"
                ),
                "shrinkage_lambda": 0.1,
                "covariance": "population over all view-position token rows",
            },
            "AP_k3_ovl_PCW": {
                "geometry": "per-position centering on P, upstream mean pooling to L/M, then per-scale global ZCA",
                "center_scope": "all windows of the current sequence; per P patch position",
                "shrinkage_lambda": 0.1,
                "covariance": "population over all centered view-position token rows",
            },
            "AP_k3_ovl_NWP": {
                "geometry": "per-position center layer-12 P, apply symmetric inverse square root of the view-nuisance covariance, then pinned upstream mean pooling to L/M",
                "center_scope": "all windows of the current sequence; per P patch position",
                "covariance": nuisance_stats,
            },
            "AP_k3_ovl_NW": {
                "geometry": "global-mean center layer-12 P, apply symmetric inverse square root of the view-nuisance covariance, then pinned upstream mean pooling to L/M",
                "center_scope": "all windows and P positions in the current sequence",
                "covariance": nuisance_stats,
            },
        }
        for fraction in RARITY_FRACTIONS:
            key = f"x{int(round(fraction * 100)):02d}"
            description = {
                "geometry": (
                    "mean of the smallest ceil(X*m_q) finite per-window "
                    "patch distances after temporal-overlap exclusion"
                ),
                "X": fraction,
                "m_q": "number of allowed reference windows for this query; clamped to at least 1",
                "distance_matrix_reuse": (
                    "same query-patch/reference-window distance matrix as "
                    "other requested k/X statistics for this geometry"
                ),
            }
            geometric_arms[f"AP_{key}_ovl"] = description
            geometric_arms[f"AP_{key}_ovl_PCW"] = {
                **description,
                "token_geometry": "per-position centering then per-scale global ZCA (lambda=0.1)",
            }
        geometric_arms = {
            name: value for name, value in geometric_arms.items()
            if name in vit_arms
        }
        render_settings = {
            "window": W, "stride": STEP, "canvas": [W, W], "dpi": 100, "marker": "*",
            "marker_size": args.marker_size, "linewidth": 1, "color": "black", "ylim": [0, 1],
            "normalization": "upstream preprocess_time_series: full-series scipy detrend + minmax",
            "tail": "upstream align_anomaly_vector linear interpolation + slope extrapolation",
            "n_views": n, "view_starts": starts.tolist(), "image_sha256": img_hash,
            "memory_policy": policy, "exact_max_windows": args.exact_max_windows,
            "sample_refs": args.sample_refs, "reference_ids": primary_refs.tolist(),
            "OEWK_k": [3] if prereg_arms else [1, 3],
            "OEWK_X": list(RARITY_FRACTIONS) if rarity_arms else [],
            "overlap_exclusion": "abs(start_i-start_j) >= 240",
            "reference_rule": (
                "all views when n_views <= 1500; otherwise 1500 unique "
                "indices from np.linspace(0, n_views-1, 1500, dtype=int64)"
            ),
        }
        meta = {
            "id": sid, "dataset": ds, "source_file": str(rec["meta"].get("source_file", "")),
            "raw_sha256": str(rec["sha256"].item() if hasattr(rec["sha256"], "item") else rec["sha256"]),
            "z_sha256": str(rec["z_sha256"].item() if hasattr(rec["z_sha256"], "item") else rec["z_sha256"]),
            "input_file_sha256": (
                str(rec["input_file_sha256"].item())
                if hasattr(rec.get("input_file_sha256"), "item")
                else rec.get("input_file_sha256")
            ),
            "render_settings": render_settings, "upstream_commit": upstream_head,
            "code_sha256": args.code_sha256, "weights_sha256": args.weights_sha256,
            "package_versions": args.package_versions,
            "token12_saved": token_saved, "forward_count": n, "gpu_seconds": gpu_seconds,
            "scoring_blocks": {
                "image_batch_size": args.batch_size,
                "query_batch": args.query_batch,
                "reference_batch": args.ref_batch,
            },
            "arm_profile": arm_profile,
            "score_readouts": {
                name: sorted(readouts) for name, (_grids, readouts) in vit_arms.items()
            },
            "scoring_matmul": (
                "tf32_screen_ieee_fp32_refinement"
                if getattr(args, "tf32_refine", False)
                else "tf32" if args.tf32 else "ieee_fp32"
            ),
            "tf32_enabled_for_scoring_only": bool(
                args.tf32 or getattr(args, "tf32_refine", False)
            ),
            "tf32_coarse_fp32_refinement": bool(
                getattr(args, "tf32_refine", False)
            ),
            "tf32_refinement_candidate_margin": (
                TF32_REFINEMENT_MARGIN
                if getattr(args, "tf32_refine", False) else None
            ),
            "memory_fraction": getattr(args, "memory_fraction", NEW_MEMORY_FRACTION),
            "gpu_runtime_policy": getattr(args, "runtime_policy", {}),
            "host_available_gib_at_start": getattr(args, "host_available_gib", None),
            "cuda_peak_allocated_bytes": cuda_peak_allocated_bytes,
            "cuda_peak_reserved_bytes": cuda_peak_reserved_bytes,
            "approximation_error": approx_err, "geometry_arms": geometric_arms,
            "diagnostics_layer12_P": diagnostics,
        }
        arrays["meta_json"] = np.asarray(json.dumps(meta, sort_keys=True))
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **arrays)
    output_sha256 = sha256_file(target)
    mark_stage("complete")
    return {
        "id": sid, "dataset": ds, "status": "ok", "path": str(target),
        "output_sha256": output_sha256, "n_forward": n, "gpu_seconds": gpu_seconds,
        "series_wall_seconds": time.perf_counter() - series_started_at,
        "stage_seconds": dict(args._stage_seconds),
        "cuda_peak_allocated_bytes": cuda_peak_allocated_bytes,
        "cuda_peak_reserved_bytes": cuda_peak_reserved_bytes,
        "n_views": n, "memory_policy": policy, "approximation_error": approx_err,
        **diagnostics,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_HOME / "core2612/S4_BENCH/data/series")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_HOME / "core2612/S4_BENCH/data/dev_series_v1.csv")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--scratch-dir", type=Path,
                    default=DEFAULT_HOME / "core2612/S4_BENCH/tmp/vit4ts")
    ap.add_argument("--upstream-src", type=Path, default=DEFAULT_HOME / "core2612/S4_BENCH/code/upstream/src")
    ap.add_argument("--expected-commit", default=EXPECTED_COMMIT)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--dataset", choices=["TSB-AD-U", "UCR-Archive-2021"], default=None)
    ap.add_argument("--unique-only", action="store_true",
                    help="drop UCR-Archive rows already represented in TSB-AD-U (keep TSB keys)")
    ap.add_argument("--eva-only", action="store_true",
                    help="keep only TSB-AD-U Eva members")
    ap.add_argument("--non-eva-only", action="store_true",
                    help="keep only TSB-AD-U non-Eva members")
    ap.add_argument("--exclude-raw-matches", action="store_true",
                    help="drop TSB rows with an exact raw-SHA UCR duplicate; alias their scores after UCR runs")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--query-batch", type=int, default=48)
    ap.add_argument("--ref-batch", type=int, default=512)
    ap.add_argument(
        "--token-batch-views", type=int, default=8,
        help="views per chunk for ZCA, centering, pooling, and nuisance transforms",
    )
    ap.add_argument(
        "--nuisance-batch-pairs", type=int, default=8192,
        help="sampled view pairs per covariance addmm chunk",
    )
    ap.add_argument("--min-views", type=int, default=0,
                    help="keep records with at least this many rendered windows")
    ap.add_argument("--max-views", type=int, default=0,
                    help="keep records with at most this many rendered windows (0 disables)")
    ap.add_argument("--exact-max-windows", type=int, default=1500)
    ap.add_argument("--sample-refs", type=int, default=1500)
    ap.add_argument("--profile-max-windows", type=int, default=3000)
    ap.add_argument("--quantify-approx", action="store_true",
                    help="for up to five >1500-view series, also score exact refs for VUS-PR comparison")
    ap.add_argument(
        "--quantify-approx-ids", nargs="*", default=None,
        help="restrict exact-reference quantification to these series IDs",
    )
    ap.add_argument("--tf32", action="store_true",
                    help="enable TF32 only in scoring GEMMs; evaluate parity before production use")
    ap.add_argument("--tf32-refine", action="store_true",
                    help="screen references with TF32, then rerank all possible top-k candidates in FP32")
    ap.add_argument(
        "--arms",
        choices=("all", "prereg", "prereg_plus_rarity", "all_plus_rarity", "dev_core"),
        default="all",
        help=(
            "detector arm profile; all_plus_rarity keeps all DEV arms and adds "
            "the raw/PCW proportional lower-tail arms; dev_core keeps FIXED and "
            "four P-only raw/PCW arms, using two P-scale distance matrices"
        ),
    )
    # E-EXPAND's actual preprocessing entry point overrides the draw_image
    # library default with markersize=0.1; use that value for anchor parity.
    ap.add_argument("--marker-size", type=float, default=0.1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if not (1 <= args.batch_size <= 128):
        raise ValueError("batch-size must be in [1,128]")
    if args.query_batch < 1 or args.ref_batch < 1:
        raise ValueError("query-batch and ref-batch must be positive")
    if args.token_batch_views < 1 or args.token_batch_views > 1024:
        raise ValueError("token-batch-views must be in [1,1024]")
    if args.nuisance_batch_pairs < 1 or args.nuisance_batch_pairs > 65536:
        raise ValueError("nuisance-batch-pairs must be in [1,65536]")
    if args.exact_max_windows != 1500 or args.sample_refs != 1500:
        raise ValueError("Stage 4 reference policy is fixed at exact <=1500 and 1500 uniform refs")
    if args.min_views < 0 or args.max_views < 0:
        raise ValueError("min-views and max-views must be non-negative")
    if args.max_views and args.min_views > args.max_views:
        raise ValueError("min-views cannot exceed max-views")
    if args.quantify_approx_ids is not None:
        if not args.quantify_approx:
            raise ValueError("--quantify-approx-ids requires --quantify-approx")
        if len(args.quantify_approx_ids) != len(set(args.quantify_approx_ids)):
            raise ValueError("--quantify-approx-ids must be unique")
        if len(args.quantify_approx_ids) > 5:
            raise ValueError("at most five exact-reference quantification IDs are allowed")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 4 anchor requires CUDA")
    args.runtime_policy = runtime_policy_snapshot()
    args.host_available_gib = host_available_gib()
    validate_runtime_start(args.runtime_policy, args.host_available_gib)
    args.query_batch, args.ref_batch = scoring_blocks_for_policy(
        args.runtime_policy, args.query_batch, args.ref_batch
    )
    args.memory_fraction = float(args.runtime_policy["memory_fraction"])
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.manual_seed(SEED)
    np.random.seed(SEED % (2**32))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.upstream_src = args.upstream_src.expanduser().resolve()
    args.scratch_dir = args.scratch_dir.expanduser().resolve()
    mu, ClipAD, preprocess, draw_image, head = load_source(args.upstream_src, args.expected_commit)
    args.code_sha256 = sha256_file(Path(__file__).resolve())
    nuisance_path = Path(__file__).with_name("s4_nuisance.py")
    args.code_dependencies_sha256 = {
        nuisance_path.name: sha256_file(nuisance_path),
    }
    args.package_versions = package_versions()
    weight_path = DEFAULT_HOME / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
    args.weights_sha256 = sha256_file(weight_path) if weight_path.exists() else "open_clip_cached_pretrained"
    if args.weights_sha256 not in (WEIGHTS_SHA256, "open_clip_cached_pretrained"):
        raise RuntimeError(f"unexpected checkpoint sha256: {args.weights_sha256}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(
        args.manifest,
        usecols=[
            "id", "dataset", "T", "source_file", "eva_member",
            "ucr_archive_match", "ucr_match_type",
        ],
    )
    manifest = manifest[manifest.dataset.isin([args.dataset]) if args.dataset else np.ones(len(manifest), bool)]
    if args.eva_only and args.non_eva_only:
        raise ValueError("--eva-only and --non-eva-only are mutually exclusive")
    if args.eva_only:
        manifest = manifest[(manifest.dataset == "TSB-AD-U") & manifest.eva_member.astype(bool)]
    elif args.non_eva_only:
        manifest = manifest[(manifest.dataset == "TSB-AD-U") & ~manifest.eva_member.astype(bool)]
    if args.unique_only:
        matches = manifest["ucr_archive_match"].fillna("").astype(str)
        manifest = manifest[(manifest.dataset == "TSB-AD-U") |
                            ((manifest.dataset == "UCR-Archive-2021") & matches.eq(""))]
    if args.exclude_raw_matches:
        matches = manifest["ucr_archive_match"].fillna("").astype(str)
        exact_duplicate = manifest.ucr_match_type.eq("raw_sha256") & matches.ne("")
        manifest = manifest[~((manifest.dataset == "TSB-AD-U") & exact_duplicate)]
    view_counts = manifest["T"].map(views_for_length)
    if args.min_views:
        manifest = manifest[view_counts >= args.min_views]
        view_counts = view_counts.loc[manifest.index]
    if args.max_views:
        manifest = manifest[view_counts <= args.max_views]
    if args.ids:
        manifest = manifest[manifest.id.isin(args.ids)]
    if args.limit:
        manifest = manifest.head(args.limit)
    recs = []
    for row in manifest.itertuples(index=False):
        path = args.data_dir / (hashlib.sha256(row.id.encode()).hexdigest()[:24] + ".npz")
        if not path.exists():
            # A package-compatible path layout may use per-id subdirectories.
            path = args.data_dir / (hashlib.sha256(row.id.encode()).hexdigest()[:24]) / "series.npz"
        rec = load_series(
            path,
            include_all=False,
            metadata={
                "source_dataset": str(row.dataset),
                "source_file": str(row.source_file),
            },
        )
        if str(rec["id"].item()) != row.id:
            raise RuntimeError(f"ID mismatch in remote data record: {path}")
        recs.append(rec)
    requested_quantify_ids = (
        set(args.quantify_approx_ids)
        if args.quantify_approx_ids is not None else None
    )
    if requested_quantify_ids is not None:
        available_ids = {str(rec["id"].item()) for rec in recs}
        missing_ids = requested_quantify_ids.difference(available_ids)
        if missing_ids:
            raise ValueError(
                f"exact-reference quantification IDs absent from this shard: "
                f"{sorted(missing_ids)}"
            )
        too_short = [
            sid for sid in requested_quantify_ids
            if not (
                args.exact_max_windows
                < views_for_length(int(manifest.loc[manifest.id.eq(sid), "T"].iloc[0]))
                <= args.profile_max_windows
            )
        ]
        if too_short:
            raise ValueError(
                f"exact-reference quantification IDs outside supported view range: "
                f"{sorted(too_short)}"
            )
    total = 0
    for r in recs:
        target = args.out_dir / hashlib.sha256(str(r["id"]).encode()).hexdigest()[:24] / "vit4ts.npz"
        if args.overwrite or not target.exists():
            total += views_for_length(len(r["x"]))
    already = own_ledger_forwards()
    if already + total > S4_BENCH_CUMULATIVE_FORWARD_CAP:
        raise RuntimeError(
            f"planned cumulative forwards {already}+{total} exceed "
            f"S4_BENCH cap {S4_BENCH_CUMULATIVE_FORWARD_CAP}"
        )
    available_gib = args.host_available_gib
    # GB10 unified memory may report only resident free pages here and omit
    # reclaimable page cache. Record this value for context, but do not use it
    # as a start gate; the authorized gate is `free -g`'s available column.
    cuda_free_gib_reference = torch.cuda.mem_get_info()[0] / (1 << 30)
    if not weight_path.exists() or args.weights_sha256 != WEIGHTS_SHA256:
        raise RuntimeError("the pinned ViT-B-16-plus-240 checkpoint is missing or has the wrong SHA-256")
    # Keep the pinned upstream CLIP_AD class/model configuration, but point its
    # pretrained tag at the already-verified local copy to avoid a download.
    import open_clip
    create_model_and_transforms = open_clip.create_model_and_transforms
    def _create_pinned(model_name, *pos, **kw):
        if model_name == "ViT-B-16-plus-240" and kw.get("pretrained") == "laion400m_e31":
            kw["pretrained"] = str(weight_path)
        return create_model_and_transforms(model_name, *pos, **kw)
    open_clip.create_model_and_transforms = _create_pinned
    model = ClipAD(model_name="ViT-B-16-plus-240", device=torch.device("cuda"), image_size=(240, 240))
    model.eval()
    code_sha = args.code_sha256
    print(json.dumps({"n_series": len(recs), "planned_forward": total,
                      "prior_forward_total": already, "cumulative_forward_total": already + total,
                      "cumulative_forward_cap": S4_BENCH_CUMULATIVE_FORWARD_CAP,
                      "forward_cap_authorization": S4_BENCH_FORWARD_CAP_AUTHORIZATION,
                      "labels_read": False, "sealed_paths_read": False,
                      "metrics_computed": False,
                      "code_dependencies_sha256": args.code_dependencies_sha256,
                        "device": torch.cuda.get_device_name(0),
                       "memory_fraction": args.memory_fraction,
                       "gpu_runtime_policy": args.runtime_policy,
                       "host_available_gib": available_gib,
                       "cuda_free_gib_reference_only": cuda_free_gib_reference,
                       "scoring_blocks": {
                            "image_batch_size": args.batch_size,
                            "query_batch": args.query_batch,
                            "reference_batch": args.ref_batch,
                            "token_batch_views": args.token_batch_views,
                            "nuisance_batch_pairs": args.nuisance_batch_pairs,
                       },
                        "tf32_enabled_for_scoring_only": bool(
                            args.tf32 or args.tf32_refine
                        ),
                        "tf32_coarse_fp32_refinement": bool(args.tf32_refine),
                       "exact_max_windows": args.exact_max_windows,
                       "sample_refs": args.sample_refs,
                       "upstream_commit": head,
                       "package_versions": args.package_versions}, sort_keys=True), flush=True)
    results = []
    args._approx_quantified_count = 0
    args._approx_quantify_ids = requested_quantify_ids
    for idx, rec in enumerate(recs):
        # A file is a replayable batch; append ledgers even for failed cases.
        n = max(0, (len(rec["x"]) - W) // STEP + 1)
        t0 = time.perf_counter()
        status = "ok"
        args._active_stage = "initializing_series"
        torch.cuda.reset_peak_memory_stats()
        try:
            row = score_one(rec, args, mu, model, preprocess, draw_image, head)
        except Exception as exc:
            failed_at = time.perf_counter()
            stage_seconds = dict(getattr(args, "_stage_seconds", {}))
            active_stage = getattr(args, "_active_stage", None)
            active_started = getattr(args, "_stage_started_at", None)
            if active_stage and active_started is not None:
                stage_seconds[active_stage] = (
                    stage_seconds.get(active_stage, 0.0) + failed_at - active_started
                )
            score_started = getattr(args, "_score_wall_started_at", None)
            score_wall_seconds = (
                failed_at - score_started if score_started is not None else 0.0
            )
            try:
                memory_stats = {
                    "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                    "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                    "cuda_allocated_bytes_at_failure": int(torch.cuda.memory_allocated()),
                    "cuda_reserved_bytes_at_failure": int(torch.cuda.memory_reserved()),
                }
            except Exception:
                memory_stats = {}
            row = {
                "id": str(rec["id"]), "status": "failed", "error": repr(exc),
                "failure_stage": active_stage or "unknown",
                "traceback": traceback.format_exc(), "n_forward": n,
                "gpu_seconds": score_wall_seconds,
                "series_wall_seconds": failed_at - t0,
                "stage_seconds": stage_seconds, **memory_stats,
            }
            status = "failed"
        sec = float(row.get("gpu_seconds", 0.0))
        ledger = {
            "agent": "S4_BENCH", "utc": datetime.now(timezone.utc).isoformat(),
            "purpose": f"stage4-vit4ts:{row.get('id')}", "n_forward": int(row.get("n_forward", 0)),
            "gpu_seconds": sec, "device": torch.cuda.get_device_name(0), "code_sha256": code_sha,
            "inputs_sha256": str(rec["sha256"].item()), "status": status,
            "failure_stage": row.get("failure_stage"),
            "cuda_peak_allocated_bytes": row.get("cuda_peak_allocated_bytes"),
            "cuda_peak_reserved_bytes": row.get("cuda_peak_reserved_bytes"),
        }
        append_jsonl(REMOTE_LEDGER, ledger)
        append_jsonl(LOCAL_PENDING, ledger)
        results.append(row)
        print(json.dumps({"completed": idx + 1, "total": len(recs), **row}, default=str), flush=True)
        if status == "failed":
            raise RuntimeError(f"GPU batch failed; stopping without retry: {row}")
        torch.cuda.empty_cache()
    actual_quantified_ids = {
        result["id"] for result in results
        if result.get("approximation_error") is not None
    }
    if (
        requested_quantify_ids is not None
        and actual_quantified_ids != requested_quantify_ids
    ):
        raise RuntimeError(
            "exact-reference quantification did not cover requested IDs: "
            f"expected={sorted(requested_quantify_ids)} "
            f"actual={sorted(actual_quantified_ids)}"
        )
    (args.out_dir / f"run_{uuid.uuid4().hex[:12]}.json").write_text(json.dumps({
        "upstream_commit": head, "code_sha256": code_sha,
        "weights_sha256": args.weights_sha256, "package_versions": args.package_versions,
        "labels_read": False, "sealed_paths_read": False, "metrics_computed": False,
        "code_dependencies_sha256": args.code_dependencies_sha256,
        "approx_quantified_ids": sorted(actual_quantified_ids),
        "cumulative_forward_cap": S4_BENCH_CUMULATIVE_FORWARD_CAP,
        "forward_cap_authorization": S4_BENCH_FORWARD_CAP_AUTHORIZATION,
        "device": torch.cuda.get_device_name(0), "memory_fraction": args.memory_fraction,
        "gpu_runtime_policy": args.runtime_policy,
        "host_available_gib_at_start": args.host_available_gib,
        "results": results,
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
