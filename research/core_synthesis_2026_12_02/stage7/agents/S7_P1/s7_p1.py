#!/usr/bin/env python3
"""Stage 7 Phase 1 primitives and preregistered evaluation helpers.

This module deliberately has no data-loading or run-at-import behavior.  The
official VUS-PR contract is delegated to stage4/harness/s4_metrics.py.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

W = 240
STEP = 60
PATCH_SIDE = 15
PCW_SHRINKAGE = 0.1
R1A_GAP = 480
R1B_BLOCK_WIDTH = 960
R2_EXCLUSION_FRACTION = 0.10
T7_POOL_K = 3
FINAL_SELECTION_FOLD = 0
FAIL_CLOSED_MAX_FRACTION = 0.02
BOOTSTRAP_OUTER = 10_000
BOOTSTRAP_INNER = 1_000
BOOTSTRAP_OUTER_SEED = 202712100701
BOOTSTRAP_INNER_SEED = 202712100702
FOLD_SALT = "|S7|20261209"
OUTER_FOLDS = 5
R_CANDIDATES = ("R1a", "R1b-x30", "R1b-k3", "R2")
H_CANDIDATES = ("H1", "H2")
OFFICIAL_EVA_METHODS = (
    "B0_PCW_x30",
    "RAW_x30",
    "PCW_k3",
    "MatrixProfile",
    "Sub_PCA",
    "discord_multiscale",
    "NUM_knn1_m4",
    "HYDRA",
)


def reference_ids(n_views: int, max_references: int = 1500) -> np.ndarray:
    """S4_BENCH reference policy: all views through 1,500, otherwise uniform."""
    if n_views < 1:
        return np.empty(0, dtype=np.int64)
    if n_views <= max_references:
        return np.arange(n_views, dtype=np.int64)
    return np.unique(
        np.linspace(0, n_views - 1, max_references, dtype=np.int64)
    )


def saved_token12_path(vit_dir: Path, series_id: str) -> Path:
    key = hashlib.sha256(str(series_id).encode("utf-8")).hexdigest()[:24]
    return Path(vit_dir) / key / "vit4ts.npz"


def stage7_token_path(cache_dir: Path, series_id: str) -> Path:
    key = hashlib.sha256(str(series_id).encode("utf-8")).hexdigest()[:24]
    return Path(cache_dir) / key / "token12.s7tok"


def load_stage7_token(
    cache_dir: Path,
    series_id: str,
    *,
    scratch_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load and verify one Stage 7-owned float32 token cache entry."""
    token_path = stage7_token_path(cache_dir, series_id)
    meta_path = token_path.with_name("meta.json")
    if not token_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"{series_id}: incomplete Stage 7 token cache")
    meta = json.loads(meta_path.read_text())
    if meta.get("id") != str(series_id):
        raise ValueError(f"{series_id}: Stage 7 token provenance ID mismatch")
    if meta.get("token_source") != "S4_BENCH.s4_vit4ts.encode_image.layer12.P":
        raise ValueError(f"{series_id}: unexpected token source")
    if meta.get("cache_codec") != "byte-shuffle+zlib-level1":
        raise ValueError(f"{series_id}: unexpected Stage 7 token cache codec")
    from token_cache_format import read_token_cache, read_token_cache_memmap

    decoded_sha = None
    if scratch_path is None:
        tokens = read_token_cache(token_path)
    else:
        tokens, decoded_sha = read_token_cache_memmap(
            token_path, Path(scratch_path)
        )
    if (
        tokens.dtype != np.float32
        or tokens.ndim != 3
        or tokens.shape[1:] != (PATCH_SIDE * PATCH_SIDE, 896)
    ):
        raise ValueError(f"{series_id}: invalid Stage 7 token shape/dtype {tokens.shape}/{tokens.dtype}")
    if list(tokens.shape) != meta.get("token_shape"):
        raise ValueError(f"{series_id}: token shape differs from metadata")
    if int(meta.get("n_views", -1)) != len(tokens):
        raise ValueError(f"{series_id}: token count differs from metadata")
    starts = np.asarray(meta.get("view_starts", []), dtype=np.int64)
    if len(starts) != len(tokens) or not len(starts):
        raise ValueError(f"{series_id}: token cache lacks matching view starts")
    # Verify a full token hash once at load; it detects truncation/corruption.
    if decoded_sha is None:
        digest = hashlib.sha256()
        for i in range(0, len(tokens), 64):
            digest.update(np.ascontiguousarray(tokens[i:i + 64]).view(np.uint8))
        decoded_sha = digest.hexdigest()
    if decoded_sha != meta.get("token_sha256"):
        raise ValueError(f"{series_id}: Stage 7 token SHA-256 mismatch")
    return tokens, starts, meta


def load_saved_token12(vit_dir: Path, series_id: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Read existing S4_BENCH token12 only; never call an encoder on a miss."""
    path = saved_token12_path(vit_dir, series_id)
    if not path.is_file():
        raise FileNotFoundError(f"{series_id}: S4_BENCH score artifact not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if "token12" not in archive.files:
            raise FileNotFoundError(
                f"{series_id}: artifact has no saved token12; Stage 7 does not encode"
            )
        meta = json.loads(str(archive["meta_json"].item()))
        if meta.get("id") != str(series_id):
            raise ValueError(f"{series_id}: token12 artifact provenance ID mismatch")
        raw = np.asarray(archive["token12"], dtype=np.float32)
    if raw.ndim == 4 and raw.shape[1:3] == (PATCH_SIDE, PATCH_SIDE):
        tokens = raw.reshape(raw.shape[0], PATCH_SIDE * PATCH_SIDE, raw.shape[-1])
    elif raw.ndim == 3 and raw.shape[1] == PATCH_SIDE * PATCH_SIDE:
        tokens = raw
    else:
        raise ValueError(f"{series_id}: unexpected token12 shape {raw.shape}")
    starts = np.asarray(
        meta.get("render_settings", {}).get("view_starts", []), dtype=np.int64
    )
    if len(starts) != len(tokens) or not len(starts):
        raise ValueError(f"{series_id}: token12 artifact lacks matching view starts")
    return tokens, starts, meta


def load_readonly_lab_cache_token12(
    series_id: str,
    raw_series: np.ndarray,
    lab_module,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Resolve S4_MAIN's existing layer-12 cache by exact rendered-image hash.

    Only ``lab.own`` / ``lab.render`` / ``lab._sha`` and the existing NPZ are
    used.  In particular this never calls ``lab.tokens`` (which can encode on
    a cache miss).  Extra end-aligned cache views are discarded so the returned
    starts follow the official S4_BENCH fixed 240/60 window contract.
    """
    x = np.asarray(raw_series, dtype=np.float64).reshape(-1)
    normalized = lab_module.own(x)
    images, cached_starts = lab_module.render(normalized)
    cache_key = lab_module._sha(images)[:24]
    cache_path = Path(lab_module.CACHE) / f"tok_{cache_key}_12.npz"
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"{series_id}: read-only S4_MAIN token cache miss: {cache_path.name}"
        )
    with np.load(cache_path, allow_pickle=False) as archive:
        if "L12" not in archive.files:
            raise ValueError(f"{cache_path}: no layer-12 tokens")
        cached_tokens = np.asarray(archive["L12"], dtype=np.float32)
    if cached_tokens.ndim != 3 or cached_tokens.shape[1] != PATCH_SIDE * PATCH_SIDE:
        raise ValueError(f"{cache_path}: unexpected layer-12 shape {cached_tokens.shape}")
    if len(cached_tokens) != len(cached_starts):
        raise ValueError(f"{cache_path}: token count differs from rendered views")
    official_starts = np.arange(
        0, len(x) - W + 1, STEP, dtype=np.int64
    )
    cache_index = {int(start): i for i, start in enumerate(cached_starts)}
    missing = [int(start) for start in official_starts if int(start) not in cache_index]
    if missing:
        raise ValueError(
            f"{series_id}: S4_MAIN cache lacks official view starts {missing[:3]}"
        )
    indices = np.asarray([cache_index[int(start)] for start in official_starts])
    return (
        cached_tokens[indices],
        official_starts,
        {
            "cache_path": str(cache_path),
            "cache_image_sha256": lab_module._sha(images),
            "cached_view_count": int(len(cached_tokens)),
            "official_view_count": int(len(official_starts)),
            "token_dtype_on_disk": "float16",
            "cache_policy": "read-only; no lab.tokens/encoder call",
        },
    )


def legal_reference_mask(
    starts: np.ndarray, query_index: int, ref_ids: np.ndarray, gap: int = W,
) -> np.ndarray:
    """True where a reference start is at least ``gap`` from the query start."""
    starts = np.asarray(starts, dtype=np.int64)
    ref_ids = np.asarray(ref_ids, dtype=np.int64)
    if gap < 0:
        raise ValueError("gap must be non-negative")
    return np.abs(starts[ref_ids] - starts[int(query_index)]) >= int(gap)


def x30_patch_reduce(
    distances: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    fraction: float = 0.30,
) -> np.ndarray:
    """Match S4_BENCH's top-k capacity and float32 per-query prefix mean."""
    distances = np.asarray(distances, dtype=np.float32)
    if distances.ndim != 2:
        raise ValueError("distances must have shape [patch, reference]")
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError("fraction must be in (0,1]")
    n_patch, n_ref = distances.shape
    if valid_mask is None:
        valid = np.isfinite(distances)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != (n_ref,):
            raise ValueError("valid_mask length must equal reference count")
        valid = np.broadcast_to(valid[None, :], distances.shape) & np.isfinite(distances)
    out = np.zeros(n_patch, dtype=np.float32)
    if n_ref == 0:
        return out
    capacity = x30_topk_capacity(n_ref, fraction)
    for p in range(n_patch):
        vals = distances[p, valid[p]]
        if len(vals):
            # S4_BENCH uses torch.ceil(valid_count.float() * float(X)); the
            # multiplication therefore rounds in float32 (e.g. 50 * .30 -> 15.000001).
            # Its topk capacity, however, is math.ceil(X * reference_count)
            # using Python float. If the float32 per-query count exceeds that
            # capacity, S4 clamps the prefix index to the last available value
            # but keeps the larger count as the divisor.
            k = max(
                1,
                int(np.ceil(np.float32(len(vals)) * np.float32(fraction))),
            )
            selected = min(k, capacity)
            ordered = np.sort(np.partition(vals, selected - 1)[:selected])
            prefix = np.cumsum(ordered, dtype=np.float32)
            out[p] = prefix[-1] / np.float32(k)
    return out


def x30_topk_capacity(reference_count: int, fraction: float = 0.30) -> int:
    """S4_BENCH ``topk`` capacity computed from the full reference pool."""
    if reference_count < 1 or not 0.0 < float(fraction) <= 1.0:
        raise ValueError("reference_count and fraction must be positive/in range")
    return min(
        int(reference_count),
        max(
            1,
            int(math.ceil(float(fraction) * int(reference_count))),
        ),
    )


def x30_patch_reduce_many(
    distances: np.ndarray,
    valid_masks: np.ndarray,
    *,
    fraction: float = 0.30,
    device: str = "cpu",
) -> np.ndarray:
    """Batched S4 top-k/prefix mean over [query, patch, reference] distances."""
    values = np.asarray(distances, dtype=np.float32)
    masks = np.asarray(valid_masks, dtype=bool)
    if values.ndim != 3 or masks.shape != (values.shape[0], values.shape[2]):
        raise ValueError("distances/masks must be [Q,P,R] and [Q,R]")
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError("fraction must be in (0,1]")
    q_count, _patches, ref_count = values.shape
    if ref_count == 0:
        return np.zeros(values.shape[:2], dtype=np.float32)
    if device == "cuda":
        import torch

        d = torch.as_tensor(
            np.ascontiguousarray(values), dtype=torch.float32, device=device
        )
        mask = torch.as_tensor(masks, dtype=torch.bool, device=device)
        d = d.masked_fill(~mask[:, None, :], float("inf"))
        max_selected = x30_topk_capacity(ref_count, fraction)
        order = torch.topk(
            d, k=max_selected, dim=-1, largest=False, sorted=True
        ).values
        valid_count = mask.sum(dim=-1)
        safe = torch.where(torch.isfinite(order), order, torch.zeros_like(order))
        prefix = torch.cumsum(safe, dim=-1)
        counts = torch.ceil(
            valid_count.to(torch.float32) * float(fraction)
        ).to(torch.long).clamp(min=1, max=ref_count)
        positions = (counts - 1).clamp(max=max_selected - 1)
        positions = positions[:, None, None].expand(
            -1, values.shape[1], 1
        )
        sums = prefix.gather(-1, positions).squeeze(-1)
        means = sums / counts[:, None].to(sums.dtype)
        means = torch.where(
            valid_count[:, None] > 0, means, torch.zeros_like(means)
        )
        return means.cpu().numpy()
    if device != "cpu":
        raise ValueError("device must be 'cpu' or 'cuda'")
    return np.stack([
        x30_patch_reduce(values[q], masks[q], fraction=fraction)
        for q in range(q_count)
    ])


def x30_patch_reduce_one(
    distances: np.ndarray,
    valid_mask: np.ndarray,
    *,
    fraction: float = 0.30,
    device: str = "cpu",
) -> np.ndarray:
    values = np.asarray(distances, dtype=np.float32)
    mask = np.asarray(valid_mask, dtype=bool)
    if values.ndim != 2 or mask.shape != (values.shape[1],):
        raise ValueError("expected [patch,reference] distances and [reference] mask")
    return x30_patch_reduce_many(
        values[None, :, :],
        mask[None, :],
        fraction=fraction,
        device=device,
    )[0]


def kth_patch_reduce(distances: np.ndarray, k: int = 3) -> np.ndarray:
    """Return the kth-smallest distance per patch (used by R1b-k3)."""
    distances = np.asarray(distances, dtype=np.float64)
    if distances.ndim != 2 or k < 1:
        raise ValueError("expected [patch, reference] distances and positive k")
    out = np.zeros(distances.shape[0], dtype=np.float64)
    for p, row in enumerate(distances):
        finite = row[np.isfinite(row)]
        if len(finite) >= k:
            out[p] = float(np.partition(finite, k - 1)[k - 1])
    return out.astype(np.float32)


def block_min_patch_distances(
    distances: np.ndarray,
    starts: np.ndarray,
    query_index: int,
    ref_ids: np.ndarray,
    *,
    block_width: int = R1B_BLOCK_WIDTH,
    overlap_gap: int = W,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce legal reference windows to one minimum distance per start block.

    Blocks are half-open intervals ``[b*block_width, (b+1)*block_width)``.
    The returned IDs are their integer block numbers in ascending order.
    """
    distances = np.asarray(distances, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.int64)
    ref_ids = np.asarray(ref_ids, dtype=np.int64)
    if distances.ndim != 2 or distances.shape[1] != len(ref_ids):
        raise ValueError("distance columns must correspond to ref_ids")
    if block_width < 1:
        raise ValueError("block_width must be positive")
    allowed = legal_reference_mask(starts, query_index, ref_ids, overlap_gap)
    block_ids = starts[ref_ids] // int(block_width)
    legal_columns = np.flatnonzero(allowed)
    present = np.unique(block_ids[legal_columns])
    if not len(present):
        return np.empty((distances.shape[0], 0), dtype=np.float32), present
    # Group the legal columns by block, then reduce each contiguous group in
    # one NumPy call instead of launching one reduction per block.
    legal_block_ids = block_ids[legal_columns]
    order = np.argsort(legal_block_ids, kind="stable")
    ordered_columns = legal_columns[order]
    ordered_block_ids = legal_block_ids[order]
    group_starts = np.r_[
        0, np.flatnonzero(np.diff(ordered_block_ids)) + 1
    ]
    mins = np.minimum.reduceat(
        distances[:, ordered_columns], group_starts, axis=1
    )
    mins[~np.isfinite(mins)] = np.inf
    return mins.astype(np.float32), present.astype(np.int64)


def apply_fallback(
    candidate_patch_scores: np.ndarray,
    baseline_patch_scores: np.ndarray,
    *,
    eligible_count: int,
    min_eligible: int = 3,
) -> np.ndarray:
    """Return B0 patch scores when the candidate has fewer than 3 units."""
    candidate = np.asarray(candidate_patch_scores, dtype=np.float32)
    baseline = np.asarray(baseline_patch_scores, dtype=np.float32)
    if candidate.shape != baseline.shape:
        raise ValueError("candidate and baseline patch shapes differ")
    return baseline.copy() if int(eligible_count) < min_eligible else candidate.copy()


def overlap_safe_reference_indices(
    starts: np.ndarray, query_index: int, ref_ids: np.ndarray, gap: int,
) -> np.ndarray:
    """Apply a preregistered temporal exclusion band to a reference set."""
    refs = np.asarray(ref_ids, dtype=np.int64)
    return refs[legal_reference_mask(starts, query_index, refs, gap)]


def fit_pcw(
    tokens: np.ndarray,
    shrinkage: float = PCW_SHRINKAGE,
    *,
    batch_views: int = 8,
    scratch_dir: Path | None = None,
) -> np.ndarray:
    """Streaming S4_BENCH PCW: float32 position centering, float64 ZCA fit."""
    x = np.asarray(tokens, dtype=np.float32)
    if x.ndim != 3 or not len(x):
        raise ValueError("tokens must have shape [views, patches, dim]")
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be in [0,1]")
    if batch_views < 1:
        raise ValueError("batch_views must be positive")
    n, positions, dim = x.shape
    pos_sum = np.zeros((positions, dim), dtype=np.float64)
    for i in range(0, n, batch_views):
        pos_sum += np.asarray(x[i:i + batch_views], dtype=np.float64).sum(axis=0)
    pos_mean = (pos_sum / n).astype(np.float32)

    if scratch_dir is None:
        centered = np.empty((n, positions, dim), dtype=np.float32)
    else:
        scratch_dir = Path(scratch_dir)
        scratch_dir.mkdir(parents=True, exist_ok=True)
        centered = np.lib.format.open_memmap(
            scratch_dir / "pcw_centered.npy",
            mode="w+",
            dtype=np.float32,
            shape=(n, positions, dim),
        )
    centered_pos_sum = np.zeros((positions, dim), dtype=np.float64)
    for i in range(0, n, batch_views):
        j = min(n, i + batch_views)
        centered[i:j] = x[i:j] - pos_mean[None, :, :]
        centered_pos_sum += np.asarray(
            centered[i:j], dtype=np.float64
        ).sum(axis=0)
    rows = n * positions
    mean = centered_pos_sum.sum(axis=0) / rows

    cov = np.zeros((dim, dim), dtype=np.float64)
    for i in range(0, n, batch_views):
        block = np.asarray(centered[i:i + batch_views], dtype=np.float64)
        flat = block.reshape(-1, dim) - mean
        cov += flat.T @ flat
    cov /= rows
    trace = float(np.trace(cov))
    shrunk = (1.0 - shrinkage) * cov
    shrunk.flat[:: len(shrunk) + 1] += shrinkage * trace / cov.shape[0]
    values, vectors = np.linalg.eigh(shrunk)
    floor = max(1e-12, float(values[-1]) * 1e-8)
    inverse_sqrt = (vectors * np.maximum(values, floor) ** -0.5) @ vectors.T
    if scratch_dir is None:
        transformed = np.empty((n, positions, dim), dtype=np.float32)
    else:
        transformed = np.lib.format.open_memmap(
            scratch_dir / "pcw_tokens.npy",
            mode="w+",
            dtype=np.float32,
            shape=(n, positions, dim),
        )
    for i in range(0, n, batch_views):
        j = min(n, i + batch_views)
        block = np.asarray(centered[i:j], dtype=np.float64).reshape(-1, dim)
        transformed[i:j] = ((block - mean) @ inverse_sqrt).astype(
            np.float32
        ).reshape(j - i, positions, dim)
    if not np.isfinite(transformed).all():
        raise FloatingPointError("PCW produced non-finite tokens")
    if isinstance(centered, np.memmap):
        centered.flush()
    if isinstance(transformed, np.memmap):
        transformed.flush()
    return transformed


def fit_pcw_official(
    tokens: np.ndarray,
    *,
    harness_dir: Path,
    scratch_dir: Path,
    batch_views: int = 8,
) -> np.ndarray:
    """Delegate PCW centering/ZCA to the exact S4_BENCH implementation."""
    if batch_views < 1:
        raise ValueError("batch_views must be positive")
    sys.path.insert(0, str(Path(harness_dir).resolve()))
    import s4_vit4ts

    scratch = Path(scratch_dir)
    scratch.mkdir(parents=True, exist_ok=True)
    centered = s4_vit4ts.center_positions(
        np.asarray(tokens, dtype=np.float32),
        scratch / "position_centered.npy",
        batch_views=batch_views,
    )
    centered_path = scratch / "position_centered.npy"
    try:
        transformed, _stats = s4_vit4ts.fit_zca(
            centered,
            scratch / "pcw_tokens.npy",
            batch_views=batch_views,
            shrinkage=PCW_SHRINKAGE,
            device="cuda",
        )
    finally:
        if isinstance(centered, np.memmap):
            centered.flush()
        del centered
        centered_path.unlink(missing_ok=True)
    return transformed


def pool_tokens_nonoverlap(tokens: np.ndarray, k: int = T7_POOL_K) -> np.ndarray:
    """Non-overlapping k×k mean pool on the 15×15 grid; drop no full blocks."""
    x = np.asarray(tokens, dtype=np.float32)
    if x.ndim != 3 or x.shape[1] != PATCH_SIDE * PATCH_SIDE:
        raise ValueError("tokens must have shape [views,225,dim]")
    if k < 1 or PATCH_SIDE % k:
        raise ValueError("pool size must divide the 15×15 token grid")
    side = PATCH_SIDE // k
    grid = x.reshape(len(x), PATCH_SIDE, PATCH_SIDE, x.shape[-1])
    blocks = grid.reshape(len(x), side, k, side, k, x.shape[-1])
    pooled = blocks.mean(axis=(2, 4), dtype=np.float32).reshape(
        len(x), side * side, x.shape[-1]
    )
    return pooled


def l2_normalize_tokens(tokens: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(tokens, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, eps)


def prepare_t7_scales(
    tokens: np.ndarray,
    *,
    pool_k: int = T7_POOL_K,
    scratch_dir: Path | None = None,
    harness_dir: Path | None = None,
    device: str = "cpu",
) -> dict[int, np.ndarray]:
    """Prepare k=1 and pooled k=3 features; k=3 is normalized then PCW re-fit."""
    source = np.asarray(tokens, dtype=np.float32)
    scratch_dir = Path(scratch_dir) if scratch_dir is not None else None
    if device == "cuda":
        if harness_dir is None or scratch_dir is None:
            raise ValueError(
                "official CUDA PCW requires harness_dir and scratch_dir"
            )
        fit = lambda values, subdir: fit_pcw_official(
            values, harness_dir=harness_dir, scratch_dir=subdir
        )
    elif device == "cpu":
        fit = lambda values, subdir: fit_pcw(
            values, scratch_dir=subdir
        )
    else:
        raise ValueError("device must be 'cpu' or 'cuda'")
    pooled_key = 0 if pool_k == 1 else pool_k
    return {
        1: fit(source, scratch_dir / "k1" if scratch_dir else None),
        pooled_key: fit(
            l2_normalize_tokens(pool_tokens_nonoverlap(source, pool_k)),
            scratch_dir / f"pooled_k{pool_k}" if scratch_dir else None,
        ),
    }


def harmonic_mean_scores(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("harmonic mean inputs must have equal shapes")
    den = a + b
    out = np.divide(2.0 * a * b, den, out=np.zeros_like(den), where=den > 0)
    return out.astype(np.float32)


def normalize_features(tokens: np.ndarray) -> np.ndarray:
    x = np.asarray(tokens, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def patch_distance_matrix(
    tokens: np.ndarray,
    ref_ids: np.ndarray,
    *,
    query_ids: np.ndarray | None = None,
    query_batch: int = 4,
    ref_batch: int = 32,
    device: str = "cpu",
    normalized_reference_bank=None,
) -> np.ndarray:
    """Exact cross-patch min cosine distance, returned as [Q,P,R].

    The arithmetic mirrors S4_BENCH ``disjoint_knn_many``: normalize token
    vectors, max cosine over reference patches, then use 0.5*(1-sim).
    Chunk sizes only bound memory and do not affect the mathematical result.
    """
    x = np.asarray(tokens, dtype=np.float32)
    refs = np.asarray(ref_ids, dtype=np.int64)
    queries = (
        np.arange(len(x), dtype=np.int64)
        if query_ids is None else np.asarray(query_ids, dtype=np.int64)
    )
    if x.ndim != 3 or not len(refs) or not len(queries):
        raise ValueError("tokens must be [views,patches,dim] and refs nonempty")
    if (
        np.any(refs < 0) or np.any(refs >= len(x))
        or np.any(queries < 0) or np.any(queries >= len(x))
    ):
        raise ValueError("query/reference ID is out of range")
    if query_batch < 1 or ref_batch < 1:
        raise ValueError("query_batch and ref_batch must be positive")
    if device == "cpu":
        q = normalize_features(x[queries])
        # q indexes selected queries, while references are drawn from all views.
        r = (
            normalize_features(x[refs])
            if normalized_reference_bank is None
            else np.asarray(normalized_reference_bank, dtype=np.float32)
        )
        if r.shape != (len(refs), x.shape[1], x.shape[2]):
            raise ValueError("normalized reference bank has an invalid shape")
        out = np.empty((len(queries), x.shape[1], len(refs)), dtype=np.float32)
        for q0 in range(0, len(queries), query_batch):
            q1 = min(len(queries), q0 + query_batch)
            for r0 in range(0, len(refs), ref_batch):
                r1 = min(len(refs), r0 + ref_batch)
                sim = np.einsum(
                    "qpd,rkd->qprk", q[q0:q1], r[r0:r1], optimize=True
                )
                out[q0:q1, :, r0:r1] = 0.5 * (1.0 - sim.max(axis=-1))
        return out
    if device != "cuda":
        raise ValueError("device must be 'cpu' or 'cuda'")
    import torch

    q = torch.as_tensor(
        np.ascontiguousarray(x[queries]), dtype=torch.float32, device=device
    )
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    # Reference IDs index the complete feature bank, not the query minibatch.
    # Normalize once here, outside the query/reference chunk loops.
    if normalized_reference_bank is None:
        r = torch.as_tensor(
            np.ascontiguousarray(x[refs]), dtype=torch.float32, device=device
        )
        r = r / r.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    else:
        r = normalized_reference_bank
        if not torch.is_tensor(r):
            r = torch.as_tensor(r, dtype=torch.float32, device=device)
        if r.device.type != "cuda" or tuple(r.shape) != (
            len(refs), x.shape[1], x.shape[2]
        ):
            raise ValueError("normalized reference bank has an invalid shape/device")
    out = np.empty((len(queries), x.shape[1], len(refs)), dtype=np.float32)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        try:
            for q0 in range(0, len(queries), query_batch):
                q1 = min(len(queries), q0 + query_batch)
                q_flat = q[q0:q1].reshape(-1, x.shape[-1])
                for r0 in range(0, len(refs), ref_batch):
                    r1 = min(len(refs), r0 + ref_batch)
                    sim = (q_flat @ r[r0:r1].reshape(
                        -1, x.shape[-1]
                    ).T).reshape(
                        q1 - q0, x.shape[1], r1 - r0, x.shape[1]
                    )
                    best = sim.amax(dim=-1)
                    out[q0:q1, :, r0:r1] = (
                        0.5 * (1.0 - best)
                    ).cpu().numpy()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
    return out


def score_reference_scheme(
    distances: np.ndarray,
    starts: np.ndarray,
    ref_ids: np.ndarray,
    *,
    scheme: str,
    query_index: int,
    baseline_patch_scores: np.ndarray,
    block_width: int = R1B_BLOCK_WIDTH,
    overlap_gap: int = W,
    r1a_gap: int = R1A_GAP,
    x_fraction: float = 0.30,
) -> np.ndarray:
    """One-query implementation of B0/R1/R2 reductions and fallback."""
    d_all = np.asarray(distances, dtype=np.float32)
    starts = np.asarray(starts, dtype=np.int64)
    refs = np.asarray(ref_ids, dtype=np.int64)
    if d_all.ndim != 3 or d_all.shape[0] != len(starts):
        raise ValueError("distances must have shape [query,patch,reference]")
    if d_all.shape[2] != len(refs):
        raise ValueError("distance reference axis does not match ref_ids")
    q = int(query_index)
    allowed = legal_reference_mask(starts, q, refs, overlap_gap)
    if scheme == "B0":
        return x30_patch_reduce_one(
            d_all[q], allowed, fraction=x_fraction, device="cpu"
        )
    if scheme in {"R1a", "R2"}:
        if scheme == "R1a":
            allowed = legal_reference_mask(starts, q, refs, r1a_gap)
        candidate = x30_patch_reduce_one(
            d_all[q], allowed, fraction=x_fraction, device="cpu"
        )
        return apply_fallback(
            candidate, baseline_patch_scores, eligible_count=int(allowed.sum())
        )
    if scheme == "R1b-x30" or scheme == "R1b-k3":
        block_d, _ = block_min_patch_distances(
            d_all[q], starts, q, refs,
            block_width=block_width, overlap_gap=overlap_gap,
        )
        candidate = (
            x30_patch_reduce_one(
                block_d,
                np.isfinite(block_d).all(axis=0),
                fraction=x_fraction,
                device="cpu",
            )
            if scheme == "R1b-x30"
            else kth_patch_reduce(block_d, 3)
        )
        return apply_fallback(
            candidate, baseline_patch_scores, eligible_count=block_d.shape[1]
        )
    raise ValueError(f"unknown reference scheme {scheme!r}")


def sp_ref_keep_ids(
    raw_x30_window_scores: np.ndarray,
    ref_ids: np.ndarray,
    *,
    q: float = R2_EXCLUSION_FRACTION,
) -> np.ndarray:
    """Remove the highest-q raw-x30 reference windows, with stable tie breaks."""
    scores = np.asarray(raw_x30_window_scores, dtype=np.float64).reshape(-1)
    refs = np.asarray(ref_ids, dtype=np.int64)
    if not 0.0 <= q < 1.0:
        raise ValueError("q must be in [0,1)")
    if np.any(refs < 0) or np.any(refs >= len(scores)):
        raise ValueError("reference ID is out of range for raw x30 scores")
    finite = np.isfinite(scores[refs])
    ranked_ids = refs[finite][
        np.lexsort((refs[finite], -scores[refs][finite]))
    ]
    n_exclude = int(math.ceil(float(q) * len(refs)))
    n_exclude = min(n_exclude, max(0, int(finite.sum()) - 3))
    excluded = set(map(int, ranked_ids[:n_exclude]))
    return np.asarray([ref for ref in refs if int(ref) not in excluded], dtype=np.int64)


def sp_ref_query_fallback(
    candidate_patch_scores: np.ndarray,
    baseline_patch_scores: np.ndarray,
    starts: np.ndarray,
    *,
    query_index: int,
    kept_refs: np.ndarray,
    overlap_gap: int = W,
) -> np.ndarray:
    """R2 query-local fallback when fewer than three cleaned refs are legal."""
    valid = legal_reference_mask(starts, query_index, kept_refs, overlap_gap)
    return apply_fallback(
        candidate_patch_scores, baseline_patch_scores,
        eligible_count=int(valid.sum()),
    )


def score_patch_grid_variants(
    features: np.ndarray,
    starts: np.ndarray,
    ref_ids: np.ndarray,
    *,
    schemes: Sequence[str],
    raw_x30_window_scores: np.ndarray | None = None,
    query_batch: int = 4,
    ref_batch: int = 32,
    device: str = "cpu",
    r1a_gap: int = R1A_GAP,
    r1b_block_width: int = R1B_BLOCK_WIDTH,
    r2_exclusion_fraction: float = R2_EXCLUSION_FRACTION,
    x_fraction: float = 0.30,
    query_start: int = 0,
    query_stop: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute several reference schemes from one streamed distance pass."""
    x = np.asarray(features, dtype=np.float32)
    starts = np.asarray(starts, dtype=np.int64)
    refs = np.asarray(ref_ids, dtype=np.int64)
    if len(x) != len(starts):
        raise ValueError("features and starts must have matching view counts")
    query_start = int(query_start)
    query_stop = len(x) if query_stop is None else int(query_stop)
    if not 0 <= query_start < query_stop <= len(x):
        raise ValueError("query range must be a nonempty subset of the view range")
    if refs.ndim != 1 or not len(refs):
        raise ValueError("ref_ids must be a nonempty one-dimensional array")
    ordered_schemes = tuple(dict.fromkeys(str(value) for value in schemes))
    known_schemes = {"B0", "R1a", "R1b-x30", "R1b-k3", "R2"}
    if not ordered_schemes or set(ordered_schemes) - known_schemes:
        raise ValueError(f"unknown or empty reference schemes: {ordered_schemes}")
    if "R2" in ordered_schemes:
        if raw_x30_window_scores is None:
            raise ValueError("R2 requires raw-x30 per-window scores")
        r2_refs = sp_ref_keep_ids(
            raw_x30_window_scores, refs, q=r2_exclusion_fraction
        )
        if not len(r2_refs):
            r2_refs = refs
        ref_columns = {int(ref_id): index for index, ref_id in enumerate(refs)}
        r2_columns = np.asarray(
            [ref_columns[int(ref_id)] for ref_id in r2_refs], dtype=np.int64
        )
    else:
        r2_refs = refs
        r2_columns = np.arange(len(refs), dtype=np.int64)
    result = {
        scheme: np.empty(
            (query_stop - query_start, x.shape[1]), dtype=np.float32
        )
        for scheme in ordered_schemes
    }
    if device == "cuda":
        import torch

        normalized_reference_bank = torch.as_tensor(
            np.ascontiguousarray(x[refs]), dtype=torch.float32, device="cuda"
        )
        normalized_reference_bank = (
            normalized_reference_bank
            / normalized_reference_bank.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        )
    elif device == "cpu":
        normalized_reference_bank = normalize_features(x[refs])
    else:
        raise ValueError("device must be 'cpu' or 'cuda'")
    # Keep the full query×patch×reference distance output bounded while
    # normalizing/transferring the reference bank less often than once per
    # four-query CUDA minibatch. patch_distance_matrix still computes in
    # ``query_batch`` minibatches internally.
    bounded_queries = min(64, query_stop - query_start)
    distance_chunk = max(
        query_batch,
        (bounded_queries // query_batch) * query_batch,
    )
    for q0 in range(query_start, query_stop, distance_chunk):
        query_ids = np.arange(
            q0, min(query_stop, q0 + distance_chunk), dtype=np.int64
        )
        distances = patch_distance_matrix(
            x, refs, query_ids=query_ids,
            query_batch=query_batch, ref_batch=ref_batch, device=device,
            normalized_reference_bank=normalized_reference_bank,
        )
        base_masks = np.stack([
            legal_reference_mask(starts, int(q), refs, W)
            for q in query_ids
        ])
        baseline_chunk = x30_patch_reduce_many(
            distances,
            base_masks,
            fraction=x_fraction,
            device=device,
        )
        for local_index, q in enumerate(query_ids):
            allowed_base = base_masks[local_index]
            baseline_patch = baseline_chunk[local_index]
            for scheme in ordered_schemes:
                if scheme == "B0":
                    result[scheme][q - query_start] = baseline_patch
                elif scheme == "R1a":
                    allowed = legal_reference_mask(
                        starts, int(q), refs, r1a_gap
                    )
                    candidate = x30_patch_reduce_one(
                        distances[local_index], allowed,
                        fraction=x_fraction, device=device,
                    )
                    result[scheme][q - query_start] = apply_fallback(
                        candidate, baseline_patch,
                        eligible_count=int(allowed.sum()),
                    )
                elif scheme == "R2":
                    allowed = legal_reference_mask(
                        starts, int(q), r2_refs, W
                    )
                    candidate = x30_patch_reduce_one(
                        distances[local_index][:, r2_columns],
                        allowed,
                        fraction=x_fraction,
                        device=device,
                    )
                    result[scheme][q - query_start] = apply_fallback(
                        candidate, baseline_patch,
                        eligible_count=int(allowed.sum()),
                    )
                else:
                    block_distances, _ = block_min_patch_distances(
                        distances[local_index], starts, int(q), refs,
                        block_width=r1b_block_width, overlap_gap=W,
                    )
                    candidate = (
                        x30_patch_reduce_one(
                            block_distances,
                            np.isfinite(block_distances).all(axis=0),
                            fraction=x_fraction,
                            device=device,
                        )
                        if scheme == "R1b-x30"
                        else kth_patch_reduce(block_distances, 3)
                    )
                    result[scheme][q - query_start] = apply_fallback(
                        candidate, baseline_patch,
                        eligible_count=block_distances.shape[1],
                    )
    return result


def score_patch_grid_variant_specs(
    features: np.ndarray,
    starts: np.ndarray,
    ref_ids: np.ndarray,
    *,
    variant_specs: Mapping[str, Mapping[str, object]],
    raw_x30_window_scores: np.ndarray,
    query_batch: int = 4,
    ref_batch: int = 32,
    device: str = "cpu",
    query_start: int = 0,
    query_stop: int | None = None,
    normalized_reference_bank=None,
    timing_callback=None,
) -> dict[str, np.ndarray]:
    """Score named preregistered parameter variants from one distance pass.

    Each specification has ``scheme`` plus the applicable ``r1a_gap``,
    ``r1b_block_width``, or ``r2_exclusion_fraction``. This keeps the
    sensitivity sweep from recomputing the expensive patch-to-reference
    distances for every setting.
    """
    x = np.asarray(features, dtype=np.float32)
    starts = np.asarray(starts, dtype=np.int64)
    refs = np.asarray(ref_ids, dtype=np.int64)
    if x.ndim != 3 or len(x) != len(starts):
        raise ValueError("features and starts must have matching [view,patch,dim]")
    query_start = int(query_start)
    query_stop = len(x) if query_stop is None else int(query_stop)
    if not 0 <= query_start < query_stop <= len(x):
        raise ValueError("query range must be a nonempty subset of the view range")
    if not variant_specs:
        raise ValueError("at least one named variant is required")
    if query_batch < 1 or ref_batch < 1:
        raise ValueError("query_batch and ref_batch must be positive")
    specs = {str(name): dict(spec) for name, spec in variant_specs.items()}
    if len(specs) != len(variant_specs):
        raise ValueError("variant names must be unique strings")
    allowed_schemes = {"B0", "R1a", "R1b-x30", "R1b-k3", "R2"}
    for name, spec in specs.items():
        scheme = str(spec.get("scheme", ""))
        if scheme not in allowed_schemes:
            raise ValueError(f"{name}: unknown reference scheme {scheme!r}")
        if scheme == "R1a" and int(spec.get("r1a_gap", R1A_GAP)) < W:
            raise ValueError(f"{name}: R1a gap must be at least one window")
        if scheme.startswith("R1b") and int(
            spec.get("r1b_block_width", R1B_BLOCK_WIDTH)
        ) < 1:
            raise ValueError(f"{name}: R1b block width must be positive")
        if scheme == "R2" and not 0.0 <= float(
            spec.get("r2_exclusion_fraction", R2_EXCLUSION_FRACTION)
        ) < 1.0:
            raise ValueError(f"{name}: R2 exclusion fraction must be in [0,1)")
    raw_scores = np.asarray(raw_x30_window_scores, dtype=np.float64).reshape(-1)
    if len(raw_scores) != len(x):
        raise ValueError("raw-x30 window scores must match the view count")

    r2_columns_by_q: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for spec in specs.values():
        if str(spec["scheme"]) != "R2":
            continue
        q = float(spec.get("r2_exclusion_fraction", R2_EXCLUSION_FRACTION))
        if q in r2_columns_by_q:
            continue
        r2_refs = sp_ref_keep_ids(raw_scores, refs, q=q)
        if not len(r2_refs):
            r2_refs = refs
        columns = {int(ref): i for i, ref in enumerate(refs)}
        r2_columns_by_q[q] = (
            r2_refs,
            np.asarray([columns[int(ref)] for ref in r2_refs], dtype=np.int64),
        )

    result = {
        name: np.empty((query_stop - query_start, x.shape[1]), dtype=np.float32)
        for name in specs
    }
    if device == "cuda":
        import torch

        if normalized_reference_bank is None:
            reference_bank = torch.as_tensor(
                np.ascontiguousarray(x[refs]), dtype=torch.float32, device="cuda"
            )
            reference_bank = reference_bank / reference_bank.norm(
                dim=-1, keepdim=True
            ).clamp_min(1e-12)
        else:
            reference_bank = normalized_reference_bank
            if (
                not torch.is_tensor(reference_bank)
                or reference_bank.device.type != "cuda"
                or tuple(reference_bank.shape)
                != (len(refs), x.shape[1], x.shape[2])
            ):
                raise ValueError("normalized reference bank must be aligned CUDA data")
    elif device == "cpu":
        reference_bank = (
            normalize_features(x[refs])
            if normalized_reference_bank is None
            else np.asarray(normalized_reference_bank, dtype=np.float32)
        )
        if reference_bank.shape != (len(refs), x.shape[1], x.shape[2]):
            raise ValueError("normalized reference bank has an invalid shape")
    else:
        raise ValueError("device must be 'cpu' or 'cuda'")

    # Small query chunks bound host-side [Q,P,R] distances while keeping one
    # normalized reference bank resident for the entire sensitivity sweep.
    distance_chunk = max(query_batch, (32 // query_batch) * query_batch)
    for q0 in range(query_start, query_stop, distance_chunk):
        query_ids = np.arange(
            q0, min(query_stop, q0 + distance_chunk), dtype=np.int64
        )
        wall_started = time.perf_counter()
        shared_started = time.perf_counter()
        distances = patch_distance_matrix(
            x,
            refs,
            query_ids=query_ids,
            query_batch=query_batch,
            ref_batch=ref_batch,
            device=device,
            normalized_reference_bank=reference_bank,
        )
        base_masks = np.stack([
            legal_reference_mask(starts, int(q), refs, W) for q in query_ids
        ])
        base_scores = x30_patch_reduce_many(
            distances, base_masks, fraction=0.30, device=device
        )
        if device == "cuda":
            torch.cuda.synchronize()
        shared_seconds = time.perf_counter() - shared_started
        arm_seconds = {name: 0.0 for name in specs}
        for local_q, query_id in enumerate(query_ids):
            width_cache: dict[int, np.ndarray] = {}
            for name, spec in specs.items():
                arm_started = time.perf_counter()
                scheme = str(spec["scheme"])
                baseline = base_scores[local_q]
                if scheme == "B0":
                    result[name][query_id - query_start] = baseline
                    arm_seconds[name] += time.perf_counter() - arm_started
                    continue
                if scheme == "R1a":
                    allowed = legal_reference_mask(
                        starts,
                        int(query_id),
                        refs,
                        int(spec.get("r1a_gap", R1A_GAP)),
                    )
                    candidate = x30_patch_reduce_one(
                        distances[local_q], allowed, fraction=0.30, device=device
                    )
                    result[name][query_id - query_start] = apply_fallback(
                        candidate, baseline, eligible_count=int(allowed.sum())
                    )
                    arm_seconds[name] += time.perf_counter() - arm_started
                    continue
                if scheme == "R2":
                    q = float(spec.get(
                        "r2_exclusion_fraction", R2_EXCLUSION_FRACTION
                    ))
                    r2_refs, r2_columns = r2_columns_by_q[q]
                    allowed = legal_reference_mask(starts, int(query_id), r2_refs, W)
                    candidate = x30_patch_reduce_one(
                        distances[local_q][:, r2_columns],
                        allowed,
                        fraction=0.30,
                        device=device,
                    )
                    result[name][query_id - query_start] = apply_fallback(
                        candidate, baseline, eligible_count=int(allowed.sum())
                    )
                    arm_seconds[name] += time.perf_counter() - arm_started
                    continue

                width = int(spec.get("r1b_block_width", R1B_BLOCK_WIDTH))
                if width not in width_cache:
                    width_cache[width], _ = block_min_patch_distances(
                        distances[local_q],
                        starts,
                        int(query_id),
                        refs,
                        block_width=width,
                        overlap_gap=W,
                    )
                block_distances = width_cache[width]
                candidate = (
                    x30_patch_reduce_one(
                        block_distances,
                        np.isfinite(block_distances).all(axis=0),
                        fraction=0.30,
                        device=device,
                    )
                    if scheme == "R1b-x30"
                    else kth_patch_reduce(block_distances, 3)
                )
                result[name][query_id - query_start] = apply_fallback(
                    candidate,
                    baseline,
                    eligible_count=block_distances.shape[1],
                )
                arm_seconds[name] += time.perf_counter() - arm_started
        if timing_callback is not None:
            timing_callback({
                "stage": "knn",
                "query_start": int(q0),
                "query_stop": int(query_ids[-1]) + 1,
                "wall_seconds": float(time.perf_counter() - wall_started),
                "shared_gpu_seconds": float(shared_seconds),
                "per_variant_gpu_seconds": {
                    name: float(
                        seconds + shared_seconds / len(specs)
                    )
                    for name, seconds in arm_seconds.items()
                },
                "device": str(device),
                "gpu_timing_method": (
                    "synchronized_cuda_wall_shared_cost_evenly_attributed"
                    if device == "cuda" else "cpu_wall_proxy"
                ),
            })
    return result


def score_patch_grid(
    features: np.ndarray,
    starts: np.ndarray,
    ref_ids: np.ndarray,
    *,
    scheme: str = "B0",
    raw_x30_window_scores: np.ndarray | None = None,
    query_batch: int = 4,
    ref_batch: int = 32,
    device: str = "cpu",
    r1a_gap: int = R1A_GAP,
    r1b_block_width: int = R1B_BLOCK_WIDTH,
    r2_exclusion_fraction: float = R2_EXCLUSION_FRACTION,
    x_fraction: float = 0.30,
    query_start: int = 0,
    query_stop: int | None = None,
) -> np.ndarray:
    """Compute one patch grid without materializing all Q×P×R distances."""
    return score_patch_grid_variants(
        features,
        starts,
        ref_ids,
        schemes=(scheme,),
        raw_x30_window_scores=raw_x30_window_scores,
        query_batch=query_batch,
        ref_batch=ref_batch,
        device=device,
        r1a_gap=r1a_gap,
        r1b_block_width=r1b_block_width,
        r2_exclusion_fraction=r2_exclusion_fraction,
        x_fraction=x_fraction,
        query_start=query_start,
        query_stop=query_stop,
    )[scheme]


def patch_grids_to_official_points(
    patch_grids: np.ndarray,
    starts: np.ndarray,
    length: int,
    harness_dir: Path,
    *,
    device: str = "cpu",
    interpolation_batch: int = 128,
) -> np.ndarray:
    """Use S4_BENCH interpolation, top-row view reduction, stitching and tail."""
    sys.path.insert(0, str(Path(harness_dir).resolve()))
    import s4_vit4ts
    import torch
    import torch.nn.functional as F

    grids = np.asarray(patch_grids, dtype=np.float32)
    starts = np.asarray(starts, dtype=np.int64)
    if interpolation_batch < 1:
        raise ValueError("interpolation_batch must be positive")
    side = int(round(math.sqrt(grids.shape[1])))
    if side * side != grids.shape[1] or len(grids) != len(starts):
        raise ValueError("patch grids must be square and match the view starts")
    vectors = np.empty((len(grids), W), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(grids), interpolation_batch):
            stop = min(len(grids), start + interpolation_batch)
            grid = torch.from_numpy(
                np.ascontiguousarray(grids[start:stop].reshape(-1, side, side))
            ).to(device)
            image = F.interpolate(
                grid.unsqueeze(1), size=(W, W), mode="bilinear"
            ).squeeze(1)
            view_scores = s4_vit4ts.view_reduce(image, torch, F)
            vectors[start:stop] = view_scores.cpu().numpy()
    stitched = s4_vit4ts.stitch_vectors(vectors, starts, int(length))
    aligned = s4_vit4ts.align_upstream(None, stitched, int(length), len(starts))
    if len(aligned) != int(length) or not np.isfinite(aligned).all():
        raise RuntimeError("official S4 scoring contract returned invalid point scores")
    return np.asarray(aligned, dtype=np.float32)


def score_visual_component(
    tokens: np.ndarray,
    starts: np.ndarray,
    ref_ids: np.ndarray,
    *,
    series_length: int,
    reference_component: str | None,
    use_t7: bool,
    harness_dir: Path,
    raw_x30_window_scores: np.ndarray | None = None,
    query_batch: int = 4,
    ref_batch: int = 32,
    device: str = "cpu",
    scratch_dir: Path | None = None,
    r1a_gap: int = R1A_GAP,
    r1b_block_width: int = R1B_BLOCK_WIDTH,
    r2_exclusion_fraction: float = R2_EXCLUSION_FRACTION,
    x_fraction: float = 0.30,
    t7_pool_k: int = T7_POOL_K,
    prepared_scale_features: Mapping[int, np.ndarray] | None = None,
) -> np.ndarray:
    """Full visual scoring adapter used by the nested runner callback."""
    source = np.asarray(tokens, dtype=np.float32)
    scheme = reference_component or "B0"
    scratch_dir = Path(scratch_dir) if scratch_dir is not None else None
    if prepared_scale_features is not None:
        scale_features = {
            int(k): np.asarray(value, dtype=np.float32)
            for k, value in prepared_scale_features.items()
        }
        pooled_key = 0 if t7_pool_k == 1 else t7_pool_k
        required = {1, pooled_key} if use_t7 else {1}
        if not required.issubset(scale_features):
            raise ValueError(
                f"prepared PCW scales must include {sorted(required)}"
            )
    else:
        scale_features = (
            prepare_t7_scales(
                source,
                pool_k=t7_pool_k,
                scratch_dir=scratch_dir,
                harness_dir=harness_dir,
                device=device,
            )
            if use_t7
            else {
                1: (
                    fit_pcw_official(
                        source,
                        harness_dir=harness_dir,
                        scratch_dir=scratch_dir / "k1",
                    )
                    if device == "cuda"
                    else fit_pcw(
                        source,
                        scratch_dir=(scratch_dir / "k1" if scratch_dir else None),
                    )
                )
            }
        )
    scale_points = []
    for k in sorted(scale_features):
        raw_scores = raw_x30_window_scores
        if scheme == "R2" and raw_scores is None:
            raw_features = normalize_features(source)
            raw_grid = score_patch_grid(
                raw_features, starts, ref_ids, scheme="B0",
                query_batch=query_batch, ref_batch=ref_batch, device=device,
                x_fraction=x_fraction,
            )
            raw_scores = raw_grid.mean(axis=1)
        grids = score_patch_grid(
            scale_features[k], starts, ref_ids, scheme=scheme,
            raw_x30_window_scores=raw_scores,
            query_batch=query_batch, ref_batch=ref_batch, device=device,
            r1a_gap=r1a_gap,
            r1b_block_width=r1b_block_width,
            r2_exclusion_fraction=r2_exclusion_fraction,
            x_fraction=x_fraction,
        )
        scale_points.append(
            patch_grids_to_official_points(
                grids, starts, int(series_length), harness_dir, device=device
            )
        )
    if use_t7:
        if len(scale_points) != 2:
            raise AssertionError("T7 must score both k=1 and k=3")
        return harmonic_mean_scores(scale_points[0], scale_points[1])
    return scale_points[0]


def period_acf_peak_value(
    x: np.ndarray, period_acf_fn: Callable[[np.ndarray], int],
) -> tuple[int, float]:
    """Use ``lab.period_acf`` for m and the same FFT ACF convention for ACF(m)."""
    values = np.asarray(x, dtype=np.float64)
    m = int(period_acf_fn(values))
    if m < 1:
        return m, float("nan")
    n = min(len(values), 20_000)
    if m >= n:
        return m, float("nan")
    centered = values - values.mean()
    spectrum = np.fft.rfft(centered[:n], 2 * n)
    acf = np.fft.irfft(spectrum * np.conj(spectrum))[:n]
    acf = acf / (acf[0] + 1e-12)
    return m, float(acf[m])


def acf_gate(
    x: np.ndarray, period_acf_fn: Callable[[np.ndarray], int],
    threshold: float = 0.5,
) -> tuple[bool, int, float]:
    m, acf_value = period_acf_peak_value(x, period_acf_fn)
    return bool(np.isfinite(acf_value) and acf_value >= threshold), m, acf_value


def h1_matrix_profile_score(
    x: np.ndarray,
    period_acf_fn: Callable[[np.ndarray], int],
    *,
    threshold: float = 0.5,
) -> tuple[np.ndarray | None, dict]:
    """Run periodic STUMPY self-join only when the preregistered ACF gate passes."""
    values = np.asarray(x, dtype=np.float64).reshape(-1)
    enabled, m, acf_value = acf_gate(values, period_acf_fn, threshold)
    info = {
        "period": int(m),
        "acf_at_period": float(acf_value),
        "acf_threshold": float(threshold),
        "gate_open": bool(enabled),
        "engine": "stumpy.stump",
    }
    if not enabled:
        return None, info
    if not 3 <= m <= len(values) // 2:
        info["gate_open"] = False
        info["reason"] = "period outside valid matrix-profile range"
        return None, info
    import stumpy
    from s4_baselines import _cover_subsequence

    profile = stumpy.stump(values, m=m, ignore_trivial=True)
    subsequence_score = np.asarray(profile[:, 0], dtype=np.float64)
    subsequence_score[~np.isfinite(subsequence_score)] = 0.0
    point_score = _cover_subsequence(subsequence_score, m, len(values))
    if not np.isfinite(point_score).all() or len(point_score) != len(values):
        raise RuntimeError("H1 generated invalid pointwise scores")
    info["point_score_length"] = int(len(point_score))
    return point_score.astype(np.float32), info


def official_hydra_score(
    x: np.ndarray, hydra_repo: Path,
) -> tuple[np.ndarray, dict]:
    """Run the official HYDRA README configuration without computing metrics."""
    root = Path(hydra_repo).resolve()
    source_root = root / "HYDRA" if (root / "HYDRA" / "HYDRA_loader.py").is_file() else root
    if not (source_root / "HYDRA_loader.py").is_file():
        raise FileNotFoundError(f"HYDRA_loader.py is not under {root}")
    sys.path.insert(0, str(source_root.parent))
    from HYDRA import HYDRA_loader

    values = np.asarray(x, dtype=np.float64).reshape(-1)
    started = __import__("time").perf_counter()
    model = HYDRA_loader.HYDRA(30, mode="approx")
    model.compress_and_score_multi(values)
    score, _ = model.ensemble_maxpool_windows()
    point_score = np.asarray(score, dtype=np.float64).reshape(-1)
    elapsed = __import__("time").perf_counter() - started
    if len(point_score) != len(values) or not np.isfinite(point_score).all():
        raise RuntimeError(
            f"HYDRA returned shape/value mismatch: {len(point_score)} for {len(values)}"
        )
    # No VUS/AP or other detection metric is computed in this function.
    return point_score.astype(np.float32), {
        "configuration": {"win_size": 30, "mode": "approx"},
        "elapsed_seconds": float(elapsed),
        "score_length": int(len(point_score)),
        "all_finite": True,
    }


def rank_percentile(values: np.ndarray) -> np.ndarray:
    """Average-tie empirical percentile rank, ``average_rank / sequence_length``."""
    from scipy.stats import rankdata

    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if not len(x):
        return x.astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("rank input must be finite")
    return (rankdata(x, method="average") / len(x)).astype(np.float32)


def _positive_intervals(labels: np.ndarray) -> list[tuple[int, int]]:
    y = np.asarray(labels, dtype=bool).reshape(-1)
    edges = np.diff(np.r_[False, y, False].astype(np.int8))
    return list(zip(
        np.flatnonzero(edges == 1).tolist(),
        np.flatnonzero(edges == -1).tolist(),
    ))


def halo_distance_profile(
    point_scores: np.ndarray,
    labels: np.ndarray,
    *,
    far_normal_minimum: int = 240,
) -> dict:
    """Stage-6-defined descriptive halo distance profile; no model selection."""
    scores = np.asarray(point_scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.uint8).reshape(-1)
    if len(scores) != len(y) or not np.isfinite(scores).all():
        raise ValueError("halo scores and labels must be finite equal-length vectors")
    events = _positive_intervals(y)
    if not events:
        return {
            "status": "not_applicable_no_events",
            "bins": {},
            "primary_halo": float("nan"),
        }
    boundaries = np.asarray(
        [point for start, end in events for point in (start, end - 1)],
        dtype=np.int64,
    )
    point_index = np.arange(len(y), dtype=np.int64)
    nearest_distance = np.min(
        np.abs(point_index[:, None] - boundaries[None, :]), axis=1
    )
    normal = y == 0
    percentile = rank_percentile(scores)
    ranges = OrderedDict((
        ("1-16", (1, 16)),
        ("17-60", (17, 60)),
        ("61-120", (61, 120)),
        ("121-240", (121, 240)),
        ("241-960", (241, 960)),
        (">960", (961, None)),
    ))
    result = {}
    for name, (lower, upper) in ranges.items():
        mask = normal & (nearest_distance >= lower)
        if upper is not None:
            mask &= nearest_distance <= upper
        values = percentile[mask]
        result[name] = {
            "n_normal_points": int(mask.sum()),
            "mean_percentile": float(values.mean()) if len(values) else float("nan"),
        }
    far = result[">960"]
    if far["n_normal_points"] < far_normal_minimum:
        status = "not_applicable_far_normal_below_240"
        primary = float("nan")
    elif (
        result["17-60"]["n_normal_points"] == 0
        or result["61-120"]["n_normal_points"] == 0
    ):
        status = "not_applicable_empty_primary_bin"
        primary = float("nan")
    else:
        near17_60 = result["17-60"]["mean_percentile"]
        near61_120 = result["61-120"]["mean_percentile"]
        primary = float((near17_60 + near61_120) / 2.0 - far["mean_percentile"])
        status = "defined"
    return {
        "status": status,
        "events": len(events),
        "bins": result,
        "primary_halo": primary,
        "scale": "within-series average-tie percentile rank",
    }


def fixed_candidate_budget_recall(
    point_scores: np.ndarray,
    labels: np.ndarray,
    *,
    window: int = W,
    stride: int = STEP,
    nms_distance: int = 120,
    proportions: Sequence[float] = (0.005, 0.01, 0.02, 0.05, 0.10),
) -> list[dict]:
    """Stage-6 fixed point-scoring candidate budget and greedy NMS metric."""
    scores = np.asarray(point_scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.uint8).reshape(-1)
    if len(scores) != len(y) or not np.isfinite(scores).all():
        raise ValueError("candidate scores and labels must be finite equal-length vectors")
    if window < 1 or stride < 1 or nms_distance < 0:
        raise ValueError("window/stride must be positive and NMS distance nonnegative")
    starts = np.arange(0, len(y) - window + 1, stride, dtype=np.int64)
    if not len(starts):
        raise ValueError("series must contain at least one full candidate window")
    window_scores = np.asarray(
        [scores[start:start + window].mean() for start in starts], dtype=float
    )
    order = np.lexsort((starts, -window_scores))
    events = _positive_intervals(y)
    output = []
    for proportion in proportions:
        p = float(proportion)
        if not 0.0 < p <= 1.0:
            raise ValueError("candidate proportions must be in (0,1]")
        budget = max(1, int(math.ceil(p * len(starts))))
        chosen: list[int] = []
        for candidate in order:
            start = int(starts[candidate])
            if any(abs(start - int(starts[old])) < nms_distance for old in chosen):
                continue
            chosen.append(int(candidate))
            if len(chosen) >= budget:
                break
        hit = [
            any(
                int(starts[index]) < end
                and int(starts[index]) + window > start
                for index in chosen
            )
            for start, end in events
        ]
        covered = np.zeros(len(y), dtype=bool)
        for index in chosen:
            covered[int(starts[index]):int(starts[index]) + window] = True
        positive_points = y.astype(bool)
        length_order = np.argsort(
            np.asarray([end - start for start, end in events]), kind="stable"
        )
        length_terciles = np.array_split(length_order, 3)
        tercile_recall = {}
        for tercile, indexes in enumerate(length_terciles, start=1):
            if len(indexes):
                tercile_recall[f"length_tercile_{tercile}"] = float(
                    np.mean(np.asarray(hit, dtype=bool)[indexes])
                )
            else:
                tercile_recall[f"length_tercile_{tercile}"] = float("nan")
        output.append({
            "p": p,
            "n_windows": int(len(starts)),
            "candidate_budget": int(budget),
            "n_selected_after_nms": len(chosen),
            "event_recall": float(np.mean(hit)) if hit else float("nan"),
            "unique_anomaly_point_coverage": (
                float(np.sum(covered & positive_points) / np.sum(positive_points))
                if np.any(positive_points) else float("nan")
            ),
            "length_tercile_event_recall": tercile_recall,
            "selected_starts": [int(starts[index]) for index in chosen],
            "nms_distance": int(nms_distance),
            "tie_break": "earlier start",
        })
    return output


def fuse_rank_scores(
    visual: np.ndarray, expert: np.ndarray, weight: float = 0.5,
) -> np.ndarray:
    """Sequence-wise percentile-rank fusion with the preregistered equal weight."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0,1]")
    v = np.asarray(visual, dtype=np.float64).reshape(-1)
    e = np.asarray(expert, dtype=np.float64).reshape(-1)
    if v.shape != e.shape or not np.isfinite(v).all() or not np.isfinite(e).all():
        raise ValueError("visual and expert must be equal-length finite vectors")
    return ((1.0 - weight) * rank_percentile(v) + weight * rank_percentile(e))


def fuse_gated_expert_score(
    current: np.ndarray, expert: np.ndarray | None, weight: float = 0.5,
) -> np.ndarray:
    """Keep gate-disabled series byte-for-byte at the current score."""
    if expert is None:
        return np.asarray(current, dtype=np.float32).copy()
    return fuse_rank_scores(current, expert, weight=weight)


def _group_values(
    values_by_id: Mapping[str, float], groups_by_id: Mapping[str, str],
) -> tuple[np.ndarray, tuple[str, ...]]:
    by_group: dict[str, list[float]] = {}
    for sid, value in values_by_id.items():
        v = float(value)
        if not np.isfinite(v):
            continue
        group = str(groups_by_id[sid])
        by_group.setdefault(group, []).append(v)
    keys = tuple(sorted(by_group))
    return np.asarray([np.mean(by_group[k]) for k in keys], dtype=float), keys


def group_macro_mean(
    values_by_id: Mapping[str, float], groups_by_id: Mapping[str, str],
) -> float:
    values, _ = _group_values(values_by_id, groups_by_id)
    return float(values.mean()) if len(values) else float("nan")


def paired_group_bootstrap(
    deltas_by_id: Mapping[str, float],
    groups_by_id: Mapping[str, str],
    *,
    replicates: int,
    seed: int,
) -> tuple[float, float, float, np.ndarray]:
    """Source-group paired bootstrap; average within group, then equal-weight."""
    groups, keys = _group_values(deltas_by_id, groups_by_id)
    if not len(groups):
        return float("nan"), float("nan"), float("nan"), np.empty(0)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(int(replicates), len(groups)))
    samples = groups[draws].mean(axis=1)
    estimate = float(groups.mean())
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return estimate, float(lo), float(hi), samples


def stratum_macro_mean(
    deltas_by_id: Mapping[str, float],
    groups_by_id: Mapping[str, str],
    strata_by_id: Mapping[str, str],
    stratum: str,
) -> float:
    selected = {
        sid: value for sid, value in deltas_by_id.items()
        if str(strata_by_id.get(sid, "")) == stratum
    }
    return group_macro_mean(selected, groups_by_id)


def admission_diagnostics(
    visual_vus: Mapping[str, float],
    expert_vus: Mapping[str, float],
    visual_scores: Mapping[str, np.ndarray],
    expert_scores: Mapping[str, np.ndarray],
    groups_by_id: Mapping[str, str],
    *,
    corr_threshold: float = 0.5,
    gap_threshold: float = 0.03,
) -> dict:
    """PREREG §2 complementarity admission using train-fold series only."""
    gap_by_id: dict[str, float] = {}
    correlations: list[float] = []
    for sid in sorted(visual_vus.keys() & expert_vus.keys()):
        v_vus, e_vus = float(visual_vus[sid]), float(expert_vus[sid])
        if not np.isfinite(v_vus) or not np.isfinite(e_vus):
            continue
        gap_by_id[sid] = max(v_vus, e_vus) - v_vus
        v = np.asarray(visual_scores[sid], dtype=np.float64).reshape(-1)
        e = np.asarray(expert_scores[sid], dtype=np.float64).reshape(-1)
        if v.shape != e.shape:
            raise ValueError(f"{sid}: visual/expert point score length mismatch")
        if len(v) >= 2 and np.std(v) > 0 and np.std(e) > 0:
            corr = float(np.corrcoef(v, e)[0, 1])
            if np.isfinite(corr):
                correlations.append(corr)
            else:
                correlations.append(1.0)
        else:
            # Degenerate/disabled experts are not evidence of complementarity.
            correlations.append(1.0)
    gap_macro = group_macro_mean(gap_by_id, groups_by_id)
    corr_median = float(np.median(correlations)) if correlations else float("nan")
    return {
        "n_series": len(gap_by_id),
        "group_macro_oracle_gap": gap_macro,
        "median_series_pearson": corr_median,
        "gap_threshold": float(gap_threshold),
        "correlation_threshold": float(corr_threshold),
        "admitted": bool(
            np.isfinite(gap_macro) and np.isfinite(corr_median)
            and gap_macro >= gap_threshold and corr_median < corr_threshold
        ),
    }


def accept_greedy_candidate(
    candidate_deltas: Mapping[str, Mapping[str, float]],
    groups_by_id: Mapping[str, str],
    strata_by_id: Mapping[str, str],
    *,
    fold: int,
    candidates_in_order: Sequence[str],
) -> dict:
    """Choose the largest train-fold gain and apply all preregistered guards."""
    evaluated = []
    seed = BOOTSTRAP_INNER_SEED + int(fold)
    for candidate in candidates_in_order:
        deltas = candidate_deltas[candidate]
        estimate, lo, hi, _ = paired_group_bootstrap(
            deltas, groups_by_id, replicates=BOOTSTRAP_INNER, seed=seed
        )
        strata = {
            name: stratum_macro_mean(deltas, groups_by_id, strata_by_id, name)
            for name in ("UCR", "TSB-MULTI", "TSB-SINGLE")
        }
        evaluated.append({
            "candidate": candidate,
            "delta": estimate,
            "ci95_low": lo,
            "ci95_high": hi,
            "strata_delta": strata,
            "accepted": bool(
                estimate >= 0.01 and lo > 0.0
                and all(np.isfinite(v) and v >= -0.02 for v in strata.values())
            ),
        })
    # max() is stable, so ties retain the fixed preregistered candidate order.
    best = max(evaluated, key=lambda row: row["delta"], default=None)
    accepted = best if best and best["accepted"] else None
    return {
        "fold": int(fold),
        "bootstrap_seed": seed,
        "evaluated": evaluated,
        "selected": accepted["candidate"] if accepted else None,
        "selected_delta": accepted["delta"] if accepted else None,
    }


def fold_for_group(group_id: str) -> int:
    payload = (str(group_id) + FOLD_SALT).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16) % OUTER_FOLDS + 1


def build_cohort_metadata(
    dev_manifest: Path, groups_manifest: Path, lineage_exclusion: Path,
) -> tuple[list[dict], set[str]]:
    """Build the preregistered 600-ID UCR+Eva cohort, excluding lineage groups."""
    import pandas as pd

    dev = pd.read_csv(dev_manifest)
    dev = dev[
        dev["dataset"].eq("UCR-Archive-2021")
        | (
            dev["dataset"].eq("TSB-AD-U")
            & dev["eva_member"].astype(bool)
        )
    ].copy()
    if len(dev) != 600 or dev["id"].astype(str).nunique() != 600:
        raise ValueError("expected exactly 600 S4_BENCH UCR+Eva logical IDs")
    groups = pd.read_csv(
        groups_manifest, usecols=["series_id", "dataset", "group_id"]
    )
    groups["series_id"] = groups["series_id"].map(
        lambda value: Path(str(value)).name
    )
    lookup = {
        (
            "UCR2021" if str(row.dataset) == "UCR-Archive-2021"
            else str(row.dataset),
            str(row.series_id),
        ): str(row.group_id)
        for row in groups.itertuples(index=False)
    }
    dev["source_file"] = dev["source_file"].map(
        lambda value: Path(str(value)).name
    )
    dev["group_id"] = [
        lookup.get((
            "UCR2021" if str(row.dataset) == "UCR-Archive-2021"
            else str(row.dataset),
            str(row.source_file),
        ), "")
        for row in dev.itertuples(index=False)
    ]
    if dev["group_id"].eq("").any():
        raise ValueError("one or more dev_core IDs lack a source-group mapping")
    excluded_groups = set(
        pd.read_csv(lineage_exclusion, usecols=["group"])["group"]
        .dropna().astype(str)
    )
    excluded_ids = set(
        dev.loc[dev["group_id"].isin(excluded_groups), "id"].astype(str)
    )
    eligible = dev.loc[~dev["id"].astype(str).isin(excluded_ids)]
    records = []
    for row in eligible.itertuples(index=False):
        sid = str(row.id)
        if row.dataset == "UCR-Archive-2021":
            stratum = "UCR"
        elif int(row.event_count) >= 2:
            stratum = "TSB-MULTI"
        elif int(row.event_count) == 1:
            stratum = "TSB-SINGLE"
        else:
            raise ValueError(f"{sid}: TSB event_count must be 1 or >=2")
        group_id = str(row.group_id)
        records.append({
            "id": sid,
            "dataset": str(row.dataset),
            "family": str(row.family),
            "T": int(row.T),
            "train_end": int(row.train_end),
            "event_count": int(row.event_count),
            "group_id": group_id,
            "stratum": stratum,
            "fold": fold_for_group(group_id),
        })
    return records, excluded_ids


def make_outer_folds(records: Sequence[Mapping]) -> dict[int, list[str]]:
    """Map preregistered group-hash folds to IDs without splitting source groups."""
    by_group: dict[str, list[str]] = {}
    for row in records:
        by_group.setdefault(str(row["group_id"]), []).append(str(row["id"]))
    result = {k: [] for k in range(1, OUTER_FOLDS + 1)}
    for group, ids in by_group.items():
        result[fold_for_group(group)].extend(ids)
    return result


def classify_primary_result(
    delta: float,
    ci_low: float,
    ci_high: float,
    strata_deltas: Mapping[str, float],
) -> str:
    """PREREG §4 classification, with mutually exclusive CI logic."""
    if ci_high < 0.0:
        return "HARMFUL"
    if ci_low <= 0.0 <= ci_high:
        return "NO_ZERO_SHOT_GAIN"
    if (
        delta >= 0.02 and ci_low > 0.0
        and all(
            np.isfinite(strata_deltas.get(s, np.nan))
            and float(strata_deltas[s]) >= -0.03
            for s in ("UCR", "TSB-MULTI", "TSB-SINGLE")
        )
    ):
        return "COMBINATION_EFFECTIVE"
    return "POSITIVE_SMALL"


@dataclass(frozen=True)
class CandidateSelection:
    component: str
    delta: float
    ci95_low: float
    ci95_high: float
    strata_delta: Mapping[str, float]
    accepted: bool


def _ordered_candidates(slot: str, hydra_available: bool) -> tuple[str, ...]:
    if slot == "R":
        return R_CANDIDATES
    if slot == "T":
        return ("T7",)
    if slot == "H":
        return tuple(c for c in H_CANDIDATES if c != "H2" or hydra_available)
    raise ValueError(f"unknown slot {slot!r}")


def _metric_vus(result: Mapping, sid: str, arm: str) -> float:
    status = str(result.get("metric_status", "ok"))
    if status != "ok":
        raise RuntimeError(
            f"{sid}: fail-closed official metric status for {arm}: "
            f"{status}; {result.get('official_error', '')}"
        )
    value = float(result.get("VUS-PR", np.nan))
    if not np.isfinite(value):
        raise RuntimeError(
            f"{sid}: fail-closed non-finite VUS-PR for {arm}"
        )
    return value


def nested_select(
    train_records: Sequence[Mapping],
    score_fn: Callable[[str, str | None, bool], np.ndarray],
    metric_fn: Callable[[str, np.ndarray], Mapping[str, float]],
    expert_score_fn: Callable[[str, str], np.ndarray | None],
    *,
    fold: int,
    hydra_available: bool,
) -> dict:
    """Run the fixed R→T→H greedy procedure on one outer training partition.

    ``score_fn(id, reference_component, use_t7)`` returns the visual score.
    ``expert_score_fn(id, H1|H2)`` returns the external score, or None when an
    ACF-gated H1 is disabled. ``metric_fn`` must delegate to s4_metrics.
    """
    ids = [str(row["id"]) for row in train_records]
    groups = {str(row["id"]): str(row["group_id"]) for row in train_records}
    strata = {str(row["id"]): str(row["stratum"]) for row in train_records}
    current_ref: str | None = None
    use_t7 = False
    current_scores = {
        sid: np.asarray(score_fn(sid, current_ref, use_t7), dtype=np.float32)
        for sid in ids
    }
    current_metrics = {
        sid: metric_fn(sid, current_scores[sid]) for sid in ids
    }
    current_vus = {
        sid: _metric_vus(current_metrics[sid], sid, "current") for sid in ids
    }
    audit = []
    selected: dict[str, str | None] = {"R": None, "T": None, "H": None}

    for slot in ("R", "T", "H"):
        candidates = _ordered_candidates(slot, hydra_available)
        candidate_scores: dict[str, dict[str, np.ndarray]] = {}
        candidate_metrics: dict[str, dict[str, float]] = {}
        admission: dict[str, dict] = {}
        for candidate in candidates:
            if slot == "R":
                scores = {
                    sid: np.asarray(score_fn(sid, candidate, False), dtype=np.float32)
                    for sid in ids
                }
            elif slot == "T":
                scores = {
                    sid: np.asarray(
                        score_fn(sid, current_ref, True), dtype=np.float32
                    )
                    for sid in ids
                }
            else:
                visual_vus: dict[str, float] = {}
                expert_vus: dict[str, float] = {}
                visual_by_id: dict[str, np.ndarray] = {}
                expert_by_id: dict[str, np.ndarray] = {}
                disabled_ids: set[str] = set()
                for sid in ids:
                    expert = expert_score_fn(sid, candidate)
                    visual_by_id[sid] = current_scores[sid]
                    if expert is None:
                        # The gate-off score equals the current combination.
                        # Its admission contribution is therefore exactly zero.
                        disabled_ids.add(sid)
                        expert = current_scores[sid]
                    expert = np.asarray(expert, dtype=np.float32)
                    expert_by_id[sid] = expert
                    visual_vus[sid] = current_vus[sid]
                    expert_vus[sid] = _metric_vus(
                        metric_fn(sid, expert), sid, f"expert:{candidate}"
                    )
                diag = admission_diagnostics(
                    visual_vus, expert_vus, visual_by_id, expert_by_id, groups
                )
                admission[candidate] = diag
                if not diag["admitted"]:
                    continue
                scores = {
                    sid: fuse_gated_expert_score(
                        current_scores[sid],
                        None if sid in disabled_ids else expert_by_id[sid],
                    )
                    for sid in ids
                }
            candidate_scores[candidate] = scores
            candidate_metrics[candidate] = {
                sid: _metric_vus(
                    metric_fn(sid, scores[sid]), sid, candidate
                )
                for sid in ids
            }

        deltas = {
            candidate: {
                sid: candidate_metrics[candidate][sid] - current_vus[sid]
                for sid in ids
                if np.isfinite(candidate_metrics[candidate][sid])
                and np.isfinite(current_vus[sid])
            }
            for candidate in candidate_scores
        }
        if deltas:
            decision = accept_greedy_candidate(
                deltas, groups, strata, fold=fold,
                candidates_in_order=tuple(c for c in candidates if c in deltas),
            )
        else:
            decision = {
                "fold": fold, "bootstrap_seed": BOOTSTRAP_INNER_SEED + fold,
                "evaluated": [], "selected": None, "selected_delta": None,
            }
        decision["slot"] = slot
        decision["admission"] = admission
        audit.append(decision)
        picked = decision["selected"]
        selected[slot] = picked
        if picked is not None:
            current_scores = candidate_scores[picked]
            current_vus = candidate_metrics[picked]
            if slot == "R":
                current_ref = picked
            elif slot == "T":
                use_t7 = True
    return {
        "fold": int(fold),
        "selected": selected,
        "current_ref": current_ref,
        "use_t7": use_t7,
        "train_ids": ids,
        "train_scores": current_scores,
        "train_vus": current_vus,
        "selection_audit": audit,
    }


def select_final_combination(
    records: Sequence[Mapping],
    score_fn: Callable[[str, str | None, bool], np.ndarray],
    metric_fn: Callable[[str, np.ndarray], Mapping[str, object]],
    expert_score_fn: Callable[[str, str], np.ndarray | None],
    *,
    hydra_available: bool,
) -> dict:
    """Run the frozen full-pool selector using S7-A1's fixed fold number 0."""
    return nested_select(
        records,
        score_fn,
        metric_fn,  # type: ignore[arg-type]
        expert_score_fn,
        fold=FINAL_SELECTION_FOLD,
        hydra_available=hydra_available,
    )


def nested_outer_evaluate(
    records: Sequence[Mapping],
    score_fn: Callable[[str, str | None, bool], np.ndarray],
    metric_fn: Callable[[str, np.ndarray], Mapping[str, float]],
    expert_score_fn: Callable[[str, str], np.ndarray | None],
    *,
    hydra_available: bool,
) -> dict:
    """Evaluate the entire train-fold selection flow on held-out outer groups."""
    folds = make_outer_folds(records)
    by_id = {str(row["id"]): row for row in records}
    # Scores and metrics depend only on an individual series and score vector,
    # not on the outer fold. Reuse them across all appearances of each series.
    score_cache: dict[tuple[str, str | None, bool], np.ndarray] = {}
    expert_cache: dict[tuple[str, str], np.ndarray | None] = {}
    metric_cache: dict[tuple[str, tuple[int, ...], bytes], dict[str, float]] = {}

    def cached_score(
        sid: str, reference_component: str | None, use_t7: bool,
    ) -> np.ndarray:
        key = (str(sid), reference_component, bool(use_t7))
        if key not in score_cache:
            score_cache[key] = np.asarray(
                score_fn(*key), dtype=np.float32
            )
        return score_cache[key]

    def cached_expert(sid: str, expert_name: str) -> np.ndarray | None:
        key = (str(sid), str(expert_name))
        if key not in expert_cache:
            result = expert_score_fn(*key)
            expert_cache[key] = (
                None if result is None else np.asarray(result, dtype=np.float32)
            )
        return expert_cache[key]

    def cached_metric(sid: str, score: np.ndarray) -> Mapping[str, float]:
        values = np.ascontiguousarray(np.asarray(score, dtype=np.float32))
        digest = hashlib.sha256(values.view(np.uint8)).digest()
        key = (str(sid), values.shape, digest)
        if key not in metric_cache:
            metric_cache[key] = dict(metric_fn(str(sid), values))
        return metric_cache[key]

    oof: list[dict] = []
    single_component_oof: list[dict] = []
    fold_audit = []
    selected_counts = {name: 0 for name in (*R_CANDIDATES, "T7", *H_CANDIDATES)}
    for fold in range(1, OUTER_FOLDS + 1):
        test_ids = set(folds[fold])
        train = [row for row in records if str(row["id"]) not in test_ids]
        choice = nested_select(
            train, cached_score, cached_metric, cached_expert,
            fold=fold, hydra_available=hydra_available,
        )
        fold_audit.append({
            "fold": fold,
            "n_train_ids": len(train),
            "n_test_ids": len(test_ids),
            "selected": choice["selected"],
            "selection_audit": choice["selection_audit"],
        })
        for name in choice["selected"].values():
            if name is not None:
                selected_counts[name] += 1
        for sid in sorted(test_ids):
            row = by_id[sid]
            base = cached_score(sid, None, False)
            combo = np.asarray(
                cached_score(
                    sid, choice["current_ref"], choice["use_t7"]
                ), dtype=np.float32
            )
            h_name = choice["selected"]["H"]
            if h_name:
                expert = cached_expert(sid, h_name)
                if expert is not None:
                    combo = fuse_rank_scores(combo, np.asarray(expert))
            base_metrics = cached_metric(sid, base)
            combo_metrics = cached_metric(sid, combo)
            base_vus = _metric_vus(base_metrics, sid, "outer:B0")
            combo_vus = _metric_vus(combo_metrics, sid, "outer:combo")
            oof.append({
                "id": sid,
                "group_id": str(row["group_id"]),
                "fold": fold,
                "stratum": str(row["stratum"]),
                "selected_R": choice["selected"]["R"],
                "selected_T": choice["selected"]["T"],
                "selected_H": h_name,
                "B0_VUS-PR": base_vus,
                "combo_VUS-PR": combo_vus,
                "delta_VUS-PR": combo_vus - base_vus,
                "B0_AP": float(base_metrics.get("AUC-PR", np.nan)),
                "combo_AP": float(combo_metrics.get("AUC-PR", np.nan)),
            })
            single_specs: list[tuple[str, np.ndarray]] = []
            for component in R_CANDIDATES:
                single_specs.append((
                    component,
                    cached_score(sid, component, False),
                ))
            t7_visual = cached_score(sid, None, True)
            single_specs.append(("T7", t7_visual))
            for expert_name in H_CANDIDATES:
                if expert_name == "H2" and not hydra_available:
                    continue
                expert = cached_expert(sid, expert_name)
                if expert is None:
                    fused = base
                else:
                    fused = fuse_rank_scores(base, np.asarray(expert))
                single_specs.append((expert_name, fused))
            for component, single_score in single_specs:
                single_metrics = cached_metric(sid, single_score)
                single_vus = _metric_vus(
                    single_metrics, sid, f"outer:single:{component}"
                )
                single_component_oof.append({
                    "id": sid,
                    "group_id": str(row["group_id"]),
                    "fold": fold,
                    "stratum": str(row["stratum"]),
                    "component": component,
                    "B0_VUS-PR": base_vus,
                    "component_VUS-PR": single_vus,
                    "delta_VUS-PR": single_vus - base_vus,
                })
    if len(oof) != len(records) or len({r["id"] for r in oof}) != len(records):
        raise AssertionError("outer fold assignment did not evaluate each ID once")
    return {
        "oof": oof,
        "single_component_oof": single_component_oof,
        "fold_audit": fold_audit,
        "component_selection_counts": selected_counts,
    }


def summarize_oof(oof_rows: Sequence[Mapping]) -> dict:
    deltas = {str(row["id"]): float(row["delta_VUS-PR"]) for row in oof_rows}
    groups = {str(row["id"]): str(row["group_id"]) for row in oof_rows}
    strata = {str(row["id"]): str(row["stratum"]) for row in oof_rows}
    estimate, low, high, _ = paired_group_bootstrap(
        deltas, groups, replicates=BOOTSTRAP_OUTER,
        seed=BOOTSTRAP_OUTER_SEED,
    )
    stratum_estimates = {
        name: stratum_macro_mean(deltas, groups, strata, name)
        for name in ("UCR", "TSB-MULTI", "TSB-SINGLE")
    }
    return {
        "n_series": len(oof_rows),
        "n_groups": len(set(groups.values())),
        "delta_VUS-PR": estimate,
        "ci95_low": low,
        "ci95_high": high,
        "strata_delta_VUS-PR": stratum_estimates,
        "decision": classify_primary_result(
            estimate, low, high, stratum_estimates
        ),
    }


def build_official_eva_table(
    rows_by_method: Mapping[str, Mapping[str, Mapping[str, float]]],
    metadata_by_id: Mapping[str, Mapping],
    *,
    eva_ids: Iterable[str],
    group_by_id: Mapping[str, str],
    final_combo_name: str,
    hydra_available: bool,
) -> list[dict]:
    """§5 official Eva table: series mean and source-group macro, no selection."""
    methods = list(OFFICIAL_EVA_METHODS)
    if not hydra_available:
        methods.remove("HYDRA")
    methods.append(f"Final_{final_combo_name}")
    eva = tuple(str(sid) for sid in eva_ids)
    output = []
    for method in methods:
        values_by_id = rows_by_method.get(method, {})
        valid = {
            sid: float(values_by_id[sid]["VUS-PR"])
            for sid in eva
            if sid in values_by_id
            and np.isfinite(float(values_by_id[sid].get("VUS-PR", np.nan)))
        }
        group_macro = group_macro_mean(valid, group_by_id)
        output.append({
            "method": method,
            "n_eva_series": len(eva),
            "n_valid_VUS-PR": len(valid),
            "series_mean_VUS-PR": (
                float(np.mean(list(valid.values()))) if valid else float("nan")
            ),
            "source_group_macro_VUS-PR": group_macro,
            "eva_development_history_disclosure": (
                "TSB-AD official Eva 350 appeared in the study's development history."
            ),
        })
    return output


def fail_closed_common_cohort(
    records: Sequence[Mapping],
    metrics_by_arm: Mapping[str, Mapping[str, Mapping]],
    *,
    max_fraction: float = FAIL_CLOSED_MAX_FRACTION,
) -> tuple[list[Mapping], list[dict]]:
    """Apply S7-A1's shared exclusion mask before any arm is compared."""
    ids = [str(row["id"]) for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("fail-closed cohort contains duplicate IDs")
    if not 0.0 <= float(max_fraction) <= 1.0:
        raise ValueError("max_fraction must be in [0,1]")
    failures: dict[str, list[dict]] = {sid: [] for sid in ids}
    for arm in sorted(metrics_by_arm):
        arm_rows = metrics_by_arm[arm]
        for sid in ids:
            result = arm_rows.get(sid)
            if result is None:
                failures[sid].append({
                    "arm": arm, "reason": "missing_metric_result",
                })
                continue
            status = str(result.get("metric_status", "ok"))
            value = float(result.get("VUS-PR", np.nan))
            if status != "ok":
                failures[sid].append({
                    "arm": arm,
                    "reason": status,
                    "detail": str(result.get("official_error", "")),
                })
            elif not np.isfinite(value):
                failures[sid].append({
                    "arm": arm, "reason": "non_finite_VUS-PR",
                })
    excluded = [
        {"id": sid, "reasons": failures[sid]}
        for sid in ids if failures[sid]
    ]
    fraction = len(excluded) / len(ids) if ids else 0.0
    if fraction > max_fraction:
        raise RuntimeError(
            "S7-A1 fail-closed exclusion limit exceeded: "
            f"{len(excluded)}/{len(ids)} ({fraction:.6%}) > "
            f"{max_fraction:.6%}; stop without selection"
        )
    excluded_ids = {row["id"] for row in excluded}
    retained = [row for row in records if str(row["id"]) not in excluded_ids]
    return retained, excluded


def assert_official_metric_allowed(metric_scope: str, arm: str) -> None:
    if metric_scope != "b0_parity" or arm != "B0":
        raise PermissionError(
            "official metrics are locked to B0 endpoint parity until R10; "
            f"scope={metric_scope!r}, arm={arm!r}"
        )


def official_metric_fn(
    data_dir: Path,
    manifest_by_id: Mapping[str, Mapping],
    *,
    expected_b0_score_sha256: Mapping[str, str],
    harness_dir: Path,
    metric_scope: str,
    method_name: str = "S7_candidate",
) -> Callable[..., dict[str, object]]:
    """Create the pre-R10 B0 parity metric only.

    Candidate-arm official metrics remain unauthorized until the separate R10
    evaluation approval. Requiring the explicit scope here prevents accidental
    metric reads/computation through a generic callback. The stored B0 digest
    additionally binds each allowed metric input to the score-store B0 vector.
    """
    assert_official_metric_allowed(metric_scope, "B0")
    if not expected_b0_score_sha256:
        raise ValueError("B0 parity requires stored per-ID B0 score digests")
    sys.path.insert(0, str(Path(harness_dir).resolve()))
    import s4_metrics

    def evaluate(
        sid: str, score: np.ndarray, *, arm: str,
    ) -> dict[str, object]:
        assert_official_metric_allowed(metric_scope, arm)
        expected_digest = expected_b0_score_sha256.get(str(sid))
        if expected_digest is None:
            raise PermissionError(
                f"{sid}: no stored B0 score digest is authorized for parity"
            )
        score_f32 = np.ascontiguousarray(score, dtype=np.float32)
        actual_digest = hashlib.sha256(score_f32.view(np.uint8)).hexdigest()
        if actual_digest != expected_digest:
            raise PermissionError(
                f"{sid}: official metric input does not match stored B0 score SHA-256"
            )
        row = manifest_by_id[str(sid)]
        record = s4_metrics.load_record(Path(data_dir), str(sid))
        output = s4_metrics.evaluate_one(
            SimpleNamespace(
                id=str(sid),
                dataset=str(row["dataset"]),
                family=str(row["family"]),
                train_end=int(row["train_end"]),
            ),
            np.asarray(record["label"], dtype=np.uint8),
            np.asarray(record["x"], dtype=np.float64),
            {method_name: np.asarray(score_f32, dtype=np.float64)},
        )
        result: dict[str, object] = {}
        official_errors = []
        metric_status = []
        for item in output:
            if item["method"] != method_name or item["scope"] != "whole_series":
                continue
            if item["metric"] == "official_error":
                official_errors.append(str(item["value"]))
            elif item["metric"] == "official_vus_pr_status":
                metric_status.append(str(item["value"]))
            elif item["metric"] in {"VUS-PR", "AUC-PR"}:
                result[str(item["metric"])] = float(item["value"])
        if official_errors:
            result["metric_status"] = "official_error"
            result["official_error"] = " | ".join(official_errors)
        elif "VUS-PR" not in result:
            result["metric_status"] = (
                metric_status[0] if metric_status else "missing_VUS-PR_row"
            )
        elif not np.isfinite(float(result["VUS-PR"])):
            result["metric_status"] = (
                metric_status[0] if metric_status else "non_finite_VUS-PR"
            )
        else:
            result["metric_status"] = "ok"
        return result

    return evaluate

