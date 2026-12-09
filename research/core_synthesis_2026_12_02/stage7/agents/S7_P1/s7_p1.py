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
    distances: np.ndarray, valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Mean of the smallest ceil(.30*m_q) distances for each patch."""
    distances = np.asarray(distances, dtype=np.float64)
    if distances.ndim != 2:
        raise ValueError("distances must have shape [patch, reference]")
    n_patch, n_ref = distances.shape
    if valid_mask is None:
        valid = np.isfinite(distances)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != (n_ref,):
            raise ValueError("valid_mask length must equal reference count")
        valid = np.broadcast_to(valid[None, :], distances.shape) & np.isfinite(distances)
    out = np.zeros(n_patch, dtype=np.float64)
    for p in range(n_patch):
        vals = distances[p, valid[p]]
        if len(vals):
            k = max(1, int(math.ceil(0.30 * len(vals))))
            out[p] = float(np.partition(vals, k - 1)[:k].mean())
    return out.astype(np.float32)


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
    present = np.unique(block_ids[allowed])
    if not len(present):
        return np.empty((distances.shape[0], 0), dtype=np.float32), present
    mins = np.full((distances.shape[0], len(present)), np.inf, dtype=np.float64)
    for col, block_id in enumerate(present):
        members = allowed & (block_ids == block_id)
        if np.any(members):
            mins[:, col] = np.min(distances[:, members], axis=1)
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


def fit_pcw(tokens: np.ndarray, shrinkage: float = PCW_SHRINKAGE) -> np.ndarray:
    """Per-position center, then re-fit pooled global-token ZCA (S4 PCW)."""
    x = np.asarray(tokens, dtype=np.float64)
    if x.ndim != 3 or not len(x):
        raise ValueError("tokens must have shape [views, patches, dim]")
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be in [0,1]")
    pos_mean = x.mean(axis=0, keepdims=True)
    centered = x - pos_mean
    flat = centered.reshape(-1, centered.shape[-1])
    mean = flat.mean(axis=0)
    centered_flat = flat - mean
    cov = centered_flat.T @ centered_flat / len(centered_flat)
    trace = float(np.trace(cov))
    shrunk = (1.0 - shrinkage) * cov
    shrunk.flat[:: len(shrunk) + 1] += shrinkage * trace / cov.shape[0]
    values, vectors = np.linalg.eigh(shrunk)
    floor = max(1e-12, float(values[-1]) * 1e-8)
    inverse_sqrt = (vectors * np.maximum(values, floor) ** -0.5) @ vectors.T
    transformed = ((centered - mean) @ inverse_sqrt).astype(np.float32)
    if not np.isfinite(transformed).all():
        raise FloatingPointError("PCW produced non-finite tokens")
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


def prepare_t7_scales(tokens: np.ndarray) -> dict[int, np.ndarray]:
    """Prepare k=1 and pooled k=3 features; k=3 is normalized then PCW re-fit."""
    source = np.asarray(tokens, dtype=np.float32)
    return {
        1: fit_pcw(source),
        3: fit_pcw(l2_normalize_tokens(pool_tokens_nonoverlap(source, 3))),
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
        r = normalize_features(x[refs])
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

    q = torch.as_tensor(x[queries], dtype=torch.float32, device=device)
    q = torch.nn.functional.normalize(q, dim=-1)
    ref_index = torch.as_tensor(refs, dtype=torch.long, device=device)
    r = q.index_select(0, ref_index)
    out = np.empty((len(queries), x.shape[1], len(refs)), dtype=np.float32)
    with torch.no_grad():
        for q0 in range(0, len(queries), query_batch):
            q1 = min(len(queries), q0 + query_batch)
            for r0 in range(0, len(refs), ref_batch):
                r1 = min(len(refs), r0 + ref_batch)
                sims = torch.einsum(
                    "qpd,rkd->qprk", q[q0:q1], r[r0:r1]
                ).amax(dim=-1)
                out[q0:q1, :, r0:r1] = (
                    0.5 * (1.0 - sims)
                ).cpu().numpy()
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
        return x30_patch_reduce(d_all[q], allowed)
    if scheme in {"R1a", "R2"}:
        if scheme == "R1a":
            allowed = legal_reference_mask(starts, q, refs, R1A_GAP)
        candidate = x30_patch_reduce(d_all[q], allowed)
        return apply_fallback(
            candidate, baseline_patch_scores, eligible_count=int(allowed.sum())
        )
    if scheme == "R1b-x30" or scheme == "R1b-k3":
        block_d, _ = block_min_patch_distances(
            d_all[q], starts, q, refs,
            block_width=block_width, overlap_gap=overlap_gap,
        )
        candidate = (
            x30_patch_reduce(block_d)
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
) -> np.ndarray:
    """Compute patch-grid scores without materializing all Q×P×R distances."""
    x = np.asarray(features, dtype=np.float32)
    starts = np.asarray(starts, dtype=np.int64)
    refs = np.asarray(ref_ids, dtype=np.int64)
    if len(x) != len(starts):
        raise ValueError("features and starts must have matching view counts")
    if scheme not in {"B0", "R1a", "R1b-x30", "R1b-k3", "R2"}:
        raise ValueError(f"unknown reference scheme {scheme!r}")
    if scheme == "R2":
        if raw_x30_window_scores is None:
            raise ValueError("R2 requires raw-x30 per-window scores")
        scoring_refs = sp_ref_keep_ids(raw_x30_window_scores, refs)
        if not len(scoring_refs):
            scheme = "B0"
            scoring_refs = refs
        else:
            refs_for_score = scoring_refs
    else:
        refs_for_score = refs
    result = np.empty((len(x), x.shape[1]), dtype=np.float32)
    for q0 in range(0, len(x), query_batch):
        query_ids = np.arange(q0, min(len(x), q0 + query_batch), dtype=np.int64)
        distances = patch_distance_matrix(
            x, refs_for_score, query_ids=query_ids,
            query_batch=query_batch, ref_batch=ref_batch, device=device,
        )
        baseline_distances = distances
        if scheme not in {"B0"} and not np.array_equal(refs_for_score, refs):
            baseline_distances = patch_distance_matrix(
                x, refs, query_ids=query_ids, query_batch=query_batch,
                ref_batch=ref_batch, device=device,
            )
        for local_index, q in enumerate(query_ids):
            allowed_base = legal_reference_mask(starts, int(q), refs, W)
            baseline_patch = x30_patch_reduce(
                baseline_distances[local_index], allowed_base
            )
            if scheme == "B0":
                result[q] = baseline_patch
            elif scheme == "R1a":
                allowed = legal_reference_mask(starts, int(q), refs, R1A_GAP)
                candidate = x30_patch_reduce(distances[local_index], allowed)
                result[q] = apply_fallback(
                    candidate, baseline_patch, eligible_count=int(allowed.sum())
                )
            elif scheme == "R2":
                allowed = legal_reference_mask(
                    starts, int(q), refs_for_score, W
                )
                candidate = x30_patch_reduce(distances[local_index], allowed)
                result[q] = apply_fallback(
                    candidate, baseline_patch, eligible_count=int(allowed.sum())
                )
            else:
                block_distances, _ = block_min_patch_distances(
                    distances[local_index], starts, int(q), refs_for_score,
                    block_width=R1B_BLOCK_WIDTH, overlap_gap=W,
                )
                candidate = (
                    x30_patch_reduce(block_distances)
                    if scheme == "R1b-x30"
                    else kth_patch_reduce(block_distances, 3)
                )
                result[q] = apply_fallback(
                    candidate, baseline_patch,
                    eligible_count=block_distances.shape[1],
                )
    return result


def patch_grids_to_official_points(
    patch_grids: np.ndarray,
    starts: np.ndarray,
    length: int,
    harness_dir: Path,
) -> np.ndarray:
    """Use S4_BENCH interpolation, top-row view reduction, stitching and tail."""
    sys.path.insert(0, str(Path(harness_dir).resolve()))
    import s4_vit4ts
    import torch
    import torch.nn.functional as F

    grids = np.asarray(patch_grids, dtype=np.float32)
    starts = np.asarray(starts, dtype=np.int64)
    side = int(round(math.sqrt(grids.shape[1])))
    if side * side != grids.shape[1] or len(grids) != len(starts):
        raise ValueError("patch grids must be square and match the view starts")
    with torch.no_grad():
        grid = torch.from_numpy(grids.reshape(-1, side, side))
        image = F.interpolate(grid.unsqueeze(1), size=(W, W), mode="bilinear").squeeze(1)
        top_rows = max(1, int(math.ceil(side * 0.25)))
        view_scores = torch.topk(image, top_rows, dim=-2).values.mean(dim=-2)
        vectors = view_scores.cpu().numpy()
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
) -> np.ndarray:
    """Full visual scoring adapter used by the nested runner callback."""
    source = np.asarray(tokens, dtype=np.float32)
    scheme = reference_component or "B0"
    scale_features = prepare_t7_scales(source) if use_t7 else {1: fit_pcw(source)}
    scale_points = []
    for k in sorted(scale_features):
        raw_scores = raw_x30_window_scores
        if scheme == "R2" and raw_scores is None:
            raw_features = normalize_features(source)
            raw_grid = score_patch_grid(
                raw_features, starts, ref_ids, scheme="B0",
                query_batch=query_batch, ref_batch=ref_batch, device=device,
            )
            raw_scores = raw_grid.mean(axis=1)
        grids = score_patch_grid(
            scale_features[k], starts, ref_ids, scheme=scheme,
            raw_x30_window_scores=raw_scores,
            query_batch=query_batch, ref_batch=ref_batch, device=device,
        )
        scale_points.append(
            patch_grids_to_official_points(
                grids, starts, int(series_length), harness_dir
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
    for sid in visual_vus.keys() & expert_vus.keys():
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
    current_vus = {sid: float(current_metrics[sid]["VUS-PR"]) for sid in ids}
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
                for sid in ids:
                    expert = expert_score_fn(sid, candidate)
                    visual_by_id[sid] = current_scores[sid]
                    if expert is None:
                        # An ACF-disabled H1 is the visual baseline, not an
                        # artificial missing case that could pass admission.
                        expert = current_scores[sid]
                    expert = np.asarray(expert, dtype=np.float32)
                    expert_by_id[sid] = expert
                    visual_vus[sid] = current_vus[sid]
                    expert_vus[sid] = float(metric_fn(sid, expert)["VUS-PR"])
                diag = admission_diagnostics(
                    visual_vus, expert_vus, visual_by_id, expert_by_id, groups
                )
                admission[candidate] = diag
                if not diag["admitted"]:
                    continue
                scores = {
                    sid: fuse_rank_scores(current_scores[sid], expert_by_id[sid])
                    for sid in ids
                }
            candidate_scores[candidate] = scores
            candidate_metrics[candidate] = {
                sid: float(metric_fn(sid, scores[sid])["VUS-PR"]) for sid in ids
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
            oof.append({
                "id": sid,
                "group_id": str(row["group_id"]),
                "fold": fold,
                "stratum": str(row["stratum"]),
                "selected_R": choice["selected"]["R"],
                "selected_T": choice["selected"]["T"],
                "selected_H": h_name,
                "B0_VUS-PR": float(base_metrics["VUS-PR"]),
                "combo_VUS-PR": float(combo_metrics["VUS-PR"]),
                "delta_VUS-PR": (
                    float(combo_metrics["VUS-PR"]) - float(base_metrics["VUS-PR"])
                ),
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
                single_component_oof.append({
                    "id": sid,
                    "group_id": str(row["group_id"]),
                    "fold": fold,
                    "stratum": str(row["stratum"]),
                    "component": component,
                    "B0_VUS-PR": float(base_metrics["VUS-PR"]),
                    "component_VUS-PR": float(single_metrics["VUS-PR"]),
                    "delta_VUS-PR": (
                        float(single_metrics["VUS-PR"])
                        - float(base_metrics["VUS-PR"])
                    ),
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


def official_metric_fn(
    data_dir: Path,
    manifest_by_id: Mapping[str, Mapping],
    *,
    harness_dir: Path,
    method_name: str = "S7_candidate",
) -> Callable[[str, np.ndarray], dict[str, float]]:
    """Create an evaluator backed only by stage4/harness/s4_metrics.evaluate_one."""
    sys.path.insert(0, str(Path(harness_dir).resolve()))
    import s4_metrics

    def evaluate(sid: str, score: np.ndarray) -> dict[str, float]:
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
            {method_name: np.asarray(score, dtype=np.float64)},
        )
        result = {}
        for item in output:
            if (
                item["method"] == method_name
                and item["scope"] == "whole_series"
                and item["metric"] in {"VUS-PR", "AUC-PR"}
            ):
                result[str(item["metric"])] = float(item["value"])
        return result

    return evaluate

