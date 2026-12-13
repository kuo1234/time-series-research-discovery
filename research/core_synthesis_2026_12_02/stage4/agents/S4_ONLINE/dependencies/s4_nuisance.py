"""Streaming view-nuisance covariance and whitening helpers for Stage 4."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def fit_nuisance_covariance(
    tokens: np.ndarray,
    starts: np.ndarray,
    *,
    stride: int = 60,
    max_pairs: int = 200_000,
    sample_seed: int = 0,
    trace_seed: int = 1,
    trace_sample: int = 50_000,
    batch_pairs: int = 8_192,
    shrinkage: float = 0.1,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Estimate Sigma_N, its symmetric shrunk inverse square root and diagnostics.

    `tokens` is [n_views, 225, D] in row-major 15x15 patch order. Pair sampling
    uses the same flattened (j, window-pair, row, column) order and NumPy RNG
    selection as S4_MAIN/e6_view_nuisance.py, while accumulating in bounded
    chunks rather than materializing all deltas.
    """
    n, n_positions, dim = tokens.shape
    side = int(round(np.sqrt(n_positions)))
    if side * side != n_positions or side != 15:
        raise ValueError(f"expected 15x15 P tokens, got {tokens.shape}")
    starts = np.asarray(starts, dtype=np.int64)
    if len(starts) != n:
        raise ValueError("view starts and token count differ")
    if max_pairs <= 0 or batch_pairs <= 0 or not 0.0 <= shrinkage <= 1.0:
        raise ValueError("invalid nuisance covariance configuration")

    specifications = []
    total_pairs = 0
    for j in (1, 2, 3):
        offset = j * stride / 16.0
        i0 = int(np.floor(offset))
        fraction = offset - i0
        # For fractional column shifts, require the upper interpolation column
        # to remain inside 0..14, matching the pinned E6 implementation.
        cmax = side - 1 - i0 - (1 if fraction > 0 else 0)
        if cmax < 0 or n <= j:
            continue
        columns = np.arange(cmax + 1, dtype=np.int64)
        pair_starts = np.flatnonzero(starts[j:] - starts[:-j] == j * stride)
        count = len(pair_starts) * side * len(columns)
        if count:
            specifications.append((j, offset, i0, fraction, columns, pair_starts, count))
            total_pairs += count

    if total_pairs == 0:
        selected = np.empty(0, dtype=np.int64)
    elif total_pairs > max_pairs:
        selected = np.sort(
            np.random.default_rng(sample_seed).choice(total_pairs, max_pairs, replace=False)
        )
    else:
        selected = np.arange(total_pairs, dtype=np.int64)

    import torch

    covariance_sum = torch.zeros((dim, dim), dtype=torch.float64, device=device)
    global_offset = 0
    for j, _offset, i0, fraction, columns, pair_starts, count in specifications:
        lo = np.searchsorted(selected, global_offset, side="left")
        hi = np.searchsorted(selected, global_offset + count, side="left")
        segment = selected[lo:hi] - global_offset
        width = len(columns)
        for begin in range(0, len(segment), batch_pairs):
            flat = segment[begin:begin + batch_pairs]
            pair_i = flat // (side * width)
            rem = flat % (side * width)
            row_i = rem // width
            col_i = rem % width
            window_i = pair_starts[pair_i]
            col0 = columns[col_i] + i0
            p_j = row_i * side + columns[col_i]
            p_0 = row_i * side + col0
            p_1 = row_i * side + col0 + (1 if fraction > 0 else 0)
            a_np = np.asarray(tokens[window_i + j, p_j], dtype=np.float32)
            x0_np = np.asarray(tokens[window_i, p_0], dtype=np.float32)
            if fraction > 0:
                x1_np = np.asarray(tokens[window_i, p_1], dtype=np.float32)
                # The reference first casts all tokens to float64, then
                # interpolates; preserve that arithmetic order.
                a = torch.as_tensor(a_np, dtype=torch.float64, device=device)
                x0 = torch.as_tensor(x0_np, dtype=torch.float64, device=device)
                x1 = torch.as_tensor(x1_np, dtype=torch.float64, device=device)
                b = (1.0 - fraction) * x0 + fraction * x1
            else:
                a = torch.as_tensor(a_np, dtype=torch.float64, device=device)
                b = torch.as_tensor(x0_np, dtype=torch.float64, device=device)
            delta = a - b
            covariance_sum.addmm_(delta.T, delta)
        global_offset += count
    n_used = len(selected)
    covariance = (
        (covariance_sum / (2.0 * n_used)).cpu().numpy()
        if n_used else covariance_sum.cpu().numpy()
    )
    trace = float(np.trace(covariance))

    shrunk = (1.0 - shrinkage) * covariance
    shrunk.flat[::dim + 1] += shrinkage * trace / dim
    eigenvalues, eigenvectors = np.linalg.eigh(shrunk)
    floor = max(1e-12, float(eigenvalues[-1]) * 1e-12) if dim else 1e-12
    inverse_sqrt = (eigenvectors * np.maximum(eigenvalues, floor) ** -0.5) @ eigenvectors.T

    # Match E6's fixed-seed, at-most-50k sample covariance trace diagnostic.
    n_rows = n * n_positions
    sample_ids = np.random.default_rng(trace_seed).choice(
        n_rows, min(n_rows, trace_sample), replace=False
    )
    sample_views, sample_positions = sample_ids // n_positions, sample_ids % n_positions
    sample = np.asarray(tokens[sample_views, sample_positions], dtype=np.float64)
    total_covariance_trace = float(np.var(sample, axis=0, ddof=1).sum()) if len(sample) > 1 else 0.0
    global_mean = np.zeros(dim, dtype=np.float64)
    for i in range(0, n, 64):
        global_mean += np.asarray(tokens[i:i + 64], dtype=np.float64).sum(axis=(0, 1))
    if n_rows:
        global_mean /= n_rows
    trace_ratio = trace / total_covariance_trace if total_covariance_trace > 0 else 0.0
    stats = {
        "nuis_trace_ratio": float(trace_ratio),
        # Pair count is the effective sample size in Sigma_N. Also retain the
        # eligible count to make the 200k cap and any sampling explicit.
        "nuisance_pair_count": int(n_used),
        "nuisance_pair_available_count": int(total_pairs),
        "nuisance_pair_sample_count": int(n_used),
        "nuisance_covariance_trace": trace,
        "token_covariance_trace": total_covariance_trace,
        "pair_sample_seed": int(sample_seed),
        "pair_sample_cap": int(max_pairs),
        "trace_sample_seed": int(trace_seed),
        "trace_sample_count": int(len(sample)),
        "shrinkage_lambda": float(shrinkage),
        "covariance_definition": "E[delta delta^T]/2; uncentered second moment",
        "pair_definition": "j=1,2,3; exact start separation j*stride; all rows; valid interpolated columns",
        "inverse_sqrt_eigenvalue_floor": float(floor),
    }
    return covariance, inverse_sqrt, global_mean, stats


def transform_tokens(
    tokens: np.ndarray,
    matrix: np.ndarray,
    path: Path,
    *,
    center: str,
    global_mean: np.ndarray,
    batch_views: int = 8,
    device: str = "cuda",
) -> np.memmap:
    """Apply a D×D transform in batches, optionally subtracting the global mean."""
    import torch

    if center not in ("global", "position", "none"):
        raise ValueError(f"unknown nuisance-token centering mode: {center}")
    n, positions, dim = tokens.shape
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                    shape=(n, positions, dim))
    matrix_t = torch.as_tensor(matrix, dtype=torch.float64, device=device)
    mean_t = torch.as_tensor(global_mean, dtype=torch.float64, device=device)
    position_mean = None
    if center == "position":
        position_sum = np.zeros((positions, dim), dtype=np.float64)
        for i in range(0, n, batch_views):
            position_sum += np.asarray(
                tokens[i:i + batch_views], dtype=np.float64
            ).sum(axis=0)
        position_mean = torch.as_tensor(
            position_sum / n, dtype=torch.float64, device=device
        )
    with torch.no_grad():
        for i in range(0, n, batch_views):
            j = min(n, i + batch_views)
            block = torch.from_numpy(
                np.array(tokens[i:j], dtype=np.float32, copy=True)
            ).to(device, dtype=torch.float64).reshape(-1, dim)
            if center == "global":
                block = block - mean_t
            elif center == "position":
                block = block.reshape(j - i, positions, dim) - position_mean
                block = block.reshape(-1, dim)
            transformed = (block @ matrix_t).to(dtype=torch.float32)
            out[i:j] = transformed.reshape(j - i, positions, dim).cpu().numpy()
    out.flush()
    return out
