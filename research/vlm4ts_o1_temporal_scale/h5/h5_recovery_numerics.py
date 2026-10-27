"""Pure numerical contracts for the separately sealed H5 NaN recovery path."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def _as_numpy(value: Any) -> np.ndarray:
    current = value
    if hasattr(current, "detach"):
        current = current.detach()
    if hasattr(current, "cpu"):
        current = current.cpu()
    if hasattr(current, "numpy"):
        current = current.numpy()
    return np.asarray(current)


def mask_support(mask: Any, *, side: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Return upstream ``idx + 1 in mask_patch`` support and match counts.

    The pinned source transposes the [mask-patches, token-ids] tensor, then
    tests each 1-based output ID against every transposed row. A location is
    defined when at least one mask patch contains that ID.
    """
    values = _as_numpy(mask)
    if values.ndim != 2 or not values.size or not np.issubdtype(values.dtype, np.number):
        raise ValueError("P0 mask must be a nonempty two-dimensional numeric tensor")
    if (
        not np.isfinite(values).all()
        or not np.equal(values, np.floor(values)).all()
        or np.any(values < 0)
        or np.any(values >= 225)
    ):
        raise ValueError("P0 mask IDs must be finite integers in the fixed zero-based 0..224 range")
    # Upstream does mask.T, and each row thereafter is one set of 0-based IDs.
    rows = values.T
    output_ids = np.arange(side * side, dtype=np.int64).reshape(side, side) + 1
    counts = np.zeros((side, side), dtype=np.int64)
    for row in rows:
        counts += np.isin(output_ids, row).astype(np.int64)
    return counts > 0, counts


def _digest(mask: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(mask, dtype=np.bool_).tobytes()).hexdigest()


def compare_raw_branch(
    actual: Any,
    expected: Any,
    expected_support: Any,
    name: str,
    tolerance: float,
) -> dict[str, Any]:
    """Compare raw P0 branches by shape, dtype, exact NaN support, finite values."""
    left = _as_numpy(actual)
    right = _as_numpy(expected)
    support = np.asarray(expected_support, dtype=np.bool_)
    shape_exact = left.shape == right.shape == (1, 15, 15)
    dtype_exact = left.dtype == right.dtype
    if support.shape != (15, 15):
        raise ValueError("expected P0 branch support must have shape [15,15]")
    support_exact = False
    finite_count = 0
    max_abs: float | None = None
    passed_values = False
    if shape_exact:
        left_map = left[0]
        right_map = right[0]
        left_valid = np.isfinite(left_map)
        right_valid = np.isfinite(right_map)
        no_inf = not np.isinf(left).any() and not np.isinf(right).any()
        # Unsupported harmonic outputs must be NaN; all supported entries must
        # be finite. The patch branch is supplied an all-true support mask.
        support_exact = (
            np.array_equal(left_valid, support)
            and np.array_equal(right_valid, support)
            and np.array_equal(np.isnan(left_map), ~support)
            and np.array_equal(np.isnan(right_map), ~support)
            and no_inf
        )
        finite_count = int(support.sum())
        if support_exact and finite_count:
            delta = np.abs(left_map[support].astype(np.float64) - right_map[support].astype(np.float64))
            max_abs = float(np.max(delta))
            passed_values = bool(np.isfinite(delta).all() and max_abs <= tolerance)
        elif support_exact:
            passed_values = True
    return {
        "name": name,
        "shape_exact": bool(shape_exact),
        "dtype_exact": bool(dtype_exact),
        "support_exact": bool(support_exact),
        "finite_exact": bool(support_exact),
        "finite_count": finite_count,
        "support_sha256": _digest(support),
        "max_abs": (0.0 if max_abs is None and support_exact else max_abs),
        "pass": bool(shape_exact and dtype_exact and support_exact and passed_values),
    }


def bilinear_valid_support(
    source_support: Any,
    output_shape: tuple[int, int] = (240, 240),
) -> np.ndarray:
    """Conservatively propagate finite support through bilinear interpolation.

    Uses PyTorch's align_corners=False coordinate mapping. Every source pixel
    with a strictly positive interpolation weight must be supported.
    """
    support = np.asarray(source_support, dtype=np.bool_)
    if support.ndim != 2 or min(output_shape) <= 0:
        raise ValueError("bilinear support needs a 2-D source and positive output shape")

    def axis_support(source: int, target: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        coordinate = (np.arange(target, dtype=np.float64) + 0.5) * source / target - 0.5
        coordinate = np.maximum(coordinate, 0.0)
        low = np.floor(coordinate).astype(np.int64)
        high = np.minimum(low + 1, source - 1)
        fraction = coordinate - low
        # Clamping to source boundaries sets both indices to the boundary.
        positive_low = (1.0 - fraction) > 0.0
        positive_high = (fraction > 0.0) & (high != low)
        return low, high, positive_low, positive_high

    y0, y1, y0_used, y1_used = axis_support(support.shape[0], output_shape[0])
    x0, x1, x0_used, x1_used = axis_support(support.shape[1], output_shape[1])
    result = np.ones(output_shape, dtype=np.bool_)
    for yi, y_used in ((y0, y0_used), (y1, y1_used)):
        for xi, x_used in ((x0, x0_used), (x1, x1_used)):
            used = y_used[:, None] & x_used[None, :]
            sampled = support[yi[:, None], xi[None, :]]
            result &= ~used | sampled
    return result


def diagnostic_time_support(
    pixel_support: Any,
    view: int,
    n_windows: int,
    T: int,
    *,
    pixel_width: int = 240,
    pixel_step: int = 60,
    time_width: int = 28,
    time_step: int = 7,
) -> np.ndarray:
    """Project one view's valid pixel columns to time using both endpoints."""
    local = np.asarray(pixel_support, dtype=np.bool_)
    expected_length = pixel_step * (n_windows - 1) + pixel_width
    covered = time_width + (n_windows - 1) * time_step
    if local.shape != (pixel_width,) or not 0 <= int(view) < n_windows or T < covered:
        raise ValueError("diagnostic support geometry differs from the fixed projection")
    global_support = np.zeros(expected_length, dtype=np.bool_)
    start = int(view) * pixel_step
    global_support[start : start + pixel_width] = local
    positions = np.linspace(0, expected_length - 1, covered)
    low = np.floor(positions).astype(np.int64)
    high = np.minimum(low + 1, expected_length - 1)
    result = np.zeros(T, dtype=np.bool_)
    result[:covered] = global_support[low] & global_support[high]
    return result


def top_fraction_column_support(resized_support: Any, top_fraction: float = 0.25) -> np.ndarray:
    """Mark columns safe for a top-fraction row aggregate.

    The top-fraction selector can choose any row based on values. If any row
    has unsupported ancestry, zero-filling could change the selected top set,
    so a column is valid only when every resized row is valid.
    """
    support = np.asarray(resized_support, dtype=np.bool_)
    if support.ndim != 2 or not 0.0 < float(top_fraction) <= 1.0:
        raise ValueError("top-fraction validity needs a 2-D support map and fraction in (0,1]")
    return support.all(axis=0)
