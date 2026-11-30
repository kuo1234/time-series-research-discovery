"""Independent signed numeric controls for offline, within-series matching."""

from dataclasses import dataclass
from operator import index

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.spatial import cKDTree


WIDTHS = (2, 4, 8, 16, 32)
_MAD_TO_SIGMA = 1.4826
_QUERY_BATCH = 512


def representations(x):
    """Return (time, features) arrays in the input's amplitude units.

    HAAR, DILATED, and FIR each have five signed, unit-filter-L2 columns
    ordered by WIDTHS. A width-w column at row t observes the inclusive
    interval [t - w/2 + 1, t + w/2] (center t + 0.5). The whole series
    is transformed once, with endpoint replication beyond its ends.

    HAAR recursively takes adjacent half-window averages, then subtracts
    the left from the right, with standard Haar normalization. DILATED
    instead differences the two endpoints, and FIR projects on a centered
    linear ramp (a normalized least-squares slope). Width 2 is identical
    across the three arms by design. No approximation/level column is
    appended. RAW is x[t], DIFF is the width-2 column, and ROLL is x[t]
    minus the width-32 rolling mean on the same window convention.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("x must be a nonempty, finite 1D series")

    radius = WIDTHS[-1] // 2
    padded = np.pad(x, (radius - 1, radius), mode="edge")
    average = padded
    haar, dilated, fir = [], [], []
    with np.errstate(over="ignore", invalid="ignore"):
        for width in WIDTHS:
            half = width // 2
            start = radius - half
            target = slice(start, start + x.size)
            left, right = average[:-half], average[half:]
            haar.append((right[target] - left[target]) * (np.sqrt(width) / 2))
            average = 0.5 * left + 0.5 * right

            if width == 2:
                dilated.append(haar[-1])
                fir.append(haar[-1])
                continue
            window = sliding_window_view(padded, width)[target]
            dilated.append((window[:, -1] - window[:, 0]) * (np.sqrt(2) / 2))
            ramp = np.arange(half, dtype=np.float64) + 0.5
            ramp /= np.sqrt(2 * np.dot(ramp, ramp))
            # Pair offsets before summing so a large additive level cancels.
            fir.append((window[:, half:] - window[:, half - 1::-1]) @ ramp)

        residual = x - average

    result = {
        "HAAR": np.column_stack(haar),
        "DILATED": np.column_stack(dilated),
        "FIR": np.column_stack(fir),
        "RAW": x[:, None],
        "DIFF": dilated[0][:, None],
        "ROLL": residual[:, None],
    }
    if not all(np.isfinite(features).all() for features in result.values()):
        raise ValueError("series exceeds the numeric range of the filter bank")
    return result


@dataclass(frozen=True)
class FeatureScale:
    center: np.ndarray
    scale: np.ndarray
    method: tuple[str, ...]


def _feature_matrix(features):
    features = np.asarray(features, dtype=np.float64)
    if features.ndim == 1:
        features = features[:, None]
    if features.ndim != 2 or not features.shape[1] or not np.isfinite(features).all():
        raise ValueError("features must be a finite (time, features) array")
    return features


def fit_scale(features):
    """Fit column medians and scaled MADs using only the given reference rows.

    If MAD is at or below floating-point resolution at the column's median,
    fall back to RMS deviation from the median so sparse changes can still
    contribute. Use a unit denominator when RMS is also at resolution.
    The fallback used for each column is recorded in FeatureScale.method.
    """
    features = _feature_matrix(features)
    if not len(features):
        raise ValueError("scale fitting requires at least one reference row")

    with np.errstate(over="ignore", invalid="ignore"):
        center = np.median(features, axis=0)
        deviation = np.abs(features - center)
        mad = _MAD_TO_SIGMA * np.median(deviation, axis=0)
    if not np.isfinite(deviation).all() or not np.isfinite(mad).all():
        raise ValueError("features exceed the numeric range of the scale estimator")

    precision = np.finfo(np.float64)
    tolerance = np.maximum(precision.tiny, precision.eps * np.abs(center))
    peak = deviation.max(axis=0)
    normalized = deviation / np.where(peak > 0, peak, 1.0)
    rms = peak * np.sqrt(np.mean(np.square(normalized), axis=0))
    use_mad = mad > tolerance
    use_rms = rms > tolerance
    return FeatureScale(
        center,
        np.where(use_mad, mad, np.where(use_rms, rms, 1.0)),
        tuple(np.where(use_mad, "mad", np.where(use_rms, "rms", "unit"))),
    )


def profile(features, gap=240, k=3, scale=None):
    """Mean Euclidean distance to the exact k nearest eligible same-series rows.

    For each t, every j with |t-j| >= gap is eligible (self is always
    excluded). All feature arms with the same T therefore share candidates.
    Rows with fewer than k candidates return NaN. By default fit column
    scales on the same series, or pass an existing FeatureScale for a
    fixed-reference scaling diagnostic. Reference *indices* remain from
    this feature matrix when a scale is passed.
    """
    features = _feature_matrix(features)
    gap, k = index(gap), index(k)
    if gap < 0 or k < 1:
        raise ValueError("gap must be nonnegative and k must be positive")
    gap = max(1, gap)
    if scale is not None and (
        not isinstance(scale, FeatureScale)
        or scale.center.shape != (features.shape[1],)
        or scale.scale.shape != scale.center.shape
        or not np.isfinite(scale.center).all()
        or not np.isfinite(scale.scale).all()
        or np.any(scale.scale <= 0)
    ):
        raise ValueError("invalid FeatureScale for this feature matrix")
    n = len(features)
    scores = np.full(n, np.nan)
    if k >= n or gap >= n:
        return scores
    time = np.arange(n)
    eligible_count = np.maximum(0, time - gap + 1)
    eligible_count += np.maximum(0, n - time - gap)
    query_rows = time[eligible_count >= k]
    if not query_rows.size:
        return scores
    if np.all(features == features[0]):
        scores[query_rows] = 0.0
        return scores

    scale = fit_scale(features) if scale is None else scale
    with np.errstate(over="ignore", invalid="ignore"):
        standardized = (features - scale.center) / scale.scale
    if not np.isfinite(standardized).all():
        raise ValueError("scaled features are not finite")

    # A temporal exclusion can discard at most 2*exclusion - 1 indices.
    # Query by distance (eps=0) and expand only unresolved rows. Ties
    # between eligible rows do not change the mean of the first k distances.
    tree = cKDTree(standardized)
    limit = min(n, 2 * gap - 1 + k)
    for start in range(0, len(query_rows), _QUERY_BATCH):
        remaining = query_rows[start:start + _QUERY_BATCH]
        n_query = min(limit, max(16, k))
        while remaining.size:
            distances, neighbors = tree.query(standardized[remaining], k=n_query)
            eligible = (np.abs(neighbors - remaining[:, None]) >= gap) & (neighbors < n)
            order = np.cumsum(eligible, axis=1)
            resolved = order[:, -1] >= k
            first_k = eligible[resolved] & (order[resolved] <= k)
            scores[remaining[resolved]] = np.where(first_k, distances[resolved], 0.0).sum(axis=1) / k
            remaining = remaining[~resolved]
            if remaining.size and n_query == limit:
                raise ValueError("eligible distances exceed the numeric range of the matcher")
            n_query = min(limit, 2 * n_query)
    return scores
