"""Unsupervised W60 stroke-profile comparisons, with no file or model access."""

from operator import index

import numpy as np


_OFFSETS = np.arange(-2, 3)
_JITTER = np.arange(-1, 2)


def _shape(w):
    # Rescale first to avoid overflow when subtracting large finite values.
    scale = np.max(np.abs(w), axis=-1, keepdims=True)
    x = w / np.where(scale > 0, scale, 1.)
    x -= np.median(x, axis=-1, keepdims=True)
    mass = np.abs(x).sum(axis=-1, keepdims=True)
    return x / np.where(mass > 0, mass, 1.)


def _reference_windows(dual, ids, j):
    """Return the aligned and displaced windows on identical reference IDs."""
    centers = np.array([j, (j + 7 * 4) % 60])
    shifts = np.clip(centers[:, None] + _JITTER, 0, 59)
    cols = np.clip(shifts[..., None] + _OFFSETS, 0, 59)
    # [layer, reference, arm, jitter, sample]; no wrapping of local windows.
    return dual[ids[..., None, None, None], cols].astype(np.float64, copy=False)


def scores(dual, ref4, ref12, st, points) -> dict[str, np.ndarray]:
    """Score absolute centers in input order. Zero denotes no anomaly evidence."""
    dual, ref4, ref12, st = map(np.asarray, (dual, ref4, ref12, st))
    if st.ndim != 1 or (st.size and st.dtype.kind not in 'iu'):
        raise ValueError('expected integer W60 starts')
    n = len(st)
    if dual.shape != (n, 60) or ref4.shape != (n, 15, 8) or ref12.shape != ref4.shape:
        raise ValueError('expected dual[N,60] and two reference arrays [N,15,8]')
    starts = st.astype(np.int64, copy=False)
    if np.any(starts < 0) or np.any(starts[1:] <= starts[:-1]):
        raise ValueError('expected strictly increasing nonnegative W60 starts')

    out = {name: np.zeros(len(points)) for name in ('MOTIF', 'REVERSE', 'EDGE')}
    for k, point in enumerate(points):
        p = index(point)
        # First covering view, including the overlap with a non-grid final view.
        i = np.searchsorted(starts, p - 59)
        if i == n or p < starts[i]:
            continue
        j = p - int(starts[i])
        row = dual[i].astype(np.float64, copy=False)
        near = np.abs(np.arange(60) - j)
        flank = row[(near >= 3) & (near <= 8)]
        if np.isfinite(row[j]) and np.isfinite(flank).all():
            with np.errstate(over='ignore'):
                edge = row[j] - np.median(flank)
            if np.isfinite(edge):
                out['EDGE'][k] = max(0., edge)

        query = row[np.clip(j + _OFFSETS, 0, 59)]
        if not np.isfinite(query).all():
            continue
        # Validate before using any ID as an index, especially -1 sentinels.
        ids = np.stack((ref4[i, j // 4], ref12[i, j // 4]))
        if ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids >= n):
            continue
        if any(np.unique(layer).size != 8 for layer in ids):
            continue
        if np.any(np.abs(starts[ids] - starts[i]) < 60):
            continue
        refs = _reference_windows(dual, ids, j)
        if not np.isfinite(refs).all():
            continue
        distance = .5 * np.abs(_shape(refs) - _shape(query)).sum(axis=-1)
        best = distance.min(axis=-1)  # one coherent shift per reference and arm
        out['MOTIF'][k], out['REVERSE'][k] = np.median(best, axis=1).mean(axis=0)
    return out
