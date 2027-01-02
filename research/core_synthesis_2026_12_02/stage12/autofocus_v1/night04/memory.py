"""Training-free W60 proposals from frozen CLIP column embeddings only."""

import numpy as np


_LAYERS = ('L4', 'L8', 'L12')
_BANK = 48
_BATCH = 256


def _unit(x):
    # Vertical averaging does not preserve the patch tokens' unit norm.
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def _rarity(st, column):
    """Nearest non-overlapping window at the same patch column."""
    n = len(st)
    order = np.argsort(st, kind='stable')
    ref = order[np.linspace(0, n - 1, min(n, _BANK), dtype=int)]
    bank = [_unit(column[key][ref]).transpose(1, 2, 0) for key in _LAYERS]
    mem = np.empty((n, 15), dtype=np.float32)
    l4 = np.empty_like(mem)
    for start in range(0, n, _BATCH):
        rows = slice(start, start + _BATCH)
        overlap = np.abs(st[rows, None] - st[ref]) < 60
        joint = None
        for key, refs in zip(_LAYERS, bank):
            query = _unit(column[key][rows]).transpose(1, 0, 2)
            sim = query @ refs  # (15, batch, bank)
            if key == 'L4':
                sim[:, overlap] = -np.inf
                l4[rows] = 1 - sim.max(axis=2).T.clip(-1, 1)
                joint = sim
            else:
                joint += sim
        # All layers must match the SAME reference, not three unrelated ones.
        mem[rows] = 1 - (joint.max(axis=2).T / 3).clip(-1, 1)
        missing = overlap.all(axis=1)
        mem[rows][missing] = l4[rows][missing] = -1  # below any observed rarity
    return mem, l4


def _centers(left, ok):
    # Four samples centered at left + 1.5. Modulo is for the HALF wrap.
    points = (left[..., None] + np.array([1, 2, 0, 3])) % len(ok)
    valid = ok[points]
    take = valid.argmax(axis=-1)
    centers = np.take_along_axis(points, take[..., None], axis=-1)[..., 0]
    return centers, valid.any(axis=-1)


def _pick(scores, candidates, legal):
    centers, valid = candidates
    # Keep the strongest observation of each point across overlapping windows.
    best = np.full(legal[-1] + 1, -np.inf, dtype=np.float32)
    np.maximum.at(best, centers[valid], scores[valid])
    out = []
    for _ in range(2):
        if not len(legal):
            break
        # legal is ascending: ties (including uncovered fallback) go earlier.
        p = int(legal[best[legal].argmax()])
        out.append(p)
        legal = legal[legal // 60 != p // 60]
    return out


def propose(st, column, ok):
    """Return MEM, half-series misalignment control, and L4-only centers."""
    st = np.asarray(st, dtype=np.int64)
    ok = np.asarray(ok, dtype=bool)
    if st.ndim != 1 or ok.ndim != 1 or np.any((st < 0) | (st > len(ok) - 60)):
        raise ValueError('expected W60 starts inside the one-dimensional mask')
    if any(column[key].shape != (len(st), 15, 896) for key in _LAYERS):
        raise ValueError('expected (N, 15, 896) column arrays')
    legal = np.flatnonzero(ok)
    if not len(legal):
        return {'MEM': [], 'HALF': [], 'L4': []}

    mem, l4 = _rarity(st, column)
    left = st[:, None] + 4 * np.arange(15)
    aligned = _centers(left, ok)
    shifted = _centers(left + len(ok) // 2, ok)
    return {'MEM': _pick(mem, aligned, legal),
            'HALF': _pick(mem, shifted, legal),
            'L4': _pick(l4, aligned, legal)}
