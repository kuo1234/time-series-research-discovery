"""NIGHT09 event accounting; positions are zero-based, boxes half-open."""
import numpy as np


def _centers(values, n):
    if not isinstance(values, (list, tuple, np.ndarray)) or (
        isinstance(values, np.ndarray) and (values.ndim != 1 or values.dtype.kind not in 'iu')
    ):
        raise ValueError('expected a vector of integer centers')
    if any(not isinstance(c, (int, np.integer)) or isinstance(c, bool)
           or not 0 <= int(c) < n for c in values):
        raise ValueError('invalid center')
    p = np.asarray(values, dtype=np.intp)
    if len(set(p)) != len(p):
        raise ValueError('duplicate center')
    return p


def score(y, boxes, reference, current):
    """Count current hits and gross ID changes from reference (see EVENTS.md)."""
    y = np.asarray(y)
    if y.ndim != 1 or y.dtype.kind not in 'buif' or not np.all((y == 0) | (y == 1)):
        raise ValueError('expected binary 1D labels')
    n = len(y)
    ref, cur = _centers(reference, n), _centers(current, n)
    if isinstance(boxes, (tuple, list)) and not boxes:
        boxes = np.empty((0, 2), int)
    b = np.asarray(boxes)
    if b.ndim != 2 or b.shape[1] != 2 or b.dtype.kind not in 'iu':
        raise ValueError('expected integer [M, 2] boxes')
    left, right = b.T
    if np.any(left < 0) or np.any(left >= right) or np.any(right > n):
        raise ValueError('invalid half-open box')

    # ID zero is normal. A box touching even one point excludes the entire run.
    edges = np.diff(y.astype(np.int8), prepend=np.int8(0), append=np.int8(0))
    lengths = np.flatnonzero(edges < 0) - np.flatnonzero(edges > 0)
    ids = (edges[:-1] > 0).cumsum()
    ids[y == 0] = 0
    depth = np.zeros(n + 1, dtype=np.intp)
    np.add.at(depth, left, 1)
    np.add.at(depth, right, -1)
    depth.cumsum(out=depth)

    def hits(points):
        seen = np.zeros(len(lengths) + 1, bool)
        seen[ids[points]] = True
        return seen[1:]

    touched, old, now = hits(depth[:-1] > 0), hits(ref), hits(cur)
    lost, gained = old & ~now, now & ~old
    lo, hi = np.maximum(0, cur - 2), np.minimum(n, cur + 3)
    prefix = np.empty(n + 1, dtype=np.intp)
    prefix[0] = 0
    np.cumsum(y == 0, out=prefix[1:])
    normals = prefix[hi] - prefix[lo]
    normal = int(np.count_nonzero(ids[cur] == 0))
    out = dict(sent=len(cur), normal=normal, normal5=int(normals.sum()),
               empty=int(np.count_nonzero(normals == hi - lo)),
               repeat=len(cur) - normal - int(now.sum()), extension=int((now & touched).sum()))
    for name, group in [('short', lengths <= 60), ('single', lengths == 1), ('long', lengths >= 61)]:
        for prefix, eligible in [('', group & ~touched), ('all_', group)]:
            for change, mask in [('', now), ('lost_', lost), ('gain_', gained)]:
                out[prefix + change + name] = int(np.count_nonzero(eligible & mask))
            assert out[prefix + name] + out[prefix + 'lost_' + name] == (
                np.count_nonzero(eligible & old) + out[prefix + 'gain_' + name])
    assert out['sent'] == sum(out[k] for k in ('normal', 'repeat', 'extension', 'short', 'long'))
    assert out['all_short'] + out['all_long'] == out['short'] + out['long'] + out['extension']
    assert out['empty'] <= normal <= out['normal5'] <= 5 * len(cur)
    return out
