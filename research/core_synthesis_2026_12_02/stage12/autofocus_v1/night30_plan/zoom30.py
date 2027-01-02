"""Read W60 L4 residuals. Image rendering and frozen inference stay on the host."""
import numpy as np
from visual30 import array, check, vec

SETS = {"PAIR": (0, 2), "ODD": (0, 1, 2, 3), "EVEN": (0, 2, 4, 6)}
OFFSETS = (0, 1, 2, 3, 4, 6)


def geometry(n, center):
    check(type(center) is int and center >= 30 and center+36 <= n, "shared W60 domain")
    starts = center-30 + np.asarray(OFFSETS)
    ids = np.arange(center-4, center+5)
    columns = (ids[None, :] - starts[:, None]) // 4
    check(((columns >= 1) & (columns <= 13)).all(), "interior columns")
    return starts, ids, columns


def column_scores(tokens, white):
    def unit(x):
        x = array(x, (15, 15, 896)).astype(float, copy=False)
        length = np.linalg.norm(x, axis=-1, keepdims=True)
        check((length > 0).all(), "zero token")
        return x / length
    z = unit(tokens) - unit(white)
    diff = z[:, 1:-1] - (z[:, :-2] + z[:, 2:]) * .5
    return (diff*diff).sum(axis=(0, 2))


def choose(base, pool, center, scores):
    """scores[6,13] in OFFSETS order. pool=True excludes an old candidate."""
    x = vec(base)
    reject = array(pool, (len(x),), "b")
    _, pos, col = geometry(len(x), center)
    a = array(scores, (6, 13)).astype(float, copy=False)
    check((a >= 0).all(), "column energy")
    legal = ~reject[pos]
    ids = pos[legal]
    out = {}
    for name, offsets in SETS.items():
        rows = [OFFSETS.index(v) for v in offsets]
        c = col[rows][:, legal]
        if not len(ids):
            out[name] = dict(pick=-1, shift=-1, old=-1, strict=-1,
                             options=0, ties=0, cells=0, cell_size=0)
            continue
        v = a[rows]
        lo = (v[:, :, None] < v[:, None, :]).sum(axis=1)
        eq = (v[:, :, None] == v[:, None, :]).sum(axis=1)
        # Exactly (14 - descending midrank)/13 on 13 internal columns.
        q = np.take_along_axis((lo + (eq + 1)*.5) / 13, c-1, axis=1).min(0)

        def pick(y):
            return int(ids[np.lexsort((ids, -x[ids], -y))[0]])

        t = pick(q)
        ties = int((q == q.max()).sum())
        cells, inv, counts = np.unique(c.T, axis=0, return_inverse=True, return_counts=True)
        size = int(counts[inv.ravel()[ids == t][0]])
        out[name] = dict(pick=t, old=pick(np.zeros_like(q)),
                         shift=pick(np.roll(q, len(ids)//2)),
                         strict=t if len(ids) > 1 and ties == 1 and q.max() >= .75 else -1,
                         options=len(ids), ties=ties, cells=len(cells), cell_size=size)
    return out
