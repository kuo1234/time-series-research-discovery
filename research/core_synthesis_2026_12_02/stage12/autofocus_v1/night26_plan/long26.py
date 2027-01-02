"""Evaluation only. Output private event rows. Publish safe aggregates only."""
import numpy as np

from eval26 import LENGTHS, classify, event_bins, truth
from visual26 import intervals, order, vector


def bands(base, labels, code="floor"):
    """Yield private event summaries and top-list accounting for a single file."""
    x = vector(base)
    y = truth(labels, len(x))
    ab, length_bins = event_bins(y)
    f, _, top = classify(x, y, code)
    place = np.empty(len(x), dtype=np.int64)
    place[order(x, code.startswith("late"))] = 1 + np.arange(len(x))
    pos = np.flatnonzero(y)
    p = np.arange(len(x))
    d1 = p - np.maximum.accumulate(np.where(y, p, -len(x)))
    d2 = np.minimum.accumulate(np.where(y, p, 2*len(x))[::-1])[::-1] - p
    far = np.minimum(d1, d2) > 60
    neg = np.sort(x[~y])
    remote = np.sort(x[far])
    k = int(top.sum())
    cutoff = x[top].min() if k else None
    rows = []
    for (a, b), band in zip(ab, length_bins):
        v = x[a:b]
        h = int(top[a:b].sum())
        peak = v.max()
        higher = len(neg) - np.searchsorted(neg, peak, "right")
        equal = np.searchsorted(neg, peak, "right") - np.searchsorted(neg, peak)
        distant = len(remote) - np.searchsorted(remote, peak, "right")
        rows.append(dict(band=LENGTHS[band], length=int(b-a), selected=h,
                         best_rank=int(place[a:b].min()),
                         left_hits=int(top[a:a+30].sum()) if b-a >= 61 else None,
                         right_hits=int(top[b-30:b].sum()) if b-a >= 61 else None,
                         interior_points=int(top[a+30:b-30].sum()) if b-a >= 61 else None,
                         missed=int(not h), partial=int(0 < h < b-a),
                         cutoff_tie=int(not h and k > 0 and peak == cutoff),
                         coverage=h/(b-a), normals_above=int(higher), normals_tied=int(equal),
                         far_above=int(distant), near_above=int(higher-distant),
                         interior_hit=int(top[a+30:b-30].any()) if b-a >= 61 else None,
                         selected_runs=len(intervals(top[a:b]))))
    masks = {"inside": f == 2, "competitor": f == 3, "other_normal": top & ~y & (f < 0)}
    counts = {key: int(m.sum()) for key, m in masks.items()}
    empty_runs = sum(not y[a:b].any() for a, b in intervals(top))
    counts.update(n=len(x), k=k, positives=len(pos), selected_true=int((top & y).sum()),
                  empty_runs=empty_runs, far_normals=int(far.sum()),
                  far_selected=int((top & far).sum()), top_runs=len(intervals(top)),
                  long_file=int(len(x) >= 50000))
    if sum(counts[key] for key in masks) + counts["selected_true"] != k:
        raise RuntimeError("point ledger")
    return rows, counts


def remote_control(base, labels, code="floor"):
    """Pre-fixed extreme demotion sensitivity, not a detector or a new test series."""
    from eval26 import edit
    x = vector(base)
    y = truth(labels, len(x))
    f, o, _ = classify(x, y, code)
    near = np.zeros(len(x), bool)
    for a, b in intervals(y):
        near[max(0, a-60):b+60] = True
    for tag, eligible in (("D_near", near), ("D_far", ~near)):
        z = np.where(eligible, f, -1)
        yield tag, edit(x, z, o, 8)


def competitor_count(total, above, draw):
    """Expected exceedances and P(none) after sampling without replacement."""
    from math import lgamma, exp
    if not all(isinstance(z, (int, np.integer)) for z in (total, above, draw)):
        raise ValueError("integer counts")
    if not (0 <= above <= total and 0 <= draw <= total):
        raise ValueError("population")
    if draw == 0:
        return 0., 1.
    if total - above < draw:
        return above*draw/total, 0.
    def logchoose(n):
        return lgamma(n+1)-lgamma(draw+1)-lgamma(n-draw+1)
    return above*draw/total, min(1., exp(logchoose(total-above)-logchoose(total)))
