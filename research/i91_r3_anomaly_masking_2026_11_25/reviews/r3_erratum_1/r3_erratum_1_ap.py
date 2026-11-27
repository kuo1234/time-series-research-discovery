"""R3 Reviewer erratum 1 -- evaluator helpers (append-only; the sealed code/r3_metrics.py is NOT modified).

Pure functions on score vectors.  No model, no encoder, no new data.

ap_old_replay : verbatim copy of the sealed code/r3_metrics.py ap() (positives concatenated before negatives,
                stable mergesort => cross-label ties are broken in favour of the positives).
ap_sklearn    : sklearn.metrics.average_precision_score on (y, s) -- the standard threshold-based AP.
ap_tiegroup   : independent implementation by threshold (distinct-score) groups, no sklearn.
tie_stats     : counts of score groups that contain BOTH a positive and a negative.
er_half       : verbatim copy of the sealed ER (half credit for ties with the maximum).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def _split(vec, span, neg):
    pos = np.asarray(vec[span[0]:span[1]], float)
    negv = np.asarray(vec[neg], float)
    return pos, negv


def ap_old_replay(vec, span, neg):
    pos = vec[span[0]:span[1]]
    s = np.concatenate([pos, vec[neg]])
    y = np.concatenate([np.ones(len(pos)), np.zeros(int(neg.sum()))])
    o = np.argsort(-s, kind="mergesort")
    y = y[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def ap_sklearn(vec, span, neg):
    pos, negv = _split(vec, span, neg)
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(negv))])
    s = np.concatenate([pos, negv])
    return float(average_precision_score(y, s))


def ap_scores_tiegroup(pos, negv):
    """AP = sum_k (R_k - R_{k-1}) P_k over DISTINCT score thresholds k (descending)."""
    pos = np.asarray(pos, float)
    negv = np.asarray(negv, float)
    P = len(pos)
    u = np.unique(np.concatenate([pos, negv]))[::-1]          # distinct scores, descending
    # counts of positives / negatives at each distinct score
    cp = np.array([(pos == v).sum() for v in u]) if len(u) < 64 else np.bincount(np.searchsorted(-u, -pos), minlength=len(u))
    cn = np.array([(negv == v).sum() for v in u]) if len(u) < 64 else np.bincount(np.searchsorted(-u, -negv), minlength=len(u))
    tp = np.cumsum(cp)
    fp = np.cumsum(cn)
    prec = tp / (tp + fp)
    return float((cp / P * prec).sum())


def ap_tiegroup(vec, span, neg):
    pos, negv = _split(vec, span, neg)
    return ap_scores_tiegroup(pos, negv)


def tie_stats(vec, span, neg):
    """Cross-label tie groups: distinct score values held by >=1 positive AND >=1 negative."""
    pos, negv = _split(vec, span, neg)
    up, un = np.unique(pos), np.unique(negv)
    common = np.intersect1d(up, un)
    n_groups = int(len(common))
    pos_in = int(np.isin(pos, common).sum()) if n_groups else 0
    neg_in = int(np.isin(negv, common).sum()) if n_groups else 0
    all_tied = bool(len(np.unique(np.concatenate([pos, negv]))) == 1)
    return {"n_pos": int(len(pos)), "n_neg": int(len(negv)), "cross_groups": n_groups,
            "pos_in_cross": pos_in, "neg_in_cross": neg_in, "all_tied": all_tied}


def er_half(vec, span, neg):
    mx = vec[max(0, span[0] - 8):span[1] + 8].max()
    v = vec[neg]
    return float((v < mx).mean() + 0.5 * (v == mx).mean())
