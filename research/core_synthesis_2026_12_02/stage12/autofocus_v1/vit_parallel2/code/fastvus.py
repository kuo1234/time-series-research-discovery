"""Exact, fast VUS-PR: same numbers as TSB_AD RangeAUC_volume_opt, using bin counts instead of a loop over thresholds."""
import numpy as np
from TSB_AD.evaluation.basic_metrics import basic_metricor


def vus_pr(score, y, w, thre=250):
    m = basic_metricor()
    y = np.asarray(y).astype(float)
    s = np.asarray(score, float)
    n = len(s)
    P = y.sum()
    seq = m.range_convers_new(y)
    l = m.new_sequence(y, seq, w)
    srt = -np.sort(-s)
    thr = srt[np.linspace(0, n - 1, thre).astype(int)]          # non-increasing
    # bin of a value v = first k with v >= thr[k]
    bin_of = lambda v: np.searchsorted(-thr, -v, side="left")
    npred = np.searchsorted(-srt, -thr, side="right").astype(float)
    pos = np.concatenate([np.arange(a, b + 1) for a, b in l])
    b = bin_of(s[pos])
    inseq = np.zeros(n, bool)
    for a, c in seq:
        inseq[a:c + 1] = True
    inq = inseq[pos]
    base = np.cumsum(np.bincount(b[inq], minlength=thre + 1)[:thre].astype(float))
    nseq = float(inq.sum())
    ap = 0.0
    pb, bb = pos[~inq], b[~inq]
    for win in range(w + 1):
        ext = m.sequencing(y, seq, win)
        L = m.new_sequence(ext, seq, win)
        soft = np.cumsum(np.bincount(bb, weights=ext[pb], minlength=thre + 1)[:thre])
        tp = base + soft
        nl = nseq + soft
        first = np.array([bin_of(s[a:c + 1].max()) for a, c in L])
        ex = np.cumsum(np.bincount(first, minlength=thre + 1)[:thre]) / len(L)
        pn = (P + nl) / 2
        rec = np.minimum(tp / pn, 1) * ex
        prec = tp / npred
        ap += np.dot(np.diff(np.r_[0.0, rec]), prec)
    return ap / (w + 1)
