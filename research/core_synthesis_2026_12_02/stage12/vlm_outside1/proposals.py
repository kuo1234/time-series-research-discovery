"""Blind RAW and AGREE proposals from three frozen visual readouts."""
import numpy as np
from scipy.stats import rankdata
from localize import maxima
from pilot import select


def nominate(d, w60, layer4, boxes):
    """Use the supplied half-open Bi intervals. No access to series, labels or replies."""
    n = len(d)
    peaks = set()
    for curve in (d, w60, layer4):
        if n < 240 or curve.shape != (n,) or not np.isfinite(curve).all():
            raise ValueError("invalid visual readout")
        if np.ptp(curve) > 0:
            peaks.update(maxima(curve, 0, n))
    blocked = np.zeros(n, dtype=bool)
    end = 0
    for a, b in boxes:
        if not end <= a < b <= n:
            raise ValueError("invalid or overlapping Bi intervals")
        blocked[max(0, a-2):min(n, b+2)] = True
        end = b
    legal = [p for p in peaks if 2 <= p % 60 <= 57 and p+2 < n and not blocked[p]]
    agree = np.minimum(rankdata(w60), rankdata(layer4))
    pool = {}
    for name, score in (("RAW", d), ("AGREE", agree)):
        winners = {}
        for p in sorted(legal, key=lambda i: (-float(score[i]), i)):
            winners.setdefault(p//60, p)
            if len(winners) == 4:
                break
        pool[name] = list(winners.values())
    return select(pool, n, boxes)
