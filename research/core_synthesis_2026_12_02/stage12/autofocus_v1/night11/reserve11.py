"""Per-file CPU12-inspired contrast. No batch voting or shared quota."""
import numpy as np
from pool11 import locate


def reserve(x, old, pool, bi_peaks):
    locked = old['L6'] + old['S6']
    result = dict(neighbor=locked, fill=locked)
    if old['L6'] or not pool:
        return result
    order = sorted(pool, key=lambda p: -p['area'])
    result['fill'] = [order[0]['center']] + locked
    anchors = list(bi_peaks) + locked
    if not anchors:
        return result
    maps = np.stack([locate._strength(x[k]) for k in ('c','c2','deep')])
    for p in order:
        c = p['center']
        for a in anchors:
            if not 61 <= abs(c-a) <= 240:
                continue
            i,j = sorted((a,c))
            roi = maps[:, i:j+1]
            # A three-sample gap between two sustained shoulders, local to this pair.
            v = roi.mean(axis=0)
            t = int(np.argmin(np.convolve(v[15:-15], np.ones(3), 'valid'))) + 16
            shoulder = np.minimum(roi[:,t-16:t-1].mean(1),roi[:,t+2:t+17].mean(1))
            gap = roi[:,t-1:t+2].mean(1)
            if np.all(shoulder >= 2) and np.all(gap <= .45*shoulder) and (v >= 2).mean() >= .82:
                result['neighbor'] = [c] + locked
                return result
    return result
