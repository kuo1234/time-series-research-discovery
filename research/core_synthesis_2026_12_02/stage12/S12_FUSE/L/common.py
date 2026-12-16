"""Fixed S12-FUSE L selection, event matching and group bootstrap."""
import math

import numpy as np


def select(s, w):
    m = np.lib.stride_tricks.sliding_window_view(s, w)[::60].mean(axis=1)
    starts = np.arange(len(m))*60
    k = math.ceil(len(m)*.01)
    keep = []
    for i in np.lexsort((starts, -m)):
        if all(abs(starts[i]-z) >= (w+1)//2 for z in keep):
            keep.append(int(starts[i]))
            if len(keep) == k:
                return keep
    raise ValueError('Budget not filled')


def overlap(starts, w, events):
    edges = np.asarray(events).reshape(-1, 2)
    st = np.asarray(starts)[:, None]
    return (st < edges[:, 1]) & (st+w > edges[:, 0])


def bs(g):
    r = np.random.default_rng(202712161000)
    dist = g[r.integers(len(g), size=(10000, len(g)))].mean(axis=1)
    return np.array([g.mean(), *np.quantile(dist, [.025, .975])])
