"""Offline segment experts. Only aligned, white-referenced visual columns enter."""
import math

import numpy as np

ARMS = ('JOINT', 'FREE', 'PULSE', 'STATE', 'ORDER', 'NO_PULSE',
        'NO_STATE', 'NO_ORDER', 'SHIFT_ORDER', 'MAX')
NAMES = ('PULSE', 'STATE', 'ORDER')


def check(ok, why):
    if not ok:
        raise ValueError(why)


def columns(value, shape):
    v = np.asarray(value)
    check(v.shape == shape and v.dtype.kind == 'f'
          and np.isfinite(v).all() and (v >= 0).all(), 'G21 shape or values')
    return v.astype(np.float64, copy=False)


def upper_tail(raw):
    # Inclusive ties. A constant or nonpositive channel never creates an event.
    return (len(raw) - np.searchsorted(np.sort(raw), raw)) / len(raw)


def order_surprise(features):
    """Held-out frame counts. Are common replies missing after a familiar pair?"""
    g = len(features)
    out = np.zeros((g, 15))
    if g < 2:
        return out.ravel()
    directions = np.random.Generator(np.random.PCG64(3301)).standard_normal((30, 12))
    signs = features @ directions > 0
    # Four independent codebooks; no vote across images or files.
    for block in range(4):
        s = signs[:, :, block*3:block*3+3].astype(np.int64) @ np.array([1, 2, 4])
        past = 8*s[:, :-2] + s[:, 1:-1]
        reply = s[:, 2:]
        def other(a, levels):
            total = np.bincount(a.ravel(), minlength=levels)[a]
            own = (a[:, :, None] == a[:, None, :]).sum(axis=2)
            return total - own
        ab = other(past, 64)
        c = other(reply, 8)
        abc = other(8*past+reply, 512)
        ratio = ((ab+8.) * (c+1.)) / (((g-1)*13+8.) * (abc+1.))
        out[:, 2:] += np.where(ab >= 4, np.maximum(0., np.log(ratio)), 0.) / 4
    return out.ravel()


def proposals(frames):
    """Return edges (type, length, vector of log potentials by start)."""
    g = len(frames)
    if not g:
        return []
    x = frames - np.median(frames, axis=0)
    if g == 1:  # Single-frame geometry has no cross-frame reference.
        x = frames - np.median(frames, axis=1, keepdims=True)
    x = x.reshape(-1, 30)
    m = len(x)
    scale = np.median(np.linalg.norm(x, axis=1))
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + max(scale, 1e-12))
    pulse = np.zeros(m)
    left, right = x[1:-1]-x[:-2], x[1:-1]-x[2:]
    pulse[1:-1] = np.maximum(0., (left*right).sum(axis=1))
    raw = [(0, 1, pulse), (2, 1, order_surprise(x.reshape(g, 15, 30)))]
    # A sustained state competes as ONE interval, including its quiet interior.
    prefix = np.vstack((np.zeros(30), np.cumsum(x, axis=0)))
    length = 2
    while length <= m//2:
        inside = prefix[length:]-prefix[:-length]
        delta = inside/length - (prefix[-1]-inside)/(m-length)
        raw.append((1, length, np.linalg.norm(delta, axis=1)))
        length *= 2
    edges = []
    for kind, length, value in raw:
        tail = upper_tail(value)
        choices = len(raw)-2 if kind == 1 else 1
        # Occurrence penalty is shared across durations within each expert.
        logw = -2*np.log(tail) - math.log(16*3*choices*length)
        edges.append((kind, length, np.where((value > 1e-12) & (tail < 1.), logw, -np.inf)))
    return edges


def decode(m, edges, arm='JOINT', *, on_edge=None):
    """Background step has weight 1. Sum over every nonoverlapping tiling."""
    check(arm in ARMS, 'arm')
    enabled = [(k, d, np.roll(w, (len(w)//30)*15) if arm == 'SHIFT_ORDER' and k == 2 else w)
               for k, d, w in edges if arm != 'NO_'+NAMES[k]
               and (arm not in NAMES or arm == NAMES[k])]
    occ = np.zeros((3, m))
    if not enabled:
        return occ
    a = np.zeros(m+1)
    b = np.zeros(m+1)
    if arm not in ('FREE', 'MAX'):
        for j in range(1, m+1):
            v = a[j-1]
            for _, d, w in enabled:
                if j >= d:
                    v = np.logaddexp(v, a[j-d]+w[j-d])
            a[j] = v
        for i in reversed(range(m)):
            v = b[i+1]
            for _, d, w in enabled:
                if i+d <= m:
                    v = np.logaddexp(v, b[i+d]+w[i])
            b[i] = v
        check(np.isclose(a[m], b[0], atol=1e-9, rtol=1e-11), 'partition mismatch')
    for k, d, w in enabled:
        if arm == 'MAX':
            # Max independent edge score covering each cell, sliding max by doubling.
            v = np.pad(-np.logaddexp(0., -w), (d-1, d-1), constant_values=-np.inf)
            j = 1
            while j < d:
                v = np.maximum(v[j:], v[:-j])
                j *= 2
            occ[k] = np.maximum(occ[k], np.exp(v))
            continue
        if arm == 'FREE':
            mass = np.logaddexp(0., w)  # negative log probability of no hit
        else:
            mass = np.exp(a[:-d] + w + b[d:] - a[m])
            if on_edge is not None:
                on_edge(k, d, mass)
        # Exact zero outside supported intervals, no prefix subtraction residue.
        v = np.pad(mass, (d-1, d-1))
        j = 1
        while j < d:
            v = v[j:] + v[:-j]
            j *= 2
        occ[k] += v
    if arm == 'FREE':
        return -np.expm1(-np.maximum(0., occ))
    if arm != 'MAX':
        check(occ.min() >= -1e-8 and occ.sum(0).max() <= 1+1e-8, 'occupancy')
    return np.clip(occ, 0., 1.)
