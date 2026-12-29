"""Small GPU-output to CPU readout references. No PyTorch dependency or model weights."""
import numpy as np
from path24 import matrix, need


def direction(tokens, white):
    """One image: unit L4 patch [row,col,feature], fixed 8 directions per row."""
    x, w = (np.asarray(a, dtype=float) for a in (tokens, white))
    need(x.shape == w.shape == (15, 15, 896), "shape")
    for u in (x, w):
        need(np.all(np.abs(np.linalg.norm(u, axis=-1)-1) < 1e-4), "unit patch")
    rng = np.random.default_rng(2408)
    proj = (2*rng.integers(0, 2, size=(896, 8))-1)/np.sqrt(896.)
    return ((x-w) @ proj).transpose(1, 0, 2).reshape(15, 120)


def cover(axis, start, n):
    """axis[obs] holds the original sample coordinates contributing to that observation."""
    need(n > 0 and len(axis) > 0, "observations")
    a = np.zeros((len(axis), n))
    for row, coords in enumerate(axis):
        c = np.asarray(coords)
        need(c.ndim == 1 and c.dtype.kind == "i" and len(c) > 0
             and np.all((c >= start) & (c < start+n)) and len(np.unique(c)) == len(c),
             "unclipped integer coordinates")
        a[row, c-start] = 1./len(c)
    return a


def inverse(a, y, steps=600, sparse=.04, level=.01, tv=.08):
    """Reference PDHG for Huber(delta=.1) sum plus nonnegative sparse and TV parts."""
    a = matrix(a)
    y = np.asarray(y, dtype=float)
    m, n = a.shape
    need((a >= 0).all() and np.allclose(a.sum(1), 1., rtol=0, atol=1e-12)
         and y.shape == (m,) and np.all((y >= 0) & (y <= 1)) and n >= 2
         and type(steps) is int and steps > 0 and min(sparse, level, tv) >= 0, "solver")
    tau = .95/np.sqrt(2*np.max(a.sum(0))+4)
    u, v = np.zeros(m), np.zeros(n-1)
    s, b = np.zeros(n), np.zeros(n)
    sb, bb = s.copy(), b.copy()
    for _ in range(steps):
        u = np.clip((u + tau*(a @ (sb+bb)-y))/(1+tau), -.1, .1)
        v = np.clip(v + tau*np.diff(bb), -tv, tv)
        g = a.T @ u
        new_s = np.maximum(0., s-tau*(g+sparse))
        new_b = np.maximum(0., b-tau*(g+level+np.r_[-v[0], -np.diff(v), v[-1]]))
        sb, bb = 2*new_s-s, 2*new_b-b
        s, b = new_s, new_b
    return s, b
