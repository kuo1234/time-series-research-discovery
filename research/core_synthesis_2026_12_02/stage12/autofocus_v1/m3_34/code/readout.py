"""Sealed read-out: maps -> curve, focus value, focus-weighted fusion. No label is read here."""
from pathlib import Path
import numpy as np


def columns(g, w, nr=4):
    """[n,225] -> [n,w]: mean of the top 4 of 15 rows per column, linear interpolation between column centres"""
    v = np.sort(np.asarray(g, float).reshape(-1, 15, 15), 1)[:, -nr:].mean(1); c = (np.arange(w) + .5) * 15 / w - .5; i = np.clip(np.floor(c).astype(int), 0, 13); t = np.clip(c - i, 0, 1)
    return v[:, i] * (1 - t) + v[:, i + 1] * t


def stitch(v, st, T, w):
    o, c = np.zeros(T), np.zeros(T)
    for x, s in zip(v, st):
        if np.isnan(x).any(): continue
        o[s:s + w] += x; c[s:s + w] += 1
    assert (c > 0).all(), "uncovered points"; return o / c


def curve(root, f, w, key="x30", keep=None):
    z = np.load(Path(root) / str(w) / (f + ".npz")); T, st, g = int(z["T"]), z["st"], z[key]
    if keep:                                                    # replay of a sparser stride: every keep-th window, always the last
        k = np.zeros(len(st), bool); k[::keep] = True; k[-1] = True; st, g = st[k], g[k]
    return stitch(columns(g, w), st, T, w)


def mx(s): s = np.maximum(s - np.median(s), 0); return s / (s.max() + 1e-12)
def focus(s): m = np.median(s); k = max(5, len(s) // 100); return min(20., (np.sort(s)[-k:].mean() - m) / max(np.quantile(s, .9) - np.quantile(s, .1), .005))
def weight(F, p=3): w = np.asarray(F, float) ** p; return w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
def fuse(cs, p=3): w = weight([focus(c) for c in cs], p); return sum(a * mx(c) for a, c in zip(w, cs))
