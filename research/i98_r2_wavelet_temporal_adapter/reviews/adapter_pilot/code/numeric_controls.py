"""Guide-only numeric controls and fixed score fusions (no CLIP).  kNN profile spec identical to reviews/rejudge1/code/indep.py
(per-column median/MAD scaling, 3 nearest rows with |i-j|>=240, brute-force distances); fusions as in reviews/erratum1/code/replay_fusion.py."""
import numpy as np
from scipy.stats import rankdata


def scale_cols(F):
    med = np.median(F, 0)
    dev = np.abs(F - med)
    mad = 1.4826 * np.median(dev, 0)
    rms = np.sqrt(np.mean(dev ** 2, 0))
    tol = np.maximum(np.finfo(float).tiny, np.finfo(float).eps * np.abs(med))
    s = np.where(mad > tol, mad, np.where(rms > tol, rms, 1.0))
    return (F - med) / s


def knn_profile(F, gap=240, k=3):
    Z = scale_cols(F if F.ndim == 2 else F[:, None])
    sq = (Z ** 2).sum(1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * Z @ Z.T, 0.0)
    i = np.arange(len(Z))
    D2[np.abs(i[:, None] - i[None, :]) < gap] = np.inf
    return np.sqrt(np.partition(D2, k - 1, axis=1)[:, :k]).mean(1)


def rz(v):
    v = np.asarray(v, float)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826
    return (v - med) / (mad if mad > 1e-12 else (np.std(v) + 1e-12))


def pr(v):
    return rankdata(np.asarray(v, float), method="average") / len(v)


def fuse(kind, a, b):
    if kind == "RK":
        return (pr(a) + pr(b)) / 2
    if kind == "ZC5":
        return (np.clip(rz(a), -5, 5) + np.clip(rz(b), -5, 5)) / 2
    raise KeyError(kind)
