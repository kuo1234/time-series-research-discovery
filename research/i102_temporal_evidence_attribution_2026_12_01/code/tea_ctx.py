"""tea_ctx.py -- Phase 2 (exploratory, label-free): cross-window context identification and readout probe.

Idea tested (DEVIATIONS.md D2): if the score of view i at time t is  v_i(t) = a(t) + g_i(t)  with a(t) shared by every view
covering t (local evidence) and g_i(t) a context term carried by OTHER content of view i, then within-t differences
v_i(t) - mean_j v_j(t) depend only on g.  We model g_i(t) = beta * load_i(t), where load_i(t) is a kernel-weighted mass of
context-free 'hot' evidence elsewhere in view i (TILE_P robust-z excess, |p'-p| > margin).  beta, the kernel scale and the
margin are fitted by least squares on the within-t differences only, on unlabeled series of the other bases (LOBO).
The corrected readout is stitch(v_i - beta * load_i).  No label is read by the fit or by the score.

Algebraically the stitched correction is LMP(t) - beta * (coverage-weighted kernel * hot)(t): a centre-surround subtraction of
a context-free branch, i.e. a structured score fusion.  The report states it as such.
"""
import numpy as np

STARTS = np.arange(0, 1201, 60)
WIN, T = 240, 1440
Z0 = 3.0


def robust_z(v):
    v = np.asarray(v, float)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826
    return (v - med) / (mad if mad > 1e-12 else (np.std(v) + 1e-12))


def stitch(v):
    out, cnt = np.zeros(T), np.zeros(T)
    for i, s in enumerate(STARTS):
        out[s:s + WIN] += v[i]
        cnt[s:s + WIN] += 1
    return out / cnt


def hot_of(tile_stitched):
    return np.maximum(robust_z(tile_stitched) - Z0, 0.0)


def kernel_matrix(lam, margin):
    d = np.abs(np.arange(WIN)[:, None] - np.arange(WIN)[None, :])
    K = np.exp(-d / lam)
    K[d <= margin] = 0.0
    return K


def loads(hot, K):
    """[21,240]: load_i(p) = sum_p' K[p,p'] hot(s_i + p')"""
    H = np.stack([hot[s:s + WIN] for s in STARTS])
    return H @ K.T


def centred(v):
    """within-time centring over covering views, returned per view: v_i(t) - mean_j v_j(t)"""
    m = stitch(v)
    return np.stack([v[i] - m[s:s + WIN] for i, s in enumerate(STARTS)])


def fit(series, lam_grid=(30, 60, 120, 240), margin_grid=(8, 16, 32)):
    """series: list of (v [21,240] scale-normalised, hot [T]).  Returns dict(beta, lam, margin, sse, r2)."""
    best = None
    rc = [centred(v) for v, _ in series]
    tot = sum(float((r ** 2).sum()) for r in rc)
    for lam in lam_grid:
        for mg in margin_grid:
            K = kernel_matrix(lam, mg)
            xc = [centred(loads(h, K)) for _, h in series]
            sxx = sum(float((x ** 2).sum()) for x in xc)
            if sxx <= 0:
                continue
            beta = sum(float((x * r).sum()) for x, r in zip(xc, rc)) / sxx
            sse = sum(float(((r - beta * x) ** 2).sum()) for x, r in zip(xc, rc))
            cand = dict(beta=beta, lam=lam, margin=mg, sse=sse, r2=1 - sse / tot)
            if best is None or sse < best["sse"]:
                best = cand
    return best


def corrected(v, hot, p):
    return stitch(v - p["beta"] * loads(hot, kernel_matrix(p["lam"], p["margin"])))
