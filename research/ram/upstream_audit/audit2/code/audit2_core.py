"""AUDIT-2 F-only core (protocol d1 + amendment A1). Pure numpy/sklearn; no torch, no labels in L0 helpers.
Geometry (upstream CLI render): z = minmax(detrend(x)) over the WHOLE series; window w covers t = 60w + tau, tau = 0..239;
x_px(tau) = tau * 240/239, y_px = (1 - z) * 240 (continuous pixel coords, origin top-left). Verified by fixture F-T1.
"""
import numpy as np
from scipy.signal import detrend
W, S, PS, G = 240, 60, 16, 15
SEED = 20261104
MIN_POS_TOTAL, MIN_POS_SERIES, MIN_FOLD_CLASS = 500, 50, 50
NEG_RATIO, PCA_DIM, K_NULL, NFOLD = 20, 64, 100, 5
MARGIN_PTS = 16             # null legality margin and negative exclusion (+-1 patch column)
BOUNDARY_PX = 2.0           # event x must be >= 2 px from its patch-column boundaries

FRAME_PX, INK_THR = 2, 0.2   # amendment A2: matplotlib axes frame (spines) is drawn on every window; ignore a 2-px ring

def fg_frac_F(img):
    """Patch ink fraction for AUDIT-2: ink = 1 - min over channels; the outer FRAME_PX ring (axes frame) is ignored;
    a pixel counts if ink > INK_THR. Returns [15,15] fractions; 'ink patch' = fraction > 0."""
    ink = 1.0 - np.asarray(img).min(axis=0)
    m = (ink > INK_THR).astype(np.float32)
    m[:FRAME_PX, :] = 0; m[-FRAME_PX:, :] = 0; m[:, :FRAME_PX] = 0; m[:, -FRAME_PX:] = 0
    return m.reshape(G, PS, G, PS).mean(axis=(1, 3))

def zseries(x):
    """== upstream preprocess_time_series (detrend + min-max; constant -> zeros)."""
    d = detrend(np.asarray(x, float)); lo, hi = d.min(), d.max()
    return (d - lo) / (hi - lo) if hi - lo > 0 else np.zeros_like(d)

def xpx(tau): return np.asarray(tau, float) * W / (W - 1)
def ypx(z): return (1.0 - np.asarray(z, float)) * W

def seg_patches(x0, y0, x1, y1, nsamp=400):
    """Patches (row, col) crossed by the straight segment (x0,y0)-(x1,y1) in pixel coords (dense sampling)."""
    t = np.linspace(0.0, 1.0, nsamp); xs = x0 + (x1 - x0) * t; ys = y0 + (y1 - y0) * t
    c = np.clip(np.floor(xs / PS).astype(int), 0, G - 1); r = np.clip(np.floor(ys / PS).astype(int), 0, G - 1)
    return set(zip(r.tolist(), c.tolist()))

def stroke_in_col(tau, zw, c, ink):
    """Ink patches in patch column c crossed by the two segments adjacent to point tau (plus the point itself)."""
    xe, ye = xpx(tau), ypx(zw[tau]); P = set()
    for nb in (tau - 1, tau + 1):
        if 0 <= nb < W:
            P |= seg_patches(xe, ye, xpx(nb), ypx(zw[nb]))
    P |= seg_patches(xe, ye, xe, ye, 2)
    return [(r, cc) for (r, cc) in P if cc == c and ink[r, cc]]

def interior_ok(tau):
    xe = xpx(tau); c = int(np.floor(xe / PS))
    return c <= G - 1 and min(xe - PS * c, PS * (c + 1) - xe) >= BOUNDARY_PX, c

def window_labels(ev_pts, z, w, ink, excl_pts=(), rng=None):
    """Patch labels for window w: 1 positive, 0 negative, -1 excluded / non-ink.
    Positives: stroke patches of each event point in its own column (boundary rule).
    Negatives (amendment A3, geometry-matched): in every column with no event / excluded point within +-1 column,
    ONE interior point tau is drawn (rng) and ITS stroke patches in that column are negatives - the same geometric
    procedure as positives, so a null with relocated events has no geometric signal."""
    lab = np.full((G, G), -1, np.int8); t0 = S * w; zw = z[t0:t0 + W]
    allpts = [t - t0 for t in list(ev_pts) + list(excl_pts) if t0 - MARGIN_PTS - PS <= t < t0 + W + MARGIN_PTS + PS]
    bad_cols = set()
    for tau in allpts:
        c = min(int(np.floor(xpx(tau) / PS)), G - 1) if 0 <= tau < W else (-1 if tau < 0 else G)
        bad_cols.update({c - 1, c, c + 1})
    rng = np.random.default_rng(0) if rng is None else rng
    cand = {}
    for tau in range(W):
        ok, c = interior_ok(tau)
        if ok: cand.setdefault(c, []).append(tau)
    for c in range(G):
        if c in bad_cols or c not in cand: continue
        tau = cand[c][int(rng.integers(0, len(cand[c])))]
        for (r, cc) in stroke_in_col(tau, zw, c, ink): lab[r, cc] = 0
    for t in ev_pts:
        tau = t - t0
        if not (0 <= tau < W): continue
        ok, c = interior_ok(tau)
        if not ok: continue
        for (r, cc) in stroke_in_col(tau, zw, c, ink): lab[r, cc] = 1
    return lab

def series_labels(ev_pts, z, ink, excl_pts=(), k=0, series_idx=0):
    return np.stack([window_labels(ev_pts, z, w, ink[w], excl_pts,
                                   np.random.default_rng(np.random.SeedSequence([SEED, 7, k, series_idx, w])))
                     for w in range(ink.shape[0])])

def relocate_events(intervals, T, rng, margin=MARGIN_PTS):
    """Null A1: relocate every event interval to a uniformly drawn LEGAL start (deterministic enumeration, no
    open-ended search). Legal = interval +-margin avoids all true event points and previously placed null events.
    Returns list of (a, b) or None (fail-closed: no legal position for some event)."""
    true_pts = np.zeros(T, bool)
    for a, b in intervals: true_pts[a:b + 1] = True
    blocked = true_pts.copy(); out = []
    for a, b in intervals:
        L = b - a + 1
        # start s legal iff blocked[s-margin : s+L+margin] has no True
        pad = np.concatenate([np.zeros(margin, bool), blocked, np.zeros(margin, bool)]).astype(np.int64)
        cs = np.concatenate([[0], np.cumsum(pad)])
        s = np.arange(0, T - L + 1); win = cs[s + L + 2 * margin] - cs[s]
        legal = s[win == 0]
        if legal.size == 0: return None
        st = int(legal[rng.integers(0, legal.size)]); out.append((st, st + L - 1)); blocked[st:st + L] = True
    return out

def pts_of(intervals):
    return sorted({t for a, b in intervals for t in range(a, b + 1)})

def fold_of(series_idx): return np.asarray(series_idx) % NFOLD

def fit_predict(Xtr, ytr, Xva, seed):
    """All transforms fitted on TRAIN rows only. Returns (val scores, explained variance)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    pca = PCA(n_components=PCA_DIM, svd_solver="randomized", random_state=SEED).fit(Xtr)
    Ztr = pca.transform(Xtr); sc = StandardScaler().fit(Ztr); Ztr = sc.transform(Ztr)
    rng = np.random.default_rng(seed); pos = np.flatnonzero(ytr == 1); neg = np.flatnonzero(ytr == 0)
    if neg.size > NEG_RATIO * pos.size: neg = np.sort(rng.choice(neg, NEG_RATIO * pos.size, replace=False))
    sel = np.concatenate([pos, neg])
    clf = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=2000).fit(Ztr[sel], ytr[sel])
    return clf.decision_function(sc.transform(pca.transform(Xva))), float(pca.explained_variance_ratio_.sum())

def oof_scores(X, y, sid, folds, k, arm):
    """y in {0,1} (only labelled rows passed). Returns (scores, info) or (None, reason) if a fold lacks classes."""
    s = np.full(y.shape[0], np.nan); ev = []
    for f in range(NFOLD):
        tr = folds[sid] != f; va = ~tr
        for nm, m in (("train", tr), ("val", va)):
            if (y[m] == 1).sum() < MIN_FOLD_CLASS or (y[m] == 0).sum() < MIN_FOLD_CLASS:
                return None, f"fold{f}_{nm}_insufficient(pos={(y[m]==1).sum()},neg={(y[m]==0).sum()})"
        sc, e = fit_predict(X[tr], y[tr], X[va], np.random.SeedSequence([SEED, k, f, arm]).generate_state(1)[0])
        s[va] = sc; ev.append(e)
    return s, {"explained_var": ev}

def auroc_w(score, y, sid, mult=None, nser=None):
    """AUROC with per-series multiplicity weights (Mann-Whitney, ties 1/2). mult[sid] = weight of series."""
    score = np.asarray(score, float); y = np.asarray(y); sid = np.asarray(sid)
    w = np.ones(score.size) if mult is None else np.asarray(mult, float)[sid]
    o = np.argsort(score, kind="mergesort"); s_, y_, w_ = score[o], y[o], w[o]
    # group ties
    uniq, start = np.unique(s_, return_index=True); end = np.append(start[1:], s_.size)
    wn = np.where(y_ == 0, w_, 0.0); wp = np.where(y_ == 1, w_, 0.0)
    cn = np.add.reduceat(wn, start); cp = np.add.reduceat(wp, start)
    below = np.concatenate([[0.0], np.cumsum(cn)[:-1]])
    num = np.sum(cp * (below + 0.5 * cn)); den = cp.sum() * cn.sum()
    return float(num / den) if den > 0 else float("nan")

def boot_auroc(score, y, sid, nser, B=10000):
    """Series-cluster bootstrap: multiplicities from default_rng(SEED).integers(0,n,(B,n)); OOF scores fixed."""
    idx = np.random.default_rng(SEED).integers(0, nser, (B, nser))
    out = np.empty(B)
    for b in range(B):
        out[b] = auroc_w(score, y, sid, np.bincount(idx[b], minlength=nser))
    return out

def boot_auroc_pair(sa, sb, y, sid, nser, B=10000):
    idx = np.random.default_rng(SEED).integers(0, nser, (B, nser)); a = np.empty(B); b_ = np.empty(B)
    for b in range(B):
        m = np.bincount(idx[b], minlength=nser); a[b] = auroc_w(sa, y, sid, m); b_[b] = auroc_w(sb, y, sid, m)
    return a, b_

def ci(v): return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

def decide(n_pos, n_ser_pos, null_mean_clip, null_mean_pix, null_invalid, auc_clip, auc_pix, ci_d):
    if n_pos < MIN_POS_TOTAL or n_ser_pos < MIN_POS_SERIES: return "F_NOT_EVALUABLE"
    if null_invalid > 5 or abs(null_mean_clip - 0.5) > 0.02 or abs(null_mean_pix - 0.5) > 0.02: return "F_PIPELINE_SUSPECT"
    if auc_clip >= 0.97 and auc_pix >= 0.97: return "F_CEILING"
    if ci_d[0] > 0: return "F_CLIP_MORE_DECODABLE"
    if ci_d[1] < 0: return "F_PIX_MORE_DECODABLE"
    if -0.02 < ci_d[0] and ci_d[1] < 0.02: return "F_EQUIVALENT_WITHIN_0.02"
    return "F_NOT_DISTINGUISHABLE"
