"""S12-PREFIX core logic (CPU-testable): which data each statistic comes from.

Factors (PREREG_S12_PREFIX §2), each 'f' (full) or 'p' (prefix):
  N  normalisation : 'f' = upstream preprocess on the whole series (B0);
                     'p' = linear detrend + min-max fitted on [0, cut), applied to all
  C  PCW statistics: 'f' = S4 official PCW on every 240/60 window of the series;
                     'p' = position mean + 896-d ZCA from windows fully inside the prefix
  R  reference bank: 'f' = b0.reference_ids(all windows) (uniform <= 1,500);
                     'p' = b0.reference_ids(prefix windows)
A cell is named by three letters N C R, e.g. 'fff' (= S12-PERIOD FIX240), 'ppp'
(= FIX240-PREF).
"""
import numpy as np
from scipy.signal import detrend

W, STEP = 240, 60
CELLS = [n+c+r for n in "fp" for c in "fp" for r in "fp"]
ALPHA_K = 100.0   # F2: alpha = n / (n + 100)


def layout(n, cut, reference_ids, legal_reference_mask):
    """Window starts, first test-covering query, and both reference banks.

    Returns None when the prefix bank gives the earliest query < 3 legal references
    (same exclusion rule as S12-PERIOD `plan(pref=True)`); such series are outside
    the common cohort because the (., ., p) cells cannot be scored."""
    starts = np.arange(0, n-W+1, STEP)
    first = int(np.searchsorted(starts+W, cut, side="right"))
    refs = {"f": reference_ids(len(starts)), "p": reference_ids(first)}
    if legal_reference_mask(starts, first, refs["p"], W).sum() < 3:
        return None
    return starts, first, refs


def fit_count(c, n_windows, first):
    """Number of leading windows the PCW statistics are fitted on."""
    return n_windows if c == "f" else first


def run_cells(tokens_by_n, starts, first, refs, pcw, score):
    """Compute all eight cells from one token array per N.

    pcw(tokens, c, fit) -> features; score(features, refs) -> test-segment points.
    C is the outer loop so each PCW fit is reused for both R."""
    out = {}
    for n in "fp":
        tokens = tokens_by_n[n]
        for c in "fp":
            feats = pcw(tokens, c, fit_count(c, len(starts), first))
            for r in "fp":
                out[n+c+r] = score(feats, refs[r])
            del feats
    return out


def window_normalize(x, starts, preprocess):
    """F1: each window drawn with its own upstream detrend + min-max (no clipping)."""
    return [np.asarray(preprocess(np.asarray(x[s:s+W], float)), float) for s in starts]


def prefix_residual(x, cut):
    """Residual of the prefix-fitted linear trend (same design as visual.prefix_normalize)."""
    import scipy.linalg
    t = np.ones((len(x), 2))
    t[:, 0] = np.arange(1, len(x)+1) / cut
    return x - t @ scipy.linalg.lstsq(t[:cut], x[:cut])[0]


def level_expert(x, cut):
    """F1+L absolute-level expert (PX-A1), all points.

    e = distance of the prefix-detrended value beyond the prefix [min, max] (0 inside);
    L = 1 - exp(-e / IQR_prefix); IQR 0 -> prefix standard deviation; still 0 -> L = 0."""
    if np.ptp(x[:cut]) == 0:  # avoid least-squares roundoff on nonzero constants
        return np.zeros(len(x), float)
    r = prefix_residual(np.asarray(x, float), cut)
    lo, hi = r[:cut].min(), r[:cut].max()
    e = np.maximum(0, np.maximum(r-hi, lo-r))
    q75, q25 = np.percentile(r[:cut], [75, 25])
    scale = q75-q25 if q75 > q25 else r[:cut].std()
    if not scale > 0:
        return np.zeros_like(r)
    return 1-np.exp(-e/scale)


def prefix_quantile(values, reference):
    """Mid-rank quantile of each value in the empirical prefix distribution."""
    ref = np.sort(np.asarray(reference, float))
    v = np.asarray(values, float)
    below = np.searchsorted(ref, v, side="left")
    upto = np.searchsorted(ref, v, side="right")
    return (below + upto) / (2.0 * len(ref))


def combine_level(f1_test, f1_prefix, level_test):
    """F1+L (PX-A1): mean of F1's prefix-distribution quantile and L in [0, 1)."""
    return .5*prefix_quantile(f1_test, f1_prefix) + .5*np.asarray(level_test, float)


# ---------- F2: cross-half prior --------------------------------------------------

def token_moments(tokens, lo, hi, xp=np, device=None, batch=8):
    """Sufficient statistics over windows [lo, hi): count, per-position sum, raw X'X."""
    p, d = tokens.shape[1:]
    pos = xp.zeros((p, d), dtype=xp.float64, **({} if device is None else {"device": device}))
    xx = xp.zeros((d, d), dtype=xp.float64, **({} if device is None else {"device": device}))
    for i in range(lo, hi, batch):
        a = tokens[i:min(i+batch, hi)]
        blk = xp.asarray(np.ascontiguousarray(a), dtype=xp.float64) if xp is np else \
            xp.as_tensor(np.ascontiguousarray(a), dtype=xp.float64, device=device)
        pos += blk.sum(0)
        flat = blk.reshape(-1, d)
        xx += flat.T @ flat
    return hi-lo, pos, xx


def prior_from_moments(count, pos_sum, xx):
    """Pooled position mean and covariance about it (all windows of all series)."""
    mu = pos_sum / count
    p = mu.shape[0]
    cov = (xx - count * (mu.T @ mu)) / (count * p)
    return mu, (cov + cov.T) / 2


def prefix_stats(tokens, fit):
    """Prefix position mean / centred global mean / covariance, as in visual.prefix_pcw."""
    n, p, d = tokens.shape
    pos = np.zeros((p, d), np.float64)
    for i in range(0, fit, 8):
        pos += tokens[i:min(i+8, fit)].sum(0, dtype=np.float64)
    pos = (pos/fit).astype(np.float32)
    total = np.zeros((p, d))
    for i in range(0, fit, 8):
        total += (tokens[i:min(i+8, fit)]-pos).astype(np.float64).sum(0)
    mean = total.sum(0)/(fit*p)
    cov = np.zeros((d, d))
    for i in range(0, fit, 8):
        c = (tokens[i:min(i+8, fit)]-pos).astype(np.float64).reshape(-1, d)-mean
        cov += c.T @ c
    return pos.astype(np.float64), mean, cov/(fit*p)


def shrink_toward_prior(stats, prior, fit):
    """alpha = n/(n+100); blend position mean and covariance with the other-half prior."""
    pos, mean, cov = stats
    mu, sigma = prior
    a = fit / (fit + ALPHA_K)
    return a*pos + (1-a)*mu, a*mean, a*cov + (1-a)*sigma, a


def zca_apply(tokens, pos, mean, cov, shrink=.1):
    """Shrinkage .1 + eigen floor exactly as visual.prefix_pcw, applied to all windows."""
    d = cov.shape[0]
    shrunk = (1-shrink)*cov
    shrunk[np.diag_indices(d)] += shrink*np.trace(cov)/d
    vals, vecs = np.linalg.eigh(shrunk)
    inv = (vecs * np.clip(vals, max(1e-12, vals[-1]*1e-8), None)**-.5) @ vecs.T
    out = np.empty(tokens.shape, np.float32)
    for i in range(0, len(tokens), 8):
        z = (tokens[i:i+8]-pos).reshape(-1, d)-mean
        out[i:i+8] = (z @ inv).reshape(-1, *tokens.shape[1:])
    return out
