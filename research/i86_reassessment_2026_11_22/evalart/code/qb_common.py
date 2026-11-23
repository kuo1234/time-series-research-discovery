"""Q-B shared definitions (QB_PROTOCOL.md). Label-free. CPU only. 0 CLIP.

Line A (protocol-matched, arms A{m}_{RAW|ZN}): numeric subsequences placed inside the SAME 240-pt / stride-60 windows
as ViT4TS, the SAME OEWK reference rule (reference windows j with |i-j| > 3, per-reference-window minimum over all
positions, k-th smallest with k = min(3, |V_i|), as mm_score.ostat 'k3'), the SAME per-window column projection
(linear interpolation between query centres with edge clamp; for m = 16 this is identical to the torch bilinear
15 -> 240 upsampling used by the vision readout), the SAME overlap-MEAN stitch and the SAME upstream
align_anomaly_vector.  Input = upstream VLM4TS standardisation (scipy detrend + global min-max), i.e. exactly the
values the renderer draws on its fixed (0, 1) y-axis.

Line B (native numeric, arms B{m}_{RAW|ZN}): matrix-profile k = 1 nearest-neighbour distance over ALL stride-1
subsequences of the full series (transductive, like OEWK), stumpy default exclusion zone ceil(m/4), z-normalised
(stumpy.stump) or non-normalised (stumpy.aamp) Euclidean, on per-series MinMax-scaled raw values (the input
convention of the existing TSB-AD baselines), projected to points with the TSB-AD MatrixProfile centring rule.

RAW_APk3_ovl: the existing protocol-matched raw-value comparator of PPM TELCO (telco_confirm.py@2cfeeb6 raw_mem /
raw_arm, kind=None), ported verbatim to torch-CPU; NOTE its k-aggregation is the MEAN of the 3 smallest (TELCO
kagg), not the 3rd smallest of Paper-11 OEWK.
"""
import numpy as np

W, S, OVL, K = 240, 60, 3, 3
MS = (16, 60, 240)
NORMS = ("RAW", "ZN")
ARMS_A = [f"A{m}_{z}" for m in MS for z in NORMS]
ARMS_B = [f"B{m}_{z}" for m in MS for z in NORMS]
STD_EPS = 1e-7                      # = stumpy config.STUMPY_STDDEV_THRESHOLD (constant-subsequence convention)


def nwin(T):
    return int((T - W) / S) + 1


def vsets(n):
    return [[j for j in range(n) if abs(i - j) > OVL] for i in range(n)]


def upstream_standardise(x):
    """VLM4TS@0be0fc5 preprocessing.preprocess.preprocess_time_series (standardization=True path)."""
    from scipy.signal import detrend
    y = detrend(np.asarray(x, float)); lo, hi = y.min(), y.max()
    return (y - lo) / (hi - lo) if hi - lo > 0 else np.zeros_like(y)


def minmax(x):
    x = np.asarray(x, float); lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi - lo > 0 else np.zeros_like(x)


def offsets(m):
    """Query/reference offsets inside a 240-pt window: stride <= 16 (token stride) with full coverage.
    m=16 -> 0,16,...,224 (15, = token columns); m=60 -> 0,15,...,180 (13); m=240 -> 0 (1)."""
    if m >= W:
        return np.array([0])
    kp = int(np.ceil((W - m) / 16)) + 1
    return np.round(np.arange(kp) * (W - m) / (kp - 1)).astype(int)


def znorm_rows(X):
    mu = X.mean(1, keepdims=True); sd = X.std(1, keepdims=True); ok = sd > STD_EPS
    return np.where(ok, (X - mu) / np.where(ok, sd, 1.0), 0.0)


def stitch_mean(wv):
    n = wv.shape[0]; T = W + (n - 1) * S; acc = np.zeros(T); cnt = np.zeros(T)
    for i in range(n):
        acc[i * S:i * S + W] += wv[i]; cnt[i * S:i * S + W] += 1
    return acc / np.maximum(cnt, 1)


def lineA_window_scores(xt, m, norm):
    """-> (sc [n, Kp] per-query OEWK-analogue distances, offsets, audit dict)."""
    T = len(xt); n = nwin(T); O = offsets(m); kp = len(O)
    starts = np.arange(n)[:, None] * S + O[None, :]                       # [n, kp]
    X = xt[starts[..., None] + np.arange(m)]                              # [n, kp, m]
    F = X.reshape(-1, m)
    if norm == "ZN":
        F = znorm_rows(F)
    sq = (F ** 2).sum(1); D2 = sq[:, None] + sq[None, :] - 2.0 * (F @ F.T)
    D = np.sqrt(np.maximum(D2, 0.0)) / np.sqrt(m)
    Dw = D.reshape(n, kp, n, kp).min(axis=3)                              # [n(q), kp, n(ref window)]
    V = vsets(n); sc = np.empty((n, kp)); min_gap = np.inf
    for i in range(n):
        v = Dw[i][:, V[i]]; k = min(K, v.shape[1])
        sc[i] = np.partition(v, k - 1, axis=1)[:, k - 1]
        # exclusion audit: smallest |query start - reference start| over every eligible pair, minus m (>= 0 means no overlap)
        js = np.array(V[i]); g = np.abs(starts[i][:, None, None] - starts[js][None, :, :]).min()
        min_gap = min(min_gap, g - m)
    audit = dict(n=n, kp=kp, min_refwin=int(min(len(v) for v in V)), med_refwin=float(np.median([len(v) for v in V])),
                 pairs=int(sum(len(v) for v in V) * kp * kp), min_nonoverlap_gap=int(min_gap))
    return sc, O, audit


def project_window(sc, O, m):
    """[n, kp] -> [n, 240]: linear interpolation between subsequence centres (o + (m-1)/2), edge clamp."""
    if len(O) == 1:
        return np.repeat(sc, W, axis=1)
    c = O + (m - 1) / 2.0; t = np.arange(W)
    return np.stack([np.interp(t, c, r) for r in sc])


def lineA(xt, m, norm):
    sc, O, audit = lineA_window_scores(xt, m, norm)
    return stitch_mean(project_window(sc, O, m)), audit


def lineB(xs, m, norm):
    import stumpy
    x = np.ascontiguousarray(np.asarray(xs, float))
    P = (stumpy.stump(x, m) if norm == "ZN" else stumpy.aamp(x, m))[:, 0].astype(float)
    T = len(x); res = np.full(T, P.min()); res[m // 2: -m // 2 + 1] = P                 # TSB-AD MatrixProfile rule
    return res


def raw_apk3_ovl(xs):
    """telco_confirm.py@2cfeeb6 raw_arm(xs, N, None, P) on torch CPU, unchanged logic (stitched, pre-align)."""
    import torch
    N = nwin(len(xs))

    def kagg(d):
        valid = (~torch.isnan(d)).sum(0); dd = torch.nan_to_num(d, nan=9.0); kk = min(3, dd.shape[0])
        v = dd.topk(kk, dim=0, largest=False).values; ke = valid.clamp(1, kk)
        o = v.cumsum(0).gather(0, (ke - 1)[None])[0] / ke; o[valid == 0] = float("nan"); return o

    def raw_mem(n, k):
        idx = np.arange(N)[:, None] * S + 16 * np.arange(n)[None, :]
        seg = torch.from_numpy(np.stack([xs[idx + o] for o in range(k)], -1)).float()
        out = torch.empty(N, n)
        for i in range(N):
            js = [j for j in range(N) if j != i and abs(j - i) > 3] or [j for j in range(N) if j != i]
            d = torch.cdist(seg[i][None].expand(len(js), -1, -1), seg[js]) / np.sqrt(k)
            dm = d.min(-1).values; dm[torch.isinf(dm)] = float("nan"); out[i] = kagg(dm)
        fill = torch.nanmedian(out) if torch.isfinite(out).any() else torch.tensor(0.)
        return torch.nan_to_num(out, nan=float(fill)).numpy()

    cols = []
    for k, n in ((16, 15), (32, 14), (48, 13)):
        s = raw_mem(n, k); span = k // 16
        if span == 1:
            cols.append(s); continue
        inv = np.zeros((N, 15)); cnt = np.zeros(15)
        for b in range(n):
            for a in range(b, b + span):
                inv[:, a] += 1 / (s[:, b] + 1e-8); cnt[a] += 1
        cols.append(cnt / inv)
    c15 = np.mean(cols, 0); centers = 8 + 16 * np.arange(15)
    maps = np.stack([np.interp(np.arange(240), centers, c) for c in c15])
    return stitch_mean(maps)


def vision_P_readout(Pmap):
    """Replica of eread_score.readouts(scale='P', row='TOP25', stitch='MEAN') from stored [n, 225] maps (Gate 0 T1)."""
    import torch, torch.nn.functional as F
    fz = torch.nan_to_num(torch.from_numpy(np.asarray(Pmap, np.float64)).reshape(-1, 15, 15), nan=0.0, posinf=0.0, neginf=0.0)
    im = F.interpolate(fz.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1)
    return stitch_mean(im.topk(60, dim=1).values.mean(1).numpy())
