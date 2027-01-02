"""clip_context_v1 readout (IMPLEMENT.md section 3): G, C and S P grids from full-view tokens.

Token layout: [W, 225, 896] is row-major, flat index i*15 + j, viewed as [W, 15, 15, 896].
i, h are vertical rows (0..14); j, k are time columns (0..14). Everything is zero-based.

    d_i(j,k;r) = 0.5 * (1 - max_h cos(q[i,j], r[h,k]))     FP32, cosine clipped to [-1, 1]
    D(j,k;r)   = mean_i d_i(j,k;r)
    g(j,k;r)   = D(j,k;r)
    c(j,k;r)   = mean_{u in (-2,-1,+1,+2)} D(j+u,k+u;r)

For j = 2..12 and each reference r the best k in 2..12 (ties -> smaller k); then the three
distinct r with the lowest (cost, r start, k). P_new[i,j] is the row-wise mean of the three
centre d_i(j,k;r). S reuses C's (r,k) and reads k' = 2 + ((k-2+5) mod 11).
P_test = 0.5 p + 0.5 P_new on columns 2..12 of windows with >= 3 references; else p.

`search` is the chunked torch version (GPU); `slow_query` is a straightforward NumPy reference.
"""

import numpy as np
import torch
import torch.nn.functional as F

GRID = 15
COLS = np.arange(2, 13)                 # centre columns j and candidate columns k
NC = len(COLS)                          # 11
FLANK = (-2, -1, 1, 2)
MIN_REFS, MAX_REFS, TOP = 3, 16, 3
EPS = 1e-12
LAMBDA = 0.5
SWAP = 5
STRIDE = 60
METHODS = ("ctx_center", "ctx_flank", "ctx_swap")
SHORT = {"ctx_center": "G", "ctx_flank": "C", "ctx_swap": "S"}


def kprime(k):
    """S column map for k in 2..12 (works on ints and integer arrays)."""
    return 2 + ((k - 2 + SWAP) % 11)


def legal(w, W):
    """Window indices with start s +/- 240m (m >= 1) among the W full windows, ascending."""
    return [v for v in range(w % 4, W, 4) if v != w]


def references(w, W):
    """(n, chosen window indices). n < 3 -> [] (fallback); n > 16 -> R[floor(t(n-1)/15)], t=0..15."""
    R = legal(w, W)
    n = len(R)
    if n < MIN_REFS:
        return n, []
    if n > MAX_REFS:
        R = [R[t * (n - 1) // 15] for t in range(MAX_REFS)]
    return n, R


def unit(x):
    """Last-dim L2 normalisation, x / max(||x||, 1e-12), FP32."""
    return F.normalize(x.float(), dim=-1, eps=EPS)


@torch.inference_mode()
def _search_block(Xn, qidx, ridx):
    """Xn [N,225,C] unit FP32; qidx [B] long; ridx [B,R] long, -1 marks an empty slot."""
    B, R = ridx.shape
    dev = Xn.device
    valid = ridx >= 0
    q = Xn[qidx]                                              # [B,225,C]
    r = Xn[ridx.clamp(min=0)]                                 # [B,R,225,C]
    cos = torch.matmul(q[:, None], r.transpose(-1, -2))       # [B,R,225 (i,j),225 (h,k)]
    cos = cos.view(B, R, GRID, GRID, GRID, GRID).amax(4)      # max over h -> [B,R,i,j,k]
    d = 0.5 * (1 - cos.clamp(-1.0, 1.0))
    del cos
    D = d.mean(2)                                             # [B,R,j,k]
    s = slice(2, 13)
    g = D[:, :, s, s]
    c = (((D[:, :, 0:11, 0:11] + D[:, :, 1:12, 1:12]) + D[:, :, 3:14, 3:14]) + D[:, :, 4:15, 4:15]) / 4
    dp = d.permute(0, 1, 3, 4, 2)                             # [B,R,j,k,i]
    bi = torch.arange(B, device=dev)[:, None, None]
    ji = torch.arange(2, 13, device=dev)[None, :, None]
    ar = torch.arange(NC, device=dev)
    inf = torch.tensor(float("inf"), device=dev)
    out = {}
    for name, cost in (("G", g), ("C", c)):
        cost = torch.where(valid[:, :, None, None], cost, inf)
        best = cost.amin(-1)                                  # [B,R,j]
        kk = torch.where(cost == best[..., None], ar, NC).amin(-1)   # first minimal k index
        order = torch.sort(best, dim=1, stable=True).indices[:, :TOP]  # [B,3,j]; ties -> earlier r
        rsel = order.permute(0, 2, 1)                         # [B,j,3] reference slot
        ksel = kk.gather(1, order).permute(0, 2, 1) + 2       # [B,j,3] column k
        csel = best.gather(1, order).permute(0, 2, 1)         # [B,j,3] cost
        rows = dp[bi, rsel, ji, ksel]                         # [B,j,3,i]
        out[name] = dict(slot=rsel, k=ksel, cost=csel,
                         P=((rows[:, :, 0] + rows[:, :, 1]) + rows[:, :, 2]) / 3,   # [B,j,i]
                         centre=D[bi, rsel, ji, ksel],
                         flank=torch.stack([D[bi, rsel, ji + u, ksel + u] for u in FLANK], -1))
    rsel, ksel = out["C"]["slot"], out["C"]["k"]
    kp = kprime(ksel)
    rows = dp[bi, rsel, ji, kp]
    out["S"] = dict(slot=rsel, k=ksel, kprime=kp, cost=out["C"]["cost"],
                    P=((rows[:, :, 0] + rows[:, :, 1]) + rows[:, :, 2]) / 3,
                    read=D[bi, rsel, ji, kp])
    return {m: {k: v.cpu() for k, v in o.items()} for m, o in out.items()}


def search(Xn, qidx, ridx, chunk=32):
    """Run `_search_block` over fixed-size query chunks (the last one padded by repeating its
    first row), so every matmul has the same shape and chunking never changes a candidate set."""
    qidx = torch.as_tensor(qidx, dtype=torch.long)
    ridx = torch.as_tensor(ridx, dtype=torch.long)
    assert ridx.ndim == 2 and len(qidx) == len(ridx) and (ridx >= 0).sum(1).min() >= TOP
    parts = []
    for a in range(0, len(qidx), chunk):
        q, r = qidx[a:a + chunk], ridx[a:a + chunk]
        m = len(q)
        if m < chunk:
            q = torch.cat([q, q[:1].expand(chunk - m)])
            r = torch.cat([r, r[:1].expand(chunk - m, -1)])
        o = _search_block(Xn, q.to(Xn.device), r.to(Xn.device))
        parts.append({k: {n: v[:m] for n, v in d.items()} for k, d in o.items()})
    return {k: {n: torch.cat([p[k][n] for p in parts]) for n in parts[0][k]} for k in parts[0]}


def series(raw, device="cuda", chunk=32):
    """Full readout for one series. raw: [W,225,896] float32 (numpy or torch)."""
    raw = torch.as_tensor(raw)
    W = len(raw)
    assert raw.ndim == 3 and raw.shape[1] == 225 and raw.dtype == torch.float32   # C = 896 in use
    if not torch.isfinite(raw).all():
        raise ValueError("non-finite token")
    zero = int((raw.abs().amax(-1) == 0).sum())
    n = np.zeros(W, np.int64)
    refs = np.full((W, MAX_REFS), -1, np.int64)
    for w in range(W):
        n[w], R = references(w, W)
        refs[w, :len(R)] = R
    valid = n >= MIN_REFS
    out = dict(W=W, n=n, refs=refs, valid=valid, zero_vectors=zero,
               P_new={m: np.full((W, GRID, GRID), np.nan, np.float32) for m in METHODS},
               start={}, k={}, cost={}, kprime=None)
    for x in "GC":
        out["start"][x] = np.full((W, NC, TOP), -1, np.int64)
        out["k"][x] = np.full((W, NC, TOP), -1, np.int64)
        out["cost"][x] = np.full((W, NC, TOP), np.nan, np.float32)
    out["kprime"] = np.full((W, NC, TOP), -1, np.int64)
    q = np.flatnonzero(valid)
    if len(q):
        Xn = unit(raw.to(device))
        res = search(Xn, q, refs[q], chunk)
        del Xn
        for m in METHODS:
            out["P_new"][m][q, :, 2:13] = res[SHORT[m]]["P"].numpy().transpose(0, 2, 1)
        for x in "GC":
            slot = res[x]["slot"].numpy()
            out["start"][x][q] = STRIDE * np.take_along_axis(refs[q][:, None, :], slot.reshape(len(q), 1, -1), 2).reshape(slot.shape)
            out["k"][x][q] = res[x]["k"].numpy()
            out["cost"][x][q] = res[x]["cost"].numpy()
        out["kprime"][q] = res["S"]["kprime"].numpy()
    return out


def mix(p, P_new, valid, lam=LAMBDA):
    """P_test = (1-lam) p + lam P_new on columns 2..12 of valid windows; elsewhere an exact copy of p."""
    out = p.clone()
    idx = np.flatnonzero(valid)
    if len(idx):
        v = out.view(-1, GRID, GRID)
        t = torch.as_tensor(idx)
        new = torch.as_tensor(P_new[idx][:, :, 2:13])
        v[t, :, 2:13] = v[t][:, :, 2:13] * (1 - lam) + new * lam
    return out


# ------------------------------------------------------------------ slow NumPy reference
def slow_query(X, q, refs, starts=None):
    """Straightforward loops for one query window q against reference windows `refs` (>= 3).
    X: [N,225,C] float32 numpy. Returns the same quantities as `search` for one query."""
    starts = list(refs) if starts is None else list(starts)
    X = np.asarray(X, np.float32)
    nrm = np.sqrt((X.astype(np.float64) ** 2).sum(-1, keepdims=True))
    U = (X / np.maximum(nrm, EPS)).astype(np.float32)
    Q = U[q].reshape(GRID, GRID, -1)
    d = np.empty((len(refs), GRID, GRID, GRID), np.float32)      # [r,i,j,k]
    for a, r in enumerate(refs):
        Rr = U[r].reshape(GRID, GRID, -1)
        for i in range(GRID):
            for j in range(GRID):
                for k in range(GRID):
                    m = max(float(np.dot(Q[i, j], Rr[h, k])) for h in range(GRID))
                    d[a, i, j, k] = 0.5 * (1 - min(1.0, max(-1.0, m)))
    D = d.mean(1)                                                  # [r,j,k]
    out = {}
    for name in "GC":
        sel = []
        for j in range(2, 13):
            cand = []
            for a in range(len(refs)):
                bestk, bestc = None, None
                for k in range(2, 13):
                    if name == "G":
                        cst = float(D[a, j, k])
                    else:
                        cst = (float(D[a, j - 2, k - 2]) + float(D[a, j - 1, k - 1]) +
                               float(D[a, j + 1, k + 1]) + float(D[a, j + 2, k + 2])) / 4
                    if bestc is None or cst < bestc:
                        bestk, bestc = k, cst
                cand.append((bestc, starts[a], bestk, a))
            sel.append(sorted(cand)[:TOP])
        out[name] = sel
    P = {}
    for name, key in (("G", "G"), ("C", "C"), ("S", "C")):
        grid = np.full((GRID, NC), np.nan)
        for jj, j in enumerate(range(2, 13)):
            for i in range(GRID):
                vals = []
                for cst, s, k, a in out[key][jj]:
                    kk = kprime(k) if name == "S" else k
                    vals.append(float(d[a, i, j, kk]))
                grid[i, jj] = (vals[0] + vals[1] + vals[2]) / 3
        P[name] = grid
    return dict(sel=out, P=P, D=D, d=d)
