"""Bold test 1: phase-aligned memory. For patch p (col a) of window i, only patches q (col b) of window j whose
time offset (j-i)*S + 16*(b-a) is a multiple of the period P (+-tol) are admissible matches; rows are free.
Same synthetic series as exp.py/exp2.py (seed argv[2]); tokens: block7, block11, final+ln_post (upstream A0)."""
import numpy as np, torch, sys, time
src = open('exp_point/exp.py').read().split('# ---------------- run')[0]
src = src.replace("rng = np.random.default_rng(7)", "rng = np.random.default_rng(int(sys.argv[2]))")
src = src.replace("LAYERS = [3, 6, 10]", "LAYERS = [6, 10, 11]")
exec(src)

def tokens3(imgs):
    t = tokens(imgs)
    with torch.no_grad(): t['A0'] = vis.ln_post(t[11])
    return {'B7': t[6], 'B11': t[10], 'A0': t['A0']}

def est_period(x, lo=4, hi=240):
    y = detrend(x); y = y - y.mean(); ac = np.correlate(y, y, 'full')[len(y)-1:]; ac = ac/ac[0]
    lags = np.arange(lo, hi); a = ac[lo:hi]
    pk = [l for l in range(1, len(a)-1) if a[l] > a[l-1] and a[l] >= a[l+1] and a[l] > 0.2]
    return int(lags[max(pk, key=lambda l: a[l])]) if pk else None

def phase_mask(P, n, kpx, tol=2):
    """mask[dj, a, b] for pooled grid with n columns; dj = j - i in [-(NW-1), NW-1]"""
    a = np.arange(n)[:, None]; b = np.arange(n)[None, :]
    out = {}
    for dj in range(-(NW-1), NW):
        off = dj*S + 16*(b - a)
        r = np.mod(off, P); out[dj] = (r <= tol) | (r >= P - tol)
    return out

RAND = {}
def rand_mask(P, n):
    key = (P, n)
    if key not in RAND:
        r = np.random.default_rng(123); pm = phase_mask(P, n, 16); out = {}
        for dj, m in pm.items():
            mm = np.zeros_like(m)
            for a in range(n):
                k = int(m[a].sum()); mm[a, r.choice(n, k, replace=False)] = True
            out[dj] = mm
        RAND[key] = out
    return RAND[key]

def win_mask(P, n, tol=2):
    out = {}
    for dj in range(-(NW-1), NW):
        r = (dj*S) % P; ok = (r <= tol) or (r >= P - tol)
        out[dj] = np.full((n, n), ok)
    return out

def allpairs_mem(F, n, P=None, agg='median', rand=False, ovl=False, win=False):
    """F (N, n*n, D). P None -> upstream all-patch min. Returns (N, n*n)."""
    Fn = torch.nn.functional.normalize(F.float(), dim=-1); N = F.shape[0]
    pm = (win_mask(P, n) if win else rand_mask(P, n) if rand else phase_mask(P, n, 16)) if P else None
    out = torch.empty(N, n*n)
    col = torch.arange(n*n) % n
    for i in range(N):
        sim = torch.einsum('pd,jqd->jpq', Fn[i], Fn)                  # (N, PP, QQ)
        js = [j for j in range(N) if j != i and (not ovl or abs(j - i) > 3)]
        if pm is None:
            d = 1 - sim[js].max(-1).values                            # (N-1, PP)
        else:
            m = torch.stack([torch.from_numpy(pm[j-i])[col][:, col] for j in js])   # (N-1, PP, QQ)
            s = sim[js].masked_fill(~m, -2.0).max(-1).values
            d = 1 - s; d[s < -1.5] = float('nan')                     # no admissible patch in window j
        if agg == 'median': out[i] = torch.nanmedian(d, 0).values
        else:   # mean of 3 smallest distances across windows (order statistic)
            valid = (~torch.isnan(d)).sum(0)                                   # (PP,)
            dd = torch.where(torch.isnan(d), torch.full_like(d, 9.), d)
            kk = min(3, dd.shape[0]); v = dd.topk(kk, dim=0, largest=False).values  # ascending (kk, PP)
            ke = valid.clamp(1, kk); cs = v.cumsum(0)
            o = cs.gather(0, (ke - 1)[None])[0] / ke
            o[valid == 0] = float('nan'); out[i] = o
    return torch.nan_to_num(out, nan=float(torch.nanmedian(out)))

def maps(F, P=None, agg='median', scales=("P", "M", "L"), rand=False, ovl=False, win=False):
    ms = []
    if "P" in scales: ms.append(allpairs_mem(F, 15, P, agg, rand, ovl, win))
    if "M" in scales: ms.append(harmonic(allpairs_mem(pool(F, 2), 14, P, agg, rand, ovl, win), 2))
    if "L" in scales: ms.append(harmonic(allpairs_mem(pool(F, 3), 13, P, agg, rand, ovl, win), 3))
    m = torch.stack(ms).mean(0).view(-1, 1, 15, 15)
    m = torch.nn.functional.interpolate(m, size=(240, 240), mode='bilinear', align_corners=False)[:, 0]
    return stitch(m.topk(60, dim=1).values.mean(1).numpy())

NS = int(sys.argv[1])
series = [("point",)+make_point(rng) for _ in range(NS)] + [("ctx",)+make_ctx(rng) for _ in range(NS)]
scores = {}; periods = []; t0 = time.time()
for si, (fam, x, lab, mag) in enumerate(series):
    xn = prep(x)
    imgs = [np.stack([line_img(xn[i*S:i*S+W])]*3, -1) for i in range(NW)]
    tk = tokens3(imgs); P = est_period(x); periods.append(P or -1); sc = {}
    for L in ('B7', 'A0'):
        F = tk[L]
        sc[f"{L}_ALL_k3"] = maps(F, None, 'k3')
        sc[f"{L}_PHASE_k3"] = maps(F, P, 'k3')
        sc[f"{L}_RAND_k3"] = maps(F, P, 'k3', rand=True)
        sc[f"{L}_PHASE24_k3"] = maps(F, 24, 'k3')
        sc[f"{L}_ALL_k3_ovl"] = maps(F, None, 'k3', ovl=True)
        sc[f"{L}_PHASE_k3_ovl"] = maps(F, P, 'k3', ovl=True)
        sc[f"{L}_RAND_k3_ovl"] = maps(F, P, 'k3', rand=True, ovl=True)
        sc[f"{L}_PHWIN_k3_ovl"] = maps(F, P, 'k3', win=True, ovl=True)
    scores[si] = sc
    print(si, fam, P, f"{time.time()-t0:.0f}s", flush=True)
np.savez_compressed(f"exp_point/scores5_seed{sys.argv[2]}.npz", fam=np.array([s[0] for s in series]),
    X=np.stack([s[1] for s in series]), LAB=np.stack([s[2] for s in series]), MAG=np.stack([s[3] for s in series]),
    PER=np.array(periods), **{k: np.stack([scores[i][k] for i in range(len(series))]) for k in scores[0]})
print("done", time.time()-t0)
