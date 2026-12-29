"""Per-file functions accept only anonymous maps, fixed geometry and the normal calibration."""
import hashlib
from functools import lru_cache
import numpy as np
from scipy.ndimage import minimum_filter1d, maximum_filter1d
from world import BOX

LOCAL = ("G_OPEN", "G_HARD", "G_HALF", "G_LOCK", "BLOCK", "LOW", "NORMAL", "SHIFT", "ALT")
EXTRA = (1, 2, 5, 10)
ALL = ("D", "E2") + LOCAL + ("ALT_FIX", "RAW_POOL", "POOL") + tuple(
    f"{arm}{p}" for p in EXTRA for arm in ("ADD", "RAWADD"))
STATS = ("G", "BLOCK", "LOW", "NORMAL", "SHIFT")


def seed(c):
    base = c//60*60
    return min(base+57, max(base+2, c))


@lru_cache(None)
def masks(n):
    p = np.arange(n)
    s = np.clip(p % 60, 2, 57)+60*(p//60)
    ok = np.ones(n, bool)
    span = (p >= 30) & (p+30 < n)
    for l, h in BOX:
        ok &= (s+2 < l) | (s-2 >= h)
        span &= (p+30 < l) | (p-30 >= h)
    return ok, span & ok


def location(x):
    m = np.median(x, axis=1, keepdims=True)
    return m, np.maximum(1e-6, 1.4826*np.median(np.abs(x-m), axis=1, keepdims=True))


def low(x):
    a, b = np.quantile(x, [.05, .2], axis=1)
    s = np.maximum((b-a)/.8032323934, 1e-6)
    return (x-(b+.8416212336*s)[:, None])/s[:, None]


def blockwise(x):
    # Exclude the evaluated quarter. Sample at a fixed step for bounded work.
    n = x.shape[1]
    y = np.empty_like(x)
    for sl in np.array_split(np.arange(n), 4):
        a, h = sl[0], sl[-1]+1
        ref = np.concatenate([x[:, :a:5], x[:, h::5]], axis=1)
        mu, s = location(ref)
        y[:, a:h] = (x[:, a:h]-mu)/s
    return y


def short(x):
    # Third largest of four, i.e. second smallest.
    a, b, c, d = x[:4]
    return np.minimum(np.minimum(np.maximum(a, b), np.maximum(c, d)),
                      np.maximum(np.minimum(a, b), np.minimum(c, d)))


def route(z, shifted=False):
    n = z.shape[1]
    coarse = np.minimum(z[4], z[5]) if n >= 2640 else z[4]
    w = np.minimum(coarse, np.roll(z[6], n//2) if shifted else z[6])
    cs = np.empty(n+1)
    cs[0] = 0
    np.cumsum(w, out=cs[1:])
    av = (cs[15:]-cs[:-15])/15
    strength = np.full(n, -np.inf)
    strength[30:-30] = minimum_filter1d(av, 47)[23:-23]
    ok, span = masks(n)
    strength[~span] = -np.inf
    t = short(z)
    t[~ok] = -np.inf
    return strength, t


def legal(q, p):
    return all(p//60 != c//60 and abs(c-p) >= 5 for c in q)


def take(scores, k, q=(), cutoff=-np.inf):
    q = list(q)
    candidates = np.flatnonzero((scores >= cutoff) & np.isfinite(scores))
    for i in candidates[np.argsort(-scores[candidates], kind="stable")]:
        if len(q) >= k:
            break
        if legal(q, i):
            q.append(int(i))
    return q


def choose(pair, mode="HARD", thresholds=(3.5, 3.)):
    strength, t = pair
    lt, st = thresholds
    p = int(strength.argmax())
    q = [p] if strength[p] >= lt else []
    if q and mode in ("HARD", "HALF"):
        mask = maximum_filter1d((strength >= lt).astype(np.uint8), 61).astype(bool)
        t = t.copy()
        if mode == "HARD":
            t[mask] = -np.inf
        else:
            t[mask] *= .5
    return take(t, 3 if mode == "LOCK" and q else 2, q, st)


def analyze(x, cal):
    assert x.ndim == 2 and x.shape[0] == 7 and np.isfinite(x).all()
    key = hashlib.sha256(x.tobytes()).hexdigest()
    mu, s = location(x)
    z = (x-mu)/s
    scale = (x-cal[0])/cal[1]
    g = route(z)
    out = {"G_"+tag: choose(g, tag) for tag in ("HARD", "HALF", "OPEN", "LOCK")}
    maxima = [round(float(g[0].max()), 6)]
    for name, pair in (("BLOCK", route(blockwise(x))), ("LOW", route(low(x))),
                       ("NORMAL", route(scale)), ("SHIFT", route(z, True))):
        out[name] = choose(pair)
        maxima.append(round(float(pair[0].max()), 6))
        if name == "NORMAL":
            normal = pair
    thresholds = tuple(np.nextafter(t, np.inf) for t in cal[2])
    out["ALT"] = choose(normal, thresholds=thresholds)
    raw = x[0].copy()
    raw[~masks(len(raw))[0]] = -np.inf
    e = take(raw, 4)
    out["E2"] = e[:2]
    out["D"] = []
    # All fallback points are real legal maxima from the M2 proxy.
    order = take(raw, 4, out["ALT"])
    out["ALT_FIX"] = order[:2]
    # The expansion retains E2 and uses new candidates only if compatible.
    extra = e[:2].copy()
    for c in out["ALT"]:
        if legal(extra, c):
            extra.append(c)
    extra = take(raw, 4, extra)
    def pool(q):
        return [[p, round(float(raw[p]), 7)]
                for p in q]
    # Explicit policy priority, including cases in which the two lists coincide.
    def promoted(q):
        return [[p, round(float(raw[p]), 7)+100*int(p in out["ALT"])] for p in q]
    return dict(key=key, picks=out, raw=pool(e), alt=promoted(order),
                more=promoted(extra), maxima=maxima,
                top=[int(normal[0].argmax()), int(normal[1].argmax())])


def allocate(rows):
    """Independent output has no access to companions. Quota controls use this separate function."""
    n = len(rows)
    out = [{**r["picks"]} for r in rows]
    for pool, fixed, tag in (("raw", 0, "RAW_POOL"), ("alt", 0, "POOL"),
                             ("raw", 2, "RAWADD"), ("more", 2, "ADD")):
        candidates = sorted((-v, r["key"], j, k, p)
                            for k, r in enumerate(rows) for j, (p, v) in
                            enumerate(r[pool]) if j >= fixed)
        for pct in EXTRA if fixed else (0,):
            cap = 2*n*pct//100 if fixed else 2*n
            name = tag+str(pct) if fixed else tag
            for i, r in enumerate(rows):
                out[i][name] = r["picks"]["E2"][:fixed]
            for _, _, _, i, c in candidates[:cap]:
                out[i][name].append(c)
            assert sum(len(z[name]) for z in out) == cap+fixed*n
    return out
