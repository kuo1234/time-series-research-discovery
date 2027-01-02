"""NIGHT22 blind prototype. Imports no parent modules. No raw series or labels."""
import argparse
from pathlib import Path
import numpy as np


def require(ok, name):
    if not ok:
        raise ValueError(name)


def signed30(tokens, blank):
    """New GPU hook adapter. Inputs after CLS removal, unit tokens in row/col order."""
    t, b = np.asarray(tokens), np.asarray(blank)
    require(t.ndim == 4 and t.shape[1:] == (15, 15, 896)
            and b.shape == (1, 15, 15, 896), "token axes")
    for u in (t, b):
        require(u.dtype == np.float32 and np.isfinite(u).all() and
                np.max(abs(np.linalg.norm(u, axis=-1)-1)) < 1e-4, "unit FP32")
    rng = np.random.Generator(np.random.PCG64(2207))
    directions = (2*rng.integers(2, size=(2, 896))-1).astype(np.float32)
    y = np.einsum("nrck,dk->ncdr", t-b, directions, optimize=False)
    return y.reshape(len(t), 15, 30)


def axes(n, w):
    require(w in (60, 240, 960) and n >= w, "unsupported width")
    a = np.unique(np.r_[np.arange(0, n-w+1, w), n-w])
    b = np.setdiff1d(np.arange(w//2, n-w+1, w), a)
    return np.union1d(a, b), a, b


def ranks(v):
    """Mid-distribution. A constant map scores 0.5."""
    require(np.isfinite(v).all() and v.size, "rank entries")
    y = np.sort(v, axis=None)
    return (np.searchsorted(y, v, "left")+np.searchsorted(y, v, "right"))/(2.*v.size)


def references(t, w, cap):
    """Evenly spaced candidate indices; remove query and all overlap before downsampling."""
    require(1 <= cap <= 256 and len(t) and np.all(np.diff(t) > 0), "reference axis")
    # Up to three intersecting starts, even at the A tail.
    k = min(cap+3, len(t))
    pool = np.linspace(0, len(t)-1, k, dtype=int)
    for a in t:
        valid = pool[abs(t[pool]-a) >= w]
        yield valid[np.linspace(0, len(valid)-1, cap, dtype=int)] if len(valid)>cap else valid


def column_map(x, t, w, *, metric="knn", cap=64, shift=0):
    require(x.shape == (len(t), 15, 30) and np.isfinite(x).all(), "descriptor")
    require(metric in ("knn", "tail") and shift in (0, 1), "metric or control")
    raw = np.zeros((len(t), 15))
    counts = np.zeros(len(t), dtype=int)
    rng = np.random.Generator(np.random.PCG64(2101))
    proj = np.vstack([np.repeat(np.eye(2), 15, axis=1), 2*rng.integers(2, size=(24, 30))-1])
    z = x.astype(np.float64)
    if metric == "tail":
        z = np.round(np.einsum("ncd,kd->nck", z, proj, optimize=False), 6)
    for i, ids in enumerate(references(t, w, cap)):
        counts[i] = len(ids)
        if len(ids) < 8:
            continue
        ref = np.roll(z[ids], shift, axis=1)
        if metric == "knn":
            dist = np.sqrt(np.mean((z[i]-ref)**2, axis=-1))
            raw[i] = np.partition(dist, 2, axis=0)[2]
        else:
            q = ((ref < z[i]).sum(0)+0.5*(ref == z[i]).sum(0)+0.5)/(len(ids)+1)
            raw[i] = -np.log(2*np.minimum(q, 1-q)).mean(-1)
    ok = counts >= 8
    if ok.any():
        raw[ok] = ranks(raw[ok])
    raw[~ok] = 0.5
    return raw, counts


def paint(n, t, w, values, counts):
    score, num = np.full(n, .5), np.zeros(n, dtype=int)
    if not len(t):
        return score, num
    idx = np.arange(n)
    cut = (t[:-1]+t[1:]+w-1)//2
    frame = np.searchsorted(cut, idx, side="left")
    offset = idx-t[frame]
    ok = (offset >= 0) & (offset < w)
    col = np.minimum(14, 240*offset[ok]//(w-1)//16)
    score[ok] = values[frame[ok], col]
    num[ok] = counts[frame[ok]]
    return score, num


def context(n, bank, *, metric="knn", cap=64, shift=0):
    """Require both independent tilings and both long views. No imputation."""
    out = {}
    for w in (60, 240, 960):
        t, x = bank[w]
        all_t, a, b = axes(n, w)
        require(t.dtype.kind in "iu" and np.array_equal(t, all_t)
                and x.shape == (len(t), 15, 30) and x.dtype.kind == "f"
                and np.isfinite(x).all(), "NIGHT21 cache mismatch")
        views = []
        for sub in (a, b):
            if not len(sub):
                views.append((np.full(n, .5), np.zeros(n, dtype=int)))
                continue
            vals, count = column_map(x[np.searchsorted(t, sub)], sub, w,
                                     metric=metric, cap=cap, shift=shift)
            views.append(paint(n, sub, w, vals, count))
        out[w] = (np.maximum(views[0][0], views[1][0]),
                  np.minimum(views[0][1], views[1][1]))
    return out


def revise(j14, maps, *, rule="both"):
    """Suppress only repeated visual backgrounds. Keep high short evidence intact."""
    j = np.asarray(j14)
    require(j.ndim == 1 and j.dtype.kind == "f" and np.isfinite(j).all(), "J14")
    require(rule in ("both", "240", "960", "no_short"), "rule")
    times = (240, 960) if rule in ("both", "no_short") else (int(rule),)
    for u, k in maps.values():
        require(u.shape == k.shape == j.shape and np.isfinite(u).all()
                and ((0 <= u) & (u <= 1)).all() and (k >= 0).all(), "map")
    q = np.maximum.reduce([maps[w][0] for w in times])
    support = np.minimum.reduce([maps[w][1] for w in times])
    veto = np.zeros(len(j), bool)
    if rule != "no_short":
        veto = (maps[60][1] < 8) | (maps[60][0] >= .90)
    strength = np.where((support >= 8) & ~veto, np.maximum(0., 1.-2*q), 0.)
    span = float(j.max())-float(j.min())
    if span == 0 or not strength.any():
        return j.copy(), strength
    adjusted = j.astype(float)-.10*span*strength
    require(np.isfinite(adjusted).all(), "adjusted")
    return adjusted, strength


def peak_report(x, y):
    """On identical original indices, include all maxima and ties."""
    x, y = np.asarray(x), np.asarray(y)
    require(x.shape == y.shape and x.ndim == 1 and x.size and
            np.isfinite(x).all() and np.isfinite(y).all(), "common support")
    a, b = np.where(x == x.max())[0], np.where(y == y.max())[0]
    return dict(first=bool(a[0] == b[0]), overlap=len(np.intersect1d(a, b))/len(np.union1d(a, b)),
                center=abs(float(a.mean()-b.mean())), nearest=int(abs(a[:, None]-b).min()),
                rank_mae=float(np.mean(abs(ranks(x)-ranks(y)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("descriptors", type=Path)
    ap.add_argument("j14", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--metric", choices=("knn", "tail"), default="knn")
    ap.add_argument("--cap", type=int, choices=(16, 64, 256), default=64)
    ap.add_argument("--wrong", action="store_true")
    args = ap.parse_args()
    j = np.load(args.j14, allow_pickle=False)
    with np.load(args.descriptors, allow_pickle=False) as f:
        names = {f"t{w}" for w in (60, 240, 960)}
        keys = {f"w{w}_l{l}" for w in (60, 240, 960) for l in (4, 8, 12)}
        require(set(f.files) in (names | keys, names | {k for k in keys if k.endswith("_l4")})
                and len(set(f.files)) == len(f.files), "descriptor members")
        bank = {w:(f[f"t{w}"], f[f"w{w}_l4"]) for w in (60, 240, 960)}
    maps = context(len(j), bank, metric=args.metric, cap=args.cap, shift=int(args.wrong))
    result = {}
    for rule in ("both", "240", "960", "no_short"):
        result[rule], result["penalty_"+rule] = revise(j, maps, rule=rule)
    for w, (values, support) in maps.items():
        result[f"view{w}"], result[f"support{w}"] = values, support
    with args.dest.open("xb") as out:
        np.savez(out, **result)


if __name__ == "__main__":
    main()
