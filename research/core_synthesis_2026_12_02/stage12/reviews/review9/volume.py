"""Vectorized TSB-AD VUS-PR. The benchmark uses raw test x for evaluation ONLY."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from TSB_AD.evaluation.basic_metrics import generate_curve
from TSB_AD.utils.slidingWindows import find_length_rank

from audit import payload
from common import cases, groups, intervals, read, run, sha


def volume(y, scores, events, window):
    # Each point votes in the histogram of the first threshold admitting it.
    n = len(y)
    k = 250
    bins = []
    for x in scores:
        threshold = np.sort(-x)[np.linspace(0, n - 1, k).astype(int)]
        bins.append(np.searchsorted(threshold, -x))
    bins = np.stack(bins)
    m = len(scores)
    binid = bins + np.arange(m)[:, None] * k

    def hist(h, w=None):
        return (
            np.bincount(
                h.ravel(), weights=None if w is None else np.tile(w, m), minlength=m * k
            )
            .reshape(m, k)
            .cumsum(1)
        )

    pred = hist(binid)
    positive = hist(binid[:, y])
    p = y.sum()
    left, right = events.T
    # Intersections of two shoulders saturate at 1. Each shoulder has weight >= sqrt(1/2).
    loc = np.arange(n)
    prev = loc - np.maximum.accumulate(np.where(y, loc, -n - window))
    nex = np.minimum.accumulate(np.where(y, loc, n + window)[::-1])[::-1] - loc
    ix = np.flatnonzero((np.minimum(prev, nex) <= window // 2) & ~y)
    first = np.minimum(prev, nex)[ix]
    second = np.maximum(prev, nex)[ix]
    # A second extension can also arrive from the SAME side through a short event.
    j = np.searchsorted(left, ix)
    second = np.minimum(second, ix - np.r_[-n - window, -n - window, right - 1][j])
    second = np.minimum(second, np.r_[left, n + window, n + window][j + 1] - ix)
    shoulders = binid[:, ix]
    # Existence: earliest threshold hitting each dilated connected component.
    minima = np.minimum.reduceat(
        binid, np.ravel(np.stack([left, right], 1)).clip(max=n - 1), axis=1
    )[:, ::2]
    if right[-1] == n:
        minima[:, -1] = binid[:, left[-1] :].min(1)
    total = np.zeros(m)
    for width in range(window + 1):
        r = width // 2
        if width % 2 == 0:
            if r:
                minima = np.minimum(minima, binid[:, np.maximum(left - r, 0)])
                minima = np.minimum(minima, binid[:, np.minimum(right + r - 1, n - 1)])
            # TSB uses inclusive endpoints and merges only on actual overlap.
            new = np.r_[0, np.flatnonzero(left[1:] - right[:-1] >= 2 * r) + 1]
            existence = hist(np.minimum.reduceat(minima, new, axis=1)) / len(new)
        w = np.sqrt(np.maximum(0, 1 - first / max(1, width)))
        w[first > r] = 0
        w[second <= r] = 1
        margin = hist(shoulders, w)
        tp = positive + margin
        tpr = existence * np.minimum(1, tp / (p + margin / 2))
        total += (np.diff(tpr, prepend=0, axis=1) * tp / pred).sum(1)
    return total / (window + 1)


def main(v1, v2, v3):
    ledger = {(r["id"], r["system"]): r for r in read(v2 / "series.csv")}
    records = []
    errors = []
    checks = 0
    for t in cases(v1, v2, v3):
        if not len(t.ev):
            continue
        s = {m: x[t.c :] for m, x in payload(t).items()}
        ref = [float(ledger[t.sid, m]["VUS-PR"]) for m in s]
        e0 = t.pool == "E0"
        if e0:
            s.update(G=t.z["G"][t.c :], mean=t.g[t.c :])
            for m in ["B0", "mean"]:
                s[m + ".smooth15"] = uniform_filter1d(s[m], 15, mode="nearest")
            names = list(s)
        with np.load(
            v1 / "series" / (sha(t.sid.encode())[:24] + ".npz"), allow_pickle=False
        ) as f:
            x = f["x"].reshape(-1)[t.c :].astype(float)
        w = int(find_length_rank(x.reshape(-1, 1), rank=1))
        y = t.y[t.c :]
        z = volume(y, list(s.values()), t.ev - t.c, w)
        err = np.abs(z[: len(ref)] - ref)
        assert err.max() < 1e-9, (t.sid, w, err)
        errors.extend(err)
        if e0:
            if checks < 5 and len(y) * w * len(t.ev) < 100000:
                exact = generate_curve(y.astype(int), s["mean"], w, "opt", 250)[-1]
                assert abs(exact - z[-3]) < 1e-9
                checks += 1
            records.append((t.group, t.stratum, z))
    assert len(errors) == 3906 and checks == 5
    print(
        "Reference R0 entries within 1e-9",
        len(errors),
        "G120/mean official spot checks",
        checks,
    )
    a = np.stack([r[2] for r in records])
    g = np.array([r[0] for r in records])
    v = groups(a, g)
    pairs = [(m, "B0") for m in names[1:]] + [
        ("mean.smooth15", "B0.smooth15"),
        ("mean.smooth15", "mean"),
    ]
    dx = np.stack([v[:, names.index(m)] - v[:, names.index(b)] for m, b in pairs], 1)
    print("E0 VUS-PR, level, vs baseline, marginal and simultaneous 95%")
    print("B0", round(v[:, 0].mean(), 6))
    for (m, b), ci in zip(pairs, intervals(dx), strict=True):
        print(m, b, " ".join(f"{y:.6f}" for y in [v[:, names.index(m)].mean(), *ci]))
    for st in ("TSB-MULTI", "TSB-SINGLE", "UCR"):
        ok = np.array([r[1] == st for r in records])
        print(st, "mean-B0", f"{groups(a[ok, -3] - a[ok, 0], g[ok]).mean():.6f}")


if __name__ == "__main__":
    run(main, __file__)
