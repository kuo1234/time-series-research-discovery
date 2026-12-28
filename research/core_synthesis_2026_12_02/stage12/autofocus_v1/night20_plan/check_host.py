"""Small deterministic contract tests, plus optional private NIGHT19 samples."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank20 as p


def check(ok):
    if not ok:
        raise ValueError("prototype invariant")


def contract(j, f):
    y, masks, log = p.predict(j, f)
    other, again, _ = p.predict(j, dict(reversed(list(f.items()))))
    check(tuple(y) == tuple(masks) == p.ARMS)
    for a, x in y.items():
        m = masks[a]
        check(np.array_equal(other[a], x) and np.array_equal(m, again[a]))
        check(x.dtype == np.float64 and x.shape == j.shape and np.isfinite(x).all())
        check(np.array_equal(x[~m], j[~m]) and j.min() <= x.min() <= x.max() <= j.max())
        check((x <= j).all() if a[0] == "R" else (x >= j).all())
        check((np.diff(x[m][np.argsort(j[m])]) >= 0).all())
    for name in "RC":
        check(np.array_equal(np.roll(masks[name+"20"], len(j)//2), masks[name+"_SHIFT"]))
    for w, rec in log.items():
        m = len(j)//w
        sec, anchors = p.geometry(m)
        q = np.arange(1, m-1)
        for v in (rec["ref"], rec["rewired"]):
            check(v.shape == (m-2, 4))
            check((abs(v-q[:, None]) >= 3).all())
            check((abs(sec[v]-sec[q, None]) >= 2).all())
            check((np.diff(np.sort(sec[v], axis=1), axis=1) > 0).all())
            check((np.diff(np.sort(v, axis=1), axis=1) >= 3).all())
        check((rec["ref"] != rec["rewired"]).all())
        check((sec[rec["ref"]] == sec[rec["rewired"]]).all())
        check(not rec["flags"][[0,-1]].any())
        check(not (rec["flags"][:,::2] & rec["flags"][:,1::2]).any())
        # Independent, slow scalar retrieval on three queries.
        z = f[8][w][::2].astype(float)
        z /= np.sqrt((z*z).sum(axis=1))[:,None]
        for i in (1, m//2, m-2):
            best, pool = [], []
            for g, options in enumerate(anchors):
                if abs(g-sec[i]) < 2:
                    continue
                scores = []
                for v in options:
                    cost = sum(np.dot(z[i+h]-z[v+h], z[i+h]-z[v+h]) for h in (-1,1))/4
                    scores.append((round(float(cost),12), v))
                best.append(min(scores))
                pool.extend(t[0] for t in scores)
            # Dot products at a rounding boundary may differ by a last digit on real machines.
            d4 = sorted(best)[3][0]
            check(abs(rec["fourth"][i-1]-d4) <= 2e-12)
            check(abs(rec["typical"][i-1]-np.median(pool)) <= 2e-12)
            for v in rec["ref"][i-1]:
                cost = sum(np.dot(z[i+h]-z[v+h], z[i+h]-z[v+h]) for h in (-1,1))/4
                check(cost <= d4+2e-12)
    return y, masks, log


def toy():
    for n in (1,749,750,2879,2880,2881,3029,12001,46081):
        j = np.arange(n, dtype=float)%17
        f = {l:{w:np.ones(((n-w)//(w//2)+1,896), np.float32)
                for w in p.WIDTHS if n >= w+23*(w//2)} for l in (4,8,12)}
        check(not any(x.any() for x in contract(j,f)[1].values()))
    # 8 sectors, three disjoint triples per sector. Only the first triple has
    # the common context. Make one center novel; the others recur with high J14.
    m = 72
    n = m*60+17
    j = np.arange(n, dtype=float)%11
    f = {l:{w:np.zeros(((n-w)//(w//2)+1,896), np.float32) for w in (60,240)}
         for l in (4,8,12)}
    for b in f.values():
        for x in b.values():
            x[:,0] = 1
    ids = 1+9*np.arange(8)
    for u in ids:
        for h in (-1,1):
            f[8][60][2*(u+h), :2] = [0,1]
        j[u*60+2] = 20+u
    f[12][60][2*ids[0], :3] = [0,0,1]
    y, masks, log = contract(j,f)
    check(masks["C20"][60] and masks["R20"][600])
    check((y["R20"] < j).any() and (y["C20"] > j).any())
    check(not masks["R_BREAK"][600])
    check(not masks["R20"][-17:].any() and not masks["C20"][-17:].any())
    # A center can affect other queries, never its own selected flanks.
    f[8][60][2, :2] = [0, 1]
    check(np.array_equal(log[60]["ref"][0], p.predict(j,f)[2][60]["ref"][0]))
    # One non-periodic, multi-block grid including anchor capping.
    rng = np.random.default_rng(20)
    n = 60*810+31
    f = {l:{w:rng.normal(size=((n-w)//(w//2)+1,896)).astype("f4") for w in p.WIDTHS}
         for l in (4,8,12)}
    j = rng.random(n)
    contract(j,f)
    for bad, frames in ((j, {}), (j, {4:f[4],8:{},12:f[12]}),
                        (j[:-60],f), (j[:,None],f), (j*np.nan, f)):
        try:
            p.predict(bad,frames)
        except ValueError:
            continue
        raise ValueError("invalid input accepted")
    print("PASS synthetic geometry, matches, effects, controls, margins, ties and rejection")


if __name__ == "__main__":
    toy()
    for path in sys.argv[1:]:
        with np.load(path, allow_pickle=False) as z:
            frames = {l:{w:z[f"w{w}_l{l}"] for w in p.WIDTHS if f"w{w}_l{l}" in z}
                      for l in (4,8,12)}
            contract(z["J14"], frames)
        print("PASS private sample")
