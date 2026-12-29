"""Exploration on exposed synthetic data: how good are the readings, and which score change uses them best?

    explore5.py SET VARIANT...
"""
import csv, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import ro5, vp_common as C
from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.utils.slidingWindows import find_length_rank

ST = sys.argv[1]; SPL = dict(dev="dev", conf="confirm")[ST]; EV = defaultdict(list)
for r in csv.DictReader(open(C.env("V2WORK") / f"private/synth/{SPL}/events_T.csv")):
    EV[r["key"]].append((int(r["start"]), int(r["end"])))
RAMP = np.minimum(1, np.minimum((np.arange(60) + 1) / 8, (60 - np.arange(60)) / 8))


def change(H, acts, kind, up, down):
    """add: move by a multiple of std(H). shrink: pull the cell towards mean(H) by the share `down`."""
    G = H.copy(); s, m = H.std(), H.mean()
    for c, *_, e in acts:
        i = slice(60 * c, 60 * c + 60)
        if e > 0: G[i] = G[i] + up * s * RAMP
        if e < 0: G[i] = G[i] - down * s * RAMP if kind == "add" else G[i] - down * np.maximum(G[i] - m, 0)
    return G


GRID = [("add", u, d) for u in (0, .5, 1, 2) for d in (0, .5, 1, 2)] + [("shrink", u, d) for u in (0, 1, 2) for d in (.25, .5, .75)]


def one(a):
    key, x, sp, f, A = a; n0 = C.load_npz(sp); T = len(n0["a"]); y = np.zeros(T, int)
    for s, e in EV[key]: y[s:e] = 1
    if not y.any(): return []
    w = int(find_length_rank(np.load(x).reshape(-1, 1), rank=1)); out = []
    for d, H in [(d, n0["a"] if d == "NONE" else n0["H__" + d]) for d in os.environ.get("DIRS", "NONE").split(",")]:
        v = lambda G: get_metrics(G, y, slidingWindow=w, pred=None, version="opt", thre=250)["VUS-PR"]
        out.append((key, d, "base", "", 0, 0, v(H)))
        for var, acts in A.items():
            for g in GRID:
                if g[1:] != (0, 0): out.append((key, d, var, *g, v(change(H, acts, *g))))
    return out


def main():
    A = {v: ro5.actions(ST, v) for v in sys.argv[2:]}; tab = Counter()
    for v, by in A.items():
        for k, q in by.items():
            for c, rank, e, m, _ in q:
                t = any(s < 60 * c + 60 and 60 * c < z for s, z in EV[k]); tab[v, "event" if t else "normal", e if m[0] != "NOT_SENT" else "unsent"] += 1
    print(pd.Series(tab).unstack().fillna(0).astype(int))
    jobs = [(*s, {v: [(c, r, e) for c, r, e, *_ in by[s[0]]] for v, by in A.items()}) for s in ro5.source(ST)]
    with ProcessPoolExecutor(int(os.environ.get("PROCS", 14))) as ex:
        t = pd.DataFrame([r for x in ex.map(one, jobs) for r in x], columns="key d var kind up down v".split())
    t.to_csv(C.WORK / f"explore/grid_{ST}_{"_".join(sys.argv[2:])}.csv", index=False); print(t[t["var"] == "base"].groupby("d").v.mean())
    g = t[t["var"] != "base"].groupby(["d", "kind", "up", "down", "var"]).v.mean().unstack("var").round(4); print(g.to_string())


if __name__ == "__main__":
    main()
