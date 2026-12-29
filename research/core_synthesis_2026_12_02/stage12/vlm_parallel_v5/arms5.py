"""One policy and its controls, unsmoothed VUS-PR per file. Truth is read here.

    arms5.py SET VARIANT UP DOWN [REPS]
VLM: the actions. NUM: same references and same number of + and -, cells ordered by how much the target's curve differs
from the references beyond their own difference. SCORE: same numbers, ordered by the detector score. PERM: actions shuffled
among the sent cells of the file. UP / DOWN: only the raises or only the cuts.
"""
import csv, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import ro5, vp_common as C
from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.utils.slidingWindows import find_length_rank

RAMP = np.minimum(1, np.minimum((np.arange(60) + 1) / 8, (60 - np.arange(60)) / 8))


def change(H, e, up, down):
    """+1 adds up*std(H) to the cell (8-point ramps). -1 removes the share `down` of what lies above mean(H)."""
    G, s, m = H.copy(), H.std(), H.mean()
    for c, a in e.items():
        i = slice(60 * c, 60 * c + 60)
        if a > 0: G[i] = G[i] + up * s * RAMP
        if a < 0: G[i] = G[i] - down * np.maximum(G[i] - m, 0)
    return G


def quota(cells, value, n_up, n_down):
    """The n_up cells with the largest value rise, the n_down with the smallest fall."""
    o = [c for _, _, c in sorted((-v, i, c) for i, (c, v) in enumerate(zip(cells, value)))]
    return {**{c: 1 for c in o[:n_up]}, **{c: -1 for c in o[len(o) - n_down:]}}


def policies(key, acts, reps):
    sent = [(c, r, e, n) for c, r, e, m, n in acts if m[0] != "NOT_SENT"]; J = [c for c, *_ in sent]; e = {c: a for c, _, a, _ in sent}
    up, dn = sum(a > 0 for a in e.values()), sum(a < 0 for a in e.values())
    out = dict(VLM=e, UP={c: max(a, 0) for c, a in e.items()}, DOWN={c: min(a, 0) for c, a in e.items()},
               NUM=quota(J, [(n[0] + n[1]) / 2 - n[2] for *_, n in sent], up, dn), SCORE=quota(J, [-r for _, r, _, _ in sent], up, dn))
    for i in range(reps):
        g = np.random.Generator(np.random.PCG64(int(ro5.sha(f"v5|perm|{key}|{i}")[:16], 16))); out[f"PERM{i}"] = dict(zip(J, g.permutation([e[c] for c in J]).tolist() if J else []))
    return out


def truth(st):
    if st == "u":
        return lambda k: np.load(C.env("U_PREV") / "private/truth" / f"{k}.npy").astype(int)
    root, s = (C.WORK, dict(new="confirm", long="long")[st]) if st in ("new", "long") else (C.env("V2WORK"), dict(dev="dev", conf="confirm")[st]); ev = defaultdict(list)
    for r in csv.DictReader(open(root / f"private/synth/{s}/events_T.csv")): ev[r["key"]].append((int(r["start"]), int(r["end"])))
    def y(k):
        v = np.zeros(len(np.load(root / f"inputs/synth/{s}/T/{k}.npy")), int)
        for a, b in ev[k]: v[a:b] = 1
        return v
    return y


def one(a):
    (key, xp, sp, field), y, acts, up, down, reps = a; H = C.load_npz(sp)[field]; assert len(H) == len(y); rows = []
    P = policies(key, acts, reps); conf = Counter(("event" if y[60 * c:60 * c + 60].any() else "normal", v if m[0] != "NOT_SENT" else "unsent") for c, _, v, m, _ in acts)
    if 0 < y.sum() < len(y):
        w = int(find_length_rank(np.load(xp).reshape(-1, 1), rank=1)); memo = {}
        def vus(e):
            k = tuple(sorted((c, v) for c, v in e.items() if v))
            if k not in memo: memo[k] = float(get_metrics(change(H, dict(k), up, down), y, slidingWindow=w, pred=None, version="opt", thre=250)["VUS-PR"])
            return memo[k]
        rows = [dict(key=key, arm="BASE", v=vus({}))] + [dict(key=key, arm=n, v=vus(e)) for n, e in P.items()]
    return rows, conf


def run(st, var, up, down, reps=3, procs=int(os.environ.get("PROCS", 14))):
    y, act, src = truth(st), ro5.actions(st, var), ro5.source(st); src.sort(key=lambda s: -s[1].stat().st_size)
    with ProcessPoolExecutor(procs) as ex:
        R = list(ex.map(one, [(s, y(s[0]), act[s[0]], up, down, reps) for s in src]))
    t = pd.DataFrame([r for x, _ in R for r in x]); conf = sum((c for _, c in R), Counter()); w = t.pivot(index="key", columns="arm", values="v")
    p = [c for c in w if c.startswith("PERM")]; w["PERM"] = w[p].mean(axis=1); w = w.drop(columns=p)
    d = C.WORK / "private/score"; d.mkdir(parents=True, exist_ok=True); w.to_csv(d / f"{st}_{var}_{up}_{down}.csv")
    print(st, var, up, down, "cells", {f"{a} {b}": n for (a, b), n in sorted(conf.items(), key=str)}); print(w.mean().round(4).to_dict(), len(w), flush=True)
    return w, conf


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 3)
