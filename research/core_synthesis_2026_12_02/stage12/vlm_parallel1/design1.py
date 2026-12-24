"""CPU replay of the exposed mixed set: which confirmation of SAME, which shape of the added score, boxes edited or recut. Exploration only.

Confirmation of SAME: none | veto (the middle part must not point at one row) | same (SAME there too) | tol (tolerant time question).
Shape of a raise: cell | span (union of the two answered ranges) | both (half and half) | first (agreed 5-point section, else the cell).
"""
import os, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.environ["VWORK"] + "/p1", os.environ["VWORK"] + "/code"]
import numpy as np, pandas as pd
from statistics import NormalDist
import core as C1, cells6 as K, compose6 as M, combine6 as B, round3 as R3

Z = NormalDist().inv_cdf(.9); ST = "mix"


def bi(d):
    s = pd.Series(d); n = max(1, len(d) // 100); return ((s.ewm(span=n).mean() + s[::-1].ewm(span=n).mean()[::-1]) / 2).to_numpy()


def cut(d, z=Z):
    H = bi(d); m = H > H.mean() + z * H.std(); e = np.flatnonzero(np.diff(np.r_[0, m, 0])); return [(int(a), int(b), int(a) + int(np.argmax(d[a:b]))) for a, b in zip(e[::2], e[1::2])]


def signs(cells, key, how, F, more):
    e = {}
    for W, j, _, r, *_ in cells:
        k = (key, W, j); v = 0
        if r in ("unknown", "ref_odd"): r = F["retry"].get(k, "unknown"); r2 = F["center2"].get(k) if r == "different" else None
        else: r2 = F["center"].get(k) if r == "different" else F["center2"].get(k)
        if r == "different": v = int(r2 == "different")
        elif r == "same":
            if F["retry"].get(k): v = 0 if how != "none" else -1                      # retried SAME was never followed up
            else: v = -int(dict(none=True, veto=r2 not in ("different", "ref_odd"), same=r2 == "same", tol=F["tol"].get(k, False))[how])
        e[W, j] = v
    for k, r in more.items():
        if k[0] == key: e[k[1], k[2]] = 1 if r == "different" else 0
    return e


def curve(d, e, spans, key, shape, up, down=.5):
    if shape == "cell": return C1.curve(d, e, up, down)
    G = C1.curve(d, e, 0, down); full = C1.curve(d, e, up, 0) - d; s = C1.state(len(d), e); part = np.zeros(len(d))
    for (W, j), v in e.items():
        if v != 1: continue
        i = slice(W * j, W * j + W); q = spans.get((key, W, j))
        if q is None: part[i] = np.maximum(part[i], full[i])
        else: part[W * j + q[0] * W // 12:W * j + (q[1] + 1) * W // 12] = up * d.std()
    part[s != 1] = 0; return G + (part if shape in ("span", "first") else (part + full) / 2)


def one(a):
    s, ev, cells, F, more, S = a; z, d, P = K.load(s); T = len(d); E = [x[:2] for x in ev]; y = np.zeros(T, int); key = s[0]; rows = []
    for p, q in E: y[p:q] = 1
    w = int(M.find_length_rank(np.load(s[1]).reshape(-1, 1), rank=1)); vus = lambda G: float(M.get_metrics(G, y, slidingWindow=w, pred=None, version="opt", thre=250)["VUS-PR"])
    def add(name, G, B0): rows.append(dict(rule=name, vus=vus(G) if G is not None else np.nan, **M.count([x[:3] for x in B0], E, T), new_miss=sum(any(p < e and s0 < q for p, q, _ in P) and not any(x[0] < e and s0 < x[1] for x in B0) for s0, e in E)))
    assert [tuple(x) for x in P.tolist()] == cut(d); add("P0", d, P.tolist())
    for how in ("none", "veto", "same", "tol"):
        e = signs(cells, key, how, F, {}); G = curve(d, e, S["span"], key, "cell", 2.); add(f"{how} cell2 recut", G, cut(G))
        B0, _ = C1.edit(d, P, e, guard=0); add(f"{how} edit", None, B0)
        b = [(60 * j, 60 * j + 60) for (W, j), v in sorted(e.items()) if W == 60 and v == 1 and not any(x < 60 * j + 60 and 60 * j < q for x, q, _ in P)]; add(f"{how} edit+add60", None, C1.edit(d, P, e, adds=b, guard=0)[0])
    e = signs(cells, key, "veto", F, {})
    for shape, sp in (("span", "span"), ("both", "span"), ("span_ov", "span_ov"), ("first", "first")):
        for up in (2., 3.): G = curve(d, e, S[sp], key, "span" if shape == "span_ov" else shape, up); add(f"veto {shape}{up:g} recut", G, cut(G))
    G = curve(d, e, {}, key, "cell", 3.); add("veto cell3 recut", G, cut(G))
    e = signs(cells, key, "veto", F, more)
    for up in (2., 3.): G = curve(d, e, S["span"], key, "span", up); add(f"veto span{up:g} +32 cells recut", G, cut(G))
    for up in (2., 3.): G = curve(d, e, {}, key, "cell", up); add(f"veto cell{up:g} +32 cells recut", G, cut(G))
    for how in ("none", "veto"):                              # raise only / lower only
        e = signs(cells, key, how, F, {}); G = C1.curve(d, {k: min(v, 0) for k, v in e.items()}); add(f"{how} lower only recut", G, cut(G))
    G = C1.curve(d, {k: max(v, 0) for k, v in e.items()}); add("raise only recut", G, cut(G))
    return rows


def main():
    cells, ev = M.readings(ST, "outbox", None), M.events(ST); F = {k: B.table(k) for k in ("center", "tol", "retry")}
    rd = lambda n: (lambda d: (K.answers(d), K.lines(d / "queue.jsonl")))(K.ROOT / f"{ST}/{n}")
    a, q = rd("r3_center2"); F["center2"] = {(x["key"], x["W"], x["j"]): K.reading(x, a) for x in q}
    a, q = rd("r3_more"); more = {(x["key"], 60, x["j"]): K.reading(x, a) for x in q}; S = {}
    for n in ("first", "span", "span_ov"):
        a, q = rd("r3_" + n); S[n] = {}
        for x in q:
            v = [R3.span(a[t["body"]]) for t in x["views"]]
            if None not in v and (n != "first" or v[0] == v[1]) and max(v[0][0], v[1][0]) <= min(v[0][1], v[1][1]): S[n][x["key"], x["W"], x["j"]] = (min(t[0] for t in v), max(t[1] for t in v))
    have = {(k, W, j) for k, c in cells.items() for W, j, *_ in c}; more = {k: v for k, v in more.items() if k not in have}
    with ProcessPoolExecutor(14) as ex: t = pd.DataFrame([r for x in ex.map(one, [(s, ev[s[0]], cells[s[0]], F, more, S) for s in K.source(ST)]) for r in x])
    g = t.groupby("rule", sort=False); o = g.sum(numeric_only=True); o["vus"] = g.vus.apply(lambda v: v.mean(skipna=False)).round(4)
    for k in ("match", "author"): o.insert(1, "F1_" + k, [round(M.f1(r)[k], 4) for _, r in o.iterrows()])
    print(o.drop(columns=["events", "TP", "short_N", "long_N", "match"]).to_string())


if __name__ == "__main__":
    main()
