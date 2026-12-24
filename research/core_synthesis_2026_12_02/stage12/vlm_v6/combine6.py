"""Which follow-up questions to keep: scores of every combination on the mixed exploration set.

    combine6.py [UP...]
c: "different" must hold in the middle part alone (c0: else no action, c-: SAME there lowers). r: second pair of references for unclear cells.
t: SAME also needs the tolerant time question (tb: only for boxes, not for the curve).
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import cells6 as K, compose6 as M

ST = "mix"
RULES = ("", "c0", "c-", "c0 r", "c- r", "c- r tb", "c- r t")


def table(kind):
    d = K.ROOT / f"{ST}/r2_{kind}"; a = K.answers(d)
    return {(q["key"], q["W"], q["j"]): (K.aligned(q, a) if kind == "tol" else K.reading(q, a)) for q in K.lines(d / "queue.jsonl")}


def signs(cells, key, rule, F):
    """(signs for the curve, signs for the boxes)"""
    c, b = {}, {}
    for W, j, _, r, *_ in cells:
        k = (key, W, j); v = dict(different=1, same=-1).get(r, 0); w = None
        if r == "different" and "c" in rule: x = F["center"][k]; v = 1 if x == "different" else -1 if x == "same" and "c-" in rule else 0
        if r in ("unknown", "ref_odd") and "r" in rule: v = dict(different=1, same=-1).get(F["retry"][k], 0)
        if r == "same" and "t" in rule and not F["tol"][k]: w = 0; v = v if "tb" in rule else 0
        c[W, j] = v; b[W, j] = v if w is None else w
    return c, b


def one(a):
    s, ev, cells, boxes, F, ups = a; z, d, P = K.load(s); T = len(d); E = [x[:2] for x in ev]; y = np.zeros(T, int); rows = []
    for p, q in E: y[p:q] = 1
    w = int(M.find_length_rank(np.load(s[1]).reshape(-1, 1), rank=1)); vus = lambda G: float(M.get_metrics(G, y, slidingWindow=w, pred=None, version="opt", thre=250)["VUS-PR"])
    rows.append(dict(rule="P0", arm="", **{f"up{u:g}": vus(d) for u in ups[:1]}, **M.count([tuple(p) for p in P.tolist()], E, T)))
    for rule in RULES:
        c, b = signs(cells, s[0], rule, F)
        for arm, (e, g) in dict(VLM=(c, b), NUM=(M.quota(cells, lambda x: x[5], c), M.quota(cells, lambda x: x[5], b))).items():
            B, _ = M.advise(d, boxes, g); rows.append(dict(rule=rule or "q1", arm=arm, **{f"up{u:g}": vus(M.curve(d, e, u, .5)) for u in ups}, **M.count(B, E, T)))
    return rows


if __name__ == "__main__":
    ups = [float(x) for x in sys.argv[1:]] or [1., 2., 3.]; cells, ev = M.readings(ST, "outbox", None), M.events(ST); F = {k: table(k) for k in ("center", "tol", "retry")}
    bx = {r["key"]: r["boxes"] for r in K.lines(K.ROOT / f"{ST}/q1_outbox/boxes.jsonl")}
    with ProcessPoolExecutor(14) as ex: t = pd.DataFrame([r for x in ex.map(one, [(s, ev[s[0]], cells[s[0]], bx[s[0]], F, ups) for s in K.source(ST)]) for r in x])
    g = t.groupby(["rule", "arm"], sort=False); u = [c for c in t if c.startswith("up")]; o = g.sum(numeric_only=True); o[u] = g[u].mean().round(4)
    for k in ("match", "author"): o.insert(len(u), "F1_" + k, [round(M.f1(r)[k], 4) for _, r in o.iterrows()])
    print(o.drop(columns=["events", "TP", "short_N", "long_N"]).to_string())
