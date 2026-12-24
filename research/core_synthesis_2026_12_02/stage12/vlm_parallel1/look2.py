"""DEV: does asking for an agreed position before raising help, and do all located positions together find more events than the highest curve points?"""
import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import judge as J, flow as F, core as C1, cells6 as K, compose6 as M, design1 as D1, round3 as R3, propose as pr
st = "p1dev"; SEC = list(R3.SEC); rd = lambda n: list(csv.DictReader(open(K.C.WORK / f"private/synth/{st}/{n}")))


def one(a):
    s, E, T1 = a; z, d, P = K.load(s); T = len(d); y = np.zeros(T, int); out = []; mp = Counter()
    for p, q in E: y[p:q] = 1
    w = int(M.find_length_rank(np.load(s[1]).reshape(-1, 1), rank=1)); vus = lambda G: float(M.get_metrics(G, y, slidingWindow=w, pred=None, version="opt", thre=250)["VUS-PR"]) if E else np.nan
    base = {(t["W"], t["j"]): F.sign(t) for t in T1}; f = {(t["W"], t["j"]): t.get("first") for t in T1}; via = {(t["W"], t["j"]): t["via"] for t in T1}
    R = {"FULL": lambda k, v: v, "need section": lambda k, v: 0 if v == 1 and k[0] == 60 and f[k] is not None and f[k] not in SEC else v, "drop if NONE": lambda k, v: 0 if v == 1 and f[k] in ("NONE", "UNSURE") else v,
         "retry needs section": lambda k, v: 0 if v == 1 and via[k] == "retry" and k[0] == 60 and f[k] not in SEC else v}
    for n, g in R.items():
        e = {k: g(k, v) for k, v in base.items()}; G = C1.curve(d, e); B = D1.cut(G); wrong = sum(v == 1 and not y[k[0] * k[1]:k[0] * k[1] + k[0]].any() for k, v in e.items()); out.append(dict(arm=n, vus=vus(G), raises=sum(v == 1 for v in e.values()), wrong=wrong, **M.count(B, E, T)))
    for t in T1: t["sgn"] = F.sign(t)
    G = C1.curve(d, base); B = J.boxes_of(G, d, T1, "micro_first"); L = []
    for t in T1:
        if t["sgn"] == 1 and t.get("first") in SEC: a0 = 60 * t["j"] + 5 * SEC.index(t["first"]); L.append(t["micro"] if isinstance(t.get("micro"), int) else a0 + int(np.argmax(d[a0:a0 + 5])))
    hit = lambda S: len({i for i, (p, q) in enumerate(E) if any(p <= x < q for x in S)}); allp = {p for *_, p in B}; more, high = set(allp), set(allp)
    for a, b, p in B:
        x = {q for q in L if a <= q < b and q != p}; more |= x; h = sorted((q for q in pr.local_maxima(d, a, b) if q != p), key=lambda q: (-d[q], q))[:len(x)]; high |= set(h)
    mp.update(events=len(E), main=hit(allp), located=hit(more), height=hit(high), extra=len(more) - len(allp)); return out, mp


by, ev = defaultdict(list), defaultdict(list)
for t in F.route(st).values(): by[t["key"]].append(t)
for r in rd("events_T.csv"): ev[r["key"]].append((int(r["start"]), int(r["end"])))
with ProcessPoolExecutor(8) as ex: R = list(ex.map(one, [(s, ev[s[0]], by[s[0]]) for s in K.source(st)]))
t = pd.DataFrame([x for r, _ in R for x in r]); g = t.groupby("arm", sort=False); o = g.sum(numeric_only=True); o["vus"] = g.vus.mean().round(4); o["F1"] = [round(M.f1(r)["match"], 4) for _, r in o.iterrows()]; print(o[["vus", "F1", "FP", "FN", "raises", "wrong"]].to_string()); print(dict(sum((m for _, m in R), Counter())))
