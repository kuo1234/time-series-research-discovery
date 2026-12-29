"""From cell readings to a changed curve and changed boxes (section 6 of the handoff), and their scores. Truth is read here.

    compose6.py SET REF [DRAW] [UP DOWN]
"""
import csv, sys, os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import cells6 as K, ro5, vp_common as C
from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.utils.slidingWindows import find_length_rank


def readings(st, ref, draw):
    """{key: [(W, j, roles, reading, score, num)]}. A cell answered SAME twice stays same_unchecked until Q2 agrees."""
    a, ok = K.answers(K.ROOT / f"{st}/q1_{ref}"), None
    if draw:
        d = K.ROOT / f"{st}/q2_{ref}_{draw}"; b = K.answers(d); ok = {(q["key"], q["W"], q["j"]): K.aligned(q, b) for q in K.lines(d / "queue.jsonl")}
    out = defaultdict(list)
    for q in K.lines(K.ROOT / f"{st}/q1_{ref}/queue.jsonl"):
        r = K.reading(q, a)
        if r == "same" and draw and not ok[q["key"], q["W"], q["j"]]: r = "same_unchecked"
        out[q["key"]].append((q["W"], q["j"], q["roles"], r, q["score"], q.get("num")))
    return out


def signs(cells):
    return {(W, j): dict(different=1, same=-1).get(r, 0) for W, j, _, r, *_ in cells}


def curve(d, e, up, down):
    """+ adds up*std with 8-point ramps, - removes the share `down` above the mean. Finer cells win over coarser ones."""
    T = len(d); s = np.zeros(T); w = np.zeros(T)
    for (W, j), v in sorted(e.items(), key=lambda x: -x[0][0]):
        if v: l = np.arange(W); i = slice(W * j, W * j + W); s[i] = v; w[i] = np.minimum(1, np.minimum((l + 1) / 8, (W - l) / 8))
    G, m = d.copy(), d.mean(); u, n = s > 0, s < 0; G[u] += up * d.std() * w[u]; G[n] -= down * np.maximum(G[n] - m, 0)
    return G


def groups(js):
    out = []
    for j in js:
        if out and j == out[-1][-1] + 1: out[-1].append(j)
        else: out.append([j])
    return out


def advise(d, boxes, e, add=True):
    """Returns the new boxes [(a, b, peak)] and the advice counts."""
    out, n = [], Counter()
    for x in boxes:
        a, b = x["interval"]; W, J = x["level"], x["cells"]; v = [e.get((W, j), 0) for j in J]
        if not J or 1 not in v:
            if J and x["coverage"] == "full" and all(t == -1 for t in v): n["drop"] += 1
            else: out.append((a, b)); n["keep"] += 1
            continue
        lo = 0
        while v[lo] == -1: lo += 1
        hi = len(v) - 1
        while v[hi] == -1: hi -= 1
        parts, cur = [], [J[lo]]
        if x["coverage"] == "full":
            for j, t in list(zip(J, v))[lo + 1:hi + 1]:
                if t == -1:
                    if cur: parts.append(cur); cur = []
                else: cur.append(j)
            if cur: parts.append(cur)
            good = [p for p in parts if any(e.get((W, j)) == 1 for j in p)]                 # a side without a "different" cell is no second event
            parts = [q for i, q in enumerate(parts) if q in good] or parts
        else: parts = [[J[lo], J[hi]]]
        iv = [(max(a, W * p[0]), min(b, W * p[-1] + W)) for p in parts]; out += iv
        n["split" if len(iv) > 1 else "trim" if iv != [(a, b)] else "keep"] += 1
    if add:
        js = sorted(j for (W, j), t in e.items() if W == 60 and t == 1 and not any(s < 60 * j + 60 and 60 * j < z for s, z in (x["interval"] for x in boxes)))
        for g in groups(js): out.append((60 * g[0], 60 * g[-1] + 60)); n["add"] += 1
    seg = []
    for a, b in sorted(out):
        if seg and a < seg[-1][1]: seg[-1][1] = max(b, seg[-1][1])
        else: seg.append([a, b])
    return [(a, b, a + int(np.argmax(d[a:b]))) for a, b in seg], n


def count(seg, ev, T):
    lab, al = np.zeros(T, bool), np.zeros(T, bool); c = Counter(boxes=len(seg), events=len(ev))
    for a, b in ev: lab[a:b] = True
    for a, b, _ in seg: al[a:b] = True
    c["outside"] = int((al & ~lab).sum()); c["FP"] = sum(not lab[a:b].any() for a, b, _ in seg); i = k = 0
    while i < len(seg) and k < len(ev):                       # maximum one-to-one matching of ordered disjoint intervals
        (a, b, _), (s, e) = seg[i], ev[k]
        if a < e and s < b: c["match"] += 1; i += 1; k += 1
        elif b <= s: i += 1
        else: k += 1
    for s, e in ev:
        t = "short" if e - s <= 60 else "long"; hit = [x for x in seg if x[0] < e and s < x[1]]; c["TP"] += len(hit); c["FN"] += not hit; c[t + "_N"] += 1; c[t + "_C"] += bool(hit); c[t + "_P"] += any(s <= p < e for *_, p in seg)
        c["alone"] += any(sum(x[0] < z and q < x[1] for q, z in ev) == 1 for x in hit)
    return c


def f1(c):
    d = lambda a, b: 2 * a / b if b else 0.
    return dict(author=d(c["TP"], 2 * c["TP"] + c["FP"] + c["FN"]), match=d(c["match"], c["boxes"] + c["events"]))


def quota(cells, value, e):
    """Same number of + and - inside each file and level, given to the cells with the largest and smallest value."""
    out = {}
    for W in K.LEVELS:
        c = [(x[0], x[1]) for x in cells if x[0] == W and x[3] != "not_sent"]; v = {(x[0], x[1]): value(x) for x in cells if x[0] == W and x[3] != "not_sent"}
        o = sorted(c, key=lambda k: (-v[k], k)); up, dn = (sum(e[k] == s for k in c) for s in (1, -1)); out.update({k: 1 for k in o[:up]}); out.update({k: -1 for k in o[len(o) - dn:]} if dn else {})
    return out


def shuffle(key, cells, e, rep=0):
    out = {}; r = np.random.Generator(np.random.PCG64(int(ro5.sha(f"v6|perm|{key}|{rep}")[:16], 16)))
    for W in K.LEVELS:
        c = [(x[0], x[1]) for x in cells if x[0] == W and x[3] != "not_sent"]
        if c: out.update(dict(zip(c, r.permutation([e[k] for k in c]).tolist())))
    return out


def events(st):
    ev = defaultdict(list); r = C.env("V2WORK") if st == "dev" else C.WORK
    for x in csv.DictReader(open(r / f"private/synth/{st}/events_T.csv")): ev[x["key"]].append((int(x["start"]), int(x["end"]), x.get("kind", "")))
    return ev


def one(a):
    s, ev, cells, boxes, up, down, vus = a; z, d, P = K.load(s); T = len(d); E = [x[:2] for x in ev]; y = np.zeros(T, int)
    for p, q in E: y[p:q] = 1
    base = signs(cells); arms = dict(VLM=base, NUM=quota(cells, lambda x: x[5], base), SCORE=quota(cells, lambda x: x[4], base), PERM=shuffle(s[0], cells, base)); rows, conf = [], Counter()
    for W, j, _, r, *_ in cells:
        k = [t[2] for t in ev if t[0] < W * j + W and W * j < t[1]]; conf["long" if any(x.startswith("long") for x in k) else "event" if k else "normal", W, r] += 1
    w = int(find_length_rank(np.load(s[1]).reshape(-1, 1), rank=1)); v = lambda G: float(get_metrics(G, y, slidingWindow=w, pred=None, version="opt", thre=250)["VUS-PR"]) if vus and 0 < y.sum() < T else np.nan
    rows.append(dict(key=s[0], arm="P0", vus=v(d), **count([tuple(p) for p in P.tolist()], E, T)))
    for n, e in arms.items():
        B, m = advise(d, boxes, e); rows.append(dict(key=s[0], arm=n, vus=v(curve(d, e, up, down)), **count(B, E, T), **{"did_" + k: c for k, c in m.items()}))
    return rows, conf


def run(st, ref, draw=None, up=1., down=.5, vus=True):
    cells, ev = readings(st, ref, draw), events(st); bx = {r["key"]: r["boxes"] for r in K.lines(K.ROOT / f"{st}/q1_{ref}/boxes.jsonl")}
    if st == "long": ev = {k: [(a, b, "long") for a, b, _ in v] for k, v in ev.items()}
    with ProcessPoolExecutor(14) as ex: R = list(ex.map(one, [(s, ev[s[0]], cells[s[0]], bx[s[0]], up, down, vus) for s in K.source(st)]))
    conf = sum((c for _, c in R), Counter()); t = pd.DataFrame([r for x, _ in R for r in x])
    print(f"== {st} {ref} {draw} up={up} down={down}"); print(pd.Series({(a, b, c): n for (a, b, c), n in conf.items()}).unstack().fillna(0).astype(int).to_string())
    g = t.groupby("arm", sort=False).sum(numeric_only=True).drop(columns="vus"); g.insert(0, "VUS", t.groupby("arm").vus.mean().round(4))
    for k in ("author", "match"): g.insert(1, "F1_" + k, [round(f1(r)[k], 4) for _, r in g.iterrows()])
    print(g.round(4).to_string(), flush=True); return t


if __name__ == "__main__":
    a = sys.argv[1:]; run(a[0], a[1], a[2] if len(a) > 2 and a[2] != "-" else None, *(float(x) for x in a[3:5]))
