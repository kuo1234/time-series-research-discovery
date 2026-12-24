"""L0R: stored answers under the old and the safe box rules (mixed exploration set), and what the v5 displaced actions were. Exposed data only."""
import json, os, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.environ["VWORK"] + "/p1", os.environ["VWORK"] + "/code"]
import numpy as np, pandas as pd
import core as C1, cells6 as K, compose6 as M, combine6 as B


def fixed_v5():
    d = K.C.WORK / "private/q/fixed"; a = {r["body"]: r["answer"] for r in map(json.loads, open(d / "answers.jsonl"))}; by = {}
    q0 = [json.loads(l) for l in open(d / "queue.jsonl")]; print("fields", sorted(q0[0]))
    for q in q0:
        if q["body"]: by.setdefault((q["f"], q["b"], q["case"]), []).append((q.get("order") or q.get("rows") or q.get("layout"), a[q["body"]]))
    c = Counter()
    for (f, b, case), v in by.items():
        m = [o["ABC".index(x)] if x in ("A", "B", "C") else x for o, x in v]; c[case, m[0] if len(set(m)) == 1 else "split"] += 1
    for k in sorted(c, key=str): print("  v5 fixed", *k, c[k])


def one(a):
    s, ev, cells, boxes, F = a; z, d, P = K.load(s); T = len(d); E = [x[:2] for x in ev]; rows = []; c0, bx = C1.schedule(d, P); allc = {(q["W"], q["j"]): 0 for q in c0}
    def add(name, B0, log=()): rows.append(dict(rule=name, **M.count([x[:3] for x in B0], E, T), **{"did_" + k: n for k, n in Counter(x[1] for x in log).items()}, lost=sum(any(p < e and s0 < q for p, q, _ in P) and not any(x[0] < e and s0 < x[1] for x in B0) for s0, e in E)))
    add("P0", P.tolist())
    for rule in ("", "c0 r", "c- r"):
        g = B.signs(cells, s[0], rule, F)[1]; add((rule or "q1") + " old", M.advise(d, boxes, g)[0]); e = {**allc, **{(W, j): 0 for x in boxes for W in [x["level"]] for j in range(x["interval"][0] // W, (x["interval"][1] - 1) // W + 1)}, **g}
        for n, k in (("safe", {}), ("safe, no top-1% guard", dict(guard=0)), ("safe, no guard, gap cut", dict(guard=0, cellcut=True))): add((rule or "q1") + " " + n, *C1.edit(d, P, e, **k))
    return rows


if __name__ == "__main__":
    try: fixed_v5()
    except Exception as x: print("fixed_v5", repr(x))
    cells, ev = M.readings("mix", "outbox", None), M.events("mix"); F = {k: B.table(k) for k in ("center", "tol", "retry")}; bx = {r["key"]: r["boxes"] for r in K.lines(K.ROOT / "mix/q1_outbox/boxes.jsonl")}
    with ProcessPoolExecutor(12) as ex: t = pd.DataFrame([r for x in ex.map(one, [(s, ev[s[0]], cells[s[0]], bx[s[0]], F) for s in K.source("mix")]) for r in x])
    g = t.groupby("rule", sort=False).sum(numeric_only=True)
    for k in ("match", "author"): g.insert(0, "F1_" + k, [round(M.f1(r)[k], 4) for _, r in g.iterrows()])
    print(g.drop(columns=["events", "TP", "short_N", "long_N"]).fillna(0).to_string())
