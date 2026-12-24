"""Scores of one synthetic batch and its fixed questions. Truth is read only here, after all answers are stored.

    judge.py series SET        SET = p1dev | p1check | p1shift
    judge.py fixed SET         SET = fixdev | fixcheck
"""
import csv, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.environ["VWORK"] + "/p1", os.environ["VWORK"] + "/code"]
import numpy as np, pandas as pd
import core as C1, cells6 as K, compose6 as M, flow as F, round3 as R3, design1 as D1, ro5

GATES = ("off", "veto", "same", "over", "strict")


def quota(cells, value, e, d):
    """Same number of raises and lowerings per file, width and inside or outside of the original boxes."""
    out = {}
    for g in {(c["W"], c["inside"]) for c in cells}:
        c = [x for x in cells if (x["W"], x["inside"]) == g]; o = sorted(c, key=lambda x: (-value(x), x["j"])); up, dn = (sum(e[x["W"], x["j"]] == s for x in c) for s in (1, -1))
        for i, x in enumerate(o): out[x["W"], x["j"]] = 1 if i < up else -1 if i >= len(o) - dn else 0
    return out


def boxes_of(d2, d, cells, how):
    """Boxes of the changed curve; the peak may move to the answered position of the best-ranked located cell inside."""
    out = []; loc = []
    for t in cells:
        if t["sgn"] != 1 or t.get("first") not in list(R3.SEC): continue
        a = 60 * t["j"] + 5 * R3.SEC.index(t["first"]); f = a + int(np.argmax(d[a:a + 5])); m = t.get("micro"); p = f if how == "first" else m if isinstance(m, int) else f if how == "micro_first" else None
        if p is not None: loc.append(p)
    for a, b, p in D1.cut(d2):
        if how != "raw": p = next((q for q in loc if a <= q < b), a + int(np.argmax(d[a:b])) if how == "old" else p)
        out.append((a, b, p))
    return out


def one(a):
    s, info, ev, T1, reps = a; z, d, P = K.load(s); T = len(d); E = [x[:2] for x in ev]; y = np.zeros(T, int); rows, safe = [], Counter()
    for p, q in E: y[p:q] = 1
    w = int(M.find_length_rank(np.load(s[1]).reshape(-1, 1), rank=1)); vus = lambda G: float(M.get_metrics(G, y, slidingWindow=w, pred=None, version="opt", thre=250)["VUS-PR"]) if E else np.nan
    def add(arm, G, B0):
        c = M.count([x[:3] for x in B0], E, T); c["new_miss"] = sum(any(p < e and s0 < q for p, q, _ in P) and not any(x[0] < e and s0 < x[1] for x in B0) for s0, e in E); c["normal"] = int((y == 0).sum()); c["T"] = T
        rows.append(dict(info, arm=arm, vus=vus(G) if G is not None else np.nan, **c))
    add("BASE", d, P.tolist()); m = np.zeros(T, bool)
    for p, q, _ in P: m[p:q] = True
    asked = [t for t in T1 if t["views"]]
    for t in T1: t["inside"] = bool(m[t["W"] * t["j"]:t["W"] * t["j"] + t["W"]].any()); t["sgn"] = F.sign(t)
    S = {g: {(t["W"], t["j"]): F.sign(t, g) for t in T1} for g in GATES}; e = S["veto"]; G0 = C1.curve(d, e); add("FULL", G0, D1.cut(G0))
    for g in GATES:
        if g != "veto": G = C1.curve(d, S[g]); add("gate_" + g, G, D1.cut(G))
    for n, f in (("up_only", lambda v: max(v, 0)), ("down_only", lambda v: min(v, 0))): G = C1.curve(d, {k: f(v) for k, v in e.items()}); add(n, G, D1.cut(G))
    G = C1.curve(d, {(t["W"], t["j"]): 0 if t["via"] == "retry" else t["sgn"] for t in T1}); add("no_retry", G, D1.cut(G))
    raw = {(t["W"], t["j"]): dict(D=1, S=-1).get(t["q1"], 0) for t in T1}; G = C1.curve(d, raw); add("q1_only", G, D1.cut(G))
    for u in (1., 3.): G = C1.curve(d, e, u); add(f"up{u:g}", G, D1.cut(G))
    zero = {(t["W"], t["j"]): 0 for t in T1}
    ctl = dict(NUM=lambda t: t["num"], SCORE=lambda t: t["top"])
    for r in range(reps): o = {(t["W"], t["j"]): v for t, v in zip(asked, np.random.Generator(np.random.PCG64([4218402, int(ro5.sha(s[0])[:16], 16) % 2**63, r])).random(len(asked)))}; ctl[f"PERM{r}"] = lambda t, o=o: o[t["W"], t["j"]]
    for n, f in ctl.items(): G = C1.curve(d, {**zero, **quota(asked, f, e, d)}); add(n, G, D1.cut(G))
    for how in ("old", "first", "micro", "micro_first"): add("peak_" + how, None, boxes_of(G0, d, T1, how))
    add("edit", None, C1.edit(d, P, e, guard=0)[0]); add("edit_guard", None, C1.edit(d, P, e)[0])
    for t in asked:
        W, j = t["W"], t["j"]; k = [x[2] for x in ev if x[0] < W * j + W and W * j < x[1]]; kind = "normal" if not k else "long" if any(x.startswith("long") for x in k) else "event"
        for g in ("off", "veto", "strict"): safe[g, kind, W, S[g][W, j]] += 1
    return rows, safe


def table(st):
    rd = lambda n: list(csv.DictReader(open(K.C.WORK / f"private/synth/{st}/{n}"))); info = {r["key"]: dict(key=r["key"], family=int(r["family"]), base=int(r["base"]), variant=r["variant"]) for r in rd("map.csv")}; ev = defaultdict(list)
    for r in rd("events_T.csv"): ev[r["key"]].append((int(r["start"]), int(r["end"]), r["kind"]))
    by = defaultdict(list)
    for t in F.route(st).values(): by[t["key"]].append(t)
    with ProcessPoolExecutor(12) as ex: R = list(ex.map(one, [(s, info[s[0]], ev[s[0]], by[s[0]], 3 if st == "p1dev" else 20) for s in K.source(st)]))
    t = pd.DataFrame([r for x, _ in R for r in x]); t["arm"] = t["arm"].str.replace(r"PERM\d+", "PERM", regex=True); return t.fillna({c: 0 for c in t.columns if c != "vus"}), sum((c for _, c in R), Counter())


def show(t):
    g = t.groupby("arm", sort=False); n = t[t.arm == "BASE"].shape[0]; k = g.size() / n; o = g.sum(numeric_only=True).drop(columns=["family", "base"]).div(k, axis=0); o["vus"] = g.vus.mean().round(4)
    for q in ("match", "author"): o.insert(0, "F1_" + q, [round(M.f1(r)[q], 4) for _, r in o.iterrows()])
    o.insert(0, "VUS", o.pop("vus")); o["FP/10k"] = (1e4 * o["FP"] / o["T"]).round(2); o["FPR%"] = (100 * o["outside"] / o["normal"]).round(2); print(o.drop(columns=["TP", "T", "normal", "events", "outside"]).round(4).to_string())


def paired(t, a, b, col="vus", draws=10000):
    """Mean difference with bases redrawn inside each family, all variants of a base together, and the worst leave-one-family-out value."""
    p = t.groupby(["arm", "family", "base", "variant"])[col].mean().unstack("arm"); x = (p[a] - p[b]).dropna().reset_index(name="v"); s = x.groupby(["family", "base"]).v.agg(["sum", "size"]).reset_index(); r = np.random.Generator(np.random.PCG64(4218402)); num = den = 0
    for _, q in s.groupby("family"): i = r.integers(0, len(q), (draws, len(q))); num = num + q["sum"].to_numpy()[i].sum(1); den = den + q["size"].to_numpy()[i].sum(1)
    lo, hi = np.percentile(num / den, [2.5, 97.5]); lofo = min(x[x.family != f].v.mean() for f in x.family.unique()); return dict(diff=round(100 * x.v.mean(), 2), lo=round(100 * lo, 2), hi=round(100 * hi, 2), worst_without_family=round(100 * lofo, 2))


def series(st):
    t, safe = table(st); out = K.C.WORK / "public/p1"; out.mkdir(parents=True, exist_ok=True); t.to_csv(out / f"{st}_files.csv.gz", index=False); show(t)
    for b in ("BASE", "NUM", "SCORE", "PERM", "gate_strict", "gate_off"): print("FULL -", b, paired(t, "FULL", b))
    p = t[t.arm.isin(["BASE", "FULL", "gate_strict", "NUM"])].groupby(["variant", "arm"]).agg(vus=("vus", "mean"), FP=("FP", "sum"), FN=("FN", "sum"), short_P=("short_P", "sum"), short_N=("short_N", "sum")).round(3).unstack("arm"); print(p[["vus", "FP", "FN"]].to_string())
    print(pd.Series({(g, k, W, v): n for (g, k, W, v), n in safe.items()}).unstack().fillna(0).astype(int).sort_index().to_string())
    q = F.route(st).values(); print("cells", len(q), "asked", sum(bool(x["views"]) for x in q), Counter(x["why"] for x in q)); u = Counter()
    for s in ("q1", "retry", "center", "over", "first", "micro"):
        for x in F.load(st, s)[0]: u[x["key"], s != "over"] += len(x["views"])
    v = [n for (k, m), n in u.items() if m]; print("views per file on the main route: mean", round(np.mean(v), 1), "max", max(v))


def fixed(st):
    n = defaultdict(Counter)
    for t in F.route(st).values():
        c = n[t["case"]]; c["q1 " + t["q1"]] += 1
        for g in GATES: c[f"{g} {dict([(1, 'raise'), (-1, 'lower'), (0, 'keep')])[F.sign(t, g)]}"] += 1
    r = pd.DataFrame(n).T.fillna(0).astype(int); print(r[sorted(r.columns)].T.to_string())


if __name__ == "__main__":
    dict(series=series, fixed=fixed)[sys.argv[1]](sys.argv[2])
