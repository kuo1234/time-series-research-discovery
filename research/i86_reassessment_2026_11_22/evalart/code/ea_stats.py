"""EVAL-ART-0 statistics and pre-registered labels (EA_PROTOCOL.md sections 4-5).
Usage: python ea_stats.py <per_series_FULL.csv> <per_event_FULL.csv> <OUT>"""
import json, pathlib, sys
import numpy as np, pandas as pd
S, E, OUT = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
NAB = ["NAB_Art", "NAB_AdEx", "NAB_AWS", "NAB_Traffic", "NAB_Tweets"]; NASA = ["MSL", "SMAP"]; ALL = NAB + NASA
XSTAR = ["DIFF", "CHRONOS", "A16_RAW"]; XDESC = ["B16_RAW", "A240_RAW", "B240_RAW", "RAW_APk3_ovl", "SubPCA", "FP", "FIXED", "MP", "POLY", "MIX"]
SMOOTH = ["DIFF", "CHRONOS", "A16_RAW"]; L98 = 1 - 0.05 / 3; NB = 10000; SEED = 9861; MARGIN = -0.02
L = pd.read_csv(S); L = L[L.labeled == True]; Ev = pd.read_csv(E)


def ci(x, lvl): a = (1 - lvl) / 2; return [float(np.quantile(x, a)), float(np.quantile(x, 1 - a))]


def series_contrast(df, a, b, metric, fams, seed):
    W = df.pivot_table(index=["benchmark", "series"], columns="arm", values=metric, aggfunc="first")
    W = W[[a, b]].dropna(); d = (W[a] - W[b]).to_numpy(); lv = W.index.get_level_values(0).to_numpy()
    fs = [f for f in fams if (lv == f).any()]; rng = np.random.default_rng(seed); g = {f: np.flatnonzero(lv == f) for f in fs}
    est = float(np.mean([d[g[f]].mean() for f in fs]))
    bt = np.array([np.mean([d[rng.choice(g[f], len(g[f]))].mean() for f in fs]) for _ in range(NB)])
    return dict(a=a, b=b, metric=metric, est=est, ci95=ci(bt, 0.95), ci98=ci(bt, L98), n_series=int(len(d)),
                n_fam=len(fs), n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()))


def event_contrast(ev, a, b, col, fams, seed, binar=None):
    A = ev[ev.arm == a].set_index(["benchmark", "series", "ev"])[col]; B = ev[ev.arm == b].set_index(["benchmark", "series", "ev"])[col].loc[A.index]
    if binar: A, B = binar(A).astype(float), binar(B).astype(float)
    d = (A - B).to_numpy(); keys = [(i[0], i[1]) for i in A.index]; ser = sorted(set(keys)); sid = np.array([ser.index(k) for k in keys])
    fam = np.array([s[0] for s in ser]); rng = np.random.default_rng(seed); g = {f: np.flatnonzero(fam == f) for f in fams if (fam == f).any()}
    per = np.bincount(sid, weights=d, minlength=len(ser)); cnt = np.bincount(sid, minlength=len(ser))
    bt = []
    for _ in range(NB):
        ix = np.concatenate([rng.choice(v, len(v)) for v in g.values()]); bt.append(per[ix].sum() / max(cnt[ix].sum(), 1))
    return dict(a=a, b=b, col=col, est=float(d.mean()) if len(d) else None, a_mean=float(A.mean()), b_mean=float(B.mean()),
                ci95=ci(np.array(bt), 0.95), ci98=ci(np.array(bt), L98), n_events=int(len(d)), n_series=int(len(ser)))


res = {}
# ---------------- Part A: NAB core labels
Ln = L[L.benchmark.isin(NAB)]; Lc = Ln[Ln.all_clean == True]; En = Ev[Ev.benchmark.isin(NAB)]; Ec = En[En.clean == True]
res["partA_population"] = {"nab_labeled_series": int(Ln.series.nunique()), "all_clean_series": int(Lc.series.nunique()),
                           "nab_events": int((En.arm == "INC").sum()), "clean_events": int((Ec.arm == "INC").sum()),
                           "all_clean_by_family": Lc[Lc.arm == "INC"].benchmark.value_counts().to_dict()}
A = {}
for k, X in enumerate(XSTAR + XDESC):
    A[X] = {"VUS_window": series_contrast(Lc, "INC", X, "VUS", NAB, SEED + k), "VUS_core": series_contrast(Lc, "INC", X, "VUS_core", NAB, SEED + k),
            "AP_window": series_contrast(Lc, "INC", X, "AP", NAB, SEED + k), "AP_core": series_contrast(Lc, "INC", X, "AP_core", NAB, SEED + k),
            "AP_core_masked": series_contrast(Lc, "INC", X, "AP_core_masked", NAB, SEED + k),
            "EVT_window_evt": event_contrast(Ec, "INC", X, "evt_window", NAB, SEED + 100 + k),
            "EVT_core_evt": event_contrast(Ec, "INC", X, "evt_core", NAB, SEED + 100 + k),
            "HIT16": event_contrast(Ec, "INC", X, "peak_to_center", NAB, SEED + 200 + k, binar=lambda s: s <= 16)}
res["partA_contrasts"] = A
status = {}
for X in XSTAR:
    w = A[X]["VUS_window"]["ci98"]; c = A[X]["VUS_core"]["ci98"]; ev = A[X]["EVT_core_evt"]["ci98"]
    st = "SURVIVES" if c[0] > 0 else "REVERSES" if c[1] < 0 else "VANISHES"
    status[X] = dict(window_adv=bool(w[0] > 0), core=st, evt_core_noninferior=bool(ev[0] > MARGIN))
survive = all(s["window_adv"] and s["core"] == "SURVIVES" and s["evt_core_noninferior"] for s in status.values())
artifact = sum(s["window_adv"] and s["core"] in ("VANISHES", "REVERSES") for s in status.values()) >= 2
res["partA_label"] = ("NAB_ADVANTAGE_SURVIVES_CORE" if survive else "NAB_ADVANTAGE_LABEL_WIDTH_DEPENDENT" if artifact else "INCONCLUSIVE")
res["partA_status"] = status
arms = sorted(Lc.arm.unique())
mean_fam = lambda df, m: {a: float(np.mean([df[(df.arm == a) & (df.benchmark == f)][m].mean() for f in NAB if ((df.arm == a) & (df.benchmark == f)).any()])) for a in arms}
res["partA_arm_means"] = {m: mean_fam(Lc, m) for m in ("VUS", "VUS_core", "AP", "AP_core", "AP_core_masked")}
res["partA_event_means"] = {c: {a: float(Ec[Ec.arm == a][c].mean()) for a in arms} for c in ("evt_window", "evt_core")}
res["partA_peak"] = {a: dict(median_peak_to_center=float(Ec[Ec.arm == a].peak_to_center.median()), hit16=float((Ec[Ec.arm == a].peak_to_center <= 16).mean()),
                             hit60=float((Ec[Ec.arm == a].peak_to_center <= 60).mean()), in_window=float(Ec[Ec.arm == a].peak_in_window.mean())) for a in arms}
rk = lambda m: {a: int(r) for a, r in pd.Series(res["partA_arm_means"][m]).rank(ascending=False, method="min").items()}
res["partA_rank_INC"] = {m: rk(m)["INC"] for m in ("VUS", "VUS_core", "AP", "AP_core", "AP_core_masked")}
# ---------------- Part B: temporal-support control (original labels, all 65 DEV)
B = {}
for k, X in enumerate(SMOOTH):
    sx = f"MA240_{X}"
    B[X] = {m: {"vs_INC": series_contrast(L, sx, "INC", m, ALL, SEED + 300 + k), "vs_raw": series_contrast(L, sx, X, m, ALL, SEED + 300 + k),
                "NAB_vs_INC": series_contrast(L, sx, "INC", m, NAB, SEED + 400 + k), "NASA_vs_INC": series_contrast(L, sx, "INC", m, NASA, SEED + 500 + k)}
            for m in ("VUS", "AP", "EVT")}
    B[X]["label"] = "MATCHES_INC_COVERAGE" if (B[X]["VUS"]["vs_INC"]["ci95"][0] > MARGIN and B[X]["AP"]["vs_INC"]["ci95"][0] > MARGIN) else "NOT_MATCHED"
res["partB"] = B
res["partB_arm_means"] = {m: {a: float(np.mean([L[(L.arm == a) & (L.benchmark == f)][m].mean() for f in ALL])) for a in sorted(L.arm.unique())} for m in ("VUS", "AP", "EVT")}
json.dump(res, open(OUT / "ea_stats.json", "w"), indent=1, default=float)
print("EA_STATS_DONE", json.dumps({"partA_label": res["partA_label"], "partA_status": status, "partA_population": res["partA_population"],
                                    "partB": {X: B[X]["label"] for X in SMOOTH}, "rank_INC": res["partA_rank_INC"]}))
