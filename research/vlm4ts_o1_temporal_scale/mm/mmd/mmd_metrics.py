"""MM-D metrics + sealed verdicts (mmd_predictions.md). CPU. Labels opened ONLY here, after scores_manifest.json exists.
Per series x arm: VUS-PR (PRIMARY; TSB-AD generate_curve 'opt', 250, window = find_length_rank(value, 1)), M2 = AP(causal EWMA),
M1 = AP(raw), Orion-unweighted counts at alpha in {0.1, 0.01, 0.001}. RX arms: metric computed per draw, then the pre-specified
per-series mean over the 5 draws (draw-level means and SD also reported). Baselines: saved E-CONFIRM POLY/MP/SubPCA/DIFF/CHRONOS.
Bootstrap: series-level, 2000 draws, seed 20261031. Usage: python mmd_metrics.py <RUN> <OUT>"""
import json, pathlib, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve()
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import ec_sets, g1_pilot_metrics as gp
W, S, SEED, NB, ND = 240, 60, 20261031, 2000, 5
BASE = ["DIFF", "MP", "SubPCA", "POLY", "CHRONOS"]
def causal(x): return pd.Series(x).ewm(span=max(1, int(len(x) * 0.01))).mean().to_numpy()
def one(args):
    G, f = args
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    co = RUN / "VLM4TS"; eu, oc, _, _ = gp.setup(co, co); data = ec_sets.data_dir(RUN, G)
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T, iv, lab = gp.labels(data, f, an); x = pd.read_csv(data / f"{f}.csv")["value"].to_numpy(float)
    win = int(find_length_rank(x.reshape(-1, 1), rank=1)); n = int((T - W) / S) + 1
    z = np.load(OUT / "scores" / G / f"{f}.npz"); sig = {a: eu.align_anomaly_vector(z[a], T, W, S, n) for a in z.files}
    for d in ("baselines", "baselines_chronos"):
        p = RUN / "e_confirm" / "out" / d / G / f"{f}.npz"
        if p.exists():
            zz = np.load(p); sig.update({k: zz[k] for k in zz.files if k in BASE})
    rows = []
    for a, s in sig.items():
        s = np.asarray(s, float); r = {"group": G, "series": f, "arm": a, "labeled": bool(lab.any())}
        if lab.any():
            r.update(VUS=float(generate_curve(lab.astype(int), s, win, "opt", 250)[7]), M2=float(average_precision_score(lab, causal(s))),
                     M1=float(average_precision_score(lab, s)))
        for al in gp.ALPHAS:
            det, thr, _ = eu.compute_detection_intervals(s, al, smoothing=True)
            _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, [tuple(q) for q in det], start=0, end=T - 1, weighted=False)
            r.update({f"tp_{al}": otp, f"fp_{al}": ofp, f"fn_{al}": ofn})
        rows.append(r)
    return rows
def boot(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; rng = np.random.default_rng(SEED); m = d[rng.integers(0, len(d), size=(NB, len(d)))].mean(1)
    return {"mean": round(float(d.mean()), 4), "ci95": [round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)], "n": int(len(d)),
            "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()), "ties": int((np.abs(d) <= 1e-12).sum())}
def main():
    assert (OUT / "scores_manifest.json").exists() and json.loads((OUT / "gate.json").read_text())["pass"]
    sc = json.loads((OUT / "scope.json").read_text()); jobs = [(s["group"], s["series"]) for s in sc["series"]]
    with Pool(16) as p: res = p.map(one, jobs, chunksize=1)
    P = pd.DataFrame([r for rs in res for r in rs]); P.to_csv(OUT / "mmd_per_series_arm.csv", index=False)
    L = P[P.labeled]; rows = []
    for q in ("k1", "k3", "med"):
        rx = L[L.arm.str.startswith(f"RX_{q}_d")]
        agg = rx.groupby(["group", "series"])[["VUS", "M2", "M1"]].mean().reset_index(); agg["arm"] = f"RX_{q}"; rows.append(agg)
    A = pd.concat([L[~L.arm.str.startswith("RX_")][["group", "series", "arm", "VUS", "M2", "M1"]]] + rows)
    A.to_csv(OUT / "mmd_per_series_main.csv", index=False)
    C = {"A3": ["A3"], "NABDEV": ["NABDEV"], "NABU": ["NABU"], "NAB": ["NABDEV", "NABU"]}
    contr = [("AP_k3_ovl", "RX_k3"), ("AP_k1_ovl", "RX_k1"), ("AP_med_ovl", "RX_med"), ("RX_k3", "AP_k3_self"), ("RX_k1", "AP_k1_self"),
             ("AP_k3_ovl", "AP_k3_self"), ("AP_k1_ovl", "AP_k1_self"), ("AP_med_ovl", "AP_med_self"), ("AP_k3_ovl", "AP_k1_ovl"),
             ("AP_k3_ovl", "M0"), ("AP_k3_ovl", "POLY"), ("AP_k3_ovl", "MP"), ("AP_k3_ovl", "CHRONOS"), ("AP_k3_ovl", "AP_med_ovl")]
    Sm = {"scope": {k: sc[k] for k in ("n_series", "encodes", "excluded")}, "contrasts": {}, "macro": {}, "rx_draw": {}}
    for cname, gs in C.items():
        q = A[A.group.isin(gs)]; Sm["macro"][cname] = {m: q.groupby("arm")[m].mean().round(4).to_dict() for m in ("VUS", "M2", "M1")}
        Sm["contrasts"][cname] = {}
        for m in ("VUS", "M2", "M1"):
            pv = q.pivot_table(index=["group", "series"], columns="arm", values=m)
            Sm["contrasts"][cname][m] = {f"{a} - {b}": boot(pv[a] - pv[b]) for a, b in contr if a in pv and b in pv}
        for qq in ("k1", "k3", "med"):
            dm = L[L.group.isin(gs) & L.arm.str.startswith(f"RX_{qq}_d")].groupby("arm").VUS.mean()
            Sm["rx_draw"].setdefault(cname, {})[qq] = {"draw_means": dm.round(4).to_dict(), "sd": round(float(dm.std()), 4)}
    P["base_arm"] = [a[:6] if a.startswith("RX_") else a for a in P.arm]; fa = {}
    for cname, gs in C.items():
        g = P[P.group.isin(gs)].groupby("base_arm")[["tp_0.01", "fp_0.01", "fn_0.01"]].sum().astype(float)
        rxi = [i for i in g.index if i.startswith("RX_")]; g.loc[rxi] = g.loc[rxi] / ND
        g["F1"] = 2 * g["tp_0.01"] / (2 * g["tp_0.01"] + g["fp_0.01"] + g["fn_0.01"]); fa[cname] = g.round(3).to_dict(orient="index")
    Sm["fixed_alpha_0.01"] = fa; Sm["verdicts"] = verdicts(Sm)
    (OUT / "mmd_summary.json").write_text(json.dumps(Sm, indent=1)); print(json.dumps(Sm["verdicts"], indent=1))
def verdicts(S):
    V = {}; c = S["contrasts"]; d1 = c["NAB"]["VUS"]["AP_k3_ovl - RX_k3"]; lo, hi = d1["ci95"]
    V["D1_primary"] = "TEMPORAL_EXCLUSION_SUPPORTED" if lo > 0 else ("RANDOM_EXCLUSION_BETTER" if hi < 0 else "EXCLUSION_NOT_DISTINGUISHABLE_FROM_CARDINALITY")
    V["D1_detail"] = {g: c[g]["VUS"]["AP_k3_ovl - RX_k3"] for g in ("NABDEV", "NABU", "NAB", "A3")}
    k1 = c["NAB"]["VUS"]["AP_k1_ovl - RX_k1"]["mean"]; V["D2_k1_effect_larger"] = bool(k1 > d1["mean"]); V["D2_detail"] = {"k1": k1, "k3": d1["mean"]}
    V["D3_A3_small"] = bool(abs(c["A3"]["VUS"]["AP_k3_ovl - RX_k3"]["mean"]) < 0.01)
    V["D4_median_insensitive"] = bool(abs(c["NAB"]["VUS"]["AP_med_ovl - RX_med"]["mean"]) < 0.01)
    V["D5_cardinality_null"] = bool(abs(c["NAB"]["VUS"]["RX_k3 - AP_k3_self"]["mean"]) < 0.01)
    V["D4_D5_detail"] = {"AP_med_ovl - RX_med": c["NAB"]["VUS"]["AP_med_ovl - RX_med"], "RX_k3 - AP_k3_self": c["NAB"]["VUS"]["RX_k3 - AP_k3_self"]}
    return V
if __name__ == "__main__":
    main()
