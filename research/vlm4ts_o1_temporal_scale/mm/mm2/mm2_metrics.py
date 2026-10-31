"""MM-2 metrics + verdicts (mm2_predictions.md). CPU. Labels are opened ONLY here, after scores_manifest.json exists.
Per series and arm: M1 = AP(point labels, aligned raw), M2 = AP(labels, causal EWMA span=max(1,int(0.01T))),
Orion-unweighted counts at alpha in {0.1, 0.01, 0.001} (upstream compute_detection_intervals, smoothing=True; sealed g1
helpers), signed peak offset per event, VUS-PR (TSB-AD 'opt', 250) for the VUS arm subset. Baselines (DIFF/MP/SubPCA/
POLY/CHRONOS) are the saved E-CONFIRM raw vectors. Usage: python mm2_metrics.py <RUN> <OUT>"""
import json, pathlib, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve()
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import ec_sets, g1_pilot_metrics as gp
W, S, SEED, NB = 240, 60, 20261031, 2000
ARMS = ["M0", "M1", "MR_ovl", "AP_med_self", "AP_med_ovl", "AP_k1_self", "AP_k1_ovl", "AP_k3_self", "AP_k3_ovl",
        "PH_med", "PH_med_ovl", "PH_k3_ovl", "ORIG"]
BASE = ["DIFF", "MP", "SubPCA", "POLY", "CHRONOS"]
VUS_ARMS = {"M0", "PH_med", "AP_med_self", "AP_k1_ovl", "AP_k3_ovl", "MR_ovl", *BASE}
def causal(x):
    return pd.Series(x).ewm(span=max(1, int(len(x) * 0.01))).mean().to_numpy()
def one(args):
    G, ds, f = args
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    co = RUN / "VLM4TS"; eu, oc, _, _ = gp.setup(co, co); data = ec_sets.data_dir(RUN, G)
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T, iv, lab = gp.labels(data, f, an); x = pd.read_csv(data / f"{f}.csv")["value"].to_numpy(float)
    win = int(find_length_rank(x.reshape(-1, 1), rank=1)); n = int((T - W) / S) + 1
    z = np.load(OUT / "scores" / G / f"{f}.npz"); sig = {a: eu.align_anomaly_vector(z[a], T, W, S, n) for a in ARMS}
    for d in ("baselines", "baselines_chronos"):
        p = RUN / "e_confirm" / "out" / d / G / f"{f}.npz"
        if p.exists():
            zz = np.load(p); sig.update({k: zz[k] for k in zz.files if k in BASE})
    rows, cnt = [], []
    for a, s in sig.items():
        s = np.asarray(s, float); r = {"group": G, "dataset": ds, "series": f, "T": T, "events": len(iv), "arm": a}
        if lab.any():
            r["M1"] = float(average_precision_score(lab, s)); r["M2"] = float(average_precision_score(lab, causal(s)))
            if a in VUS_ARMS: r["VUS"] = float(generate_curve(lab.astype(int), s, win, "opt", 250)[7])
            offs = []
            for (lo, hi) in iv:
                L, R = max(0, lo - 120), min(T, hi + 121); offs.append(int(L + np.argmax(s[L:R])) - (lo + hi) / 2)
            r["peak_offset_median"] = float(np.median(offs))
        rows.append(r)
        for al in gp.ALPHAS:
            det, thr, _ = eu.compute_detection_intervals(s, al, smoothing=True)
            _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, [tuple(q) for q in det], start=0, end=T - 1, weighted=False)
            cnt.append({"group": G, "series": f, "arm": a, "alpha": al, "otp": otp, "ofp": ofp, "ofn": ofn, "n_det": len(det)})
    return rows, cnt
def boot(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; rng = np.random.default_rng(SEED)
    m = d[rng.integers(0, len(d), size=(NB, len(d)))].mean(1)
    return {"mean": round(float(d.mean()), 4), "ci95": [round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)],
            "n": int(len(d)), "pos": int((d > 0).sum()), "neg": int((d < 0).sum())}
def main():
    assert (OUT / "scores_manifest.json").exists(), "scores must be hashed before labels are read"
    jobs = [(G, ds, f) for G in ("A3", "NABDEV", "A4", "NABU") for ds, f in ec_sets.members(RUN, G)]
    with Pool(16) as p: res = p.map(one, jobs, chunksize=1)
    P = pd.DataFrame([r for rs, _ in res for r in rs]); C = pd.DataFrame([c for _, cs in res for c in cs])
    info = json.loads((OUT / "real_info.json").read_text())
    P["multiphase"] = [bool((info[f"{g}/{s}"]["n_phases"] or 0) >= 2 and info[f"{g}/{s}"]["acf_h"] >= 0.3) for g, s in zip(P.group, P.series)]
    P.to_csv(OUT / "mm2_per_series.csv", index=False); C.to_csv(OUT / "mm2_counts.csv", index=False)
    Sm = {}
    for G in ("A3", "NABDEV", "A4", "NABU"):
        q = P[P.group == G]; piv = {m: q.pivot_table(index="series", columns="arm", values=m) for m in ("M1", "M2", "VUS")}
        s = {"n_series": int(q.series.nunique()), "macro": {m: piv[m].mean().round(4).to_dict() for m in piv}, "d_vs_M0": {}}
        for a in ARMS + BASE:
            if a == "M0" or a not in piv["M2"]: continue
            s["d_vs_M0"][a] = {m: boot(piv[m][a] - piv[m]["M0"]) for m in ("M1", "M2") if a in piv[m]}
        mp = q[q.arm == "M0"].set_index("series").multiphase; s["n_multiphase"] = int(mp.sum())
        if mp.sum() >= 3:
            s["PH_med_minus_M0_M2_multiphase"] = boot((piv["M2"]["PH_med"] - piv["M2"]["M0"])[mp[mp].index])
        pa = C[C.group == G].groupby(["arm", "alpha"])[["otp", "ofp", "ofn"]].sum().reset_index()
        pa["F1"] = [gp.f1(r.otp, r.ofp, r.ofn) for r in pa.itertuples()]
        s["orion_F1"] = {a: {str(al): round(float(v), 4) for al, v in zip(g.alpha, g.F1)} for a, g in pa.groupby("arm")}
        s["orion_F1max"] = {a: round(float(g.F1.max()), 4) for a, g in pa.groupby("arm")}
        s["orion_FP_alpha0.01"] = {a: int(g[g.alpha == 0.01].ofp.sum()) for a, g in pa.groupby("arm")}
        s["peak_offset_median"] = q.groupby("arm").peak_offset_median.median().round(1).to_dict()
        Sm[G] = s
    Sm["verdicts"] = verdicts(Sm)
    (OUT / "mm2_summary.json").write_text(json.dumps(Sm, indent=1)); print(json.dumps(Sm["verdicts"], indent=1))
def verdicts(S):
    V, G4 = {}, ("A3", "NABDEV", "A4", "NABU")
    d = {G: S[G]["d_vs_M0"]["PH_med"]["M2"] for G in G4}
    up = sum(d[G]["ci95"][0] > 0 for G in G4); harm = any(d[G]["ci95"][1] < -0.01 for G in G4)
    V["R1_PH_candidate"] = "MEMORY_PH_CANDIDATE" if (up >= 2 and not harm) else "PH_NO_REAL_INCREMENT"
    V["R1_detail"] = {G: d[G] for G in G4}
    V["R2_A3_PH_small"] = bool(-0.01 <= d["A3"]["mean"] <= 0.03)
    k1 = {G: S[G]["d_vs_M0"]["AP_k1_ovl"]["M2"]["mean"] for G in G4}
    V["R3_kNN_A3A4_worse_NAB_not"] = bool(k1["A3"] < 0 and k1["A4"] < 0 and k1["NABDEV"] >= 0 and k1["NABU"] >= 0); V["R3_detail"] = k1
    V["R4_self_leak"] = {G: round(S[G]["macro"]["M2"]["AP_k1_self"] - S[G]["macro"]["M2"]["AP_k1_ovl"], 4) for G in G4}
    V["R4_pass"] = all(v < 0 for v in V["R4_self_leak"].values())
    V["R5_LOO"] = {G: S[G]["d_vs_M0"]["M1"]["M2"]["mean"] for G in G4}; V["R5_pass"] = all(abs(v) < 0.01 for v in V["R5_LOO"].values())
    V["R6_allpairs_NAB"] = {G: S[G]["d_vs_M0"]["AP_med_self"]["M2"]["mean"] for G in ("NABDEV", "NABU")}
    V["R6_pass"] = all(v > 0 for v in V["R6_allpairs_NAB"].values())
    mem = ["M0", "M1", "MR_ovl", "AP_med_self", "AP_med_ovl", "AP_k1_ovl", "AP_k3_ovl", "AP_k3_self", "PH_med", "PH_med_ovl", "PH_k3_ovl"]
    gap = {}
    for G in ("A3", "A4"):
        mm = S[G]["macro"]["M1"]; bm = max(mm.get(b, -1) for b in BASE); gap[G] = round(bm - max(mm[a] for a in mem), 4)
    V["R7_gap_best_baseline_minus_best_memory_M1"] = gap; V["R7_pass"] = all(g > 0.2 for g in gap.values())
    return V
if __name__ == "__main__":
    main()
