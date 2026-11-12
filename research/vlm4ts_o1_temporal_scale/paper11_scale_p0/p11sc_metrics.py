"""PAPER11-SCALE-P0 metrics (PAPER11_SCALE_P0_PROTOCOL.md). CPU. Derived from the sealed PAPER11-MA-P0 p11ma_metrics.py (itself from Paper11-C p11_metrics.py); Derived from the sealed Paper11-C p11_metrics.py: identical label reader,
VUS/M1/M2, repo-rule F1 counts, bootstrap and family aggregation; only arms, contrasts, aggregates and parity references differ.
Opens labels ONLY here, and only after the score stage finished (gate.json status DONE; scores_manifest sha re-verified).
Per series x arm: VUS-PR (TSB-AD generate_curve 'opt', 250, win = find_length_rank(value, 1)), M1 = AP(raw), M2 = AP(causal EWMA)
-- the MM-D mmd_metrics.one formulas -- for series with >= 1 label point; repo-rule TP/FP/FN at gp.ALPHAS for ALL series
(no-event series contribute FP to the benchmark-pooled F1), F1 = 2TP/(2TP+FP+FN), F1-max = max over alphas of the pooled F1.
Arms: ORIG, FIXED (= M0), OEWK, C (aligned with align_anomaly_vector); baselines DIFF, MP, SubPCA, POLY, CHRONOS (+P-only extras).
Post-label evaluator parity (TECH_STOP before any statistic): see PARITY below.
Smoke (P11_SYNLABEL=1): synthetic labels (one block of 5% T per series, seed 20261109), no real label file is opened.
Usage: python p11_metrics.py <RUN> <SCORE_OUT> <OUT> <series_manifest.csv> <refdir>"""
import json, os, pathlib, sys, hashlib
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
RUN, SO, OUT, MANCSV, REF = (pathlib.Path(a).resolve() for a in sys.argv[1:6])
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
SYN = os.environ.get("P11_SYNLABEL") == "1"; SEED, NB = 20261109, 10000; W, S = 240, 60
VIT = ["ORIG", "FIXED", "PONLY_M0", "FULL", "P_ONLY", "L_ONLY", "M_ONLY"]; BASE = ["DIFF", "MP", "SubPCA", "POLY", "CHRONOS"]; PONLY = ["ROLLMAD", "STL", "IForest", "ARIMA", "TIMESFM"]
CONTRASTS = {"SP": ("P_ONLY", "FULL"), "SL": ("L_ONLY", "FULL"), "SM": ("M_ONLY", "FULL"), "dOEWK": ("FULL", "FIXED"), "dFIX": ("FIXED", "ORIG"),
             "SUPP_PONLY_M0": ("PONLY_M0", "FIXED")}
PRIMARY_FAMILY = ["SP", "SL", "SM"]                          # Holm family for the three P1 equal-weight tests (pre-specified)
SEEDTAG = {"dOEWK": 5, "dFIX": 4}                              # same bootstrap stream as Paper11-C dOEWK / dFIX -> exact CI parity
EXCL_KFALLBACK = {"YAHOOA1_real_54", "YAHOOA1_real_62"}; DEDUP_DROP = {"A4Benchmark-TS4", "YAHOOA1_real_33", "YAHOOA1_real_49", "YAHOOA1_real_53"}
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def causal(x): return pd.Series(x).ewm(span=max(1, int(len(x) * 0.01))).mean().to_numpy()
def labels(b, f, data, T):
    if SYN:
        g = np.random.default_rng([SEED, int(hashlib.sha256(f.encode()).hexdigest()[:8], 16)]); L = max(3, int(0.05 * T)); a = int(g.integers(0, T - L))
        lab = np.zeros(T, bool); lab[a:a + L] = True; return T, [(a, a + L - 1)], lab
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    return gp.labels(data, f, an)
def one(args):
    b, f = args
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    co = RUN / "VLM4TS"; eu = gp.load(co / "src" / "evaluation" / "evaluation_utils.py", "eu")
    p = pc.paths(RUN, b, f); x = pd.read_csv(p["data"] / f"{f}.csv")["value"].to_numpy(float); T = len(x)
    T2, iv, lab = labels(b, f, p["data"], T); assert T2 == T
    win = int(find_length_rank(x.reshape(-1, 1), rank=1)); n = pc.nwin(T)
    z = np.load(p["vit"]); s = np.load(SO / "scores" / b / f"{f}.npz")
    sig = {"ORIG": eu.align_anomaly_vector(z["ORIG"], T, W, S, n), "FIXED": eu.align_anomaly_vector(z["FIXED"], T, W, S, n),
           "PONLY_M0": eu.align_anomaly_vector(z["PONLY"], T, W, S, n)}
    for a in ("FULL", "P_ONLY", "L_ONLY", "M_ONLY"): sig[a] = eu.align_anomaly_vector(s[a], T, W, S, n)
    kind, G, ds = pc.BENCH[b]
    bdirs = ([RUN / "e_confirm" / "out" / d / G for d in ("baselines", "baselines_chronos")] if kind == "ec"
             else [RUN / "e_expand" / "out" / d / "P" for d in ("baselines", "baselines_chronos", "baselines_timesfm")])
    for d in bdirs:
        q = d / f"{f}.npz"
        if q.exists():
            zz = np.load(q); sig.update({k: zz[k] for k in zz.files if k in BASE + PONLY})
    rows, cnt = [], []
    for a, v in sig.items():
        v = np.asarray(v, float); assert v.shape[0] == T, (b, f, a, v.shape)
        r = dict(benchmark=b, series=f, arm=a, T=T, labeled=bool(lab.any()), label_points=int(lab.sum()), events=len(iv), win=win, stratum=stratum(iv))
        if lab.any():
            r.update(VUS=float(generate_curve(lab.astype(int), v, win, "opt", 250)[7]), M1=float(average_precision_score(lab, v)), M2=float(average_precision_score(lab, causal(v))))
        rows.append(r)
        for al in gp.ALPHAS:
            det, thr, _ = eu.compute_detection_intervals(v, al, smoothing=True); det = [tuple(map(int, q)) for q in det]
            rec = eu.make_window_eval_record(iv, det, threshold=thr)
            cnt.append(dict(benchmark=b, series=f, arm=a, alpha=al, tp=int(rec["TP"]), fp=int(rec["FP"]), fn=int(rec["FN"])))
    return rows, cnt
def stratum(iv):                                            # E-EXPAND ex_metrics.stratum, verbatim
    L = [b - a + 1 for a, b in iv]
    if not L:
        return "NONE"
    if all(l <= 2 for l in L):
        return "POINT"
    if all(3 <= l <= 32 for l in L):
        return "SHORT"
    if all(l > 32 for l in L):
        return "LONG"
    return "MIXED"
def strata(L, metric):
    """Mechanism stratification (descriptive; fixed E-EXPAND definition from GT event lengths; never used as a router):
    per stratum, series-weighted mean of the paired contrast, bootstrap stratified by benchmark (B = 10,000)."""
    Q = L[L.labeled]; piv = Q.pivot_table(index=["benchmark", "series", "stratum"], columns="arm", values=metric).reset_index(); out = {}
    for cn in ("SP", "SL", "SM", "dOEWK"):
        x, y = CONTRASTS[cn]; piv["d"] = piv[x] - piv[y]; out[cn] = {}
        for k, st in enumerate(("POINT", "SHORT", "LONG", "MIXED")):
            q = piv[piv.stratum == st]
            if len(q) < 3: out[cn][st] = {"n": int(len(q))}; continue
            rng = np.random.default_rng([SEED, 900 + k, list(CONTRASTS).index(cn)]); groups = [g.d.to_numpy() for _, g in q.groupby("benchmark")]
            m = np.array([np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]).mean() for _ in range(NB)])
            lo, hi = np.quantile(m, .025), np.quantile(m, .975)
            out[cn][st] = {"n": int(len(q)), "benchmarks": q.groupby("benchmark").size().to_dict(), "mean": float(q.d.mean()), "ci95": [float(lo), float(hi)],
                           "gain": int((q.d > 0).sum()), "harm": int((q.d < 0).sum()), "label": label_of(lo, hi)}
    return out
def f1(tp, fp, fn): return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
def bmean(d, rng, nb=NB):
    d = np.asarray(d, float); i = rng.integers(0, len(d), size=(nb, len(d))); return d[i].mean(1)
def summ_ci(m, pt): return {"mean": float(pt), "ci95": [float(np.quantile(m, .025)), float(np.quantile(m, .975))]}
def label_of(lo, hi, band=0.01):
    return "GAIN" if lo > 0 else "HARM" if hi < 0 else "NO_MATERIAL" if (lo >= -band and hi <= band) else "INCONCLUSIVE"
def stats(L, metric, keep=None):
    """Per-benchmark paired contrasts + equal-weight family means (stratified bootstrap); keep = optional series filter."""
    Q = L[L.labeled] if keep is None else L[L.labeled & L.series.isin(keep)]
    piv = Q.pivot_table(index=["benchmark", "series"], columns="arm", values=metric)
    out = {}
    for cn, (x, y) in CONTRASTS.items():
        d = (piv[x] - piv[y]).dropna(); per, boots = {}, {}
        for i, b in enumerate(pc.BENCH):
            if b not in d.index.get_level_values(0): continue
            v = d.loc[b].to_numpy(); rng = np.random.default_rng([SEED, i, SEEDTAG.get(cn, 100 + list(CONTRASTS).index(cn))]); m = bmean(v, rng); boots[b] = m
            lo, hi = np.quantile(m, .025), np.quantile(m, .975)
            per[b] = {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)), "ci95": [float(lo), float(hi)],
                      "gain": int((v > 0).sum()), "harm": int((v < 0).sum()), "tie": int((v == 0).sum()), "label": label_of(lo, hi),
                      "p_two_sided": float(min(1, 2 * min((m <= 0).mean(), (m >= 0).mean())))}
        def fam(bs, w=None):
            bs = [b for b in bs if b in boots]; w = np.ones(len(bs)) / len(bs) if w is None else np.asarray([w[b] for b in bs])
            M = np.stack([boots[b] for b in bs]); pt = float(sum(wi * per[b]["mean"] for wi, b in zip(w, bs))); m = (w[:, None] * M).sum(0)
            r = summ_ci(m, pt); r["label"] = label_of(*r["ci95"]); r["benchmarks"] = bs; r["p_two_sided"] = float(min(1, 2 * min((m <= 0).mean(), (m >= 0).mean()))); return r
        src_w = {b: 1 / 3 / sum(1 for c in pc.BENCH if pc.SOURCE[c] == pc.SOURCE[b] and c in boots) for b in boots}
        n_w = {b: per[b]["n"] / sum(per[c]["n"] for c in boots) for b in boots}
        ps = sorted((per[b]["p_two_sided"], b) for b in per); holm = {}; mm = len(ps)
        for k, (pv, b) in enumerate(ps):
            holm[b] = min(1.0, max(pv * (mm - k), max(holm.values()) if holm else 0))
        NEW4 = ["A1", "A2", "MSL", "SMAP"]; R7 = [b for b in pc.BENCH if b not in NEW4]
        out[cn] = {"per_benchmark": per, "P1_equal11": fam(list(pc.BENCH)), "S_new247_4bench": fam(NEW4), "S_reuse245_7bench": fam(R7),
                   "S2_source_equal": fam(list(pc.BENCH), src_w), "S3_series_weighted": fam(list(pc.BENCH), n_w), "S4_real_only": fam(list(pc.REAL_ONLY)),
                   "S1_paper11_new5": fam(list(pc.NEW)), "NAB5": fam([b for b in pc.BENCH if b.startswith("NAB")]), "YAHOO4": fam(["A1", "A2", "A3", "A4"]), "NASA2": fam(["MSL", "SMAP"]),
                   "holm": {b: {"p_holm": holm[b], "label_holm": (per[b]["label"] if holm[b] < 0.05 and per[b]["label"] in ("GAIN", "HARM") else "NS")} for b in holm}}
    return out
def parity(L, C):
    """Post-label evaluator parity (TECH_STOP before any statistic if one fails).
    (a) ORIG/FIXED vs Paper11-C per-series and FULL vs Paper11-C OEWK per-series: VUS/M1/M2 <= 1e-12, n = 488 each.
    (b) PONLY_M0 (saved vector) vs E-EXPAND P per-series AP|PONLY, VUS|PONLY (5-decimal csv): <= 1e-5.
    (c) ORIG F1-max (repo rule) vs E-EXPAND ex_f1max.csv (4 decimals): exact."""
    res, ok = {}, True
    ref = pd.read_csv(REF / "p11c_per_series_arm.csv"); dd = {}
    for a, ra in (("ORIG", "ORIG"), ("FIXED", "FIXED"), ("FULL", "OEWK")):
        m = L[(L.arm == a) & L.labeled].set_index(["benchmark", "series"]); r = ref[(ref.arm == ra) & ref.labeled].set_index(["benchmark", "series"]); j = m.index.intersection(r.index)
        dd[a] = {"n": int(len(j)), **{k: float(np.max(np.abs(m.loc[j, k] - r.loc[j, k]))) for k in ("VUS", "M1", "M2")}}
    good = all(v["n"] == 488 and max(v[k] for k in ("VUS", "M1", "M2")) <= 1e-12 for v in dd.values()); res["vs Paper11-C per-series (ORIG/FIXED/FULL=OEWK)"] = {"detail": dd, "pass": good}; ok &= good
    ex = pd.read_csv(REF / "ex_per_series.csv"); ex = ex[ex.group == "P"].set_index("series"); m = L[(L.arm == "PONLY_M0") & L.labeled].set_index("series"); j = m.index.intersection(ex.index)
    dd = {"n": int(len(j)), "VUS": float(np.max(np.abs(m.loc[j, "VUS"] - ex.loc[j, "VUS|PONLY"]))), "AP": float(np.max(np.abs(m.loc[j, "M1"] - ex.loc[j, "AP|PONLY"])))}
    good = dd["n"] == 244 and dd["VUS"] <= 1e-5 and dd["AP"] <= 1e-5; res["PONLY_M0 vs E-EXPAND P (5-decimal)"] = {"detail": dd, "pass": good}; ok &= good
    fx = pd.read_csv(REF / "ex_f1max.csv"); fx = fx[fx.method == "ORIG"].set_index("dataset"); mine = C[C.arm == "ORIG"]; fd = {}
    for b, ds in {"A1": "YAHOOA1", "A2": "YAHOOA2", "MSL": "MSL", "SMAP": "SMAP"}.items():
        g = mine[mine.benchmark == b].groupby("alpha")[["tp", "fp", "fn"]].sum(); v = max(f1(*r) for r in g.itertuples(index=False))
        fd[b] = {"mine": v, "ref": float(fx.loc[ds, "F1_repo"]), "absdiff": abs(round(v, 4) - float(fx.loc[ds, "F1_repo"]))}
    good = all(v["absdiff"] < 1e-9 for v in fd.values()); res["ORIG F1-max vs E-EXPAND"] = {"detail": fd, "pass": good}; ok &= good
    return ok, res
def main():
    OUT.mkdir(parents=True, exist_ok=True); g = json.load(open(SO / "gate.json"))
    if g.get("status") != "DONE": print("P11_METRICS_BLOCKED score stage not DONE"); sys.exit(3)
    sm = json.load(open(SO / "scores_manifest.json")); bad = [k for k, v in sm.items() if sha(SO / k) != v]
    if bad or sha(SO / "scores_manifest.json") != g["scores_manifest_sha256"]: print("P11_METRICS_BLOCKED scores sha", bad[:5]); sys.exit(3)
    M = pd.read_csv(MANCSV); jobs = [(r.benchmark, r.series) for r in M.itertuples()]
    with Pool(16) as p: res = p.map(one, jobs)
    L = pd.DataFrame([r for rr, _ in res for r in rr]); C = pd.DataFrame([c for _, cc in res for c in cc])
    L.to_csv(OUT / "p11sc_per_series_arm.csv", index=False); C.to_csv(OUT / "p11sc_counts.csv", index=False)
    ok, par = parity(L, C); json.dump(par, open(OUT / "p11sc_evaluator_parity.json", "w"), indent=1)   # SYN: code-path test only (expected to fail numerically)
    if not ok and not SYN: print("TECH_STOP evaluator parity", json.dumps(par)[:1500]); sys.exit(7)
    pooled = C.groupby(["benchmark", "arm", "alpha"])[["tp", "fp", "fn"]].sum().reset_index(); pooled["F1"] = [f1(r.tp, r.fp, r.fn) for r in pooled.itertuples()]
    f1max = pooled.groupby(["benchmark", "arm"]).F1.max().unstack(); f1max.to_csv(OUT / "p11sc_f1max.csv")
    S = {"n_input": int(M.shape[0]), "n_labeled": int(L[L.arm == "FULL"].labeled.sum()), "no_event_series": L[(L.arm == "FULL") & ~L.labeled].series.tolist(),
         "evidence_level": "PAPER_BENCHMARK_REPRODUCIBLE_EXPLORATORY", "synthetic_labels": SYN}
    for met in ("VUS", "M1", "M2"):
        S[met] = stats(L, met)
    p11 = json.load(open(REF / "p11c_summary.json"))["VUS"]
    S["parity_vs_Paper11C_P1"] = {c: {"mine": S["VUS"][c]["P1_equal11"], "paper11": p11[c]["P1_equal11"],
                                      "pass": abs(S["VUS"][c]["P1_equal11"]["mean"] - p11[c]["P1_equal11"]["mean"]) <= 1e-12 and max(abs(a - b) for a, b in zip(S["VUS"][c]["P1_equal11"]["ci95"], p11[c]["P1_equal11"]["ci95"])) <= 1e-12}
                                  for c in ("dOEWK", "dFIX")}
    if not SYN and not all(v["pass"] for v in S["parity_vs_Paper11C_P1"].values()):
        json.dump(S, open(OUT / "p11sc_summary.json", "w"), indent=1); print("TECH_STOP dOEWK/dFIX parity vs Paper11-C"); sys.exit(7)
    ps = sorted((S["VUS"][c]["P1_equal11"]["p_two_sided"], c) for c in PRIMARY_FAMILY); hol, run = {}, 0.0
    for k, (pv, c) in enumerate(ps): run = max(run, min(1.0, pv * (len(ps) - k))); hol[c] = run
    S["P1_holm_family3_VUS"] = {c: {"p_two_sided": S["VUS"][c]["P1_equal11"]["p_two_sided"], "p_holm": hol[c], "label": S["VUS"][c]["P1_equal11"]["label"],
                                    "label_holm": S["VUS"][c]["P1_equal11"]["label"] if hol[c] < 0.05 and S["VUS"][c]["P1_equal11"]["label"] in ("GAIN", "HARM") else "NS"} for c in PRIMARY_FAMILY}
    S["strata"] = {met: strata(L, met) for met in ("VUS", "M1")}
    keep_k = L[~L.series.isin(EXCL_KFALLBACK)].series.unique(); keep_d = L[~L.series.isin(DEDUP_DROP)].series.unique()
    sk, sdd = stats(L, "VUS", keep_k), stats(L, "VUS", keep_d)
    S["sens_no_kfallback_VUS"] = {c: {k: sk[c][k] for k in ("P1_equal11", "S1_paper11_new5")} for c in PRIMARY_FAMILY}
    S["sens_dedup_VUS"] = {c: {k: sdd[c][k] for k in ("P1_equal11", "S1_paper11_new5")} for c in PRIMARY_FAMILY}
    S["F1max"] = {b: {a: float(f1max.loc[b, a]) for a in f1max.columns if not np.isnan(f1max.loc[b, a])} for b in f1max.index}
    S["harm_lists_VUS"] = {c: [b for b, v in S["VUS"][c]["per_benchmark"].items() if v["label"] == "HARM"] for c in PRIMARY_FAMILY}
    S["evidence_level"] = "PAPER_BENCHMARK_REPRODUCIBLE_EXPLORATORY (fusion-stage mechanism ablation; not an independent confirmation)"
    json.dump(S, open(OUT / "p11sc_summary.json", "w"), indent=1)
    print("P11SC_METRICS_DONE", json.dumps({c: [round(S["VUS"][c]["P1_equal11"]["mean"], 4), [round(x, 4) for x in S["VUS"][c]["P1_equal11"]["ci95"]], S["P1_holm_family3_VUS"][c]["label_holm"]] for c in PRIMARY_FAMILY}),
          "parity_P11C", {c: v["pass"] for c, v in S["parity_vs_Paper11C_P1"].items()})
if __name__ == "__main__":
    main()
