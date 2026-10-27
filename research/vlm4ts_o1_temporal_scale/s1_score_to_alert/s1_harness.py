"""S1 'short-window score -> stable alert' CPU pilot (#20 Reviewer 6393066665, S1_CPU_PILOT_AUTHORIZED). Protocol: S1_PROTOCOL.md.

NO model forward, NO download, NO training, NO A4 / new NAB, G1 confirm80 not used. Reads existing private scores/cache on kuo.
Series: Yahoo A3 pilot20 (exploration; real sparse PL from the P0 embedding cache for TS2/4/5/13/23) + NAB Art6/AdEx5 (guardrail).
Same K=10 coarse top-K candidates as G2-P1/FC (fc.candidates). Fine values on candidates:
  CF  = G1 full-reference w28 scores on the candidate spans  -> FULL_MEMORY_COUNTERFACTUAL (also includes 4-window overlap stitch)
  SP  = real sparse m=12 PL values (FC harness memory/cols rule) from the P0 cache, 5 A3 series only
Merges (only candidate spans change; outside = coarse s_A):
  REP  replace, fine moment-matched to s_A over refined points (P0/P1/FC rule; status quo)
  MAX  max(s_A, matched fine)                                (naive fusion control)
  CON  evidence-conserving refinement (candidate C1/C3): b = median(s_A); e = max(s_A - b, 0); per span S, M = sum_S e;
       q = f_S - min_S f_S (uniform if sum q = 0); h_S = b + M * q / sum q      (coarse decides HOW MUCH, fine decides WHERE)
Post-processing -> alert score a(t), detection = contiguous a > mean(a) + z_alpha std(a):
  E16  upstream EWMA span max(1, floor(0.01 T))  (detection via upstream compute_detection_intervals(smoothing=True))
  RAW  no smoothing;  E7  EWMA span 7 (fine stride)
  SCAN multi-scale normalized scan: a = max_w (MA_w - mean(MA_w)) / std(MA_w), centered moving averages, w in {1,7,29,61,241}
Candidates: C1 = CON+E16, C2 = REP+SCAN, C3 = CON+SCAN. Naive controls: COARSE+E16, REP+E16, REP+RAW, REP+E7, MAX+E16.
References (not same budget): FULLB+E16 (w28 everywhere, 9.48x). Other merge x post combos are reported descriptively only.
Modes: preflight <RUN> <OUT>  (shapes/counts only, no labels)     run <RUN> <OUT>
"""
import ast, json, os, pathlib, sys, time, importlib.util
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
FCF = HERE / "g2_fc_harness.py" if (HERE / "g2_fc_harness.py").exists() else HERE.parent / "g2" / "g2_fc_harness.py"
spec = importlib.util.spec_from_file_location("fc", FCF); fc = importlib.util.module_from_spec(spec); spec.loader.exec_module(fc)
K, W, S = 10, 28, 7
ALPHAS = [0.1, 0.01, 0.001]; PRIMARY = 0.01
SCAN_W = [1, 7, 29, 61, 241]
P0S = ["A3Benchmark-TS2", "A3Benchmark-TS4", "A3Benchmark-TS5", "A3Benchmark-TS13", "A3Benchmark-TS23"]
CANDS = {"C1": ("CON", "E16"), "C2": ("REP", "SCAN"), "C3": ("CON", "SCAN")}
CONTROLS = {"COARSE_E16": ("COARSE", "E16"), "REP_E16": ("REP", "E16"), "REP_RAW": ("REP", "RAW"), "REP_E7": ("REP", "E7"), "MAX_E16": ("MAX", "E16")}
MERGES = ["COARSE", "REP", "MAX", "CON", "FULLB"]; POSTS = ["E16", "RAW", "E7", "SCAN"]

def matched(sA, v, m):
    sd = v[m].std(); return (v[m] - v[m].mean()) / sd * sA[m].std() + sA[m].mean() if sd > 0 else sA[m].copy()

def merge(name, sA, sB, cand, vals):
    if name == "COARSE": return sA.copy()
    if name == "FULLB": return sB.copy()
    T = len(sA); m = np.zeros(T, bool); v = np.full(T, np.nan)
    for c, vv in zip(cand, vals): v[c * S: c * S + W] = vv; m[c * S: c * S + W] = True
    h = sA.copy()
    if name == "REP": h[m] = matched(sA, v, m)
    elif name == "MAX": h[m] = np.maximum(sA[m], matched(sA, v, m))
    elif name == "CON":
        b = np.median(sA); e = np.maximum(sA - b, 0.0)
        for c, vv in zip(cand, vals):
            sl = slice(c * S, c * S + W); M = e[sl].sum(); q = vv - vv.min()
            q = np.ones_like(vv) if q.sum() <= 0 else q
            h[sl] = b + M * q / q.sum()
    return h

def post(name, h, T):
    if name == "E16": return pd.Series(h).ewm(span=max(1, int(T * 0.01))).mean().values
    if name == "RAW": return h.copy()
    if name == "E7": return pd.Series(h).ewm(span=7).mean().values
    if name == "SCAN":
        best = np.full(T, -np.inf)
        for w in SCAN_W:
            ma = pd.Series(h).rolling(w, center=True, min_periods=1).mean().values; sd = ma.std()
            if sd > 0: best = np.maximum(best, (ma - ma.mean()) / sd)
        return best

def detect(eu, a, alpha):
    return [tuple(int(x) for x in d) for d in eu.compute_detection_intervals(a, alpha, smoothing=False)[0]]

def event_auc(s, iv, lab):
    out = []
    for a, b in iv:
        l = b - a + 1; em = s[a:b + 1].max(); rm = pd.Series(s).rolling(l).max().to_numpy(); bad = pd.Series(lab.astype(float)).rolling(l).max().to_numpy()
        ok = (~np.isnan(rm)) & (bad == 0); out.append(float(((rm[ok] < em).sum() + 0.5 * (rm[ok] == em).sum()) / ok.sum()) if ok.sum() else np.nan)
    return out

def inputs(RUN, d, f, eu, prep):
    si = fc.series_inputs(RUN, d, f, eu, prep); T = si["T"]
    broot = RUN / ("g1_pilot" if d == "YAHOOA3" else "g1_nab") / "VLM4TS_B" / "results" / d / f
    si["sB"] = eu.align_anomaly_vector(np.load(broot / f"{f}_agg.npy"), T, W, S, si["nB"])
    si["cand"] = fc.candidates(si["sA"], si["nB"])
    si["CF"] = np.array([si["sB"][c * S: c * S + W] for c in si["cand"]])
    return si

def sparse_vals(RUN, f, si, p0, torch, mu):
    ck = torch.load(RUN / "g2_p0_cache" / f"{f}.pt", weights_only=False)
    mem = fc.memory_positions(si["nB"], si["cand"])
    V = p0.window_vectors(p0.score_windows(ck["cache"], ck["lm"], ck["mm"], mem, si["cand"], torch, mu, cls=f), mu)
    return np.array([np.interp(fc.cols_plain(), np.arange(240), v) for v in V])

def preflight(RUN, OUT):
    RUN, OUT = pathlib.Path(RUN).resolve(), pathlib.Path(OUT).resolve(); OUT.mkdir(parents=True, exist_ok=True)
    p0, torch, mu, cv, eu, prep = fc.setup(RUN); rows = []
    for d, f in fc.SERIES:
        si = inputs(RUN, d, f, eu, prep)
        r = {"dataset": d, "series": f, "T": si["T"], "nB": si["nB"], "K": len(si["cand"]), "finite": bool(np.isfinite(si["sA"]).all() and np.isfinite(si["sB"]).all())}
        if f in P0S: sp = sparse_vals(RUN, f, si, p0, torch, mu); r["sparse_shape"] = list(sp.shape); r["sparse_finite"] = bool(np.isfinite(sp).all())
        for mg in ["REP", "MAX", "CON"]:
            h = merge(mg, si["sA"], si["sB"], si["cand"], si["CF"]); r[f"{mg}_finite"] = bool(np.isfinite(h).all())
        r["scan_finite"] = bool(np.isfinite(post("SCAN", si["sA"], si["T"])).all()); rows.append(r)
    ok = all(r["finite"] and r["K"] == K and r["REP_finite"] and r["MAX_finite"] and r["CON_finite"] and r["scan_finite"] and r.get("sparse_finite", True) for r in rows)
    (OUT / "s1_preflight.json").write_text(json.dumps({"series": rows, "pass": ok}, indent=1)); print(json.dumps({"pass": ok, "n": len(rows)}))
    if not ok: sys.exit(3)

def run(RUN, OUT):
    from sklearn.metrics import average_precision_score
    RUN, OUT = pathlib.Path(RUN).resolve(), pathlib.Path(OUT).resolve(); OUT.mkdir(parents=True, exist_ok=True)
    p0, torch, mu, cv, eu, prep = fc.setup(RUN)
    sys.path.insert(0, str(RUN / "orion_eval")); from orion.evaluation import contextual as oc
    rows, evs = [], []
    for d, f in fc.SERIES:
        si = inputs(RUN, d, f, eu, prep); T, iv, lab, sA, sB, cand = si["T"], si["iv"], si["lab"], si["sA"], si["sB"], si["cand"]
        sources = [("CF", si["CF"])] + ([("SP", sparse_vals(RUN, f, si, p0, torch, mu))] if f in P0S else [])
        for src, vals in sources:
            for mg in MERGES:
                if src == "SP" and mg in ("COARSE", "FULLB"): continue
                t0 = time.perf_counter(); h = merge(mg, sA, sB, cand, vals); tm = time.perf_counter() - t0
                for ps in POSTS:
                    t1 = time.perf_counter(); a = post(ps, h, T); tp = time.perf_counter() - t1
                    r = {"dataset": d, "series": f, "source": src, "merge": mg, "post": ps, "arm": f"{mg}_{ps}", "T": T, "events": len(iv),
                         "label_points": int(lab.sum()), "M1": average_precision_score(lab, h), "M2p": average_precision_score(lab, a), "cpu_ms": 1000 * (tm + tp)}
                    for al in ALPHAS:
                        det = ([tuple(int(x) for x in z) for z in eu.compute_detection_intervals(h, al, smoothing=True)[0]] if ps == "E16" else detect(eu, a, al))
                        _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, det, start=0, end=T - 1, weighted=False)
                        dm = np.zeros(T, bool)
                        for p_, q_ in det: dm[p_:q_ + 1] = True
                        r.update({f"otp_{al}": int(otp), f"ofp_{al}": int(ofp), f"ofn_{al}": int(ofn), f"ndet_{al}": len(det), f"cov_{al}": int((dm & lab).sum())})
                    rows.append(r)
                    ea = event_auc(a, iv, lab)
                    for i, x in enumerate(ea): evs.append({"dataset": d, "series": f, "source": src, "arm": f"{mg}_{ps}", "event": i, "event_auc": x})
    R, E = pd.DataFrame(rows), pd.DataFrame(evs)
    R.round(6).to_csv(OUT / "s1_series_arm.csv", index=False); E.round(6).to_csv(OUT / "s1_event_auc.csv", index=False)

    def f1(tp, fp, fn): return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    def agg(Q, arm, al=PRIMARY):
        X = Q[Q.arm == arm]; tp, fp, fn = X[f"otp_{al}"].sum(), X[f"ofp_{al}"].sum(), X[f"ofn_{al}"].sum()
        EE = E[(E.arm == arm) & E.series.isin(X.series) & (E.source == X.source.iloc[0])]
        return {"M1": float(X.M1.mean()), "M2p": float(X.M2p.mean()), "F1": f1(tp, fp, fn), "TP": int(tp), "FP": int(fp), "FN": int(fn),
                "P": tp / (tp + fp) if tp + fp else 0.0, "R": tp / (tp + fn) if tp + fn else 0.0, "FP_per_series": float(fp / len(X)),
                "coverage": float(X[f"cov_{al}"].sum() / X.label_points.sum()), "event_auc": float(EE.event_auc.mean()),
                "top1": float((EE.event_auc >= 0.99).mean()), "cpu_ms_per_series": float(X.cpu_ms.mean()), "n": int(len(X))}
    A3 = R[(R.dataset == "YAHOOA3") & (R.source == "CF")]; NB = R[(R.dataset != "YAHOOA3") & (R.source == "CF")]; SP = R[R.source == "SP"]
    TAB = {grp: {arm: {str(al): agg(Q, arm, al) for al in ALPHAS} for arm in sorted(Q.arm.unique())} for grp, Q in (("A3_pilot20_CF", A3), ("NAB11_CF", NB), ("A3_5_SP", SP))}
    g = lambda grp, arm, k, al=PRIMARY: TAB[grp][arm][str(al)][k]
    ctrl = [f"{m}_{p}" for m, p in CONTROLS.values()]
    best_m2 = max(ctrl, key=lambda a: g("A3_pilot20_CF", a, "M2p")); best_f1 = max(ctrl, key=lambda a: g("A3_pilot20_CF", a, "F1"))
    sp_ctrl = [a for a in ctrl if a != "COARSE_E16"]; best_m2_sp = max(sp_ctrl, key=lambda a: g("A3_5_SP", a, "M2p"))
    gates = {}
    for cname, (m, p) in CANDS.items():
        X = f"{m}_{p}"
        G1 = (g("A3_pilot20_CF", X, "F1") - max(g("A3_pilot20_CF", a, "F1") for a in ctrl) >= 0.02) and (g("A3_pilot20_CF", X, "M2p") - max(g("A3_pilot20_CF", a, "M2p") for a in ctrl) >= 0.02)
        ps = A3.pivot_table(index="series", columns="arm", values="M2p"); dlt = ps[X] - ps[best_m2]
        G2 = bool((dlt > 0).sum() >= 12 and dlt.drop("A3Benchmark-TS5", errors="ignore").mean() > 0)
        fpc = g("NAB11_CF", "COARSE_E16", "FP")
        G3 = (g("NAB11_CF", X, "M2p") >= g("NAB11_CF", "COARSE_E16", "M2p") - 0.02) and (g("NAB11_CF", X, "coverage") >= g("NAB11_CF", "COARSE_E16", "coverage") - 0.05) and (g("NAB11_CF", X, "FP") <= max(1.2 * fpc, fpc + 2))
        G4 = g("A3_pilot20_CF", X, "FP") <= 1.2 * g("A3_pilot20_CF", best_f1, "FP")
        G5 = g("A3_5_SP", X, "M2p") - g("A3_5_SP", best_m2_sp, "M2p") > 0
        gates[cname] = {"arm": X, "G1_A3_beats_all_controls_by_0.02_F1_and_M2p": bool(G1), "G2_paired_12of20_and_noTS5": G2,
                        "G2_series_positive": int((dlt > 0).sum()), "G2_noTS5_mean_delta": float(dlt.drop("A3Benchmark-TS5", errors="ignore").mean()),
                        "G3_NAB_guardrail": bool(G3), "G4_A3_FP_guardrail": bool(G4), "G5_real_sparse_direction": bool(G5)}
        gates[cname]["PASS"] = all(v for k, v in gates[cname].items() if k.startswith("G") and isinstance(v, bool))
    passed = [c for c in CANDS if gates[c]["PASS"]]
    verdict = ("S1_CANDIDATE_PASS:" + ",".join(passed)) if passed else "S1_NO_NOVEL_METHOD"
    S_ = {"verdict": verdict, "gates": gates, "best_control_by_M2p": best_m2, "best_control_by_F1": best_f1, "best_sparse_control_by_M2p": best_m2_sp,
          "primary_alpha": PRIMARY, "tables": TAB, "scope": "CPU-only; CF = FULL_MEMORY_COUNTERFACTUAL; SP = real sparse on 5 A3 series; exploration sets only"}
    (OUT / "s1_summary.json").write_text(json.dumps(S_, indent=1, default=float)); print(json.dumps({"verdict": verdict, "gates": gates}, default=float))

if __name__ == "__main__":
    {"preflight": preflight, "run": run}[sys.argv[1]](sys.argv[2], sys.argv[3])
