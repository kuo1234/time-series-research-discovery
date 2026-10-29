"""Issue #38 — aggregate the replay outputs (local CPU). Usage: python i38_analyze.py <OUT_DIR> <PR37_O1_DIR> <RESULT_DIR>"""
import sys, json, pathlib
import numpy as np, pandas as pd
OUT, O1, RES = map(pathlib.Path, sys.argv[1:4]); RES.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(OUT / "i38_series_arm.csv"); e = pd.read_csv(OUT / "i38_events_private.csv")
P = {}
# ---- parity 1: Orion counts / n_det on causal path vs committed baseline-audit counts
b = pd.read_csv(O1 / "baseline_audit/results/paper_f1_per_series_counts.csv")
b = b[b.method.isin(["ORIG", "FIXED", "PONLY"])].rename(columns={"method": "arm"})
m = d[(d.path == "causal") & d.set.isin(["A3", "NABDEV", "A4", "NABU"])].merge(b, on=["series", "arm", "alpha"], how="inner")
ev = m.events > 0
P["orion_counts_vs_committed"] = {"rows": int(len(m)), "n_det_equal": int((m.n_cand == m.n_det).sum()),
    "orion_equal_events>0": int(((m.orion_tp_x == m.orion_tp_y) & (m.orion_fp_x == m.orion_fp_y) & (m.orion_fn_x == m.orion_fn_y))[ev].sum()) if "orion_tp_y" in m else None,
    "rows_events>0": int(ev.sum())}
# ---- parity 2: AP vs committed per-series values
ea = pd.read_csv(O1 / "e_align/results/e_align_per_series.csv"); ec = pd.read_csv(O1 / "e_confirm/results/ec_per_series.csv")
mx = 0.0; nn = 0
for S, sname in (("A3", "A3_w240"), ("NABDEV", "NAB_w240"), ("A3P20_w28", "A3P20_w28")):
    q = ea[ea.set == sname]
    for v in ("ORIG", "FIXED", "PONLY"):
        x = d[(d.set == S) & (d.arm == v) & (d.path == "causal") & (d.alpha == 0.01)].set_index("series")
        mx = max(mx, float((x.loc[q.series, "AP_raw"].values - q[f"M1_{v}"].values).__abs__().max())); nn += len(q)
        if v != "PONLY":
            mx = max(mx, float(abs(x.loc[q.series, "AP_post"].values - q[f"M2_{v}"].values).max()))
for S in ("A4", "NABU"):
    q = ec[(ec.group == S) & (ec.events > 0)]
    for v in ("ORIG", "FIXED"):
        for p, col in (("causal", f"AP|{v}|causal"), ("ZP", f"AP|{v}|ZP")):
            x = d[(d.set == S) & (d.arm == v) & (d.path == p) & (d.alpha == 0.01)].set_index("series")
            mx = max(mx, float(abs(x.loc[q.series, "AP_post"].values - q[col].values).max())); nn += len(q)
        x = d[(d.set == S) & (d.arm == v) & (d.path == "causal") & (d.alpha == 0.01)].set_index("series")
        mx = max(mx, float(abs(x.loc[q.series, "AP_raw"].values - q[f"AP|{v}|raw"].values).max()))
P["AP_vs_committed_max_abs_diff"] = mx  # committed CSVs are rounded to 5 decimals
json.dump(P, open(RES / "i38_parity.json", "w"), indent=1)

def f1(tp, fp, fn): return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
g = d.groupby(["set", "arm", "path", "alpha"])
A = g.agg(series=("series", "nunique"), events=("events", "sum"), ev_hit=("ev_hit", "sum"), n_cand=("n_cand", "sum"),
          cand_tp=("cand_tp", "sum"), cand_fp=("cand_fp", "sum"), width_sum=("width_sum", "sum"), near_miss=("near_miss", "sum"),
          otp=("orion_tp", "sum"), ofp=("orion_fp", "sum"), ofn=("orion_fn", "sum"),
          AP_raw=("AP_raw", "mean"), AP_post=("AP_post", "mean")).reset_index()
A["ev_recall"] = A.ev_hit / A.events; A["orion_F1"] = [f1(r.otp, r.ofp, r.ofn) for r in A.itertuples()]
A["width_mean"] = A.width_sum / A.n_cand.replace(0, np.nan)
A.round(4).to_csv(RES / "i38_aggregate.csv", index=False)
# paired per-series deltas FIXED/PONLY - ORIG
rows = []
for (S, p, a), q in d.groupby(["set", "path", "alpha"]):
    o = q[q.arm == "ORIG"].set_index("series")
    for t in ("FIXED", "PONLY"):
        x = q[q.arm == t].set_index("series").loc[o.index]
        dh = x.ev_hit - o.ev_hit; dfp = x.cand_fp - o.cand_fp; dn = x.n_cand - o.n_cand
        rows.append(dict(set=S, path=p, alpha=a, tgt=t, n=len(o),
                         hit_up=int((dh > 0).sum()), hit_down=int((dh < 0).sum()), hit_same=int((dh == 0).sum()),
                         fp_up=int((dfp > 0).sum()), fp_down=int((dfp < 0).sum()), ncand_up=int((dn > 0).sum()), ncand_down=int((dn < 0).sum()),
                         d_hit_sum=int(dh.sum()), d_fp_sum=int(dfp.sum()),
                         dAP_raw=float((x.AP_raw - o.AP_raw).mean()), dAP_post=float((x.AP_post - o.AP_post).mean()),
                         dAP_raw_pos=int(((x.AP_raw - o.AP_raw) > 0).sum()), dAP_post_pos=int(((x.AP_post - o.AP_post) > 0).sum())))
D = pd.DataFrame(rows); D.round(4).to_csv(RES / "i38_paired.csv", index=False)
# event transitions (aggregate only; no event positions are written)
T = e.groupby(["set", "tgt", "path", "alpha", "kind"]).size().unstack("kind", fill_value=0).reset_index()
C = e[e.kind.isin(["lost", "gained"])].groupby(["set", "tgt", "path", "alpha", "kind", "cause"]).size().unstack("cause", fill_value=0).reset_index()
PO = e[e.kind.isin(["lost", "gained"])].groupby(["set", "tgt", "path", "alpha", "kind"]).loser_peak_off.median().rename("loser_peak_off_median").reset_index()
C = C.merge(PO, on=["set", "tgt", "path", "alpha", "kind"]); T.to_csv(RES / "i38_event_transitions.csv", index=False); C.to_csv(RES / "i38_event_causes.csv", index=False)
# descriptive verdicts (FIXED vs ORIG, alpha=0.01, pooled), rules from I38_PLAN.md §4
V = {}
for S in A.set.unique():
    for p in ("causal", "ZP"):
        k = lambda v: A[(A.set == S) & (A.arm == v) & (A.path == p) & (A.alpha == 0.01)].iloc[0]
        o, x = k("ORIG"), k("FIXED")
        dRaw, dRec, dFP, dF1 = x.AP_raw - o.AP_raw, x.ev_recall - o.ev_recall, x.cand_fp - o.cand_fp, x.orion_F1 - o.orion_F1
        lab = []
        if (dRec > 0 and dFP <= 0) or (dF1 > 0 and dRec >= 0): lab.append("INTERVAL_GAIN_OBSERVED")
        if dRec != 0 and dFP != 0 and np.sign(dRec) == np.sign(dFP) and "INTERVAL_GAIN_OBSERVED" not in lab: lab.append("TRADEOFF")
        if dRaw > 0 and dRec <= 0 and dF1 <= 0: lab.append("SCORE_ONLY_GAIN")
        if dRaw <= 0 and dRec <= 0 and dF1 <= 0: lab.append("NO_OBSERVED_GAIN")
        V[f"{S}|{p}"] = dict(dAP_raw=round(dRaw, 4), dAP_post=round(x.AP_post - o.AP_post, 4), d_ev_recall=round(dRec, 4),
                             d_ev_hit=int(x.ev_hit - o.ev_hit), d_cand_fp=int(dFP), d_n_cand=int(x.n_cand - o.n_cand),
                             d_orion_F1=round(dF1, 4), labels=lab or ["UNCLASSIFIED"])
json.dump(V, open(RES / "i38_verdicts.json", "w"), indent=1)
print(json.dumps(P, indent=1)); print(json.dumps(V, indent=1))
