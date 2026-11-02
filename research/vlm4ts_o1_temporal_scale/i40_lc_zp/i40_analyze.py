"""Issue #40 — aggregate + parity (local CPU). Usage: python i40_analyze.py <OUT_DIR> <O1_DIR> <I38_RESULTS_DIR> <RESULT_DIR>"""
import sys, json, pathlib
import numpy as np, pandas as pd
OUT, O1, I38, RES = map(pathlib.Path, sys.argv[1:5]); RES.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(OUT / "i40_series_arm.csv"); e = pd.read_csv(OUT / "i40_events_private.csv", low_memory=False)
f1 = lambda tp, fp, fn: 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
P = {"run": {k: v for k, v in json.load(open(OUT / "i40_run_summary.json")).items() if k != "toy"}}
# parity A: causal rows vs PR #39 per-series rows
i38 = pd.read_csv(I38 / "i38_series_arm.csv"); i38 = i38[i38.arm.isin(["ORIG", "FIXED"])]
m = d[d.path.isin(["causal", "ZP"])].merge(i38, on=["set", "series", "arm", "path", "alpha"], suffixes=("", "_39"))
cols = ["n_cand", "cand_fp", "ev_hit", "orion_tp", "orion_fp", "orion_fn", "width_sum"]
P["vs_PR39_causal_ZP"] = {"rows": len(m), "all_equal": int((m[cols].values == m[[c + "_39" for c in cols]].values).all(1).sum()),
                         "AP_post_maxdiff": float((m.AP_post - m.AP_post_39).abs().max())}
# parity B: pooled Orion counts for LC/ZP/causal vs E-CONFIRM ec_per_alpha.csv
ec = pd.read_csv(O1 / "e_confirm/results/ec_per_alpha.csv")
ok, tot = 0, 0; bad = []
for S in ("A3", "NABDEV", "A4", "NABU"):
    for v in ("ORIG", "FIXED"):
        for p, tag in (("causal", "causal_thr"), ("LC", "LC_thr"), ("ZP", "ZP_thr")):
            for a in (0.1, 0.01, 0.001):
                q = d[(d.set == S) & (d.arm == v) & (d.path == p) & (d.alpha == a)]  # all series incl. the zero-event NABU series, as in E-CONFIRM pooling
                r = ec[(ec.group == S) & (ec.method == f"{v}|{tag}") & (np.isclose(ec.alpha, a))]
                if r.empty: continue
                tot += 1; mine = (q.orion_tp.sum(), q.orion_fp.sum(), q.orion_fn.sum()); ref = tuple(r[["otp", "ofp", "ofn"]].iloc[0])
                ok += mine == ref
                if mine != ref: bad.append([S, v, p, a, list(map(int, mine)), list(map(int, ref))])
P["vs_ECONFIRM_pooled_orion"] = {"cells": tot, "equal": ok, "mismatch": bad}
eps = pd.read_csv(O1 / "e_confirm/results/ec_per_series.csv"); mx = 0.0
for v in ("ORIG", "FIXED"):
    for p in ("causal", "LC", "ZP"):
        q = d[(d.arm == v) & (d.path == p) & (d.alpha == 0.01) & d.set.isin(["A3", "NABDEV", "A4", "NABU"])].merge(eps[["series", f"AP|{v}|{p}"]], on="series")
        mx = max(mx, float((q.AP_post - q[f"AP|{v}|{p}"]).abs().max()))
P["vs_ECONFIRM_AP_post_maxdiff"] = mx
json.dump(P, open(RES / "i40_parity.json", "w"), indent=1, default=int)
# aggregates
A = d.groupby(["set", "arm", "path", "alpha"]).agg(series=("series", "nunique"), L_median=("L", "median"), events=("events", "sum"),
    ev_hit=("ev_hit", "sum"), n_cand=("n_cand", "sum"), cand_fp=("cand_fp", "sum"), fp_late_shadow=("fp_late_shadow", "sum"),
    fp_early_shadow=("fp_early_shadow", "sum"), width_sum=("width_sum", "sum"), otp=("orion_tp", "sum"), ofp=("orion_fp", "sum"),
    ofn=("orion_fn", "sum"), AP_raw=("AP_raw", "mean"), AP_post=("AP_post", "mean")).reset_index()
A["ev_recall"] = A.ev_hit / A.events; A["orion_F1"] = [f1(r.otp, r.ofp, r.ofn) for r in A.itertuples()]
A["width_mean"] = A.width_sum / A.n_cand.replace(0, np.nan); A.round(4).to_csv(RES / "i40_aggregate.csv", index=False)
# paired per-series
rows = []
for (S, a), q in d.groupby(["set", "alpha"]):
    q = q.assign(k=q.arm + "|" + q.path).set_index(["k", "series"])
    for A_, B_ in [("ORIG|causal", "FIXED|causal"), ("FIXED|causal", "FIXED|LC"), ("FIXED|LC", "FIXED|ZP"), ("ORIG|causal", "FIXED|LC"),
                   ("ORIG|causal", "FIXED|ZP"), ("ORIG|causal", "ORIG|LC"), ("ORIG|LC", "ORIG|ZP")]:
        x, y = q.loc[A_], q.loc[B_].loc[q.loc[A_].index]; dh = y.ev_hit - x.ev_hit; dfp = y.cand_fp - x.cand_fp
        rows.append(dict(set=S, alpha=a, pair=f"{A_}->{B_}", n=len(x), hit_up=int((dh > 0).sum()), hit_down=int((dh < 0).sum()),
                         fp_up=int((dfp > 0).sum()), fp_down=int((dfp < 0).sum()), d_hit=int(dh.sum()), d_fp=int(dfp.sum()),
                         dAP_post=float((y.AP_post - x.AP_post).mean())))
pd.DataFrame(rows).round(4).to_csv(RES / "i40_paired.csv", index=False)
# event transitions with non-exclusive flags (aggregate only)
t = e[e.kind.isin(["lost", "gained"])].copy()
for c in ("thr_shift", "score_below", "loser_below_own_thr"): t[c] = t[c].astype(str) == "True"
G = t.groupby(["set", "alpha", "pair", "kind"])
EV = G.size().rename("n").to_frame()
for g in ("OVERLAP", "LATE_1_3", "EARLY_1_3", "FAR", "NONE"): EV[g] = G.loser_geom.apply(lambda s: int((s == g).sum()))
EV["thr_shift"] = G.thr_shift.sum(); EV["score_below"] = G.score_below.sum()
EV["late13_and_score_below"] = G[["loser_geom", "score_below", "thr_shift"]].apply(lambda q: int(((q.loser_geom == "LATE_1_3") & q.score_below).sum()))
EV["late13_and_thr_shift"] = G[["loser_geom", "score_below", "thr_shift"]].apply(lambda q: int(((q.loser_geom == "LATE_1_3") & q.thr_shift).sum()))
EV["peak_off_median"] = G.loser_peak_off.median(); EV["loser_margin_median"] = G.loser_margin.median()
EV = EV.reset_index()
K = e.groupby(["set", "alpha", "pair", "kind"]).size().unstack("kind", fill_value=0).reset_index()
B = e[e.kind == "both"].groupby(["set", "alpha", "pair"]).agg(both=("d_start", "size"), d_start_median=("d_start", "median"),
     d_end_median=("d_end", "median"), d_start_mean=("d_start", "mean"), d_end_mean=("d_end", "mean")).reset_index()
EV.to_csv(RES / "i40_event_flags.csv", index=False); K.merge(B, on=["set", "alpha", "pair"], how="left").round(3).to_csv(RES / "i40_event_transitions.csv", index=False)
# signed geometry of every event per arm-path at alpha=.01 is not stored per arm; report recovery of PR39-lost LATE events under LC
e2 = e[e.alpha == 0.01]
lost_late = e2[(e2.pair == "ORIG|causal->FIXED|causal") & (e2.kind == "lost") & (e2.loser_geom == "LATE_1_3")][["set", "series", "event"]]
lcpair = e2[e2.pair == "FIXED|causal->FIXED|LC"][["set", "series", "event", "kind"]]
rec = lost_late.merge(lcpair, on=["set", "series", "event"]).groupby(["set", "kind"]).size().unstack(fill_value=0)
rec.to_csv(RES / "i40_late_lost_recovery.csv")
# H-A / H-ZP descriptive labels
V = {}
for S in A.set.unique():
    g = lambda k: A[(A.set == S) & (A.arm + "|" + A.path == k) & (A.alpha == 0.01)].iloc[0]
    oc, fc, fl, fz = g("ORIG|causal"), g("FIXED|causal"), g("FIXED|LC"), g("FIXED|ZP")
    if fl.ev_recall >= oc.ev_recall and fl.cand_fp <= oc.cand_fp: ha = "LC_RECOVERS"
    elif fl.ev_recall > fc.ev_recall: ha = "LC_PARTIAL"
    else: ha = "LC_NO_RECOVERY"
    V[S] = {"H_A": ha, "FIXED_LC_minus_ORIG_causal": dict(d_hit=int(fl.ev_hit - oc.ev_hit), d_fp=int(fl.cand_fp - oc.cand_fp), d_F1=round(fl.orion_F1 - oc.orion_F1, 4)),
            "FIXED_LC_minus_FIXED_causal": dict(d_hit=int(fl.ev_hit - fc.ev_hit), d_fp=int(fl.cand_fp - fc.cand_fp), d_F1=round(fl.orion_F1 - fc.orion_F1, 4)),
            "FIXED_ZP_minus_FIXED_LC": dict(d_hit=int(fz.ev_hit - fl.ev_hit), d_fp=int(fz.cand_fp - fl.cand_fp), d_F1=round(fz.orion_F1 - fl.orion_F1, 4))}
json.dump(V, open(RES / "i40_verdicts.json", "w"), indent=1)
print(json.dumps(P, indent=1, default=int)); print(json.dumps(V, indent=1)); print(rec)
