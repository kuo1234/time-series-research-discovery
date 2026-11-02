"""PR #51 Reviewer corrections (comment 6580939919) -- READ-ONLY post-hoc tables.
Inputs (committed, never modified): ../p3_holdout_run/out/{p3_per_series_arm.csv,p3_summary.json,info.json,baselines.json},
../p0_holdout_audit/out/p0_frozen_list.csv. 0 encode, 0 model/API call, 0 label access (VUS already in the committed CSV),
0 new scorer/threshold. Bootstrap = byte-for-byte the boot() of p3_metrics.py (10,000 resamples, seed 20261102, stat_cluster_final).
All new numbers are DESCRIPTIVE / post-hoc; they do not change any sealed P2 verdict.
Usage: python p51_posthoc.py   (from this directory)  -> out/*.csv, out/*.json"""
import json, pathlib
import numpy as np, pandas as pd
H = pathlib.Path(__file__).resolve().parent; MM = H.parent; OUT = H / "out"; OUT.mkdir(exist_ok=True)
NB, SEED = 10000, 20261102

def boot(d, cl):                                   # identical to p3_metrics.py::boot
    d = np.asarray(d, float); g = pd.Series(d).groupby(np.asarray(cl)).apply(list).tolist(); rng = np.random.default_rng(SEED)
    bm = np.array([np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(NB)])
    q = lambda p: round(float(np.quantile(bm, p)), 4)
    return dict(mean=round(float(d.mean()), 4), ci95=[q(.025), q(.975)], ci975=[q(.0125), q(.9875)], n=int(len(d)), n_clusters=len(g),
                better=int((d > 1e-12).sum()), worse=int((d < -1e-12).sum()))

P = pd.read_csv(MM / "p3_holdout_run/out/p3_per_series_arm.csv")
S = json.loads((MM / "p3_holdout_run/out/p3_summary.json").read_text())
fl = pd.read_csv(MM / "p0_holdout_audit/out/p0_frozen_list.csv").set_index("oid")
W = {f: P[(P.family == f) & P.labeled].pivot_table(index="oid", columns="arm", values="VUS") for f in ("UCR", "WSD")}
CL = {f: fl.loc[W[f].index, "stat_cluster_final"].to_numpy() for f in W}

# (0) reproduction check against the sealed summary
rep = {}
for f in W:
    Fs = S["families"][f]; w = W[f]
    chk = {"AP_k3_ovl - M0": Fs["primary"]["AP_k3_ovl - M0"], **Fs["secondary"]}
    rep[f] = {k: boot(w[k.split(" - ")[0]] - w[k.split(" - ")[1]], CL[f]) == v for k, v in chk.items()}
    rep[f]["macro_VUS"] = all(abs(w.mean()[a] - Fs["macro_VUS"][a]) < 5e-5 for a in Fs["macro_VUS"])
    rep[f]["n_clusters_eq_n_series"] = bool(len(set(CL[f])) == len(w))
(OUT / "repro_check.json").write_text(json.dumps(rep, indent=1))

# (R2) UCR domain strata + leave-one-domain-out (descriptive; only 3 domains)
w, cl = W["UCR"], pd.Series(CL["UCR"], index=W["UCR"].index); dom = fl.loc[w.index, "domain"]; rows = []
for name, (a, b) in {"C*-M0": ("AP_k3_ovl", "M0"), "C*-MP": ("AP_k3_ovl", "MP"), "AP_k1_ovl-M0": ("AP_k1_ovl", "M0")}.items():
    d = w[a] - w[b]
    for D in ("Medical", "Facility", "HumanActivity"):
        for tag, m in ((f"only {D}", dom == D), (f"drop {D}", dom != D)):
            rows.append(dict(contrast=name, subset=tag, **boot(d[m], cl[m])))
    rows.append(dict(contrast=name, subset="domain-equal-weight mean (no CI)", mean=round(float(d.groupby(dom).mean().mean()), 4), n=int(len(d))))
pd.DataFrame(rows).to_csv(OUT / "r2_ucr_domain_lodo.csv", index=False)

# (R3) matched contrasts: same encoder / renderer / scales / FIXED fusion; only the memory rule changes
C3 = [("A0 M0 -> AP_med_self (median prototype incl. i -> individual refs, median of per-window distance, j!=i)", "AP_med_self", "M0"),
      ("A1 AP_med_self -> AP_k3_self (aggregation median -> 3rd smallest)", "AP_k3_self", "AP_med_self"),
      ("A1 AP_med_self -> AP_k1_self (aggregation median -> min)", "AP_k1_self", "AP_med_self"),
      ("A1 AP_k3_self -> AP_k1_self", "AP_k1_self", "AP_k3_self"),
      ("B AP_med_self -> AP_med_ovl (temporal exclusion)", "AP_med_ovl", "AP_med_self"),
      ("B AP_k3_self -> AP_k3_ovl (temporal exclusion) [=S1]", "AP_k3_ovl", "AP_k3_self"),
      ("B AP_k1_self -> AP_k1_ovl (temporal exclusion)", "AP_k1_ovl", "AP_k1_self"),
      ("S2 AP_k3_ovl -> AP_k1_ovl", "AP_k1_ovl", "AP_k3_ovl"),
      ("total AP_k3_ovl - M0 [=primary]", "AP_k3_ovl", "M0")]
rows = [dict(family=f, contrast=lab, a=a, b=b, **boot(W[f][a] - W[f][b], CL[f])) for f in W for lab, a, b in C3]
pd.DataFrame(rows).to_csv(OUT / "r3_matched_contrasts.csv", index=False)

# (R4) cost fields straight from committed logs
I = pd.DataFrame(json.loads((MM / "p3_holdout_run/out/info.json").read_text())).T
bj = json.loads((MM / "p3_holdout_run/out/baselines.json").read_text())
bs = pd.DataFrame([{m: s[m]["s"] for m in ("DIFF", "MP", "POLY")} for s in bj["series"]])
cost = dict(n_series=int(len(I)), encodes=int(I.windows.sum()), encode_s_sum=round(float(I.encode_s.sum()), 1),
            arms_s_sum=round(float(I.arms_s.sum()), 1), peak_gpu_MiB=float(I.peak_gpu_mb.max()),
            peak_series_windows=int(I.loc[I.peak_gpu_mb.astype(float).idxmax(), "windows"]),
            baselines_wall_s_pool16=bj["wall_s"], baselines_cpu_s_sum=bs.sum().round(1).to_dict(), baselines_failed=bj["failed"])
(OUT / "r4_cost.json").write_text(json.dumps(cost, indent=1))
print(json.dumps({"repro_all_true": all(all(v.values()) for v in rep.values()), **cost}))
