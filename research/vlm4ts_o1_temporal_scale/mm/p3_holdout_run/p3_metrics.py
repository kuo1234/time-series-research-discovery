"""P3 metrics + sealed verdicts (P2_PROTOCOL.md). FIRST label access: the Label column of the frozen series is read from
TSB-AD-U.zip (via the private oid map) only after scores_manifest.json and baselines.json exist.
Primary arm C* = AP_k3_ovl if P1 H1a == SUPPORTED else AP_k1_ovl (rule sealed before P1 ran).
Usage: python p3_metrics.py <RUN> <E> <OUT> <ZIP> <PRIVATE_MAP_CSV> <FROZEN_LIST_CSV> <P1_SUMMARY_JSON>"""
import sys, json, pathlib, zipfile
from multiprocessing import Pool
import numpy as np, pandas as pd
RUN, E, OUT = (pathlib.Path(a).resolve() for a in sys.argv[1:4]); ZP, PMP, FLP, P1S = sys.argv[4:8]
W, S, NB, SEED = 240, 60, 10000, 20261102
VIT = ["M0", "AP_k1_self", "AP_k3_self", "AP_med_self", "AP_k1_ovl", "AP_k3_ovl", "AP_med_ovl"]
STRONG = {"UCR": "MP", "WSD": "POLY"}

def runs(flag):
    out, i, n = [], 0, len(flag)
    while i < n:
        if flag[i]:
            j = i
            while j + 1 < n and flag[j + 1]:
                j += 1
            out.append((i, j)); i = j + 1
        else:
            i += 1
    return out

def one(job):
    ds, f = job; fam, oid = f.split("_", 1)
    sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
    from TSB_AD.evaluation.metrics import generate_curve
    from TSB_AD.utils.slidingWindows import find_length_rank
    co = RUN / "VLM4TS"; eu, oc, _, _ = gp.setup(co, co)
    pm = dict(pd.read_csv(PMP).values); z = zipfile.ZipFile(ZP); nm = {pathlib.PurePosixPath(n).name: n for n in z.namelist()}
    with z.open(nm[pm[oid]]) as fh:
        lab = pd.read_csv(fh, usecols=["Label"])["Label"].to_numpy() == 1
    x = pd.read_csv(E / "data" / "raw" / f"{f}.csv")["value"].to_numpy(float); T = len(x); assert len(lab) == T
    n = int((T - W) / S) + 1; zs = np.load(OUT / "scores" / ds / f"{f}.npz"); zb = np.load(OUT / "baselines" / ds / f"{f}.npz")
    sig = {a: eu.align_anomaly_vector(zs[a], T, W, S, n) for a in VIT}; sig.update({a: zb[a] for a in zb.files})
    win = int(find_length_rank(x.reshape(-1, 1), rank=1)); iv = runs(lab); rows = []
    for a, s in sig.items():
        s = np.asarray(s, float); r = dict(family=fam, oid=oid, arm=a, T=T, n_events=len(iv), labeled=bool(lab.any()))
        if lab.any():
            r["VUS"] = float(generate_curve(lab.astype(int), s, win, "opt", 250)[7])
        det, _, _ = eu.compute_detection_intervals(s, 0.01, smoothing=True)
        _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, [tuple(q) for q in det], start=0, end=T - 1, weighted=False)
        r.update(tp=otp, fp=ofp, fn=ofn); rows.append(r)
    return rows

def boot(d, cl):
    d = np.asarray(d, float); g = pd.Series(d).groupby(np.asarray(cl)).apply(list).tolist(); rng = np.random.default_rng(SEED)
    bm = np.array([np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(NB)])
    q = lambda p: round(float(np.quantile(bm, p)), 4)
    return dict(mean=round(float(d.mean()), 4), ci95=[q(.025), q(.975)], ci975=[q(.0125), q(.9875)], n=int(len(d)), n_clusters=len(g),
                better=int((d > 1e-12).sum()), worse=int((d < -1e-12).sum()))

def lab3(b):
    return "SUPPORTED" if b["ci95"][0] > 0 else ("CONTRADICTED" if b["ci95"][1] < 0 else "NOT_DISTINGUISHABLE")

def main():
    assert (OUT / "scores_manifest.json").exists() and (OUT / "baselines.json").exists()
    h1a = json.loads(pathlib.Path(P1S).read_text())["H1a_K3_ANTI_MASKING"]["verdict"]
    C = "AP_k3_ovl" if h1a == "SUPPORTED" else "AP_k1_ovl"; k = C.split("_")[1]; other = "AP_k1_ovl" if k == "k3" else "AP_k3_ovl"
    jobs = json.loads((E / "jobs.json").read_text())
    with Pool(16) as p:
        res = p.map(one, jobs, chunksize=1)
    P = pd.DataFrame([r for rs in res for r in rs]); P.to_csv(OUT / "p3_per_series_arm.csv", index=False)
    fl = pd.read_csv(FLP).set_index("oid"); V = {"P1_H1a": h1a, "primary_arm": C, "families": {}}
    for fam in ("UCR", "WSD"):
        q = P[(P.family == fam) & P.labeled]; w = q.pivot_table(index="oid", columns="arm", values="VUS")
        cl = fl.loc[w.index, "stat_cluster_final"].to_numpy(); st = STRONG[fam]
        prim = boot(w[C] - w["M0"], cl)
        pv = "CONFIRMED" if prim["mean"] >= 0.02 and prim["ci975"][0] > 0 else ("HARM" if prim["ci975"][1] < 0 else "INCONCLUSIVE")
        sec = {f"{C} - AP_{k}_self": boot(w[C] - w[f"AP_{k}_self"], cl), f"{C} - {other}": boot(w[C] - w[other], cl),
               f"{C} - {st}": boot(w[C] - w[st], cl), f"{other} - M0": boot(w[other] - w["M0"], cl),
               "AP_k3_ovl - AP_k3_self": boot(w["AP_k3_ovl"] - w["AP_k3_self"], cl), f"M0 - {st}": boot(w["M0"] - w[st], cl)}
        dom = {}
        for dname, g in fl.loc[w.index].groupby("domain"):
            dd = w.loc[g.index, C] - w.loc[g.index, "M0"]
            dom[dname] = dict(n=int(len(dd)), mean=round(float(dd.mean()), 4), better=int((dd > 0).sum()), worse=int((dd < 0).sum()))
        fa = P[P.family == fam].groupby("arm")[["tp", "fp", "fn"]].sum().astype(float); fa["F1"] = 2 * fa.tp / (2 * fa.tp + fa.fp + fa.fn)
        s1 = sec[f"{C} - AP_{k}_self"]; s3 = sec[f"{C} - {st}"]
        V["families"][fam] = dict(
            n_labeled=int(len(w)), n_unlabeled=int((~P[P.family == fam].groupby("oid").labeled.first()).sum()),
            macro_VUS=w.mean().round(4).to_dict(), primary={f"{C} - M0": prim, "verdict": f"MEMORY_GAIN_{pv}"},
            S1_overlap_exclusion=dict(stat=s1, verdict=lab3(s1)),
            S3_vs_strongest_numeric=dict(comparator=st, stat=s3, verdict={"SUPPORTED": "BEATS", "CONTRADICTED": "LOSES", "NOT_DISTINGUISHABLE": "NOT_DISTINGUISHABLE"}[lab3(s3)]),
            secondary=sec, domain_primary=dom, fixed_alpha_0_01=fa.round(3).to_dict(orient="index"))
    (OUT / "p3_summary.json").write_text(json.dumps(V, indent=1))
    print(json.dumps({"primary_arm": C, **{f: {"primary": V["families"][f]["primary"]["verdict"], "S1": V["families"][f]["S1_overlap_exclusion"]["verdict"],
                                             "S3": V["families"][f]["S3_vs_strongest_numeric"]["verdict"]} for f in ("UCR", "WSD")}}, indent=1))

if __name__ == "__main__":
    main()
