"""P1 metrics + sealed verdicts (P1_DESIGN.md section 6). Events (manifest.json) are opened ONLY after both
scores_manifest.json and raw_manifest.json exist. VUS-PR = TSB-AD generate_curve(label, score, find_length_rank(x,1), 'opt', 250)[7].
Cluster bootstrap over (bg, seed) = 15 clusters, 2000 draws, seed 20261102.
Usage: python p1_metrics.py <RUN> <E> <OUT>"""
import sys, json, pathlib, numpy as np, pandas as pd
from multiprocessing import Pool
RUN, E, OUT = (pathlib.Path(a).resolve() for a in sys.argv[1:4]); W, S, NB, SEED = 240, 60, 2000, 20261102
VIT = ["M0", "AP_k1_self", "AP_k3_self", "AP_med_self", "AP_k1_ovl", "AP_k3_ovl", "AP_med_ovl"]; RAW = ["MP_k1", "MP_k3", "DIFF"]
def one(m):
    sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
    from TSB_AD.evaluation.metrics import generate_curve
    from TSB_AD.utils.slidingWindows import find_length_rank
    eu = gp.load(RUN / "VLM4TS" / "src" / "evaluation" / "evaluation_utils.py", "eu")
    ds, f = f"SYNP1_{m['bg']}", m["name"]
    x = pd.read_csv(E / "data" / "raw" / f"{f}.csv")["value"].to_numpy(float); T = len(x); n = int((T - W) / S) + 1
    z = np.load(OUT / "scores" / ds / f"{f}.npz"); r = np.load(OUT / "raw" / ds / f"{f}.npz")
    sig = {a: eu.align_anomaly_vector(z[a], T, W, S, n) for a in VIT}; sig.update({a: r[a] for a in RAW})
    lab = np.zeros(T, bool)
    for a, b in m["events"]: lab[a:b + 1] = True
    rows = []; win = int(find_length_rank(x.reshape(-1, 1), rank=1))
    for a, s in sig.items():
        s = np.asarray(s, float); row = dict(series=f, bg=m["bg"], seed=m["seed"], kind=m["kind"], R=m["R"], L=m["L"], shape=m["shape"], arm=a)
        if lab.any(): row["VUS"] = float(generate_curve(lab.astype(int), s, win, "opt", 250)[7])
        if m["rare"]:
            q = int(lab.sum()); top = np.argsort(-s, kind="stable")[:q]; r0, r1 = m["rare"]
            row["rare_top_frac"] = float(((top >= r0) & (top <= r1)).mean())
        rows.append(row)
    return rows
def cboot(df, col="d"):
    g = {k: v[col].to_numpy() for k, v in df.groupby(["bg", "seed"])}; keys = list(g); rng = np.random.default_rng(SEED)
    bm = [np.concatenate([g[keys[i]] for i in rng.integers(0, len(keys), len(keys))]).mean() for _ in range(NB)]
    return dict(mean=round(float(df[col].mean()), 4), ci95=[round(float(np.quantile(bm, .025)), 4), round(float(np.quantile(bm, .975)), 4)], n=int(len(df)))
def paired(P, a, b, sel):
    q = P[sel]; w = q.pivot_table(index=["series", "bg", "seed", "R", "L", "shape"], columns="arm", values="VUS").reset_index()
    w["d"] = w[a] - w[b]; return w
def main():
    assert (OUT / "scores_manifest.json").exists() and (OUT / "raw_manifest.json").exists()
    man = json.loads((E / "gen" / "manifest.json").read_text())["series"]
    with Pool(16) as p: res = p.map(one, man, chunksize=4)
    P = pd.DataFrame([r for rs in res for r in rs]); P.to_csv(OUT / "p1_per_series_arm.csv", index=False)
    V = {}; L_ = P[P.VUS.notna()]
    h1 = L_[(L_.kind == "H1")]
    w = paired(h1, "AP_k3_ovl", "AP_k1_ovl", h1.R.isin([2, 3]) & h1.L.isin([30, 120])); b = cboot(w)
    V["H1a_K3_ANTI_MASKING"] = dict(stat=b, verdict="SUPPORTED" if b["mean"] >= 0.02 and b["ci95"][0] > 0 else "NOT_SUPPORTED")
    mr = {}
    for a in ("AP_k3_ovl", "AP_k1_ovl", "M0", "AP_med_ovl", "MP_k1", "MP_k3"):
        for R in (2, 3, 5):
            num = h1[(h1.arm == a) & (h1.R == R) & h1.L.isin([30, 120])].VUS.mean(); den = h1[(h1.arm == a) & (h1.R == 1) & h1.L.isin([30, 120])].VUS.mean()
            mr[f"{a}|R{R}"] = round(float(num / den), 4) if den > 0 else None
    V["H1b_MASKING_ONSET_R2"] = dict(masking_ratio=mr, verdict="SUPPORTED" if (mr["AP_k3_ovl|R2"] or 9) < 0.8 and (mr["AP_k1_ovl|R2"] or 9) < 0.8 else "NOT_SUPPORTED")
    byR = {R: cboot(paired(h1, "AP_k3_ovl", "AP_k1_ovl", (h1.R == R) & h1.L.isin([30, 120]))) for R in (1, 2, 3, 5)}
    V["H1c_K3_CROSSOVER"] = dict(k3_minus_k1_by_R=byR, verdict="CROSSOVER" if byR[1]["mean"] <= 0 and byR[2]["mean"] > 0 and byR[2]["ci95"][0] > 0 else "NO_CROSSOVER")
    r1 = L_[L_.R == 1]; G = {}
    for Lv in (30, 120, 240, 480):
        G[Lv] = cboot(paired(r1, "AP_k3_ovl", "AP_k3_self", (r1.L == Lv) & r1.kind.isin(["H1", "H2"])))
    oe = {Lv: float(r1[(r1.arm == "AP_k3_ovl") & (r1.L == Lv) & r1.kind.isin(["H1", "H2"])].VUS.mean()) for Lv in (30, 120, 240, 480)}
    if G[30]["mean"] <= 0: v2 = "NOT_EVALUABLE_G30_NONPOSITIVE"
    else: v2 = "SUPPORTED" if G[480]["mean"] <= 0.5 * G[30]["mean"] and oe[480] < oe[120] - 0.05 else "NOT_SUPPORTED"
    V["H2_LONG_EVENT_SELF_MASKING"] = dict(G=G, OEWK_VUS_by_L={k: round(v, 4) for k, v in oe.items()}, verdict=v2)
    cells = {}
    for (R, Lv), g in L_[L_.kind.isin(["H1", "H2"])].groupby(["R", "L"]):
        w = g.pivot_table(index="series", columns="arm", values="VUS"); cells[f"R{R}_L{Lv}"] = round(float((w["MP_k3"] - w["AP_k3_ovl"]).mean()), 4)
    V["H3_RAW_MP_COMPARATOR"] = dict(MP_k3_minus_OEWK=cells, verdict="RAW_MP_DOMINATES_SYNTHETIC" if all(v >= 0 for v in cells.values()) else "MIXED")
    h4 = P[P.kind == "H4"]
    V["H4_RARE_NORMAL_FP"] = dict(rare_top_frac=h4.groupby("arm").rare_top_frac.mean().round(4).to_dict(), verdict="DESCRIPTIVE")
    macro = L_[L_.kind.isin(["H1", "H2"])].pivot_table(index=["R", "L"], columns="arm", values="VUS", aggfunc="mean").round(4)
    macro.to_csv(OUT / "p1_macro_by_cell.csv")
    (OUT / "p1_summary.json").write_text(json.dumps(V, indent=1)); print(json.dumps({k: v["verdict"] for k, v in V.items()}, indent=1))
if __name__ == "__main__":
    main()
