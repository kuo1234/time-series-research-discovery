"""E-HYB Stage A (E_HYB_PREREG.md section 2). CPU only, 0 encodes, read data only.
Groups:
  A3 / A4 / NABDEV / NABU (E-CONFIRM ec_sets; A0 = saved FIXED stitched vector; DIFF/POLY/MP = saved
  e_confirm/out/baselines);
  ELB_SMD / ELB_OTHER = the labelled E-LAYER Stage B series (A0 = elayer_B/score A0; DIFF/POLY/MP computed here with the
  ec_baselines.py definitions).
VUS-PR = TSB-AD generate_curve(lab, s, find_length_rank(value, 1), 'opt', 250)[7]. Fusions as in section 1.
Usage: python ehyb_stageA.py <RUN> <OUT>"""
import json, pathlib, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import rankdata
RUN, OUT = (pathlib.Path(a).resolve() for a in sys.argv[1:3]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import ec_sets, g1_pilot_metrics as gp
W, S, NB, SEED = 240, 60, 10000, 20261103; THETAS = (2, 3, 5, 10)
CANDS = ["H_mean", "H_max"] + [f"G_{t}" for t in THETAS]
NVS = {"H_mean": "NV_mean", "H_max": "NV_max", **{f"G_{t}": f"NVG_{t}" for t in THETAS}}
EB = RUN / "elayer_B"

def r(v): return rankdata(v, method="average") / len(v)

def kappa(d):
    p = np.percentile(d, 99); return float(np.max(d) / p) if p > 0 else float("inf")

def fusions(A0, D, P):
    out = {}; k = kappa(D)
    for vis, tag in ((A0, ""), (P, "NV")):
        ra, rd = r(vis), r(D); mx = np.maximum(ra, rd)
        out["NV_mean" if tag else "H_mean"] = (ra + rd) / 2; out["NV_max" if tag else "H_max"] = mx
        for t in THETAS: out[(f"NVG_{t}" if tag else f"G_{t}")] = mx if k > t else vis
    return out, k

def raw_baselines(x):
    from sklearn.preprocessing import MinMaxScaler
    from TSB_AD.model_wrapper import run_Unsupervise_AD
    from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict as HP
    xs = MinMaxScaler().fit_transform(x.reshape(-1, 1)); out = {"DIFF": np.concatenate([[0.0], np.abs(np.diff(xs[:, 0]))])}
    for m, name in (("POLY", "POLY"), ("MP", "MatrixProfile")):
        try: out[m] = np.asarray(run_Unsupervise_AD(name, xs, **HP[name]), float).ravel()
        except Exception: out[m] = None
    return out

def one(job):
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    G, ds, f = job; co = RUN / "VLM4TS"; eu, oc, _, _ = gp.setup(co, co)
    if G.startswith("ELB"):
        x = pd.read_csv(EB / "b0v3" / "render" / "data" / "raw" / f"{f}.csv")["value"].to_numpy(float); T = len(x)
        lab = np.load(EB / "b0v3" / "labels" / f"{f}.npy"); z = np.load(EB / "score" / "scores" / f"{f}.npz")["A0"]; base = raw_baselines(x)
    else:
        data = ec_sets.data_dir(RUN, G); an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
        T, iv, lab = gp.labels(data, f, an); x = pd.read_csv(data / f"{f}.csv")["value"].to_numpy(float)
        z = np.load(ec_sets.vit_score_path(RUN, G, f))["FIXED"]; b = np.load(RUN / "e_confirm" / "out" / "baselines" / G / f"{f}.npz")
        base = {k: (b[k] if k in b.files else None) for k in ("DIFF", "POLY", "MP")}
    if not lab.any(): return None
    n = int((T - W) / S) + 1; A0 = eu.align_anomaly_vector(z, T, W, S, n)
    sc = {"A0": A0, **base}
    if base["POLY"] is not None and base["DIFF"] is not None:
        fu, k = fusions(A0, base["DIFF"], base["POLY"]); sc.update(fu)
    else: k = None
    win = int(find_length_rank(x.reshape(-1, 1), rank=1))
    row = {"group": G, "dataset": ds, "series": f, "T": T, "kappa": k, "cluster": (f.split("_ch")[0] if G == "ELB_SMD" else f)}
    for key, v in sc.items():
        row[f"VUS|{key}"] = float(generate_curve(lab.astype(int), np.asarray(v, float), win, "opt", 250)[7]) if v is not None and len(v) == T else np.nan
    return row

def boot(df, col, rng):
    g = df.groupby("cluster")[col].mean().to_numpy()
    b = np.array([g[rng.integers(0, len(g), len(g))].mean() for _ in range(NB)]); return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

def main():
    jobs = [(G, ds, f) for G in ("A3", "A4", "NABDEV", "NABU") for ds, f in ec_sets.members(RUN, G)]
    aud = json.loads((EB / "b0v3" / "audit.json").read_text())
    for c in aud["candidates"]:
        if c["status"] == "ELIGIBLE" and c["has_labelled_anomaly"]:
            jobs.append(("ELB_SMD" if c["source"] == "SMD" else "ELB_OTHER", c["source"], c["name"]))
    with Pool(16) as p: rows = [x for x in p.map(one, jobs, chunksize=1) if x is not None]
    df = pd.DataFrame(rows); df.to_csv(OUT / "ehyb_A_per_series.csv", index=False)
    groups = ["A3", "A4", "NABDEV", "NABU", "ELB_SMD", "ELB_OTHER"]; R = {"n": {g: int((df.group == g).sum()) for g in groups}}
    allc = CANDS + list(NVS.values()) + ["DIFF", "POLY", "MP"]
    R["group_mean_dVUS_vs_A0"] = {c: {g: float((df.loc[df.group == g, f"VUS|{c}"] - df.loc[df.group == g, "VUS|A0"]).mean()) for g in groups} for c in allc}
    R["group_mean_VUS"] = {g: {c: float(df.loc[df.group == g, f"VUS|{c}"].mean()) for c in ["A0"] + allc} for g in groups}
    R["router"] = {g: max(("A0", "DIFF", "POLY"), key=lambda c: R["group_mean_VUS"][g][c]) for g in groups}
    adm = [c for c in CANDS if all(R["group_mean_dVUS_vs_A0"][c][g] >= -0.02 for g in groups)]
    score = {c: float(np.mean([R["group_mean_dVUS_vs_A0"][c][g] for g in groups])) for c in CANDS}
    if adm: Hs = max(adm, key=lambda c: score[c]); lab = "SELECTED_ADMISSIBLE"
    else: Hs = max(CANDS, key=lambda c: min(R["group_mean_dVUS_vs_A0"][c][g] for g in groups)); lab = "NO_NONINFERIOR_CANDIDATE"
    R.update(admissible=adm, mean_of_group_means=score, H_star=Hs, NV_star=NVS[Hs], selection_label=lab)
    rng = np.random.default_rng(SEED); ci = {}
    for g in groups:
        d = df[df.group == g].copy()
        for a, b in ((Hs, "A0"), (Hs, NVS[Hs]), (Hs, "DIFF")):
            d["_d"] = d[f"VUS|{a}"] - d[f"VUS|{b}"]; ci[f"{a}-{b}|{g}"] = {"mean": float(d["_d"].mean()), "ci95": boot(d, "_d", rng)}
    R["selected_contrasts"] = ci; R["kappa_median_by_group"] = {g: float(df.loc[df.group == g, "kappa"].median()) for g in groups}
    R["gate_on_fraction_by_group"] = {f"G_{t}": {g: float((df.loc[df.group == g, "kappa"] > t).mean()) for g in groups} for t in THETAS}
    (OUT / "ehyb_A_result.json").write_text(json.dumps(R, indent=1))
    print("SELECTED", Hs, lab, "admissible", adm); print("dVUS", json.dumps(R["group_mean_dVUS_vs_A0"][Hs])); print("router", R["router"])

if __name__ == "__main__":
    main()
