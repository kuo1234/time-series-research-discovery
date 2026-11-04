"""E-LAYER Stage B metrics + pre-registered verdict (E_LAYER_PREREG.md section 3; CPU).
VUS-PR as in Stage A / E-CONFIRM. Labels come from the audit's labels/<name>.npy (point labels), and are read only
here, after the score manifest has been verified. Primary: dVUS(B6 - A0) over eligible series with >= 1 labelled
point; paired bootstrap, 10,000 resamples, seed 20261103.
STAGE_B_CONFIRMED iff CI lb > 0; STAGE_B_HARM iff CI ub < 0; otherwise STAGE_B_INCONCLUSIVE.
Descriptive: B9, PONLY, LMIX and the baselines DIFF / MP (TSB-AD wrappers, MinMax-scaled values, Optimal HP dict; as in
ec_baselines.py). For anomaly-free series, see the run record amendment: score peakedness p99/median of the aligned
score per arm.
Usage: python elayer_b_metrics.py <RUN> <B0_DIR> <SCORE_OUT> <OUT>"""
import hashlib, json, pathlib, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
RUN, B0, SO, OUT = (pathlib.Path(a).resolve() for a in sys.argv[1:5]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
W, S, NB, SEED = 240, 60, 10000, 20261103; ARMS = ("A0", "B6", "B9", "PONLY", "LMIX")

def znorm(v):
    sd = v.std(); return (v - v.mean()) / sd if sd > 0 else v * 0.0

def one(r):
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    from sklearn.preprocessing import MinMaxScaler
    from TSB_AD.model_wrapper import run_Unsupervise_AD
    from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict as HP
    co = RUN / "VLM4TS"; eu, oc, _, _ = gp.setup(co, co)
    x = pd.read_csv(B0 / "render" / "data" / "raw" / f"{r['name']}.csv")["value"].to_numpy(float); T = len(x)
    lab = np.load(B0 / "labels" / f"{r['name']}.npy"); n = int((T - W) / S) + 1; z = dict(np.load(SO / "scores" / f"{r['name']}.npz"))
    z["LMIX"] = (znorm(z["A0"]) + znorm(z["B6"]) + znorm(z["B9"])) / 3.0
    al = {k: eu.align_anomaly_vector(z[k], T, W, S, n) for k in ARMS}
    xs = MinMaxScaler().fit_transform(x.reshape(-1, 1))
    al["DIFF"] = np.concatenate([[0.0], np.abs(np.diff(xs[:, 0]))])
    try:
        s = run_Unsupervise_AD("MatrixProfile", xs, **HP["MatrixProfile"]); al["MP"] = np.asarray(s, float).ravel()
    except Exception as e:
        al["MP"] = None
    row = {"name": r["name"], "source": r["source"], "T": T, "label_points": int(lab.sum())}
    if lab.any():
        win = int(find_length_rank(x.reshape(-1, 1), rank=1)); row["vus_win"] = win
        for k, v in al.items():
            row[f"VUS|{k}"] = float(generate_curve(lab.astype(int), v, win, "opt", 250)[7]) if v is not None and len(v) == T else np.nan
    else:
        for k, v in al.items():
            if v is not None: row[f"PEAK|{k}"] = float(np.percentile(v, 99) / max(np.median(v), 1e-12))
    return row

def main():
    man = json.loads((SO / "scores_manifest.json").read_text())
    bad = [k for k, h in man.items() if hashlib.sha256((SO / "scores" / k).read_bytes()).hexdigest() != h]; assert not bad, bad
    aud = json.loads((B0 / "audit.json").read_text()); el = [r for r in aud["candidates"] if r["status"] == "ELIGIBLE"]
    assert len(man) == len(el), (len(man), len(el))
    with Pool(16) as p: rows = p.map(one, el, chunksize=1)
    df = pd.DataFrame(rows); df.to_csv(OUT / "elayer_B_per_series.csv", index=False)
    L = df[df.label_points > 0]; rng = np.random.default_rng(SEED); R = {"n_labelled": len(L), "n_anomaly_free": int((df.label_points == 0).sum())}
    def boot(d):
        d = np.asarray(d, float); m = len(d); b = np.array([d[rng.integers(0, m, m)].mean() for _ in range(NB)])
        return {"mean": float(d.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "n_pos": int((d > 0).sum()), "n": m}
    con = {f"{a}-A0": boot(L[f"VUS|{a}"] - L["VUS|A0"]) for a in ("B6", "B9", "PONLY", "LMIX")}
    R["contrasts"] = con; c = con["B6-A0"]
    R["verdict"] = "STAGE_B_CONFIRMED" if c["ci95"][0] > 0 else ("STAGE_B_HARM" if c["ci95"][1] < 0 else "STAGE_B_INCONCLUSIVE")
    vc = [k for k in df.columns if k.startswith("VUS|")]
    R["mean_VUS"] = {k: float(L[k].mean()) for k in vc}
    R["mean_VUS_by_source"] = {s: {k: float(g[k].mean()) for k in vc} | {"n": len(g)} for s, g in L.groupby("source")}
    R["by_source_B6_minus_A0"] = {s: float((g["VUS|B6"] - g["VUS|A0"]).mean()) for s, g in L.groupby("source")}
    pk = [k for k in df.columns if k.startswith("PEAK|")]
    if pk: R["anomaly_free_peakedness_median"] = {k: float(df.loc[df.label_points == 0, k].median()) for k in pk}
    (OUT / "elayer_B_result.json").write_text(json.dumps(R, indent=1)); print("VERDICT", R["verdict"], json.dumps(con))

if __name__ == "__main__":
    main()
