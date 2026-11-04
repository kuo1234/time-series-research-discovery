"""E-LAYER Stage A metrics + pre-registered labels (E_LAYER_PREREG.md section 2). CPU only.
VUS-PR exactly as E-CONFIRM / MM-R: TSB-AD generate_curve(lab, aligned, win, 'opt', 250)[7],
win = find_length_rank(value, rank=1), aligned = upstream align_anomaly_vector(stitched, T, 240, 60, n).
Verifies the score manifest SHA-256 before reading labels. Parity: VUS(A0) vs committed ec_per_series.csv
'VUS|FIXED|raw' (that CSV is rounded to 5 decimals, so tolerance 5e-6).
Usage: python elayer_metrics.py <RUN> <SCORE_OUT> <EC_PER_SERIES_CSV> <OUT>"""
import hashlib, json, pathlib, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
RUN, SO, ECCSV, OUT = (pathlib.Path(a).resolve() for a in sys.argv[1:5]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import ec_sets, g1_pilot_metrics as gp
W, S, NB, SEED = 240, 60, 10000, 20261103; ARMS = ("A0", "B6", "B9", "LMIX"); GROUPS = ("A3", "NABDEV")

def znorm(v):
    sd = v.std(); return (v - v.mean()) / sd if sd > 0 else v * 0.0

def one(a):
    G, ds, f = a
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    co = RUN / "VLM4TS"; eu, oc, _, _ = gp.setup(co, co); data = ec_sets.data_dir(RUN, G)
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T, iv, lab = gp.labels(data, f, an); x = pd.read_csv(data / f"{f}.csv")["value"].to_numpy(float)
    if not lab.any(): return None
    win = int(find_length_rank(x.reshape(-1, 1), rank=1)); n = int((T - W) / S) + 1; z = dict(np.load(SO / "scores" / G / f"{f}.npz"))
    z["LMIX"] = (znorm(z["A0"]) + znorm(z["B6"]) + znorm(z["B9"])) / 3.0
    row = {"group": G, "dataset": ds, "series": f, "T": T, "events": len(iv), "vus_win": win}
    for k in ARMS:
        al = eu.align_anomaly_vector(z[k], T, W, S, n)
        row[f"VUS|{k}"] = float(generate_curve(lab.astype(int), al, win, "opt", 250)[7]); row[f"AP|{k}"] = float(average_precision_score(lab, al))
    return row

def boot(d, rng):
    d = np.asarray(d, float); m = len(d); b = np.array([d[rng.integers(0, m, m)].mean() for _ in range(NB)])
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

def main():
    man = json.loads((SO / "scores_manifest.json").read_text())
    bad = [k for k, h in man.items() if hashlib.sha256((SO / k).read_bytes()).hexdigest() != h]; assert not bad, bad
    jobs = [(G, ds, f) for G in GROUPS for ds, f in ec_sets.members(RUN, G)]
    with Pool(16) as p: rows = [r for r in p.map(one, jobs, chunksize=1) if r is not None]
    df = pd.DataFrame(rows); ec = pd.read_csv(ECCSV); ec = ec[ec["group"].isin(GROUPS)]
    df = df.merge(ec[["group", "series"] + [c for c in ec.columns if c.startswith("VUS|") and c.endswith("|raw")]], on=["group", "series"], how="left")
    df["parity_absdiff"] = (df["VUS|A0"] - df["VUS|FIXED|raw"]).abs()
    df.to_csv(OUT / "elayer_A_per_series.csv", index=False)
    R = {"parity_max_absdiff": float(df["parity_absdiff"].max()), "parity_pass": bool(df["parity_absdiff"].max() <= 5e-6),
         "n": {G: int((df.group == G).sum()) for G in GROUPS}}
    if not R["parity_pass"]:
        R["verdict"] = "RUN_INVALID (VUS parity)"; (OUT / "elayer_A_result.json").write_text(json.dumps(R, indent=1)); print(R); sys.exit(7)
    rng = np.random.default_rng(SEED); con = {}
    for arm in ("B6", "B9", "LMIX"):
        for G in GROUPS:
            d = (df.loc[df.group == G, f"VUS|{arm}"] - df.loc[df.group == G, "VUS|A0"]).to_numpy()
            est, lo, hi = boot(d, rng); con[f"{arm}-A0|{G}"] = {"mean": est, "ci95": [lo, hi], "n_pos": int((d > 0).sum()), "n": len(d)}
    R["contrasts"] = con; lab = {}
    for arm in ("B6", "B9"):
        a3, nab = con[f"{arm}-A0|A3"], con[f"{arm}-A0|NABDEV"]
        lab[arm] = (f"STAGE_A_SIGNAL({arm})" if a3["ci95"][0] > 0 and nab["mean"] >= -0.02 else
                    f"STAGE_A_HARM({arm})" if a3["ci95"][1] < 0 else f"STAGE_A_NO_SIGNAL({arm})")
    R["labels"] = lab
    R["carried_to_stage_B"] = "B6" if lab["B6"].startswith("STAGE_A_SIGNAL") else ("B9 (selected on Stage A)" if lab["B9"].startswith("STAGE_A_SIGNAL") else None)
    cols = [c for c in df.columns if c.startswith("VUS|")]
    R["descriptive_mean_VUS"] = {G: {c: float(df.loc[df.group == G, c].mean()) for c in cols} for G in GROUPS}
    R["descriptive_mean_VUS_by_dataset"] = {ds: {c: float(df.loc[df.dataset == ds, c].mean()) for c in ("VUS|A0", "VUS|B6", "VUS|B9", "VUS|LMIX", "VUS|DIFF|raw", "VUS|MP|raw")} for ds in df.dataset.unique()}
    (OUT / "elayer_A_result.json").write_text(json.dumps(R, indent=1))
    print("PARITY", R["parity_max_absdiff"]); print("LABELS", lab, "CARRY", R["carried_to_stage_B"]); print("CON", json.dumps(con))

if __name__ == "__main__":
    main()
