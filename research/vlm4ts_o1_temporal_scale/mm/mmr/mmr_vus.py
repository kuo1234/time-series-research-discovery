"""MM-R (reconciliation, CPU only, no model calls): VUS-PR for EVERY MM-2 arm from the saved, hashed MM-2 score files.
Same definition as mm2_metrics.py (TSB-AD generate_curve 'opt', 250; window = find_length_rank(value, rank=1)).
Also re-verifies the score-file sha256 against MM-2 scores_manifest.json before reading labels.
Usage: python mmr_vus.py <RUN> <MM2_OUT> <OUT>"""
import hashlib, json, pathlib, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
RUN, MO, OUT = (pathlib.Path(a).resolve() for a in sys.argv[1:4]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import ec_sets, g1_pilot_metrics as gp
ARMS = ["M0", "M1", "MR_ovl", "AP_med_self", "AP_med_ovl", "AP_k1_self", "AP_k1_ovl", "AP_k3_self", "AP_k3_ovl",
        "PH_med", "PH_med_ovl", "PH_k3_ovl", "ORIG"]
W, S = 240, 60
def one(a):
    G, ds, f = a
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    co = RUN / "VLM4TS"; eu, oc, _, _ = gp.setup(co, co); data = ec_sets.data_dir(RUN, G)
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T, iv, lab = gp.labels(data, f, an); x = pd.read_csv(data / f"{f}.csv")["value"].to_numpy(float)
    if not lab.any(): return []
    win = int(find_length_rank(x.reshape(-1, 1), rank=1)); n = int((T - W) / S) + 1; z = np.load(MO / "scores" / G / f"{f}.npz")
    return [{"group": G, "series": f, "arm": k, "VUS": float(generate_curve(lab.astype(int), eu.align_anomaly_vector(z[k], T, W, S, n), win, "opt", 250)[7])} for k in ARMS]
def main():
    man = json.loads((MO / "scores_manifest.json").read_text())
    bad = [k for k, h in man.items() if hashlib.sha256((MO / k).read_bytes()).hexdigest() != h]
    (OUT / "manifest_check.json").write_text(json.dumps({"n": len(man), "mismatch": bad})); assert not bad, bad
    jobs = [(G, ds, f) for G in ("A3", "NABDEV", "A4", "NABU") for ds, f in ec_sets.members(RUN, G)]
    with Pool(16) as p: res = p.map(one, jobs, chunksize=1)
    pd.DataFrame([r for rs in res for r in rs]).to_csv(OUT / "mmr_vus_all_arms.csv", index=False); print("VUS_DONE", sum(map(len, res)))
if __name__ == "__main__":
    main()
