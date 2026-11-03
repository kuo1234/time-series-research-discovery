"""E-HYB Stage B metrics + pre-registered labels (E_HYB_PREREG.md section 3). CPU. Reuses the sealed Stage A functions
(fusions, raw_baselines) from ehyb_stageA.py unchanged. H* / NV* / router are read from the Stage A result JSON.
Labels are read only after the score manifest is verified. Machine-cluster bootstrap, 10,000 resamples,
seed 20261103.
Usage: python ehyb_stageB.py <RUN> <B0V4_DIR> <SCORE_OUT> <STAGE_A_RESULT_JSON> <OUT>"""
import hashlib, json, pathlib, sys
from multiprocessing import Pool
RUN_, B0_, SO_, AJ_, OUT_ = sys.argv[1:6]
sys.argv = [sys.argv[0], RUN_, OUT_]
import numpy as np, pandas as pd
import ehyb_stageA as HA
RUN, B0, SO, OUT = (pathlib.Path(a).resolve() for a in (RUN_, B0_, SO_, OUT_)); OUT.mkdir(parents=True, exist_ok=True)

def one(rw):
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    co = RUN / "VLM4TS"; eu, oc, _, _ = HA.gp.setup(co, co); n_ = rw["name"]
    x = pd.read_csv(B0 / "render" / "data" / "raw" / f"{n_}.csv")["value"].to_numpy(float); T = len(x)
    lab = np.load(B0 / "labels" / f"{n_}.npy"); z = np.load(SO / "scores" / f"{n_}.npz")["A0"]
    A0 = eu.align_anomaly_vector(z, T, HA.W, HA.S, int((T - HA.W) / HA.S) + 1); base = HA.raw_baselines(x)
    sc = {"A0": A0, **base}; fu, k = HA.fusions(A0, base["DIFF"], base["POLY"]); sc.update(fu)
    win = int(find_length_rank(x.reshape(-1, 1), rank=1)); row = {"name": n_, "cluster": rw["orig"].split("_ch")[0], "T": T, "kappa": k}
    for key, v in sc.items():
        row[f"VUS|{key}"] = float(generate_curve(lab.astype(int), np.asarray(v, float), win, "opt", 250)[7]) if v is not None and len(v) == T else np.nan
    return row

def main():
    man = json.loads((SO / "scores_manifest.json").read_text())
    bad = [k for k, h in man.items() if hashlib.sha256((SO / "scores" / k).read_bytes()).hexdigest() != h]; assert not bad, bad
    A = json.loads(pathlib.Path(AJ_).read_text()); Hs, NVs, router = A["H_star"], A["NV_star"], A["router"]["ELB_SMD"]
    aud = json.loads((B0 / "audit.json").read_text()); el = [r for r in aud["candidates"] if r["status"] == "ELIGIBLE"]
    assert len(el) == len(man), (len(el), len(man))
    with Pool(16) as p: rows = p.map(one, el, chunksize=1)
    df = pd.DataFrame(rows); df.to_csv(OUT / "ehyb_B_per_series.csv", index=False); rng = np.random.default_rng(HA.SEED)
    R = {"H_star": Hs, "NV_star": NVs, "router_choice_for_SMD": router, "n_series": len(df), "n_machines": int(df.cluster.nunique())}
    con = {}
    for a, b in ((Hs, "A0"), (Hs, NVs), (Hs, router), (Hs, "DIFF"), ("DIFF", "A0"), ("POLY", "A0")):
        df["_d"] = df[f"VUS|{a}"] - df[f"VUS|{b}"]; con[f"{a}-{b}"] = {"mean": float(df["_d"].mean()), "ci95": HA.boot(df, "_d", rng), "n_pos": int((df["_d"] > 0).sum())}
    R["contrasts"] = con; c1, c2 = con[f"{Hs}-A0"], con[f"{Hs}-{NVs}"]
    R["P1"] = ("SUPERIOR_TO_VIT4TS" if c1["ci95"][0] > 0 else "NONINFERIOR_TO_VIT4TS" if c1["ci95"][0] > -0.02 else "NONINFERIORITY_NOT_SHOWN")
    R["P2"] = "VISION_ADDS_OVER_NONVISUAL" if c2["ci95"][0] > 0 else "VISION_ADDS_NOT_SHOWN"
    R["mean_VUS"] = {k.replace("VUS|", ""): float(df[k].mean()) for k in df.columns if k.startswith("VUS|")}
    R["gate_on_fraction"] = {f"G_{t}": float((df["kappa"] > t).mean()) for t in HA.THETAS}
    (OUT / "ehyb_B_result.json").write_text(json.dumps(R, indent=1)); print("P1", R["P1"], "P2", R["P2"], json.dumps(con))

if __name__ == "__main__":
    main()
