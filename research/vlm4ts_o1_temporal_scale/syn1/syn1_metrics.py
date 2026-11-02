"""SYN-1 metrics + pre-registered verdicts (SYN1_PROTOCOL.md sections 4-5). CPU.
VUS-PR = TSB-AD generate_curve(..., window=100, "opt", 250)[7] with a FIXED buffer window 100 for every synthetic series
(declared deviation from the real-data runs, which used find_length_rank; avoids a cell-dependent label buffer).
Usage: python syn1_metrics.py <RUN> <SYN_ROOT> <OUT>"""
import ast, json, pathlib, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
RUN = pathlib.Path(sys.argv[1]).resolve(); SYN = pathlib.Path(sys.argv[2]).resolve(); OUT = pathlib.Path(sys.argv[3]).resolve()
RAW = SYN / "data" / "raw"; W, S, VWIN, SEED, NB, ALPHA = 240, 60, 100, 20261029, 2000, 0.05
ARMS = ["FIXED_a", "PIX_a", "RVIT_a", "FIXED_b", "PIX_b", "RVIT_b"]

def _eu():
    import importlib.util
    sp = importlib.util.spec_from_file_location("eu", RUN / "VLM4TS" / "src" / "evaluation" / "evaluation_utils.py")
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m

def one(f):
    from TSB_AD.evaluation.metrics import generate_curve
    eu = _eu(); an = pd.read_csv(RAW / "anomalies.csv"); ev = dict(zip(an.signal, an.events.apply(json.loads)))[f]
    T = len(pd.read_csv(RAW / f"{f}.csv")); n = int((T - W) / S) + 1; lab = np.zeros(T, bool)
    for a, b in ev: lab[a:b + 1] = True
    z = np.load(OUT / "scores" / f"{f}.npz"); sig = {a: eu.align_anomaly_vector(z[a], T, W, S, n) for a in ARMS}
    sig["SubPCA"] = np.load(OUT / "subpca" / f"{f}.npy")
    c, s_, rest = f.split("_", 2); row = {"series": f, "cell": c, "seed": int(s_[1:]), "cond": rest}
    if f.endswith("_CLEAN"):                                   # secondary: self-referenced tail exceedance at mu+3sd
        for m, v in sig.items(): row[f"EXC|{m}"] = float(np.mean(v > v.mean() + 3 * v.std()))
        return row
    row["type"], row["L"], row["k"] = rest.split("_")
    for m, v in sig.items(): row[f"VUS|{m}"] = float(generate_curve(lab.astype(int), np.asarray(v, float), VWIN, "opt", 250)[7])
    return row

def boot(d):
    d = np.asarray(d, float); rng = np.random.default_rng(SEED)
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(NB)])
    p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
    return {"mean": round(float(d.mean()), 4), "ci95": [round(float(np.quantile(b, .025)), 4), round(float(np.quantile(b, .975)), 4)], "p_boot": round(float(p), 4), "n_seeds": int(len(d))}

def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); rej = [False] * len(ps)
    for r, i in enumerate(o):
        if ps[i] <= ALPHA / (len(ps) - r): rej[i] = True
        else: break
    return rej

def verdict(parts):
    pos = [p["holm_reject"] and p["mean"] > 0 for p in parts]; neg = [p["holm_reject"] and p["mean"] < 0 for p in parts]
    if all(pos): return "SUPPORTED"
    if any(pos) and any(neg): return "INTERACTION"
    if any(pos): return "PARTIAL"
    if any(neg): return "CONTRADICTED"
    return "NOT_SUPPORTED"

def contrasts(cs, D):
    out = {}
    for lvl in ("LOW", "HIGH"): out[f"PER_{lvl}"] = (cs.loc[f"SEAS{lvl}", D] - cs.loc[f"PERS{lvl}", D]).values
    for per in ("SEAS", "PERS"): out[f"PST_{per}"] = (cs.loc[f"{per}LOW", D] - cs.loc[f"{per}HIGH", D]).values
    return out

def main():
    m = pd.read_csv(RAW / "datasets_multivariate.csv", header=None, names=["d", "files"])
    fs = [f for r in m.itertuples() for f in ast.literal_eval(r.files) if not f.endswith("_MEM")]
    with Pool(16) as p: R = pd.DataFrame(p.map(one, fs, chunksize=4))
    R.round(6).to_csv(OUT / "syn1_per_series.csv", index=False)
    X = R[~R.cond.eq("CLEAN")].copy(); C = R[R.cond.eq("CLEAN")]
    import os; ns = 1 if os.environ.get("SYN1_SMOKE") == "1" else 10
    assert len(X) == 64 * ns and len(C) == 4 * ns and X.filter(like="VUS|").notna().all().all()
    X["D1"] = X["VUS|FIXED_a"] - X["VUS|SubPCA"]; X["D2"] = X["VUS|FIXED_a"] - X["VUS|PIX_a"]
    X["D1b"] = X["VUS|FIXED_b"] - X["VUS|SubPCA"]; X["D2b"] = X["VUS|FIXED_b"] - X["VUS|PIX_b"]; X["MEMb_a"] = X["VUS|FIXED_b"] - X["VUS|FIXED_a"]
    cs = X.groupby(["cell", "seed"])[["D1", "D2", "D1b", "D2b", "MEMb_a"]].mean().sort_index()   # equal weight over 16 conditions
    Su = {"n_test": int(len(X)), "n_clean": int(len(C)), "vus_window": VWIN}
    prim = {k: boot(v) for k, v in contrasts(cs, "D1").items()}; rej = holm([prim[k]["p_boot"] for k in prim])
    for k, r in zip(prim, rej): prim[k]["holm_reject"] = bool(r)
    Su["primary_D1"] = prim
    Su["verdicts"] = {"H-PER": verdict([prim["PER_LOW"], prim["PER_HIGH"]]), "H-PST": verdict([prim["PST_SEAS"], prim["PST_PERS"]])}
    Su["H-CLIP_D2_descriptive"] = {k: boot(v) for k, v in contrasts(cs, "D2").items()}
    Su["secondary_memory_b"] = {"D1b": {k: boot(v) for k, v in contrasts(cs, "D1b").items()}, "D2b": {k: boot(v) for k, v in contrasts(cs, "D2b").items()},
                                "FIXED_b_minus_a_by_cell": {c: boot(cs.loc[c, "MEMb_a"].values) for c in cs.index.levels[0]}}
    Su["cell_means"] = {c: {k: round(float(g[f"VUS|{k}"].mean()), 4) for k in ARMS + ["SubPCA"]} for c, g in X.groupby("cell")}
    Su["cell_D_means"] = {c: {d: boot(cs.loc[c, d].values) for d in ("D1", "D2")} for c in cs.index.levels[0]}
    Su["by_type_D1"] = X.groupby(["cell", "type"]).D1.mean().round(4).unstack().to_dict()
    Su["by_type_D2"] = X.groupby(["cell", "type"]).D2.mean().round(4).unstack().to_dict()
    Su["clean_exceedance_mu3sd"] = {c: {k[4:]: round(float(g[k].mean()), 5) for k in g.columns if k.startswith("EXC|")} for c, g in C.groupby("cell")}
    (OUT / "syn1_summary.json").write_text(json.dumps(Su, indent=1)); print(json.dumps(Su["verdicts"]))

if __name__ == "__main__":
    main()
