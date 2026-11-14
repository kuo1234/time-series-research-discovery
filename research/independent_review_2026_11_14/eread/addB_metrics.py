"""E-READ Addendum B (POST-HOC, descriptive): are the mid-layer view (B6|OEWK|P) and the 4 px/pt view (PXD-1 T60_PONLY)
complementary or redundant as second views next to the incumbent?  Per-series robust z, label-free fusion:
  Z2_DENSE_MEAN/MAX = incumbent + T60_PONLY (= DX-2 ZMEAN/ZMAX_T60_PONLY; parity-checked against the committed dx2 CSV)
  Z2_DEPTH_MEAN/MAX = incumbent + B6|OEWK|P|TOP25|MEAN (= pre-registered DUAL_MEAN/MAX)
  Z3_MEAN/MAX       = incumbent + T60_PONLY + B6|OEWK|P|TOP25|MEAN
Usage: python addB_metrics.py <RUN> <SCORE_OUT> <PXD_scores_dir> <OUT> <manifest.csv> <DEV|HOLD>"""
import hashlib, json, pathlib, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
RUN, SO, PXS, OUT, MANCSV = (pathlib.Path(a).resolve() for a in sys.argv[1:6]); SPLIT = sys.argv[6]
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
W, S = 240, 60; INC = "FINAL|OEWK|LMP|TOP25|MEAN"; LOC = "B6|OEWK|P|TOP25|MEAN"
def rz(v):
    med = np.median(v); mad = np.median(np.abs(v - med)); return (v - med) / (1.4826 * mad + 1e-12)
def split_map(M):
    out = {}
    for b, g in M.groupby("benchmark"):
        for k, f in enumerate(sorted(g.series, key=lambda z: hashlib.sha256(z.encode()).hexdigest())): out[(b, f)] = "DEV" if k % 2 == 0 else "HOLD"
    return out
def one(args):
    b, f = args
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    eu = gp.load(RUN / "VLM4TS" / "src" / "evaluation" / "evaluation_utils.py", "eu")
    p = pc.paths(RUN, b, f); x = pd.read_csv(p["data"] / f"{f}.csv")["value"].to_numpy(float); T = len(x)
    an = pd.read_csv(p["data"] / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T2, iv, lab = gp.labels(p["data"], f, an); assert T2 == T
    win = int(find_length_rank(x.reshape(-1, 1), rank=1)); n = pc.nwin(T)
    s = np.load(SO / "scores" / b / f"{f}.npz"); px = np.load(PXS / b / f"{f}.npz")
    a = rz(eu.align_anomaly_vector(np.asarray(s[INC], float), T, W, S, n)); d = rz(eu.align_anomaly_vector(np.asarray(s[LOC], float), T, W, S, n))
    t = np.asarray(px["T60_PONLY"], float); assert t.shape[0] == T, (b, f, t.shape, T); t = rz(t)
    sig = {"Z2_DENSE_MEAN": (a + t) / 2, "Z2_DENSE_MAX": np.maximum(a, t), "Z2_DEPTH_MEAN": (a + d) / 2, "Z2_DEPTH_MAX": np.maximum(a, d),
           "Z3_MEAN": (a + t + d) / 3, "Z3_MAX": np.maximum(np.maximum(a, t), d), "INC": a}
    rows = []
    for k, v in sig.items():
        r = dict(benchmark=b, series=f, arm=k, labeled=bool(lab.any()))
        if lab.any(): r.update(VUS=float(generate_curve(lab.astype(int), v, win, "opt", 250)[7]), AP=float(average_precision_score(lab, v)))
        rows.append(r)
    return rows
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); M = pd.read_csv(MANCSV); sm = split_map(M)
    jobs = [(r.benchmark, r.series) for r in M.itertuples() if sm[(r.benchmark, r.series)] == SPLIT]
    with Pool(18) as p: res = p.map(one, jobs, chunksize=1)
    pd.DataFrame([r for rr in res for r in rr]).to_csv(OUT / f"addB_{SPLIT}.csv", index=False); print("ADDB_DONE", SPLIT, len(jobs))
