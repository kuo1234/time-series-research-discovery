"""DX-3 (EXPLORATORY, CPU only, labels already read): ensemble control for the two-density fusion.
ZMEAN(A, B) with A = standard w240 OEWK FULL (1 px/pt, 4 versions) and B in:
  same-density controls (1 px/pt, cached tokens, 1 version): W240_1V_PONLY, W240_1V_FULL
  4 px/pt views: T60_PONLY, T60_FULL, WIDE_interp_PONLY, WIDE_interp_FULL, WIDE_tile_PONLY, WIDE_tile_FULL
Usage: python dx3.py <RUN> <OUT> <manifest.csv> <PXD_scores_dir>"""
import json, pathlib, sys
import numpy as np, pandas as pd
RUN, OUT, MANCSV, PXS = (pathlib.Path(a).resolve() for a in sys.argv[1:5])
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
W, S = 240, 60; BS = ("W240_1V_PONLY", "W240_1V_FULL", "T60_PONLY", "T60_FULL", "WIDE_interp_PONLY", "WIDE_interp_FULL", "WIDE_tile_PONLY", "WIDE_tile_FULL")
def rz(s):
    m = np.median(s); return (s - m) / (1.4826 * np.median(np.abs(s - m)) + 1e-12)
def one(args):
    b, f = args
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    from sklearn.metrics import average_precision_score
    eu = gp.load(RUN / "VLM4TS" / "src" / "evaluation" / "evaluation_utils.py", "eu")
    p = pc.paths(RUN, b, f); x = pd.read_csv(p["data"] / f"{f}.csv")["value"].to_numpy(float); T = len(x); n = pc.nwin(T)
    an = pd.read_csv(p["data"] / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads))); T2, iv, lab = gp.labels(p["data"], f, an)
    if not lab.any(): return []
    win = int(find_length_rank(x.reshape(-1, 1), rank=1))
    A = eu.align_anomaly_vector(np.load(RUN / "p11_20261109" / "score" / "scores" / b / f"{f}.npz")["OEWK"], T, W, S, n); px = np.load(PXS / b / f"{f}.npz")
    sig = {"OEWK_FULL": A}; sig.update({f"ZMEAN_{k}": (rz(A) + rz(px[k])) / 2 for k in BS})
    return [dict(benchmark=b, series=f, arm=a, VUS=float(generate_curve(lab.astype(int), np.nan_to_num(v), win, "opt", 250)[7]), M1=float(average_precision_score(lab, np.nan_to_num(v)))) for a, v in sig.items()]
if __name__ == "__main__":
    import multiprocessing as mp
    OUT.mkdir(parents=True, exist_ok=True); M = pd.read_csv(MANCSV)
    with mp.get_context("spawn").Pool(16) as pool: res = pool.map(one, [(r.benchmark, r.series) for r in M.itertuples()], chunksize=2)
    df = pd.DataFrame([x for rr in res for x in rr]); df.to_csv(OUT / "dx3_per_series_arm.csv", index=False); print("DX3_DONE", len(df), df.series.nunique())
