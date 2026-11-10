"""DX-2 (EXPLORATORY; paper-11 labels already read). 0 CLIP encode.
(A) Two-density fusion, label-free fixed rules, between the standard w240 OEWK FULL score (1 px/pt) and a 4 px/pt tile score from PXD-1:
    z(s) = (s - median(s)) / (1.4826*MAD(s) + 1e-12) per series;  ZMEAN = (zA + zB)/2 ;  ZMAX = max(zA, zB).
(B) OEWK_NT: OEWK with non-trivial neighbours (Matrix-Profile style): the 3 accepted reference windows must be mutually
    non-overlapping (|j-j'| > 3), greedy by ascending distance per query token; standard fusion/readout.
Usage: python dx2.py score|metrics <RUN> <OUT> <manifest.csv> <PXD_scores_dir>"""
import json, os, pathlib, sys, time
import numpy as np, pandas as pd
MODE = sys.argv[1]; RUN, OUT, MANCSV, PXS = (pathlib.Path(a).resolve() for a in sys.argv[2:6])
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
SMOKE = os.environ.get("DX_SMOKE") == "1"; W, S = 240, 60
G = {"NAB_Art": "NABDEV", "NAB_AdEx": "NABDEV", "NAB_AWS": "NABU", "NAB_Traffic": "NABU", "NAB_Tweets": "NABU", "A3": "A3"}
def token_path(b, f): return (RUN / "mmd_tokens_w240" / G[b] / f"{f}.pt") if b in G else (RUN / "p11_tokens_w240" / b / f"{f}.pt")
def manifest():
    M = pd.read_csv(MANCSV)
    if SMOKE: M = pd.concat([M[M.benchmark == b].sort_values("series").head(2) for b in ("A3", "NAB_Art", "A1")])
    return M
def score():
    import torch
    sys.argv = [sys.argv[0], str(RUN), str(OUT), str(OUT)]; import mm_score as ms
    DEV = ms.DEV; t0 = time.time(); M = manifest(); info = {}
    def ostat_nt(Dt, allowed):
        out = []; share = []
        for i, Sx in enumerate(allowed):
            v = Dt[i][:, list(Sx)].clone(); ids = torch.tensor(list(Sx), device=DEV); A = (ids[:, None] - ids[None, :]).abs() <= 3
            cur = None; plain3 = torch.kthvalue(Dt[i][:, list(Sx)], min(3, len(Sx)), dim=1).values
            for _ in range(3):
                val, idx = v.min(dim=1); ok = torch.isfinite(val); cur = val if cur is None else torch.where(ok, val, cur)
                v = v.masked_fill(A[idx], float("inf"))
            out.append(cur); share.append(float((cur > plain3 + 1e-12).float().mean()))
        return torch.stack(out), float(np.mean(share))
    with torch.no_grad():
        for r in M.itertuples():
            b, f = r.benchmark, r.series; ts = time.time(); P = torch.load(token_path(b, f)).to(DEV); n = P.shape[0]; V = pc.vsets(n)
            L, Mm_, Lm, Mm = ms.multi_scale_aggregation(P, 16, ms.MASK); Z = {"L": L, "M": Mm_, "P": P}; Am = {"L": ms.member(Lm), "M": ms.member(Mm)}; sc = {}; sh = {}
            for s, z in Z.items():
                Dt = ms.pairdist(z); sc[s], sh[s] = ostat_nt(Dt, V); del Dt
            vec = np.asarray(ms.fuse(sc, Am), dtype=np.float64); (OUT / "scores" / b).mkdir(parents=True, exist_ok=True); np.savez(OUT / "scores" / b / f"{f}.npz", OEWK_NT=vec)
            info[f"{b}/{f}"] = {"n": n, "changed_share": sh, "s": round(time.time() - ts, 2)}; print(b, f, n, sh, round(time.time() - ts, 2), flush=True)
    (OUT / "score_info.json").write_text(json.dumps({"n": len(info), "wall_s": round(time.time() - t0, 1), "series": info}, indent=0)); print("DX2_SCORE_DONE", len(info), round(time.time() - t0, 1))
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
    L = [e - a + 1 for a, e in iv]; st = "POINT" if all(l <= 2 for l in L) else "SHORT" if all(3 <= l <= 32 for l in L) else "LONG" if all(l > 32 for l in L) else "MIXED"
    win = int(find_length_rank(x.reshape(-1, 1), rank=1))
    A = eu.align_anomaly_vector(np.load(RUN / "p11_20261109" / "score" / "scores" / b / f"{f}.npz")["OEWK"], T, W, S, n); px = np.load(PXS / b / f"{f}.npz")
    sig = {"OEWK_FULL": A, "OEWK_NT": eu.align_anomaly_vector(np.load(OUT / "scores" / b / f"{f}.npz")["OEWK_NT"], T, W, S, n)}
    for k in ("T60_PONLY", "T60_FULL", "WIDE_tile_PONLY", "WIDE_interp_PONLY"):
        sig[f"ZMEAN_{k}"] = (rz(A) + rz(px[k])) / 2; sig[f"ZMAX_{k}"] = np.maximum(rz(A), rz(px[k]))
    rows = []
    for a, v in sig.items():
        v = np.nan_to_num(np.asarray(v, float)); rows.append(dict(benchmark=b, series=f, stratum=st, arm=a, VUS=float(generate_curve(lab.astype(int), v, win, "opt", 250)[7]), M1=float(average_precision_score(lab, v))))
    return rows
def metrics():
    import multiprocessing as mp
    M = manifest()
    with mp.get_context("spawn").Pool(16) as pool: res = pool.map(one, [(r.benchmark, r.series) for r in M.itertuples()], chunksize=2)
    df = pd.DataFrame([x for rr in res for x in rr]); df.to_csv(OUT / "dx2_per_series_arm.csv", index=False)
    print(df.pivot_table(index="benchmark", columns="arm", values="VUS").round(3).T.to_string()); print("DX2_METRICS_DONE", len(df), df.series.nunique())
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); {"score": score, "metrics": metrics}[MODE]()
