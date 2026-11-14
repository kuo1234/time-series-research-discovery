"""E-CAUSE metrics (ECAUSE_PROTOCOL.md). CPU. The only stage that opens the injected labels.
Per base x class x arm on the scored interior (1,920 points):
  AP   point average precision with the exact injected labels (primary)
  EVT  event-level AUROC: positive = max score in [s-8, s+L+8) of each of the 8 events; negatives = max score in windows of
       the same length sliding with stride 8 over the interior and not intersecting any [s-24, s+L+24)
  APT  point AP with labels dilated by +-8 points (range-tolerant)
Arms: every ViT vector of cf_score, DIFF / NK*{R,Z} / CHRONOS, and label-free two-view fusions with the incumbent
INC = A|FINAL|OEWK|LMP|V4: ZMEAN[X] / ZMAX[X] of per-series robust z (median/MAD over the interior) for the second views X in DUAL.
Usage: python cf_metrics.py <OUT> <DEV|CONFIRM|SMOKE>"""
import pathlib, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
OUT = pathlib.Path(sys.argv[1]).resolve(); SET = sys.argv[2]
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import cf_common as cc
INC = "A|FINAL|OEWK|LMP|V4"
DUAL = ("B|FINAL|OEWK|P|V1", "B|FINAL|OEWK|P|V4", "B|FINAL|OEWK|H4|V1", "B|FINAL|OEWK|LMP|V1", "U|FINAL|OEWK|P|V1", "C|FINAL|OEWK|P|V1", "A2|FINAL|OEWK|LMP|V4", "A2|FINAL|OEWK|P|V4",
        "A|FINAL|OEWK|P|V4", "A|B6|OEWK|P|V4", "D|FINAL|OEWK|P|V1", "DIFF", "NK4R", "CHRONOS")
def rz(v):
    med = np.median(v); mad = np.median(np.abs(v - med)); return (v - med) / (1.4826 * mad + 1e-12)
def one(args):
    fam, seed = args; S = np.load(OUT / "img" / SET / f"{fam}_{seed}_series.npz"); starts = [int(s) - cc.INT0 for s in S["starts"]]; n = cc.INT1 - cc.INT0; rows = []
    for c in cc.CLASSES:
        y = S[f"y_{c}"][cc.INT0:cc.INT1].astype(int); L = int(c[3:].split("_")[0]); assert y.sum() == 8 * L
        sig = dict(np.load(OUT / "scores" / SET / f"{fam}_{seed}_{c}.npz")); sig.update(dict(np.load(OUT / "baselines" / SET / f"{fam}_{seed}_{c}.npz")))
        q = OUT / "baselines_chronos" / SET / f"{fam}_{seed}_{c}.npz"
        if q.exists(): sig.update(dict(np.load(q)))
        a = rz(sig[INC].astype(np.float64))
        for x in DUAL:
            if x in sig: b = rz(sig[x].astype(np.float64)); sig[f"ZMEAN[{x}]"] = 0.5 * (a + b); sig[f"ZMAX[{x}]"] = np.maximum(a, b)
        yt = np.zeros(n, int); blocked = np.zeros(n, bool)
        for s in starts: yt[max(0, s - 8):s + L + 8] = 1; blocked[max(0, s - 24):s + L + 24] = True
        wl = L + 16; neg = [i for i in range(0, n - wl + 1, 8) if not blocked[i:i + wl].any()]
        for arm, v in sig.items():
            v = np.asarray(v, dtype=np.float64); assert v.shape == (n,) and np.isfinite(v).all(), (fam, seed, c, arm, v.shape)
            pos = [v[max(0, s - 8):s + L + 8].max() for s in starts]; ng = np.lib.stride_tricks.sliding_window_view(v, wl).max(1)[neg]
            rows.append(dict(family=fam, seed=seed, cls=c, arm=arm, AP=float(average_precision_score(y, v)),
                             EVT=float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(ng))], np.r_[pos, ng])), APT=float(average_precision_score(yt, v)), n_neg=len(neg)))
    return rows
if __name__ == "__main__":
    seeds = {"DEV": cc.DEV_SEEDS, "CONFIRM": cc.CONFIRM_SEEDS, "SMOKE": (8001,)}[SET]
    with Pool(15) as p: res = p.map(one, cc.base_ids(seeds), chunksize=1)
    df = pd.DataFrame([r for rr in res for r in rr]); df.to_csv(OUT / f"cf_metrics_{SET}.csv", index=False)
    print("CF_METRICS_DONE", SET, "bases", len(res), "arms", df.arm.nunique(), "rows", len(df), "min n_neg", int(df.n_neg.min()))
