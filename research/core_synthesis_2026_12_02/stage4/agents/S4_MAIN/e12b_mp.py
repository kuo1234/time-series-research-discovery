"""E12b: TSB-AD MatrixProfile (exact replica of TSB_AD 1.5 MatrixProfile + find_length_rank(rank=1)) on the E12 list,
compared with X12 / PW12 cached scores using the same lab metrics (VUS sw=100, AUC-PR, top-1).  Statistic unit = group.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import stumpy
from scipy.signal import argrelextrema

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402

HERE = Path(__file__).resolve().parent


def acf_fft(x, nlags):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    a = np.fft.irfft(f * np.conj(f))[: nlags + 1]
    return a / a[0]


def find_length_rank1(data):
    data = np.asarray(data, float).squeeze()[:20000]
    base = 3
    ac = acf_fft(data, 400)[base:]
    lm = argrelextrema(ac, np.greater)[0]
    try:
        best = lm[np.argsort([ac[i] for i in lm])[::-1][0]]
        if best < 3 or best > 300:
            return 125
        return int(best + base)
    except Exception:
        return 125


def mp_score(x, w):
    prof = stumpy.stump(np.asarray(x, float).ravel(), m=w)[:, 0].astype(float)
    res = np.full(len(x), np.nanmin(prof))
    res[w // 2: -w // 2 + 1] = prof
    return np.nan_to_num(res)


def main():
    lst = pd.read_csv(HERE / "e12_list.csv")
    base = pd.read_csv(HERE / "e12_deva_ucr.csv")
    rows = []
    for _, r in lst.iterrows():
        nm = r["name"]
        if nm not in set(base.series):
            continue
        x, y, tr = lab.load_tsbad(nm)
        w = find_length_rank1(x)
        m = lab.metrics(mp_score(x, w), y)
        rows.append({"series": nm, "MP_w": w, **{f"MP|{k}": v for k, v in m.items()}})
    mp = pd.DataFrame(rows)
    d = base.merge(mp, on="series")
    d.to_csv(HERE / "e12b_mp.csv", index=False)
    for met in ("VUS_PR", "AUC_PR", "top1"):
        g = d.groupby("group")[[f"X12|{met}", f"PW12|{met}", f"MP|{met}"]].mean()
        for a, b in (("PW12", "MP"), ("X12", "MP")):
            diff = (g[f"{a}|{met}"] - g[f"{b}|{met}"]).values
            rng = np.random.default_rng(0)
            bs = [rng.choice(diff, len(diff)).mean() for _ in range(10000)]
            print(met, a, "vs", b, "means", round(g[f"{a}|{met}"].mean(), 3), round(g[f"{b}|{met}"].mean(), 3),
                  "diff", round(diff.mean(), 3), np.round(np.percentile(bs, [2.5, 97.5]), 3), int((diff > 0).sum()), int((diff < 0).sum()))
        oracle = np.maximum(g[f"PW12|{met}"], g[f"MP|{met}"]).mean()
        print(met, "oracle max(PW12,MP)", round(oracle, 3), "corr", round(np.corrcoef(g[f"PW12|{met}"], g[f"MP|{met}"])[0, 1], 3))


if __name__ == "__main__":
    main()
