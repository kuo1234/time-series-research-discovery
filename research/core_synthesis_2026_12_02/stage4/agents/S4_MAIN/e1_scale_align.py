"""E1 (exploratory, PROTO-12 exposed UCR series): does ViT4TS's failure on cycle-morphology anomalies come from
(a) window scale (240 raw points ~ 1 cycle) or (b) arrangement-invariant cross-position matching?
Arms (all P-scale layer-12 tokens, k=3, temporal-overlap exclusion, label-free reference subsample <= R windows):
  NAT_X    : W=240,S=60 native windows, cross-position min (OEWK-P)            [anchor-like]
  PER{c}_X : W=c*period (resampled to 240 px), S=W/4, cross-position             [scale only]
  PER{c}_A : W=c*period, S=period (phase-aligned starts), same-position +-1 cell  [scale + alignment]
  MP       : stumpy self-join, m=period
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402

R = 400
NAMES = """332_UCR_id_30_Facility_tr_13750_1st_52600
406_UCR_id_104_Facility_tr_20000_1st_67950
517_UCR_id_215_Facility_tr_7482_1st_24005
391_UCR_id_89_Medical_tr_1875_1st_5759
371_UCR_id_69_Medical_tr_1853_1st_6200
426_UCR_id_124_Sensor_tr_2827_1st_4711
439_UCR_id_137_HumanActivity_tr_48750_1st_110800
326_UCR_id_24_Medical_tr_1875_1st_4187
304_UCR_id_2_Medical_tr_2499_1st_7000
504_UCR_id_202_Environment_tr_2046_1st_5549
387_UCR_id_85_Environment_tr_2046_1st_5549
500_UCR_id_198_Facility_tr_7482_1st_23357""".split()


def sub_refs(n, R):
    """label-free uniform subsample of reference windows (fixed rule)."""
    return np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))


def run_arm(z, T, W, S, mode, aligned_start=0):
    st = lab.starts_of(T, W, S)
    if aligned_start:
        st = st[st >= 0]
    imgs = np.stack([lab.draw(lab.resample(z[s:s + W], 240)) for s in st]).astype(np.uint8)
    tok = lab.tokens(imgs, tag="E1")[12].astype(np.float32)
    ref = sub_refs(len(st), R)
    ex = lab.overlap_excl(st, W)[:, ref]
    g = lab.knn_grid(tok, tok[ref], ex, k=3, mode=mode)
    return lab.readout(g, st, T, W), len(st)


def mp_score(x, m):
    import stumpy
    mp = stumpy.stump(np.asarray(x, float), m)[:, 0].astype(float)
    mp[~np.isfinite(mp)] = 0
    s = np.zeros(len(x))
    cnt = np.zeros(len(x))
    for i, v in enumerate(mp):
        s[i:i + m] = np.maximum(s[i:i + m], v)
    return s


def main():
    out = []
    for nm in NAMES:
        x, y, tr = lab.load_tsbad(nm)
        T = len(x)
        p = lab.period_acf(x[:tr] if tr > 2000 else x)
        p = int(np.clip(p if p > 0 else 100, 16, 2000))
        z = lab.own(x)
        row = {"series": nm, "T": T, "period": p, "L": int(y.sum())}
        t0 = time.time()
        arms = {"NAT_X": (240, 60, "cross")}
        for c in (2, 4):
            W = int(c * p)
            arms[f"PER{c}_X"] = (W, max(1, W // 4), "cross")
            arms[f"PER{c}_A"] = (W, p, "nbr")
        for a, (W, S, mode) in arms.items():
            if W > T // 3:
                continue
            sc, n = run_arm(z, T, W, S, mode)
            m = lab.metrics(sc, y)
            row.update({f"{a}|{k}": v for k, v in m.items()})
            row[f"{a}|nwin"] = n
        try:
            m = lab.metrics(mp_score(x, p), y)
            row.update({f"MP|{k}": v for k, v in m.items()})
        except Exception as e:
            row["MP|err"] = str(e)
        row["sec"] = round(time.time() - t0, 1)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k in ("series", "period", "sec")}), flush=True)
        out.append(row)
    import pandas as pd
    pd.DataFrame(out).to_csv(Path(__file__).with_suffix(".csv"), index=False)


if __name__ == "__main__":
    main()
