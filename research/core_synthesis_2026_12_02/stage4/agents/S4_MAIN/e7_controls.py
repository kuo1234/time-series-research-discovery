"""E7 (exploratory, cached tokens, 0 encode): controls for view-nuisance whitening (NWP).
Arms (all: per-position centring first, then a whitening matrix W, then OEWK-P cross / same readout):
  NWP_self   Sigma_N from the series' own co-located pairs (E6 definition)
  NWP_pool   Sigma_N pooled (equal weight) over the OTHER series of the same run (leave-one-out) -> is it universal?
  NWP_shift  Sigma from mis-located pairs (column offset +2 patches = 32 points away; content differs)
  NWP_far    Sigma from same-position pairs of non-overlapping windows (|dstart| >= 240; content unrelated)
  PW         total-covariance ZCA after per-position centring (E3 PW12)
Usage: python e7_controls.py [proto|e5]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e1_scale_align import NAMES, R, sub_refs  # noqa: E402
from e3_whiten_mech import zca  # noqa: E402
from e4_axis_debias import knn_cross  # noqa: E402
from e6_view_nuisance import inv_sqrt, nuisance_cov  # noqa: E402


def pair_cov(z, st, kind, S=60):
    n, Rr, C, D = z.shape
    st = np.asarray(st)
    rng = np.random.default_rng(0)
    if kind == "shift":
        diffs = []
        for j in (1, 2, 3):
            off = j * S / 16.0 + 2.0
            i0 = int(np.floor(off))
            f = off - i0
            cmax = C - 2 - i0
            if cmax < 0:
                continue
            ok = np.where((st[j:] - st[:-j]) == j * S)[0]
            cs = np.arange(0, cmax + 1)
            a = z[j:][ok][:, :, cs, :]
            zb = z[:-j][ok]
            b = (1 - f) * zb[:, :, cs + i0, :] + f * zb[:, :, cs + i0 + 1, :]
            diffs.append((a - b).reshape(-1, D))
        Dm = np.concatenate(diffs)
    else:  # far
        i = rng.integers(0, n, 4000)
        j = rng.integers(0, n, 4000)
        keep = np.abs(st[i] - st[j]) >= 240
        i, j = i[keep], j[keep]
        Dm = (z[i] - z[j]).reshape(-1, D)
    if len(Dm) > 200000:
        Dm = Dm[rng.choice(len(Dm), 200000, replace=False)]
    return Dm.T @ Dm / len(Dm) / 2.0


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "proto"
    names = NAMES if which == "proto" else list(pd.read_csv(Path(__file__).with_name("e5_sample.csv"))["name"])
    def load(nm):
        x, y, tr = lab.load_tsbad(nm)
        T = len(x)
        z = lab.own(x)
        st = lab.starts_of(T, 240, 60)
        imgs = np.stack([lab.draw(z[s:s + 240]) for s in st]).astype(np.uint8)
        L = (6, 9, 12) if nm in NAMES else (12,)
        tok = lab.tokens(imgs, layers=L, tag="E7-cached")[12].astype(np.float64).reshape(len(st), 15, 15, -1)
        return y, T, st, tok - tok.mean(0, keepdims=True)
    meta, allSN = {}, {}
    for nm in names:                      # pass 1: only the 896x896 nuisance covariances are kept in memory
        y, T, st, zc = load(nm)
        if y.sum() == 0:
            continue
        allSN[nm] = nuisance_cov(zc, st)
        del zc
    rows = []
    for nm in allSN:
        y, T, st, zc = load(nm)
        n, _, _, D = zc.shape
        X = zc.reshape(-1, D)
        mats = {"NWP_self": inv_sqrt(allSN[nm]),
                "NWP_pool": inv_sqrt(np.mean([v for k, v in allSN.items() if k != nm], axis=0)),
                "NWP_shift": inv_sqrt(pair_cov(zc, st, "shift")),
                "NWP_far": inv_sqrt(pair_cov(zc, st, "far"))}
        mu, Wm = zca(X, 0.1)
        ref = sub_refs(n, R)
        ex = lab.overlap_excl(st, 240)[:, ref]
        row = {"series": nm}
        feats = {k: (X @ M).reshape(n, 225, D).astype(np.float32) for k, M in mats.items()}
        feats["PW"] = ((X - mu) @ Wm).reshape(n, 225, D).astype(np.float32)
        for a, F_ in feats.items():
            g = knn_cross(F_, F_[ref], ex, k=3)
            sc = lab.readout(g, st, T, 240)
            m = lab.metrics(sc, y)
            row[f"{a}|VUS_PR"] = m["VUS_PR"]
            row[f"{a}|AUC_PR"] = m["AUC_PR"]
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k == "series"}), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(Path(__file__).with_name(f"e7_{which}.csv"), index=False)


if __name__ == "__main__":
    main()
