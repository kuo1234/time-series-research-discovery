"""E6 (exploratory, cached tokens -> 0 encode): view-nuisance whitening from overlapping windows.

Overlapping ViT4TS windows (W=240, stride S=60 at native scale, 16 px = 16 points per patch column) show the SAME time
content at different column positions and with different surrounding context: patch column c of window w+j covers the
same points as column c + j*S/16 (= c + 3.75 j) of window w.  Differences between such "co-located" tokens contain no
content change, only view nuisance (absolute position, attention context, rendering phase).  Estimate
    Sigma_N = Cov[ z_{w+j, r, c} - z~_{w, r, c + 3.75 j} ]      (z~ = linear interpolation between adjacent columns)
from the series itself (label-free, 0 extra encode) and match in the metric Sigma_N^{-1/2} (WCCN / within-class
normalisation).  Arms (OEWK-P cross, k=3, overlap exclusion, same readout as E1-E5):
  X12   raw cosine
  W12   total-covariance ZCA (lam .1)
  PW12  per-position centring + ZCA
  NW12  view-nuisance whitening: (z - mean) Sigma_N^{-1/2}, shrinkage lam .1 toward isotropic
  NWP12 per-position centring then view-nuisance whitening
  LDA12 Sigma_N^{-1/2} followed by whitening of the transformed total covariance's top content directions? (not used)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e1_scale_align import NAMES, R, sub_refs  # noqa: E402
from e3_whiten_mech import zca  # noqa: E402
from e4_axis_debias import knn_cross  # noqa: E402


def nuisance_cov(z, st, S=60, js=(1, 2, 3)):
    """z [n,15,15,D] float64 -> Sigma_N [D,D] from co-located token pairs of overlapping windows."""
    n, Rr, C, D = z.shape
    diffs = []
    for j in js:
        off = j * S / 16.0
        i0 = int(np.floor(off))
        f = off - i0
        cmax = C - 1 - i0 - (1 if f > 0 else 0)
        if cmax < 0 or n <= j:
            continue
        cs = np.arange(0, cmax + 1)
        ok = np.where((np.asarray(st)[j:] - np.asarray(st)[:-j]) == j * S)[0]
        a = z[j:][ok][:, :, cs, :]                                   # window w+j, column c
        zb = z[:-j][ok]
        b = (1 - f) * zb[:, :, cs + i0, :] + f * zb[:, :, np.minimum(cs + i0 + 1, C - 1), :]   # window w, col c+off
        diffs.append((a - b).reshape(-1, D))
    Dm = np.concatenate(diffs)
    if len(Dm) > 200000:
        Dm = Dm[np.random.default_rng(0).choice(len(Dm), 200000, replace=False)]
    return Dm.T @ Dm / len(Dm) / 2.0                               # /2: variance of a single view's nuisance


def inv_sqrt(C, lam=0.1):
    C = (1 - lam) * C + lam * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    w, V = np.linalg.eigh(C)
    return V @ np.diag(w ** -0.5) @ V.T


def variants(tok, st):
    n, N, D = tok.shape
    z = tok.reshape(n, 15, 15, D).astype(np.float64)
    pos = z.mean(0, keepdims=True)
    X = z.reshape(-1, D)
    out = {"X12": z}
    mu, Wm = zca(X, 0.1)
    out["W12"] = ((X - mu) @ Wm).reshape(z.shape)
    Xp = (z - pos).reshape(-1, D)
    mu2, Wm2 = zca(Xp, 0.1)
    out["PW12"] = ((Xp - mu2) @ Wm2).reshape(z.shape)
    SN = nuisance_cov(z, st)
    Wn = inv_sqrt(SN, 0.1)
    out["NW12"] = ((X - X.mean(0)) @ Wn).reshape(z.shape)
    out["NWP12"] = (Xp @ Wn).reshape(z.shape)
    tr_ratio = float(np.trace(SN) / np.trace(np.cov(X[np.random.default_rng(1).choice(len(X), min(len(X), 50000), replace=False)].T)))
    return {k: v.reshape(n, N, D).astype(np.float32) for k, v in out.items()}, tr_ratio


def main():
    import pandas as pd
    names = NAMES
    if len(sys.argv) > 1 and sys.argv[1] == "e5":
        names = list(pd.read_csv(Path(__file__).with_name("e5_sample.csv"))["name"])
    rows = []
    for nm in names:
        x, y, tr = lab.load_tsbad(nm)
        if y.sum() == 0:
            continue
        T = len(x)
        z = lab.own(x)
        st = lab.starts_of(T, 240, 60)
        imgs = np.stack([lab.draw(z[s:s + 240]) for s in st]).astype(np.uint8)
        L = (6, 9, 12) if nm in NAMES else (12,)
        tok = lab.tokens(imgs, layers=L, tag="E6-cached")[12].astype(np.float32)
        ref = sub_refs(len(st), R)
        ex = lab.overlap_excl(st, 240)[:, ref]
        V, trr = variants(tok, st)
        row = {"series": nm, "T": T, "nuis_trace_ratio": round(trr, 3)}
        for a, F_ in V.items():
            g = knn_cross(F_, F_[ref], ex, k=3)
            sc = lab.readout(g, st, T, 240)
            m = lab.metrics(sc, y)
            row[f"{a}|VUS_PR"] = m["VUS_PR"]
            row[f"{a}|AUC_PR"] = m["AUC_PR"]
            row[f"{a}|top1"] = m["top1"]
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k in ("series", "nuis_trace_ratio")}), flush=True)
        rows.append(row)
        tag = "e5" if (len(sys.argv) > 1 and sys.argv[1] == "e5") else "proto"
        pd.DataFrame(rows).to_csv(Path(__file__).with_name(f"e6_{tag}.csv"), index=False)


if __name__ == "__main__":
    main()
