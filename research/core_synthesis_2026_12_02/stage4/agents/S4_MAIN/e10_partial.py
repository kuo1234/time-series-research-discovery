"""E10 (exploratory, DEV-A E5 sample + PROTO-12, cached tokens): keep both texture and morphology sensitivity.
  X12        raw cosine OEWK-P (anchor-like)
  PW12       per-position centring + full ZCA (gamma = 1)
  PG25/50/75 per-position centring + partial whitening  (Sigma + shrink)^(-gamma/2), gamma in {.25,.5,.75}
  MAXZ       max( robust_z(X12 score), robust_z(PW12 score) )  per series (label-free, median/MAD of each stitched score)
  MEANR      mean of per-series rank-normalised X12 and PW12 scores
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e1_scale_align import NAMES  # noqa: E402
from e4_axis_debias import knn_cross  # noqa: E402

R = 400


def powmat(C, gamma, lam=0.1):
    C = (1 - lam) * C + lam * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    w, V = np.linalg.eigh(C)
    w = np.maximum(w, w.max() * 1e-8)
    return V @ np.diag(w ** (-gamma / 2)) @ V.T


def rz(s):
    s = np.asarray(s, float)
    med = np.median(s)
    mad = np.median(np.abs(s - med)) * 1.4826
    return (s - med) / (mad if mad > 1e-12 else s.std() + 1e-12)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "e5"
    names = NAMES if which == "proto" else list(pd.read_csv(Path(__file__).with_name("e5_sample.csv"))["name"])
    rows = []
    for nm in names:
        x, y, tr = lab.load_tsbad(nm)
        if y.sum() == 0:
            continue
        T = len(x)
        z = lab.own(x)
        st = lab.starts_of(T, 240, 60)
        imgs = np.stack([lab.draw(z[a:a + 240]) for a in st]).astype(np.uint8)
        L = (6, 9, 12) if nm in NAMES else (12,)
        tok = lab.tokens(imgs, layers=L, tag="E10-cached")[12].astype(np.float64)
        n, N, D = tok.shape
        zc = (tok - tok.mean(0, keepdims=True)).reshape(-1, D)
        mu = zc.mean(0)
        Xs = zc[np.random.default_rng(0).choice(len(zc), min(len(zc), 200000), replace=False)] - mu
        C = Xs.T @ Xs / len(Xs)
        ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
        ex = lab.overlap_excl(st, 240)[:, ref]
        feats = {"X12": tok.astype(np.float32)}
        for g, nmg in ((1.0, "PW12"), (0.25, "PG25"), (0.5, "PG50"), (0.75, "PG75")):
            feats[nmg] = ((zc - mu) @ powmat(C, g)).reshape(n, N, D).astype(np.float32)
        row = {"series": nm, "T": T}
        scores = {}
        for a, F_ in feats.items():
            g_ = knn_cross(F_, F_[ref], ex, k=3)
            scores[a] = lab.readout(g_, st, T, 240)
        from scipy.stats import rankdata
        scores["MAXZ"] = np.maximum(rz(scores["X12"]), rz(scores["PW12"]))
        scores["MEANR"] = (rankdata(scores["X12"]) + rankdata(scores["PW12"])) / (2 * T)
        for a, sc in scores.items():
            m = lab.metrics(sc, y)
            row[f"{a}|VUS_PR"], row[f"{a}|AUC_PR"] = m["VUS_PR"], m["AUC_PR"]
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k == "series"}), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(Path(__file__).with_name(f"e10_{which}.csv"), index=False)


if __name__ == "__main__":
    main()
