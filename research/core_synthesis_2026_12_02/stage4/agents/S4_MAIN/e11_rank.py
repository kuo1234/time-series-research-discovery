"""E11 (exploratory, DEV-A E5 sample, cached tokens): rank-truncated PCA whitening after per-position centring.
Hypothesis: full whitening also amplifies the noise tail of the spectrum; the raised noise floor is what buries isolated
spikes.  Keep only the top-r principal directions (whitened), drop the rest.  r in {32, 64, 128, 256}; PW12 = full (r=896,
shrinkage .1) for reference.  Shrinkage .1 is applied before eigen-decomposition in all arms.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e4_axis_debias import knn_cross  # noqa: E402

R = 400
RANKS = (32, 64, 128, 256)


def main():
    s = pd.read_csv(Path(__file__).with_name("e5_sample.csv"))
    rows = []
    for _, r in s.iterrows():
        nm = r["name"]
        x, y, tr = lab.load_tsbad(nm)
        if y.sum() == 0:
            continue
        T = len(x)
        z = lab.own(x)
        st = lab.starts_of(T, 240, 60)
        imgs = np.stack([lab.draw(z[a:a + 240]) for a in st]).astype(np.uint8)
        tok = lab.tokens(imgs, layers=(12,), tag="E11-cached")[12].astype(np.float64)
        n, N, D = tok.shape
        zc = (tok - tok.mean(0, keepdims=True)).reshape(-1, D)
        mu = zc.mean(0)
        Xs = zc[np.random.default_rng(0).choice(len(zc), min(len(zc), 200000), replace=False)] - mu
        C = Xs.T @ Xs / len(Xs)
        C = 0.9 * C + 0.1 * np.trace(C) / D * np.eye(D)
        w, V = np.linalg.eigh(C)
        w, V = w[::-1], V[:, ::-1]
        ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
        ex = lab.overlap_excl(st, 240)[:, ref]
        feats = {"X12": tok.astype(np.float32), "PW12": ((zc - mu) @ (V @ np.diag(w ** -0.5) @ V.T)).reshape(n, N, D).astype(np.float32)}
        for rk in RANKS:
            feats[f"PR{rk}"] = ((zc - mu) @ (V[:, :rk] * w[:rk] ** -0.5)).reshape(n, N, rk).astype(np.float32)
        row = {"series": nm, "family": r["group_family"], "T": T}
        for a, F_ in feats.items():
            g_ = knn_cross(F_, F_[ref], ex, k=3)
            sc = lab.readout(g_, st, T, 240)
            m = lab.metrics(sc, y)
            row[f"{a}|VUS_PR"], row[f"{a}|AUC_PR"] = m["VUS_PR"], m["AUC_PR"]
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k == "series"}), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(Path(__file__).with_name("e11_rank.csv"), index=False)


if __name__ == "__main__":
    main()
