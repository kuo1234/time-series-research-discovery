"""E9 (exploratory, DEV-A E5 sample + PROTO-12): nuisance/total covariance interpolation.
After per-position centring (zc), Sigma_tot = Cov(zc) ~= Sigma_C + Sigma_N.  Whitening matrix from
    Sigma_alpha = (1 - alpha) * Sigma_N + alpha * Sigma_tot        (alpha=1 -> PW, alpha=0 -> NWP)
with the same shrinkage (lam .1, toward isotropic at the trace of Sigma_alpha).  alpha in {0, .25, .5, .75, 1}.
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
from e6_view_nuisance import inv_sqrt, nuisance_cov  # noqa: E402

R = 400
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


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
        tok = lab.tokens(imgs, layers=L, tag="E9-cached")[12].astype(np.float64).reshape(len(st), 15, 15, -1)
        n, _, _, D = tok.shape
        zc = tok - tok.mean(0, keepdims=True)
        X = zc.reshape(-1, D)
        SN = nuisance_cov(zc, st)
        Xs = X[np.random.default_rng(0).choice(len(X), min(len(X), 200000), replace=False)]
        Xs = Xs - Xs.mean(0)
        ST = Xs.T @ Xs / len(Xs)
        mu = X.mean(0)
        ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
        ex = lab.overlap_excl(st, 240)[:, ref]
        row = {"series": nm, "T": T, "n_win": n}
        for a in ALPHAS:
            Wm = inv_sqrt((1 - a) * SN + a * ST, 0.1)
            F_ = ((X - mu) @ Wm).reshape(n, 225, D).astype(np.float32)
            g = knn_cross(F_, F_[ref], ex, k=3)
            sc = lab.readout(g, st, T, 240)
            m = lab.metrics(sc, y)
            row[f"A{a}|VUS_PR"], row[f"A{a}|AUC_PR"] = m["VUS_PR"], m["AUC_PR"]
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k == "series"}), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(Path(__file__).with_name(f"e9_{which}.csv"), index=False)


if __name__ == "__main__":
    main()
