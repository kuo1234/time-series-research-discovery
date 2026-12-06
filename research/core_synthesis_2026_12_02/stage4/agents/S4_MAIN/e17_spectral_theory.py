"""E17 (DEV-A diagnostic; labels read): does the spectral position of the anomaly displacement predict when whitening
helps?  Theory (Gaussian normal tokens N(0, Sigma) after per-position centring, kNN distance):
    SNR_raw ~ ||delta||^2 / tr(Sigma),   SNR_white ~ delta' Sigma^-1 delta / D
    rho(delta) = (delta' Sigma^-1 delta / ||delta||^2) * (tr(Sigma) / D)   (= lambda_bar / lambda_i along eigendirection i)
Prediction: series whose anomalous-patch displacements have rho > 1 (low-variance directions) gain from PCW; rho < 1
(high-variance directions, e.g. spikes) lose.
Per series: per-position-centred layer-12 tokens zc; Sigma (shrinkage .1, as PCW); anomalous patches = patches in windows
fully containing >= 1 labelled point, at the patch columns covering labelled points; reference = patches of windows that do
not overlap any labelled point; delta = z_a - nearest reference patch (raw cosine NN on centred tokens); rho from the top-20
anomalous patches by raw NN distance (the ones raw OEWK would score highest).  Correlate log(rho) with
Delta = VUS(PW12) - VUS(X12) from E12 / E5 CSVs.  CPU only, cached tokens.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402

HERE = Path(__file__).resolve().parent


def series_rho(nm):
    x, y, tr = lab.load_tsbad(nm)
    T = len(x)
    z = lab.own(x)
    st = lab.starts_of(T, 240, 60)
    imgs = np.stack([lab.draw(z[a:a + 240]) for a in st]).astype(np.uint8)
    tok = lab.tokens(imgs, layers=(12,), tag="E17-cached")[12].astype(np.float64)
    n, N, D = tok.shape
    zc = tok - tok.mean(0, keepdims=True)
    X = zc.reshape(-1, D)
    Xs = X[np.random.default_rng(0).choice(len(X), min(len(X), 100000), replace=False)]
    C = np.cov(Xs.T)
    C = 0.9 * C + 0.1 * np.trace(C) / D * np.eye(D)
    Ci = np.linalg.inv(C)
    lam_bar = np.trace(C) / D
    lab_win = np.array([y[s:s + 240].any() for s in st])
    if lab_win.all() or not lab_win.any():
        return None
    refZ = zc[~lab_win].reshape(-1, D)
    if len(refZ) > 60000:
        refZ = refZ[np.random.default_rng(1).choice(len(refZ), 60000, replace=False)]
    refN = refZ / (np.linalg.norm(refZ, axis=1, keepdims=True) + 1e-9)
    A = []
    for w in np.where(lab_win)[0]:
        s = st[w]
        cols = sorted({min(14, (t - s) // 16) for t in range(s, s + 240) if y[t]})
        for c in cols:
            for r in range(15):
                A.append(zc[w, r * 15 + c])
    A = np.asarray(A)
    if len(A) > 3000:
        A = A[np.random.default_rng(2).choice(len(A), 3000, replace=False)]
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    sim = An @ refN.T
    j = sim.argmax(1)
    dist = 1 - sim.max(1)
    top = np.argsort(dist)[::-1][:20]
    delta = A[top] - refZ[j[top]]
    rho = np.einsum("nd,de,ne->n", delta, Ci, delta) / np.einsum("nd,nd->n", delta, delta) * lam_bar
    return float(np.median(rho))


def main():
    a = pd.read_csv(HERE / "e12_deva_ucr.csv")[["series", "group", "X12|VUS_PR", "PW12|VUS_PR"]].assign(src="UCR")
    b = pd.read_csv(HERE / "e5_deva_sample.csv")
    b = b[~b.family.str.startswith("UCR")][["series", "group", "X12|VUS_PR", "PW12|VUS_PR"]].assign(src="nonUCR")
    d = pd.concat([a, b]).drop_duplicates("series")
    rows = []
    for _, r in d.iterrows():
        try:
            rho = series_rho(r["series"])
        except Exception as e:  # noqa: BLE001
            print("skip", r["series"], e, flush=True)
            continue
        if rho is None:
            continue
        rows.append({**r.to_dict(), "rho": rho, "delta_vus": r["PW12|VUS_PR"] - r["X12|VUS_PR"]})
        print(r["series"][:40], round(rho, 3), round(rows[-1]["delta_vus"], 3), flush=True)
    o = pd.DataFrame(rows)
    o.to_csv(HERE / "e17_spectral_theory.csv", index=False)
    from scipy.stats import spearmanr
    for src in ("UCR", "nonUCR", None):
        s = o if src is None else o[o.src == src]
        rr = spearmanr(np.log(s.rho), s.delta_vus)
        sign = ((s.rho > 1) == (s.delta_vus > 0)).mean()
        print(src or "ALL", "n", len(s), "spearman", round(rr.statistic, 3), "p", round(rr.pvalue, 4), "sign-agreement", round(sign, 3),
              "median rho", round(s.rho.median(), 3))


if __name__ == "__main__":
    main()
