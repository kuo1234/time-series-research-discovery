"""E3 (exploratory, PROTO-12, cached tokens -> 0 new encode): what does per-series whitening fix?
Arms on layer-12 tokens, OEWK-P cross matching, native windows:
  X12   raw cosine (anchor-like)
  G12   global mean-centred
  POS12 per-position mean-centred (subtract mean token of each (row,col) over the series' windows)
  ABT8  global-centred, top-8 principal directions removed ("all-but-the-top")
  DZ12  per-dimension z-score (diagonal whitening)
  W12   full ZCA whitening, shrinkage lam=0.1 (E2 arm);  W12a/W12b lam=0.01 / 0.5
  PW12  per-position centring then whitening
Diagnostics per series: mean pairwise cosine (anisotropy), top-8 PC variance share, share of variance explained by
per-position means (positional component), and the same after whitening.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e1_scale_align import NAMES, R, sub_refs  # noqa: E402


def zca(X, lam):
    mu = X.mean(0)
    Xc = X - mu
    C = Xc.T @ Xc / len(Xc)
    C = (1 - lam) * C + lam * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    w, V = np.linalg.eigh(C)
    return mu, V @ np.diag(w ** -0.5) @ V.T


def feats(tok):
    n, N, D = tok.shape
    X = tok.reshape(-1, D).astype(np.float64)
    out = {"X12": tok}
    g = X.mean(0)
    out["G12"] = (X - g).reshape(n, N, D)
    pm = tok.mean(0, keepdims=True)
    out["POS12"] = tok - pm
    Xc = X - g
    U, S, Vt = np.linalg.svd(Xc[np.random.default_rng(0).choice(len(Xc), min(len(Xc), 20000), replace=False)], full_matrices=False)
    P = Vt[:8]
    out["ABT8"] = (Xc - (Xc @ P.T) @ P).reshape(n, N, D)
    sd = X.std(0) + 1e-6
    out["DZ12"] = ((X - g) / sd).reshape(n, N, D)
    for nm, lam in (("W12", 0.1), ("W12a", 0.01), ("W12b", 0.5)):
        mu, Wm = zca(X, lam)
        out[nm] = ((X - mu) @ Wm).reshape(n, N, D)
    Xp = (tok - pm).reshape(-1, D).astype(np.float64)
    mu, Wm = zca(Xp, 0.1)
    out["PW12"] = ((Xp - mu) @ Wm).reshape(n, N, D)
    return {k: np.asarray(v, np.float32) for k, v in out.items()}


def diag(tok):
    n, N, D = tok.shape
    X = tok.reshape(-1, D).astype(np.float64)
    rng = np.random.default_rng(1)
    i, j = rng.integers(0, len(X), 4000), rng.integers(0, len(X), 4000)
    nx = X / np.linalg.norm(X, axis=1, keepdims=True)
    cos = float((nx[i] * nx[j]).sum(1).mean())
    Xc = X - X.mean(0)
    ev = np.linalg.eigvalsh(Xc.T @ Xc / len(Xc))[::-1]
    top8 = float(ev[:8].sum() / ev.sum())
    pm = tok.mean(0, keepdims=True)
    pos_share = float(((pm - tok.mean((0, 1), keepdims=True)) ** 2).sum() * n / (Xc ** 2).sum())
    return {"mean_cos": round(cos, 3), "top8_var": round(top8, 3), "pos_var_share": round(pos_share, 3)}


def main():
    rows = []
    for nm in NAMES:
        x, y, tr = lab.load_tsbad(nm)
        T = len(x)
        z = lab.own(x)
        st = lab.starts_of(T, 240, 60)
        imgs = np.stack([lab.draw(z[s:s + 240]) for s in st]).astype(np.uint8)
        tok = lab.tokens(imgs, layers=(6, 9, 12), tag="E3-cached")[12].astype(np.float32)
        ref = sub_refs(len(st), R)
        ex = lab.overlap_excl(st, 240)[:, ref]
        row = {"series": nm, **diag(tok)}
        for a, F_ in feats(tok).items():
            g = lab.knn_grid(F_, F_[ref], ex, k=3, mode="cross")
            sc = lab.readout(g, st, T, 240)
            m = lab.metrics(sc, y)
            row[f"{a}|VUS_PR"] = m["VUS_PR"]
            row[f"{a}|top1"] = m["top1"]
            row[f"{a}|AUC_PR"] = m["AUC_PR"]
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k in ("series", "mean_cos", "top8_var", "pos_var_share")}), flush=True)
        rows.append(row)
    import pandas as pd
    pd.DataFrame(rows).to_csv(Path(__file__).with_suffix(".csv"), index=False)


if __name__ == "__main__":
    main()
