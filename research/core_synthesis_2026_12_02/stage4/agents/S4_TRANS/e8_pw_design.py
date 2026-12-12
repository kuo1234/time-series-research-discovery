"""E8 (exploratory, DEV-A E5 sample, 51 series): design checks for PW (per-position centring + total-cov ZCA).
Arms (native 240/60 windows, OEWK-P cross unless noted, R<=400 refs, overlap exclusion):
  X12_k3   anchor-like raw cosine, k=3
  PW12_k3  PW, layer 12, lam .1, k=3  (E5/E6 arm)
  PW12_k1  PW, k=1
  PW12_l01 / PW12_l5   lam .01 / .5
  PW9_k3   PW on layer-9 tokens
  PADIM    per-position Gaussian, shared covariance (lam .1): score = Mahalanobis norm of (z - mu_p), no kNN
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e3_whiten_mech import zca  # noqa: E402
from e4_axis_debias import knn_cross  # noqa: E402

R = 400


def pw(tok, lam):
    n, N, D = tok.shape
    z = tok.astype(np.float64)
    zc = (z - z.mean(0, keepdims=True)).reshape(-1, D)
    mu, Wm = zca(zc, lam)
    return ((zc - mu) @ Wm).reshape(n, N, D).astype(np.float32)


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
        toks = lab.tokens(imgs, layers=(9, 12), tag="E8")
        t12 = toks[12].astype(np.float32)
        t9 = toks[9].astype(np.float32)
        n = len(st)
        ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
        ex = lab.overlap_excl(st, 240)[:, ref]
        row = {"series": nm, "family": r["group_family"], "group": r["group_id"], "T": T}
        arms = {"X12_k3": (t12, 3), "PW12_k3": (pw(t12, .1), 3), "PW12_k1": (None, 1), "PW12_l01": (pw(t12, .01), 3),
                "PW12_l5": (pw(t12, .5), 3), "PW9_k3": (pw(t9, .1), 3)}
        arms["PW12_k1"] = (arms["PW12_k3"][0], 1)
        for a, (F_, k) in arms.items():
            g = knn_cross(F_, F_[ref], ex, k=k)
            sc = lab.readout(g, st, T, 240)
            m = lab.metrics(sc, y)
            row[f"{a}|VUS_PR"], row[f"{a}|AUC_PR"] = m["VUS_PR"], m["AUC_PR"]
        # PaDiM-style: per-position mean, shared covariance, Mahalanobis norm (no kNN)
        Zw = pw(t12, .1)                       # already centred per position and whitened -> Mahalanobis = L2 norm
        g = np.linalg.norm(Zw, axis=-1)
        sc = lab.readout(g, st, T, 240)
        m = lab.metrics(sc, y)
        row["PADIM|VUS_PR"], row["PADIM|AUC_PR"] = m["VUS_PR"], m["AUC_PR"]
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k == "series"}), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(Path(__file__).with_name("e8_pw_design.csv"), index=False)


if __name__ == "__main__":
    main()
