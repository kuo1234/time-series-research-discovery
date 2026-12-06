"""E2 (exploratory, PROTO-12): representation probes at native ViT4TS windows (W=240,S=60), OEWK-P cross matching.
  X12  : layer-12 tokens, cosine                       (anchor-like, = E1 NAT_X)
  X9/X6: layer-9 / layer-6 tokens
  W12  : layer-12 tokens whitened with the series' own token covariance (label-free, shrinkage 0.1)
  W9   : same for layer 9
  PIX  : raw 16x16 pixel patches (no network)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e1_scale_align import NAMES, R, sub_refs  # noqa: E402


def whiten(tok, lam=0.1, rank=None):
    X = tok.reshape(-1, tok.shape[-1]).astype(np.float64)
    mu = X.mean(0)
    Xc = X - mu
    C = Xc.T @ Xc / len(Xc)
    C = (1 - lam) * C + lam * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    w, V = np.linalg.eigh(C)
    Wm = V @ np.diag(w ** -0.5) @ V.T
    return ((tok.reshape(-1, tok.shape[-1]) - mu) @ Wm).reshape(tok.shape).astype(np.float32)


def pix_tokens(imgs):
    n = len(imgs)
    p = imgs.reshape(n, 15, 16, 15, 16).transpose(0, 1, 3, 2, 4).reshape(n, 225, 256).astype(np.float32) / 255.0
    return 1.0 - p  # line pixels dark -> positive mass


def main():
    out = []
    for nm in NAMES:
        x, y, tr = lab.load_tsbad(nm)
        T = len(x)
        z = lab.own(x)
        st = lab.starts_of(T, 240, 60)
        imgs = np.stack([lab.draw(z[s:s + 240]) for s in st]).astype(np.uint8)
        toks = lab.tokens(imgs, layers=(6, 9, 12), tag="E2")
        ref = sub_refs(len(st), R)
        ex = lab.overlap_excl(st, 240)[:, ref]
        feats = {"X12": toks[12].astype(np.float32), "X9": toks[9].astype(np.float32), "X6": toks[6].astype(np.float32)}
        feats["W12"] = whiten(feats["X12"])
        feats["W9"] = whiten(feats["X9"])
        feats["PIX"] = pix_tokens(imgs)
        row = {"series": nm, "T": T}
        t0 = time.time()
        for a, F_ in feats.items():
            g = lab.knn_grid(F_, F_[ref], ex, k=3, mode="cross")
            sc = lab.readout(g, st, T, 240)
            np.save(lab.CACHE / f"e2_{nm[:12]}_{a}.npy", sc.astype(np.float32))
            for k, v in lab.metrics(sc, y).items():
                row[f"{a}|{k}"] = v
        row["sec"] = round(time.time() - t0, 1)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k == "series"}), flush=True)
        out.append(row)
    import pandas as pd
    pd.DataFrame(out).to_csv(Path(__file__).with_suffix(".csv"), index=False)


if __name__ == "__main__":
    main()
