"""E4 (exploratory, cached tokens -> 0 encode): which positional axis carries the nuisance?
Token z[w, r, c] (window w, patch row r = value level, patch column c = time phase within the window).
  X12    raw
  POS12  z - mean_w z[:, r, c]                     (full per-position centring; E3)
  COL12  z - mean_{w,r} z[:, :, c]                 (remove column / time-phase component only; keep row = level)
  ROW12  z - mean_{w,c} z[:, r, :]                 (remove row / level component only)
  ADD12  z - (row effect + column effect)           (additive two-way decomposition, no interaction)
Same OEWK-P cross matching / readout as E1-E3.  Batched cross-kNN on MPS.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e1_scale_align import NAMES, R, sub_refs  # noqa: E402


def knn_cross(Zq, Zr, excl, k=3, bq=8):
    import torch
    F = torch.nn.functional
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    zq = F.normalize(torch.from_numpy(np.asarray(Zq, np.float32)).to(dev), dim=-1)
    zr = F.normalize(torch.from_numpy(np.asarray(Zr, np.float32)).to(dev), dim=-1)
    n, N, D = zq.shape
    m = zr.shape[0]
    flat = zr.reshape(m * N, D)
    ex = torch.from_numpy(np.asarray(excl, bool)).to(dev)
    out = []
    for a in range(0, n, bq):
        q = zq[a:a + bq]
        sim = (q.reshape(-1, D) @ flat.T).view(q.shape[0], N, m, N).amax(3)     # [b,N,m]
        d = 0.5 * (1 - sim)
        d = d.masked_fill(ex[a:a + bq][:, None, :], float("inf"))
        kk = min(k, m)
        out.append(torch.topk(d, kk, dim=2, largest=False).values[..., -1].cpu())
    return torch.cat(out).numpy()


def variants(tok):
    n, N, D = tok.shape
    z = tok.reshape(n, 15, 15, D).astype(np.float32)
    g = z.mean((0, 1, 2), keepdims=True)
    pos = z.mean(0, keepdims=True)
    col = z.mean((0, 1), keepdims=True)
    row = z.mean((0, 2), keepdims=True)
    out = {"X12": z, "POS12": z - pos, "COL12": z - col, "ROW12": z - row, "ADD12": z - (row - g) - (col - g) - g}
    return {k: v.reshape(n, N, D) for k, v in out.items()}


def main():
    rows = []
    for nm in NAMES:
        x, y, tr = lab.load_tsbad(nm)
        T = len(x)
        z = lab.own(x)
        st = lab.starts_of(T, 240, 60)
        imgs = np.stack([lab.draw(z[s:s + 240]) for s in st]).astype(np.uint8)
        tok = lab.tokens(imgs, layers=(6, 9, 12), tag="E4-cached")[12].astype(np.float32)
        ref = sub_refs(len(st), R)
        ex = lab.overlap_excl(st, 240)[:, ref]
        row = {"series": nm}
        for a, F_ in variants(tok).items():
            g = knn_cross(F_, F_[ref], ex, k=3)
            sc = lab.readout(g, st, T, 240)
            np.save(lab.CACHE / f"e4_{nm[:12]}_{a}.npy", sc.astype(np.float32))
            m = lab.metrics(sc, y)
            for kk, v in m.items():
                row[f"{a}|{kk}"] = v
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k == "series"}), flush=True)
        rows.append(row)
    import pandas as pd
    pd.DataFrame(rows).to_csv(Path(__file__).with_suffix(".csv"), index=False)


if __name__ == "__main__":
    main()
