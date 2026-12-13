"""E5 (exploratory, DEV-A only): label-free random sample of DEV-A TSB-AD-U series, stratified by family, to check
whether the PROTO-12 token-geometry effects generalise beyond hand-picked UCR extremes.
Sampling (fixed before looking at any score): per family up to 3 series (UCR-linked-source: 12) with T <= 40000,
seed 202712060101, from stage4/agents/S4_DATA/dev_split_v1.csv (split == DEV-A, dataset == TSB-AD-U).
Arms (layer-12, OEWK-P cross, k=3, overlap exclusion, R<=400 label-free uniform refs, native 240/60 windows):
  X12, G12 (global centre), POS12, COL12, W12 (ZCA lam .1), PW12 (pos-centre + ZCA), CW12 (col-centre + ZCA)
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
HERE = Path(__file__).resolve().parent
SPLIT = HERE.parent / "S4_DATA/dev_split_v1.csv"


def sample():
    d = pd.read_csv(SPLIT)
    d = d[(d.split == "DEV-A") & (d.dataset == "TSB-AD-U")].copy()
    d["name"] = d.series_id.str.replace(".csv", "", regex=False)
    lens = {}
    for nm in d.name:
        f = lab.DATA / f"{nm}.csv"
        lens[nm] = sum(1 for _ in open(f)) - 1
    d["T"] = d.name.map(lens)
    d = d[d["T"] <= 40000]
    rng = np.random.default_rng(202712060101)
    out = []
    for fam, g in sorted(d.groupby("group_family")):
        k = 12 if fam == "UCR-linked-source" else 3
        # one series per group first (group-level independence), then fill
        g = g.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        g1 = g.drop_duplicates("group_id")
        out.append(g1.head(k))
    s = pd.concat(out)
    return s[["name", "group_id", "group_family", "T"]].reset_index(drop=True)


def variants(tok):
    n, N, D = tok.shape
    z = tok.reshape(n, 15, 15, D).astype(np.float64)
    g = z.mean((0, 1, 2), keepdims=True)
    pos = z.mean(0, keepdims=True)
    col = z.mean((0, 1), keepdims=True)
    out = {"X12": z, "G12": z - g, "POS12": z - pos, "COL12": z - col}

    def W(a):
        X = a.reshape(-1, D)
        mu, Wm = zca(X, 0.1)
        return ((X - mu) @ Wm).reshape(a.shape)
    out["W12"] = W(z)
    out["PW12"] = W(z - pos)
    out["CW12"] = W(z - col)
    return {k: v.reshape(n, N, D).astype(np.float32) for k, v in out.items()}


def main():
    s = sample()
    s.to_csv(HERE / "e5_sample.csv", index=False)
    print("sample", len(s), s.group_family.value_counts().to_dict(), flush=True)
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
        tok = lab.tokens(imgs, layers=(12,), tag="E5")[12].astype(np.float32)
        ref = np.arange(len(st)) if len(st) <= R else np.unique(np.linspace(0, len(st) - 1, R).round().astype(int))
        ex = lab.overlap_excl(st, 240)[:, ref]
        row = {"series": nm, "family": r["group_family"], "group": r["group_id"], "T": T}
        for a, F_ in variants(tok).items():
            g = knn_cross(F_, F_[ref], ex, k=3)
            sc = lab.readout(g, st, T, 240)
            np.save(lab.CACHE / f"e5_{nm[:40]}_{a}.npy", sc.astype(np.float32))
            m = lab.metrics(sc, y)
            row[f"{a}|VUS_PR"] = m["VUS_PR"]
            row[f"{a}|AUC_PR"] = m["AUC_PR"]
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k in ("series",)}), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(HERE / "e5_deva_sample.csv", index=False)


if __name__ == "__main__":
    main()
