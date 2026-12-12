"""E18 (exploratory, DEV-A): theory-guided spectral-split scoring.
E17 theory: whitening helps iff the anomaly displacement lies in directions with eigenvalue below the mean lambda_bar.
SPLIT: after per-position centring, eigendecompose Sigma (shrinkage .1).  H = {i: lambda_i > lambda_bar} kept at raw scale
(salient / spike-like deviations), L = complement whitened (subtle morphology).  Rarity is computed separately in each
subspace (same OEWK per-reference-window min distances, cosine within the subspace), each stitched score is robust-z'd
per series (median/MAD), final = max of the two.  No tuned parameter (threshold = lambda_bar from the theory).
Arms: PCW_k3, PCW_x30 (references), RAW_x30, SPLIT_k3, SPLIT_x30, plus the two halves (H_x30, L_x30) for diagnosis.
Lists (DEV-A): E12 UCR (76), E5 non-UCR (39), E15 stratified subset (<= 6 per family, seed 202712070301).
Usage: python e18_split.py <shard> <nshards>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e15_rarity import per_window_dist_stats  # noqa: E402

R = 400
HERE = Path(__file__).resolve().parent


def rz(s):
    s = np.asarray(s, float)
    med = np.median(s)
    mad = np.median(np.abs(s - med)) * 1.4826
    return (s - med) / (mad if mad > 1e-12 else s.std() + 1e-12)


def build_list():
    f = HERE / "e18_list.csv"
    if f.exists():
        return pd.read_csv(f)
    a = pd.read_csv(HERE / "e12_list.csv")[["name", "group_id"]].assign(src="E12_UCR", crop=False)
    b = pd.read_csv(HERE / "e5_sample.csv")
    b = b[~b.group_family.str.startswith("UCR")][["name", "group_id"]].assign(src="E5_nonUCR", crop=False)
    c = pd.read_csv(HERE / "e15_list.csv")
    rng = np.random.default_rng(202712070301)
    parts = []
    for fam, g in sorted(c.groupby("family")):
        parts.append(g.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).drop_duplicates("group").head(6))
    c = pd.concat(parts).rename(columns={"group": "group_id"})[["name", "group_id", "crop40k"]].rename(columns={"crop40k": "crop"}).assign(src="E15_multi")
    out = pd.concat([a, b, c]).drop_duplicates("name").reset_index(drop=True)
    out.to_csv(f, index=False)
    return out


def main():
    shard, nsh = int(sys.argv[1]), int(sys.argv[2])
    lst = build_list()
    lst = lst[lst.index % nsh == shard]
    rows = []
    for _, r in lst.iterrows():
        x, y, tr = lab.load_tsbad(r["name"])
        if bool(r["crop"]):
            x, y = x[:40000], y[:40000]
        if y.sum() == 0:
            continue
        T = len(x)
        z = lab.own(x)
        st = lab.starts_of(T, 240, 60)
        imgs = np.stack([lab.draw(z[q:q + 240]) for q in st]).astype(np.uint8)
        tok = lab.tokens(imgs, layers=(12,), tag="E18")[12].astype(np.float64)
        n, N, D = tok.shape
        zc = (tok - tok.mean(0, keepdims=True)).reshape(-1, D)
        mu = zc.mean(0)
        Xs = zc[np.random.default_rng(0).choice(len(zc), min(len(zc), 100000), replace=False)] - mu
        C = Xs.T @ Xs / len(Xs)
        C = 0.9 * C + 0.1 * np.trace(C) / D * np.eye(D)
        w, V = np.linalg.eigh(C)
        lam_bar = w.mean()
        Hm = w > lam_bar
        Zc = zc - mu
        feats = {"PCW": (Zc @ (V @ np.diag(w ** -0.5) @ V.T)), "RAW": tok.reshape(-1, D),
                 "H": Zc @ V[:, Hm], "L": (Zc @ V[:, ~Hm]) * (w[~Hm] ** -0.5)}
        ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
        stq, sr = np.asarray(st), np.asarray(st)[ref]
        ao = np.abs(stq[:, None] - sr[None, :]) >= 240
        ac = (sr[None, :] + 240) <= stq[:, None]
        scores = {}
        for nm, F_ in feats.items():
            F_ = F_.reshape(n, N, -1).astype(np.float32)
            S = per_window_dist_stats(F_, F_[ref], ao, ac)
            for k in ("k3", "x30"):
                scores[f"{nm}_{k}"] = lab.readout(S[k], st, T, 240)
        for k in ("k3", "x30"):
            scores[f"SPLIT_{k}"] = np.maximum(rz(scores[f"H_{k}"]), rz(scores[f"L_{k}"]))
        row = {"series": r["name"], "group": r["group_id"], "src": r["src"], "T": T, "n_high": int(Hm.sum())}
        for a in ("PCW_k3", "PCW_x30", "RAW_k3", "RAW_x30", "SPLIT_k3", "SPLIT_x30", "H_x30", "L_x30"):
            m = lab.metrics(scores[a], y)
            row[f"{a}|VUS_PR"], row[f"{a}|AUC_PR"] = m["VUS_PR"], m["AUC_PR"]
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k in ("series", "n_high")}), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(HERE / f"e18_split_s{shard}.csv", index=False)


if __name__ == "__main__":
    main()
