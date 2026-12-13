"""E15 (exploratory, DEV-A only): premise check for the Owner's RareCLIP/MemStream proposal.
Q1  Is OEWK's fixed k=3 order statistic fooled by REPEATED anomalies in real multi-event series, and does a RareCLIP-style
    proportional rarity (mean of the smallest X% per-reference-window distances, X in {5,10,30}%) help?
Q2  How much does going causal (only past windows as references) cost, offline vs online?
Both questions use the SAME per-reference-window distance vector d_v(q) = min_p' 1/2(1-cos(q, z_{v,p'})) that OEWK computes,
so no new encode is needed beyond the tokens (cached where available).
Series (DEV-A, labels may be read on DEV): TSB-AD-U series with >= 3 anomaly events and T <= 40000 (label-dependent
selection, declared), plus DEV-A ECG families (MITDB/SVDB/LTDB) cropped label-free to the first 40000 points.
Token spaces: raw layer-12 (X12) and PCW (per-position centring + ZCA .1; statistics from the whole series = offline).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e8_pw_design import pw  # noqa: E402

R = 400
HERE = Path(__file__).resolve().parent
XS = (0.05, 0.10, 0.30)


def per_window_dist_stats(Zq, Zr, allowed_off, allowed_causal, bq=8):
    """-> dict name -> [n,N] patch scores. allowed_* [n,m] bool (True = may be used as reference)."""
    import torch
    F = torch.nn.functional
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    zq = F.normalize(torch.from_numpy(np.asarray(Zq, np.float32)).to(dev), dim=-1)
    zr = F.normalize(torch.from_numpy(np.asarray(Zr, np.float32)).to(dev), dim=-1)
    n, N, D = zq.shape
    m = zr.shape[0]
    flat = zr.reshape(m * N, D)
    ao = torch.from_numpy(allowed_off).to(dev)
    ac = torch.from_numpy(allowed_causal).to(dev)
    out = {k: [] for k in ("k1", "k3", "x05", "x10", "x30", "causal_k3", "causal_x10")}
    for a in range(0, n, bq):
        q = zq[a:a + bq]
        d = 0.5 * (1 - (q.reshape(-1, D) @ flat.T).view(q.shape[0], N, m, N).amax(3))   # [b,N,m]
        for tag, mask in (("", ao[a:a + bq]), ("causal_", ac[a:a + bq])):
            dd = d.masked_fill(~mask[:, None, :], float("inf"))
            srt = torch.sort(dd, dim=2).values
            cnt = mask.sum(1).clamp(min=1)                                               # [b]
            if tag == "":
                out["k1"].append(srt[..., 0].cpu())
                out["k3"].append(srt[..., min(2, m - 1)].cpu())
                for x, nm in zip(XS, ("x05", "x10", "x30")):
                    kk = (cnt.float() * x).ceil().clamp(min=1).long()                    # per query
                    idx = torch.arange(m, device=dev)[None, None, :]
                    sel = (idx < kk[:, None, None]).float()
                    vals = torch.where(torch.isinf(srt), torch.zeros_like(srt), srt)
                    out[nm].append(((vals * sel).sum(2) / kk[:, None].float()).cpu())
            else:
                has3 = (cnt >= 3)[:, None]
                k3 = srt[..., min(2, m - 1)]
                k3 = torch.where(has3 & torch.isfinite(k3), k3, torch.zeros_like(k3))
                out["causal_k3"].append(k3.cpu())
                kk = (cnt.float() * 0.10).ceil().clamp(min=1).long()
                idx = torch.arange(m, device=dev)[None, None, :]
                sel = (idx < kk[:, None, None]).float()
                vals = torch.where(torch.isinf(srt), torch.zeros_like(srt), srt)
                out["causal_x10"].append(((vals * sel).sum(2) / kk[:, None].float()).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def build_list():
    d = pd.read_csv(HERE.parent / "S4_DATA/dev_split_v1.csv")
    d = d[(d.split == "DEV-A") & (d.dataset == "TSB-AD-U")].copy()
    d["name"] = d.series_id.str.replace(".csv", "", regex=False)
    rows = []
    for _, r in d.iterrows():
        x, y, tr = lab.load_tsbad(r["name"])
        ecg = r["group_family"] in ("MITDB", "SVDB", "LTDB")
        if ecg:
            x, y = x[:40000], y[:40000]
        elif len(x) > 40000:
            continue
        ev = int(np.sum(np.diff(np.r_[0, y, 0]) == 1))
        if ev >= 3:
            rows.append({"name": r["name"], "group": r["group_id"], "family": r["group_family"], "T": len(x), "events": ev,
                         "pos_frac": float(y.mean()), "crop40k": ecg})
    out = pd.DataFrame(rows).sort_values(["family", "T"])
    out.to_csv(HERE / "e15_list.csv", index=False)
    return out


def main():
    shard = int(sys.argv[1]) if len(sys.argv) > 2 else None
    nsh = int(sys.argv[2]) if len(sys.argv) > 2 else None
    lst = pd.read_csv(HERE / "e15_list.csv") if (HERE / "e15_list.csv").exists() and shard is not None else build_list()
    done = set(pd.read_csv(HERE / "e15_rarity.csv").series) if (shard is not None and (HERE / "e15_rarity.csv").exists()) else set()
    if shard is not None:
        lst = lst[~lst.name.isin(done)].reset_index(drop=True)
        lst = lst[lst.index % nsh == shard]
    print("n", len(lst), "groups", lst.group.nunique(), lst.family.value_counts().to_dict(), flush=True)
    res = []
    for _, r in lst.iterrows():
        x, y, tr = lab.load_tsbad(r["name"])
        if r["crop40k"]:
            x, y = x[:40000], y[:40000]
        T = len(x)
        z = lab.own(x)
        st = lab.starts_of(T, 240, 60)
        imgs = np.stack([lab.draw(z[a:a + 240]) for a in st]).astype(np.uint8)
        tok = lab.tokens(imgs, layers=(12,), tag="E15")[12].astype(np.float32)
        n = len(st)
        ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
        stq, str_ = np.asarray(st), np.asarray(st)[ref]
        allowed_off = np.abs(stq[:, None] - str_[None, :]) >= 240
        allowed_causal = (str_[None, :] + 240) <= stq[:, None]
        row = {"series": r["name"], "family": r["family"], "group": r["group"], "T": T, "events": r["events"]}
        for space, F_ in (("X", tok), ("PCW", pw(tok, .1))):
            S = per_window_dist_stats(F_, F_[ref], allowed_off, allowed_causal)
            for k, g in S.items():
                sc = lab.readout(g, st, T, 240)
                m = lab.metrics(sc, y)
                row[f"{space}_{k}|VUS_PR"], row[f"{space}_{k}|AUC_PR"] = m["VUS_PR"], m["AUC_PR"]
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k and ("k3" in k or "x10" in k) or k == "series"}), flush=True)
        res.append(row)
        pd.DataFrame(res).to_csv(HERE / ("e15_rarity.csv" if shard is None else f"e15_rarity_s{shard}.csv"), index=False)


if __name__ == "__main__":
    main()
