"""E20 (exploratory, DEV-A; cached tokens only, 0 new encodes expected): equal-neighbour-count decomposition of k3 -> x30.
k3 -> x30 changes two things at once: the number of reference windows that enter the score (3 -> ceil(.3 c)) and the
aggregation (order statistic -> mean).  E20 crosses them in a 2x2 on the same per-reference-window distance vector
d_v(q) = min_p' 1/2 (1 - cos(q, z_{v,p'})) (OEWK, overlap-excluded references, R <= 400 uniform references):
    k3   = 3rd smallest              (order, count 3)       [OEWK]
    m3   = mean of the 3 smallest    (mean,  count 3)
    o30  = ceil(.3c)-th smallest     (order, count 30%)
    x30  = mean of the ceil(.3c) smallest (mean, count 30%)  [proportional rarity]
    xall = mean of all allowed       (reference: no rarity at all)
c = number of allowed references for that query; ceil computed exactly in integers ((3c+9)//10), which differs from the
float32 ceil of E15/E16 for a few c (R1 item 9).  Token spaces: raw layer-12 (RAW) and PCW (offline, whole series).
Lists: E15 multi-event (194 series) + E18 list UCR-linked (76) and non-UCR stratified (39); duplicates keep the first.
Usage: python e20_equal_count.py <shard> <nshards> [tag]   (skips series already in any e20_s*.csv)
"""
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e8_pw_design import pw  # noqa: E402

R = 400
HERE = Path(__file__).resolve().parent
STATS = ("k3", "m3", "o30", "x30", "xall")


def build_list():
    a = pd.read_csv(HERE / "e15_list.csv")
    a = pd.DataFrame({"name": a["name"], "group": a["group"], "stratum": "MULTI", "crop": a["crop40k"]})
    b = pd.read_csv(HERE / "e18_list.csv")
    b = b[b.src.isin(["E12_UCR", "E5_nonUCR"])]
    b = pd.DataFrame({"name": b["name"], "group": b["group_id"], "stratum": b.src.map({"E12_UCR": "UCR", "E5_nonUCR": "NONUCR"}),
                      "crop": b["crop"]})
    out = pd.concat([a, b]).drop_duplicates("name", keep="first").reset_index(drop=True)
    out.to_csv(HERE / "e20_list.csv", index=False)
    return out


def dist_stats(Zq, Zr, allowed, bq=8):
    import torch
    F = torch.nn.functional
    dev = lab.DEVICE if lab.DEVICE == "cuda" else ("mps" if torch.backends.mps.is_available() else "cpu")
    zq = F.normalize(torch.from_numpy(np.asarray(Zq, np.float32)).to(dev), dim=-1)
    zr = F.normalize(torch.from_numpy(np.asarray(Zr, np.float32)).to(dev), dim=-1)
    n, N, D = zq.shape
    m = zr.shape[0]
    flat = zr.reshape(m * N, D)
    al = torch.from_numpy(allowed).to(dev)
    out = {k: [] for k in STATS}
    idx = torch.arange(m, device=dev)[None, None, :]
    for a in range(0, n, bq):
        q = zq[a:a + bq]
        d = 0.5 * (1 - (q.reshape(-1, D) @ flat.T).view(q.shape[0], N, m, N).amax(3))     # [b,N,m]
        mask = al[a:a + bq]
        srt = torch.sort(d.masked_fill(~mask[:, None, :], float("inf")), dim=2).values
        vals = torch.where(torch.isinf(srt), torch.zeros_like(srt), srt)
        cnt = mask.sum(1).clamp(min=1).long()                                              # [b]
        k3 = torch.clamp(cnt, max=3)
        k30 = ((3 * cnt + 9) // 10).clamp(min=1)

        def order(k):
            return torch.gather(srt, 2, (k - 1)[:, None, None].expand(-1, N, 1)).squeeze(2)

        def mean_first(k):
            return (vals * (idx < k[:, None, None]).float()).sum(2) / k[:, None].float()

        out["k3"].append(order(k3).cpu())
        out["m3"].append(mean_first(k3).cpu())
        out["o30"].append(order(k30).cpu())
        out["x30"].append(mean_first(k30).cpu())
        out["xall"].append(mean_first(cnt).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def _metrics(args):
    """CPU worker: official-lab metrics of one point score (VUS-PR is slow on multi-event labels)."""
    sc, y = args
    return lab.metrics(sc, y)


def make_pool():
    return ProcessPoolExecutor(max_workers=int(os.environ.get("S4_METRIC_WORKERS", "1")), mp_context=mp.get_context("spawn"))


def main():
    shard, nsh = int(sys.argv[1]), int(sys.argv[2])
    lst = pd.read_csv(HERE / "e20_list.csv") if (HERE / "e20_list.csv").exists() else build_list()
    done = set()
    for f in HERE.glob("e20_s*.csv"):
        done |= set(pd.read_csv(f).series)
    lst = lst[~lst.name.isin(done)].reset_index(drop=True)
    lst = lst[lst.index % nsh == shard]
    tag = sys.argv[3] if len(sys.argv) > 3 else ""
    print("todo", len(lst), flush=True)
    pool = make_pool()
    out_csv = HERE / f"e20_s{tag}{shard}.csv"
    rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []   # append on restart (never overwrite)
    for _, r in lst.iterrows():
        x, y, tr = lab.load_tsbad(r["name"])
        if bool(r["crop"]):
            x, y = x[:40000], y[:40000]
        if y.sum() == 0:
            continue
        T = len(x)
        z = lab.own(x)
        st = lab.starts_of(T, 240, 60)
        imgs = np.stack([lab.draw(z[a:a + 240]) for a in st]).astype(np.uint8)
        tok = lab.tokens(imgs, layers=(12,), tag="E20")[12].astype(np.float32)
        n = len(st)
        ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
        stq = np.asarray(st)
        allowed = np.abs(stq[:, None] - stq[ref][None, :]) >= 240
        row = {"series": r["name"], "group": r["group"], "stratum": r["stratum"], "T": T}
        scores = {}
        for space, F_ in (("RAW", tok), ("PCW", pw(tok, .1))):
            S = dist_stats(F_, F_[ref], allowed)
            for k, g in S.items():
                scores[f"{space}_{k}"] = lab.readout(g, st, T, 240)
        keys = list(scores)
        for key, m in zip(keys, pool.map(_metrics, [(scores[k], y) for k in keys])):
            row[f"{key}|VUS_PR"], row[f"{key}|AUC_PR"] = m["VUS_PR"], m["AUC_PR"]
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                          if "VUS" in k or k == "series"}), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_csv, index=False)


if __name__ == "__main__":
    main()
