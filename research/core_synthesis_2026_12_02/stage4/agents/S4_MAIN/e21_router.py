"""E21 (exploratory; rule fixed in MAIN_LOG before any E21 number): label-free recurrence router between the order
statistic (k3) and proportional rarity (x30).

Mechanism (E15/E19): a repeated (or long) anomaly is "explained" by its own copies under k3 (3rd-nearest reference window)
but not under x30 (mean of the nearest 30%).  So on the most suspicious windows, x30/k3 is unusually high when anomalies
recur, and unusually low when the anomaly is unique.  Label-free statistic, per token space (RAW, PCW):
    s_w^stat = mean of the top-10% (23 of 225) patch scores of window w        (stat in {k3, x30})
    ratio_w  = s_w^x30 / s_w^k3
    top      = the max(3, ceil(.01 n)) windows with the largest s_w^x30
    RR       = median(ratio_w over top) / median(ratio_w over all windows)
Also saved (diagnostic only): RRk (top by s^k3), SAL = (max s^k3 - median) / (1.4826 MAD) on RAW.
Per-window grids (float16) for RAW/PCW x {k3, m3, o30, x30, xall} are saved to OUT for later diagnosis.
Lists: DEV-A = e20_list.csv (metrics come from E20); DEV-B = multi-event (E15 rule applied to DEV-B) + e13_list
(UCR-linked 76, non-UCR 37), duplicates keep MULTI; metrics (lab VUS-PR sw=100, AUC-PR) for the 4 arms on DEV-B only.
Usage: python e21_router.py build            (local, reads DEV-B labels for the event-count rule, writes e21_list.csv)
       python e21_router.py <shard> <nshards> [tag]
"""
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e8_pw_design import pw  # noqa: E402
from e20_equal_count import dist_stats  # noqa: E402

R = 400
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("S4_E21_OUT", HERE / "e21_out"))


def build_list():
    a = pd.read_csv(HERE / "e20_list.csv")
    a["split"] = "DEV-A"
    d = pd.read_csv(HERE.parent / "S4_DATA/dev_split_v1.csv")
    d = d[(d.split == "DEV-B") & (d.dataset == "TSB-AD-U")].copy()
    d["name"] = d.series_id.str.replace(".csv", "", regex=False)
    multi = []
    for _, r in d.iterrows():
        x, y, tr = lab.load_tsbad(r["name"])
        ecg = r["group_family"] in ("MITDB", "SVDB", "LTDB")
        if ecg:
            x, y = x[:40000], y[:40000]
        elif len(x) > 40000:
            continue
        if int(np.sum(np.diff(np.r_[0, y, 0]) == 1)) >= 3:
            multi.append({"name": r["name"], "group": r["group_id"], "stratum": "MULTI", "crop": ecg})
    b13 = pd.read_csv(HERE / "e13_list.csv")
    b13 = pd.DataFrame({"name": b13["name"], "group": b13["group_id"],
                        "stratum": b13.part.map({"UCR": "UCR", "nonUCR": "NONUCR"}), "crop": False})
    b = pd.concat([pd.DataFrame(multi), b13]).drop_duplicates("name", keep="first")
    b["split"] = "DEV-B"
    out = pd.concat([a, b]).reset_index(drop=True)
    out.to_csv(HERE / "e21_list.csv", index=False)
    print(out.groupby(["split", "stratum"]).agg(n=("name", "size"), g=("group", "nunique")))
    return out


def window_scalar(grid):
    g = np.nan_to_num(np.asarray(grid, np.float64), posinf=0.0)
    k = max(1, int(round(0.10 * g.shape[1])))
    return np.sort(g, axis=1)[:, -k:].mean(1)


def router_stats(S):
    sk, sx = window_scalar(S["k3"]), window_scalar(S["x30"])
    ratio = sx / np.maximum(sk, 1e-9)
    n = len(sk)
    ntop = max(3, math.ceil(0.01 * n))
    top_x = np.argsort(-sx, kind="stable")[:ntop]
    top_k = np.argsort(-sk, kind="stable")[:ntop]
    med = np.median(ratio)
    mad = 1.4826 * np.median(np.abs(sk - np.median(sk))) + 1e-12
    return {"RR": float(np.median(ratio[top_x]) / med), "RRk": float(np.median(ratio[top_k]) / med),
            "SAL": float((sk.max() - np.median(sk)) / mad)}


def _metrics(args):
    """CPU worker: official-lab metrics of one point score (VUS-PR is slow on multi-event labels)."""
    sc, y = args
    return lab.metrics(sc, y)


def make_pool():
    return ProcessPoolExecutor(max_workers=int(os.environ.get("S4_METRIC_WORKERS", "1")), mp_context=mp.get_context("spawn"))


def main():
    if sys.argv[1] == "build":
        build_list()
        return
    shard, nsh = int(sys.argv[1]), int(sys.argv[2])
    tag = sys.argv[3] if len(sys.argv) > 3 else ""
    OUT.mkdir(parents=True, exist_ok=True)
    lst = pd.read_csv(HERE / "e21_list.csv")
    done = set()
    for f in HERE.glob("e21_s*.csv"):
        done |= set(pd.read_csv(f).series)
    lst = lst[~lst.name.isin(done)].reset_index(drop=True)
    lst = lst[lst.index % nsh == shard]
    print("todo", len(lst), flush=True)
    pool = make_pool()
    out_csv = HERE / f"e21_s{tag}{shard}.csv"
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
        tok = lab.tokens(imgs, layers=(12,), tag="E21")[12].astype(np.float32)
        n = len(st)
        ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
        stq = np.asarray(st)
        allowed = np.abs(stq[:, None] - stq[ref][None, :]) >= 240
        row = {"series": r["name"], "group": r["group"], "stratum": r["stratum"], "split": r["split"], "T": T, "n": n}
        arrays = {"starts": stq}
        scores = {}
        for space, F_ in (("RAW", tok), ("PCW", pw(tok, .1))):
            S = dist_stats(F_, F_[ref], allowed)
            for k, v in router_stats(S).items():
                row[f"{space}_{k}"] = v
            for k, g in S.items():
                arrays[f"{space}_{k}"] = g.astype(np.float16)
            if r["split"] == "DEV-B":
                for k in ("k3", "x30"):
                    scores[f"{space}_{k}"] = lab.readout(S[k], st, T, 240)
        keys = list(scores)
        for key, m in zip(keys, pool.map(_metrics, [(scores[k], y) for k in keys])):
            row[f"{key}|VUS_PR"], row[f"{key}|AUC_PR"] = m["VUS_PR"], m["AUC_PR"]
        np.savez_compressed(OUT / f"{r['name']}.npz", **arrays)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                          if k in ("series", "RAW_RR", "PCW_RR") or "VUS" in k}), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_csv, index=False)


if __name__ == "__main__":
    main()
