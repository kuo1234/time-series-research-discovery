"""E21-A1 runner: amendment of E21 after S4_REVIEW R3 (web review of commit 0248350). Supersedes e21_router.py, which
never produced any number.  Rule text: MAIN_LOG "E21-A1 修正案".

Per series (list e21_list.csv: DEV-A 289 / DEV-B 234), one computation path for BOTH the routing statistics and the
k3 / x30 metrics (so tau on DEV-A uses the same distances as its metrics):
  c_w      = number of allowed (non-overlapping) reference windows of query window w
  S^stat   = per-patch OEWK statistic grid [n,225] from e20_equal_count.dist_stats (k3, m3, o30, x30, xall)
  s_w^stat = mean of the top ceil(.10*225)=23 patch values of window w
  ok_w     = c_w >= 1 and s_w^k3 > 1e-6 and both finite;  ratio_w = s_w^x30 / s_w^k3 over ok windows
  ntop     = max(3, ceil(.01 * n_ok));  RR = median(ratio | top-ntop by s^x30) / median(ratio | all ok)
  invalid RR (-> router falls back to PCW-x30): n_ok < 10, median <= 1e-12 or non-finite, non-finite PCW tokens
  structural flag (-> fallback): median c over ok windows <= 10 (then ceil(.3c) <= 3 and x30 <= k3 by construction)
Diagnostics (never used for routing): RRk (top by s^k3), RRsym (top by sqrt(s^k3 s^x30)), RRrand (200 random top sets
of the same size; seed from the series name) and RR_pct = P(RRrand < RR); top-window overlap; c / k30 statistics.
Outputs: atomic per-series JSON (rows/) + NPZ (grids/); immutable hash sharding; existing rows are never rewritten.
Usage: python e21a_router.py <shard> <nshards>
"""
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e8_pw_design import pw  # noqa: E402
from e20_equal_count import dist_stats  # noqa: E402

R = 400
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("S4_E21A_OUT", HERE / "e21a_out"))
TOPK_PATCH = math.ceil(0.10 * 225)       # 23
EPS_K3 = 1e-6
MIN_OK = 10
STRUCT_C = 10
N_RAND = 200
CODE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def shard_of(name, nsh):
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % nsh


def atomic_write(path, write_fn):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    write_fn(tmp)
    os.replace(tmp, path)


def window_scalar(grid):
    g = np.asarray(grid, np.float64)
    return np.sort(g, axis=1)[:, -TOPK_PATCH:].mean(1)


def rr_of(ratio, sel_score, ntop):
    top = np.argsort(-sel_score, kind="stable")[:ntop]
    med = np.median(ratio)
    if not np.isfinite(med) or med <= 1e-12:
        return np.nan, top
    return float(np.median(ratio[top]) / med), top


def routing_stats(S, c, starts, seed):
    sk, sx = window_scalar(S["k3"]), window_scalar(S["x30"])
    ok = (c >= 1) & np.isfinite(sk) & np.isfinite(sx) & (sk > EPS_K3)
    n_ok = int(ok.sum())
    out = {"n_ok": n_ok, "n_zero_ref": int((c < 1).sum()), "n_small_k3": int(((c >= 1) & (sk <= EPS_K3)).sum())}
    if n_ok < MIN_OK:
        out.update(RR=np.nan, RR_reason="too_few_ok_windows")
        return out
    ratio, skk, sxx, st = sx[ok] / sk[ok], sk[ok], sx[ok], np.asarray(starts)[ok]
    cc = c[ok]
    ntop = max(3, math.ceil(0.01 * n_ok))
    RR, top = rr_of(ratio, sxx, ntop)
    RRk, _ = rr_of(ratio, skk, ntop)
    RRsym, _ = rr_of(ratio, np.sqrt(skk * sxx), ntop)
    rng = np.random.default_rng(seed)
    med_all = np.median(ratio)
    rand = np.array([np.median(ratio[rng.choice(n_ok, ntop, replace=False)]) / med_all for _ in range(N_RAND)])
    ts = st[top]
    pairs = [(i, j) for i in range(len(ts)) for j in range(i + 1, len(ts))]
    overlap = float(np.mean([abs(ts[i] - ts[j]) < 240 for i, j in pairs])) if pairs else 0.0
    c_med = float(np.median(cc))
    out.update(RR=RR, RR_reason="ok" if np.isfinite(RR) else "degenerate_median", RRk=RRk, RRsym=RRsym,
               RRrand_med=float(np.median(rand)), RR_pct=float(np.mean(rand < RR)) if np.isfinite(RR) else np.nan,
               ntop=ntop, top_frac=ntop / n_ok, top_overlap=overlap, c_min=int(cc.min()), c_med=c_med,
               k30_med=int((3 * int(c_med) + 9) // 10), structural=bool(c_med <= STRUCT_C),
               med_ratio_top=float(np.median(ratio[top])), med_ratio_all=float(med_all),
               med_sk_top=float(np.median(skk[top])), med_sx_top=float(np.median(sxx[top])))
    return out


def _metrics(args):
    sc, y = args
    return lab.metrics(sc, y)


def main():
    shard, nsh = int(sys.argv[1]), int(sys.argv[2])
    (OUT / "rows").mkdir(parents=True, exist_ok=True)
    (OUT / "grids").mkdir(parents=True, exist_ok=True)
    lst = pd.read_csv(HERE / "e21_list.csv")
    lst = lst[[shard_of(n, nsh) == shard for n in lst.name]]
    lst = lst.assign(o=(lst.split == "DEV-A").astype(int)).sort_values(["o", "name"])   # DEV-B first
    todo = [r for _, r in lst.iterrows() if not (OUT / "rows" / f"{r['name']}.json").exists()]
    print("shard", shard, "assigned", len(lst), "todo", len(todo), flush=True)
    pool = ProcessPoolExecutor(max_workers=int(os.environ.get("S4_METRIC_WORKERS", "1")), mp_context=mp.get_context("spawn"))
    for r in todo:
        t0 = time.time()
        x, y, tr = lab.load_tsbad(r["name"])
        if bool(r["crop"]):
            x, y = x[:40000], y[:40000]
        T = len(x)
        st = lab.starts_of(T, 240, 60)
        row = {"series": r["name"], "group": r["group"], "stratum": r["stratum"], "split": r["split"],
               "crop": bool(r["crop"]), "T": T, "n": len(st), "code_sha": CODE_SHA, "device": lab.DEVICE}
        if y.sum() == 0:
            row["status"] = "no_positive"
        else:
            z = lab.own(x)
            imgs = np.stack([lab.draw(z[a:a + 240]) for a in st]).astype(np.uint8)
            tok = lab.tokens(imgs, layers=(12,), tag="E21A")[12].astype(np.float32)
            n = len(st)
            ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
            stq = np.asarray(st)
            allowed = np.abs(stq[:, None] - stq[ref][None, :]) >= 240
            c = allowed.sum(1)
            row["n_ref"] = int(len(ref))
            seed = int(hashlib.sha256(("E21A|" + r["name"]).encode()).hexdigest()[:8], 16)
            arrays, scores = {"starts": stq, "c": c.astype(np.int32)}, {}
            for space, F_ in (("RAW", tok), ("PCW", pw(tok, .1))):
                if not np.isfinite(F_).all():
                    row[f"{space}_RR"], row[f"{space}_RR_reason"] = np.nan, "nonfinite_tokens"
                    continue
                S = dist_stats(F_, F_[ref], allowed)
                for k, v in routing_stats(S, c, stq, seed).items():
                    row[f"{space}_{k}"] = v
                for k, g in S.items():
                    arrays[f"{space}_{k}"] = g.astype(np.float16)
                for k in ("k3", "x30"):
                    scores[f"{space}_{k}"] = lab.readout(S[k], st, T, 240)
            keys = list(scores)
            for key, m in zip(keys, pool.map(_metrics, [(scores[k], y) for k in keys])):
                row[f"{key}|VUS_PR"], row[f"{key}|AUC_PR"] = m["VUS_PR"], m["AUC_PR"]
            atomic_write(OUT / "grids" / f"{r['name']}.npz", lambda p: np.savez_compressed(open(p, "wb"), **arrays))
            row["status"] = "ok"
        row["sec"] = round(time.time() - t0, 1)
        row["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        clean = {k: (None if isinstance(v, float) and not np.isfinite(v) else
                     (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}
        atomic_write(OUT / "rows" / f"{r['name']}.json", lambda p: p.write_text(json.dumps(clean)))
        print(json.dumps({k: clean.get(k) for k in ("series", "split", "status", "PCW_RR", "RAW_RR", "sec")}), flush=True)


if __name__ == "__main__":
    main()
