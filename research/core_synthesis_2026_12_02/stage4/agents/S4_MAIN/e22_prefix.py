"""E22 (rule: MAIN_LOG "E22 規則凍結"): independent normal reference = the series' own `_tr_` training prefix
(TSB-AD semi-supervised setting), instead of transductive self-reference.  0 new encodes (cached layer-12 tokens; the
weights path is disabled in the runner so a cache miss errors instead of encoding).

2x2(+RAW) design, statistic in {k3, x30}, evaluated on the test region t >= train_end only:
  reference  SELF = other non-overlapping windows of the whole series (R<=400 uniform)   [current ViT4TS/OEWK]
             PREF = windows lying entirely inside the prefix (s+240 <= train_end; R<=400 uniform), overlap-excluded
  geometry   RAW; PCWs = PCW with position means / ZCA fitted on all windows (current);
             PCWp = PCW fitted on prefix windows only, applied to all windows
  arms: {SELF,PREF} x {RAW,PCWs,PCWp} x {k3,x30} = 12.  SELF_RAW / SELF_PCWs grids are recomputed here (same code path).
Queries = windows overlapping the test region (s+240 > train_end); a query with 0 allowed references is excluded from
stitching (never scored 0); a test point covered by no valid query gets the median test score (counted, reported).
Eligibility (label-free): >= 5 prefix windows and >= 1 query window; metric definability: >= 1 positive in the test
region.  Outputs: atomic per-series JSON (rows/) + NPZ (grids/), immutable hash sharding.
Usage: python e22_prefix.py <shard> <nshards>    |   python e22_prefix.py toy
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
from e3_whiten_mech import zca  # noqa: E402
from e20_equal_count import dist_stats  # noqa: E402

R = 400
MIN_PRE = 5
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("S4_E22_OUT", HERE / "e22_out"))
CODE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
ARMS = [f"{ref}_{g}_{k}" for ref in ("SELF", "PREF") for g in ("RAW", "PCWs", "PCWp") for k in ("k3", "x30")]


def shard_of(name, nsh):
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % nsh


def atomic_write(path, fn):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    fn(tmp)
    os.replace(tmp, path)


def pw_fit_apply(tok, fit_idx, lam=0.1):
    n, N, D = tok.shape
    z = tok.astype(np.float64)
    pm = z[fit_idx].mean(0, keepdims=True)
    mu, W = zca((z[fit_idx] - pm).reshape(-1, D), lam)
    return (((z - pm).reshape(-1, D) - mu) @ W).reshape(n, N, D).astype(np.float32)


def uniform_ref(idx):
    idx = np.asarray(idx)
    if len(idx) <= R:
        return idx
    return idx[np.unique(np.linspace(0, len(idx) - 1, R).round().astype(int))]


def readout_valid(grid, st, T, valid):
    """lab.readout restricted to valid windows (no zero-filling of windows without references)."""
    import torch
    import i96_core as core
    g = torch.from_numpy(np.asarray(grid, float).reshape(-1, 15, 15))
    vec = core.grid_to_window_vectors(g, core.coarse_centres()).cpu().numpy()
    out, cnt = np.zeros(T), np.zeros(T)
    for v, s, ok in zip(vec, st, valid):
        if ok:
            out[s:s + 240] += lab.resample(v, 240)
            cnt[s:s + 240] += 1
    return out, cnt


def _metrics(args):
    sc, y = args
    return lab.metrics(sc, y)


def score_series(x, y, tr, crop, pool):
    if crop:
        x, y = x[:40000], y[:40000]
    T = len(x)
    st = np.asarray(lab.starts_of(T, 240, 60))
    n = len(st)
    pre = np.where(st + 240 <= tr)[0]
    q = np.where(st + 240 > tr)[0]
    row = {"T": T, "n": n, "train_end": int(tr), "n_pre": int(len(pre)), "n_query": int(len(q)),
           "test_pos": int(y[tr:].sum()) if tr < T else 0,
           "prefix_pos": int(y[:min(tr, T)].sum())}          # diagnostic only (clean-prefix sensitivity), never used to select
    if len(pre) < MIN_PRE or len(q) == 0:
        row["status"] = "ineligible_prefix"
        return row, None
    if row["test_pos"] == 0:
        row["status"] = "no_positive_test"
        return row, None
    z = lab.own(x)
    imgs = np.stack([lab.draw(z[a:a + 240]) for a in st]).astype(np.uint8)
    tok = lab.tokens(imgs, layers=(12,), tag="E22")[12].astype(np.float32)
    spaces = {"RAW": tok, "PCWs": pw_fit_apply(tok, np.arange(n)), "PCWp": pw_fit_apply(tok, pre)}
    for nm, F_ in spaces.items():
        if not np.isfinite(F_).all():
            row["status"] = f"nonfinite_{nm}"
            return row, None
    refs = {"SELF": uniform_ref(np.arange(n)), "PREF": uniform_ref(pre)}
    yt = y[tr:]
    arrays, scores, cover = {"starts": st, "query": q}, {}, {}
    for ref, ridx in refs.items():
        allowed = np.abs(st[q][:, None] - st[ridx][None, :]) >= 240
        c = allowed.sum(1)
        valid = c >= 1
        row[f"{ref}_c_min"], row[f"{ref}_c_med"] = int(c.min()), float(np.median(c))
        row[f"{ref}_q_noref"] = int((~valid).sum())
        arrays[f"{ref}_c"] = c.astype(np.int32)
        for g, F_ in spaces.items():
            S = dist_stats(F_[q], F_[ridx], allowed)
            for k in ("k3", "x30"):
                grid = np.where(valid[:, None], S[k], np.nan)
                arrays[f"{ref}_{g}_{k}"] = grid.astype(np.float16)
                sc, cnt = readout_valid(np.nan_to_num(grid), st[q], T, valid)
                sct, cntt = sc[tr:], cnt[tr:]
                miss = cntt == 0
                sct = np.where(miss, np.nan, sct / np.maximum(cntt, 1))
                med = np.nanmedian(sct) if np.isfinite(sct).any() else 0.0
                cover[f"{ref}_{g}_{k}"] = int(miss.sum())
                scores[f"{ref}_{g}_{k}"] = np.where(miss, med, sct)
    keys = list(scores)
    for key, m in zip(keys, pool.map(_metrics, [(scores[k], yt) for k in keys])):
        row[f"{key}|VUS_PR"], row[f"{key}|AUC_PR"] = m["VUS_PR"], m["AUC_PR"]
    row["uncovered_test_points"] = cover
    row["status"] = "ok"
    return row, arrays


def main():
    pool = ProcessPoolExecutor(max_workers=int(os.environ.get("S4_METRIC_WORKERS", "1")), mp_context=mp.get_context("spawn"))
    if sys.argv[1] == "toy":
        SRC = [("253_SVDB_id_17_Medical_tr_17803_1st_17903", 17803, 202712070201),
               ("237_SVDB_id_1_Medical_tr_11587_1st_11687", 11587, 202712070202),
               ("172_MITDB_id_3_Medical_tr_27274_1st_27374", 27274, 202712070203)]
        rows = []
        for name, cut, seed in SRC:
            x, y, _ = lab.load_tsbad(name)
            base = x[:cut][:10000].astype(float).copy()
            scale = float(np.std(base))
            rng = np.random.default_rng(seed)
            pat = np.convolve(rng.normal(size=60), np.ones(7) / 7, mode="same")
            pat -= pat.mean()
            pat *= (3.0 * scale) / (np.std(pat) + 1e-12)
            for variant, starts in (("single", (5700,)), ("repeat5", (3300, 4500, 5700, 6900, 8100))):
                xx, yy = base.copy(), np.zeros(10000, int)
                for s in starts:
                    xx[s:s + 60] += pat
                    yy[s:s + 60] = 1
                r, _ = score_series(xx, yy, 1200, False, pool)
                r.update(source=name, variant=variant)
                rows.append(r)
                print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                                  if "VUS" in k or k in ("source", "variant", "status")}), flush=True)
        pd.DataFrame(rows).drop(columns=["uncovered_test_points"], errors="ignore").to_csv(HERE / "e22_toy.csv", index=False)
        return
    shard, nsh = int(sys.argv[1]), int(sys.argv[2])
    (OUT / "rows").mkdir(parents=True, exist_ok=True)
    (OUT / "grids").mkdir(parents=True, exist_ok=True)
    lst = pd.read_csv(HERE / "e21_list.csv")
    lst = lst[[shard_of(n_, nsh) == shard for n_ in lst.name]].sort_values("name")
    todo = [r for _, r in lst.iterrows() if not (OUT / "rows" / f"{r['name']}.json").exists()]
    print("shard", shard, "assigned", len(lst), "todo", len(todo), flush=True)
    for r in todo:
        t0 = time.time()
        x, y, tr = lab.load_tsbad(r["name"])
        try:
            row, arrays = score_series(x, y, tr, bool(r["crop"]), pool)
        except Exception as e:  # recorded, never silently dropped
            row, arrays = {"status": f"error:{type(e).__name__}:{str(e)[:200]}"}, None
        row.update(series=r["name"], group=r["group"], stratum=r["stratum"], split=r["split"], crop=bool(r["crop"]),
                   code_sha=CODE_SHA, device=lab.DEVICE, sec=round(time.time() - t0, 1),
                   utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        if arrays is not None:
            atomic_write(OUT / "grids" / f"{r['name']}.npz", lambda p: np.savez_compressed(open(p, "wb"), **arrays))
        clean = json.loads(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)).replace("NaN", "null"))
        atomic_write(OUT / "rows" / f"{r['name']}.json", lambda p: p.write_text(json.dumps(clean)))
        print(json.dumps({"series": r["name"], "status": row.get("status"), "sec": row["sec"]}), flush=True)


if __name__ == "__main__":
    main()
