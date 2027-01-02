#!/usr/bin/env python3
"""Opus CUT (PR #123 review 6 §1.1/§1.2/§6.1): split alias-pair hit flips into
range / grid residue / K / calibration-cut factors, using existing FP32 point scores.

Run on lab (CPU only). E1 alias pairs only (62 IDs) + all 109 original configs for a
re-verification against P0. No GPU, no encoding, no E==0 IDs.

Inputs (all read-only):
  --cache   lab ~/explore_2612/S12_P0/in/layer_cache/<key>.{npz,json}  (P0 copy of kuo ~/layer_cache_s12_layer)
  --series  lab ~/explore_2612/S7_SRC_RERUN/core/S4_BENCH/data/series/<key>.npz
  --aliases reviews/pr123_review6_aliases.csv ; --pool S12_X/LAYER/pool.csv
  --run     S12_X/LAYER/run.json ; --p0arms S12_X/P0/out/arms.csv
Outputs (--out): arms.csv, verify_pairs.csv, verify_p0.csv, run_meta.json
Window score = per-window float64 direct mean (s7_p1.py L1552-1559) or max (B0max).
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

W, STEP, NMS = 240, 60, 120
METHODS = ("B0", "B0max", "L6", "W6", "B0+W6/mean", "B0+L6/mean")
FACTORS = ("range", "grid", "K", "cal")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def key(sid):
    return sha(sid.encode())[:24]


def short(sid):
    return sid.split("::")[1][:3]


def robust_prefix(values, cut):
    """Part V run_part_v.robust_prefix (same as S12_X/P0/p0_analyze.py)."""
    values = np.asarray(values, dtype=np.float64)
    finite = values[:cut][np.isfinite(values[:cut])]
    if not len(finite) or np.ptp(finite) == 0:
        return None
    med = np.median(finite)
    q1, q3 = np.quantile(finite, [0.25, 0.75])
    scale = q3 - q1
    if not scale > 0:
        scale = finite.std()
    if not scale > 0:
        scale = 1.0
    return (values - med) / scale


def window_scores(v, starts, pool):
    v = np.asarray(v, dtype=np.float64)
    if pool == "mean":
        out = np.array([v[s:s + W].mean() for s in starts], dtype=np.float64)
    else:
        out = np.array([v[s:s + W].max() for s in starts], dtype=np.float64)
    valid = np.array([np.isfinite(v[s:s + W]).all() for s in starts], bool)
    return out, valid


def grid(lo, rho, right):
    first = lo + ((rho - lo) % STEP)
    return np.arange(first, right - W + 1, STEP, dtype=np.int64)


def nms(starts, order):
    """Greedy NMS over the whole ordered list; returns kept indices in order."""
    blocked = np.zeros(len(starts), bool)
    kept = []
    for i in order:
        if blocked[i]:
            continue
        kept.append(int(i))
        lo = np.searchsorted(starts, starts[i] - NMS, side="right")
        hi = np.searchsorted(starts, starts[i] + NMS, side="left")
        blocked[lo:hi] = True
    return kept


def evaluate(starts, ws, K, a, b, early_lo, early_hi):
    ov = (starts < b) & (starts + W > a)
    res = {}
    orders = {
        "early": np.lexsort((starts, -ws)),
        "late": np.lexsort((-starts, -ws)),
        "worst": np.lexsort((starts, ov.astype(int), -ws)),
    }
    for rule, order in orders.items():
        kept = nms(starts, order)
        res[rule] = (kept, order)
    kept, order = res["early"]
    sel = kept[:K]
    hit = {r: int(any(ov[i] for i in res[r][0][:K])) for r in res}
    pre_pos = {int(i): p for p, i in enumerate(order)}
    kept_pos = {i: p for p, i in enumerate(kept)}
    ev_idx = np.flatnonzero(ov)
    row = {
        "n_cand": len(starts), "K": K,
        "top1_start": int(starts[kept[0]]), "top1_score": float(ws[kept[0]]),
        "top1_event": int(ov[kept[0]]),
        "top1_ties": int(np.sum(ws == ws[kept[0]])),
        "top3": " ".join(str(int(starts[i])) for i in kept[:3]),
        "selected": " ".join(str(int(starts[i])) for i in sel),
        "hit": hit["early"], "hit_late": hit["late"], "hit_worst": hit["worst"],
        "kth_start": int(starts[sel[-1]]), "kth_score": float(ws[sel[-1]]),
        "kth_ties": int(np.sum(ws == ws[sel[-1]])),
        "next_start": int(starts[kept[K]]) if len(kept) > K else -1,
        "next_score": float(ws[kept[K]]) if len(kept) > K else "",
    }
    if not len(ev_idx):
        row.update(reason="no_candidate", ev_pre_rank=-1, ev_post_rank=-1, ev_start=-1, ev_score="",
                   ev_best_start=-1, ev_best_score="", gap_to_kth="", suppressor=-1, n_above_early_only=-1)
        return row
    best = min(ev_idx, key=lambda i: pre_pos[int(i)])
    kev = sorted((kept_pos[int(i)], int(i)) for i in ev_idx if int(i) in kept_pos)
    post, fw = (kev[0][0] + 1, kev[0][1]) if kev else (-1, -1)
    row.update(ev_pre_rank=pre_pos[int(best)] + 1, ev_post_rank=post,
               ev_start=int(starts[fw]) if fw >= 0 else -1, ev_score=float(ws[fw]) if fw >= 0 else "",
               ev_best_start=int(starts[best]), ev_best_score=float(ws[best]))
    kth = float(ws[sel[-1]])
    sup_j = None
    if int(best) not in kept_pos:
        # kept is in processing order: the first kept window within NMS distance processed before `best`
        cand = [j for j in kept if abs(int(starts[j]) - int(starts[best])) < NMS and pre_pos[j] < pre_pos[int(best)]]
        sup_j = cand[0] if cand else None
    ref = fw if fw >= 0 else int(best)
    above = [j for j in sel if pre_pos[j] < pre_pos[ref]]
    row["n_above_early_only"] = int(sum(early_lo <= starts[j] < early_hi for j in above))
    row["gap_to_kth"] = float(kth - ws[ref])
    row["suppressor"] = int(starts[sup_j]) if sup_j is not None else -1
    if row["hit"]:
        row["reason"] = "hit"
    elif fw >= 0 and ws[fw] == kth:
        row["reason"] = "tie_lost"
    elif sup_j is not None and not ov[sup_j]:
        row["reason"] = "nms_suppressed"
    else:
        row["reason"] = "outranked"
    return row


def load_series(series_dir, sid):
    with np.load(series_dir / f"{key(sid)}.npz", allow_pickle=False) as f:
        if str(f["id"].item()) != sid:
            raise ValueError(f"series id mismatch {sid}")
        return f["x"].reshape(-1).astype(np.float64), f["label"].reshape(-1).astype(np.int64)


def events_of(y, cut):
    yy = np.asarray(y[cut:], bool)
    e = np.diff(np.r_[False, yy, False].astype(np.int8))
    return [(int(a) + cut, int(b) + cut) for a, b in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--series", type=Path, required=True)
    ap.add_argument("--aliases", type=Path, required=True)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--p0arms", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    alias = {r["id"]: r for r in csv.DictReader(args.aliases.open())}
    pool = {r["id"]: r for r in csv.DictReader(args.pool.open())}
    assert len(alias) == 109 and set(alias) == set(pool)
    recs = {r["id"]: r for r in json.loads(args.run.read_text())["cache_records"]}
    p0 = {(r["id"], r["system"]): r for r in csv.DictReader(args.p0arms.open())}

    cache = {}

    def load(sid):
        if sid in cache:
            return cache[sid]
        npz = args.cache / f"{key(sid)}.npz"
        b = npz.read_bytes()
        meta = json.loads((args.cache / f"{key(sid)}.json").read_text())
        assert sha(b) == meta["scores_sha256"] == recs[sid]["score_cache_sha256"] == alias[sid]["score_cache_sha256"], sid
        with np.load(npz, allow_pickle=False) as f:
            pts = {k: f[k].astype(np.float64) for k in ("B0", "L6", "W6")}
        x, y = load_series(args.series, sid)
        assert sha(np.ascontiguousarray(x).tobytes()) == alias[sid]["input_sha256"], sid
        tim = meta["timing_seconds"]
        usable = bool(tim["L6"]["usable_ref"])  # W6 and L6 share the L6 usable flag (P0 USABLE_KEY)
        cache[sid] = dict(pts=pts, x=x, y=y, usable=usable, npz_sha=sha(b), T=len(x))
        return cache[sid]

    def signal(d, method, C):
        pts = d["pts"]
        if method in ("B0", "L6", "W6"):
            return pts[method], "mean", ""
        if method == "B0max":
            return pts["B0"], "max", ""
        s2 = method[3:].split("/")[0]
        zb, zs = robust_prefix(pts["B0"], C), robust_prefix(pts[s2], C)
        if d["usable_at"][C] and zb is not None and zs is not None:
            return (zb + zs) / 2, "mean", ""
        return pts["B0"], "mean", "fallback_B0"

    # ---------- (1) re-verify all 109 original configs against P0 arms.csv
    vp0 = []
    for sid in sorted(alias):
        d = load(sid)
        cut, T = int(pool[sid]["train_end"]), d["T"]
        d.setdefault("usable_at", {})[cut] = d["usable"]
        right = T // STEP * STEP
        starts = grid(cut, cut % STEP, right)
        K = math.ceil(len(starts) * 0.01)
        evs = events_of(d["y"], cut)
        assert len(evs) == 1 and evs[0] == (int(alias[sid]["a"]), int(alias[sid]["b"])), sid
        a, b = evs[0]
        for m in METHODS:
            v, pool_kind, fb = signal(d, m, cut)
            ws, valid = window_scores(v, starts, pool_kind)
            r = evaluate(starts, ws, K, a, b, 0, 0)
            pr = p0[(sid, m)]
            vp0.append({"id": sid, "method": m, "K": K, "K_p0": pr["K"], "n_cand": len(starts), "n_cand_p0": pr["n_cand"],
                        "hit": r["hit"], "hit_p0": pr["hits"], "selected": r["selected"], "selected_p0": pr["selected"],
                        "same_selected": int(r["selected"] == pr["selected"]), "fallback": fb, "fallback_p0": pr["fallback"],
                        "all_windows_finite": int(valid.all()), "top1_ties": r["top1_ties"], "kth_ties": r["kth_ties"],
                        "hit_late": r["hit_late"], "hit_worst": r["hit_worst"]})

    # ---------- (2) pairs
    pairs = []
    seen = set()
    for sid, r in alias.items():
        if r["other_id"] and sid not in seen:
            o = r["other_id"]
            seen |= {sid, o}
            e, l = sorted((sid, o), key=lambda s: int(pool[s]["train_end"]))
            pairs.append((e, l))
    pairs.sort(key=lambda p: short(p[0]))
    assert len(pairs) == 31

    vpairs, rows = [], []
    for e, l in pairs:
        de, dl = load(e), load(l)
        c1, c2 = int(pool[e]["train_end"]), int(pool[l]["train_end"])
        T = de["T"]
        right = T // STEP * STEP
        K1 = math.ceil(len(grid(c1, c1 % STEP, right)) * 0.01)
        K2 = math.ceil(len(grid(c2, c2 % STEP, right)) * 0.01)
        a, b = events_of(de["y"], c1)[0]
        ok_lab = (dl["T"] == T and not de["y"][c1:c2].any() and np.array_equal(de["y"][c2:], dl["y"][c2:])
                  and events_of(dl["y"], c2) == [(a, b)])
        same_pts = all(np.array_equal(de["pts"][k], dl["pts"][k]) for k in de["pts"])
        vpairs.append({"early": e, "late": l, "group": pool[e]["group_id"], "c1": c1, "c2": c2,
                       "rho1": c1 % STEP, "rho2": c2 % STEP, "K1": K1, "K2": K2, "a": a, "b": b, "T": T,
                       "labels_ok": int(ok_lab), "same_points": int(same_pts),
                       "npz_sha_equal": int(de["npz_sha"] == dl["npz_sha"]),
                       "input_sha_equal": int(alias[e]["input_sha256"] == alias[l]["input_sha256"]),
                       "usable_early": int(de["usable"]), "usable_late": int(dl["usable"])})
        assert ok_lab and same_pts, (e, l)
        de["usable_at"] = {c1: de["usable"], c2: dl["usable"]}
        lev = {"range": (c1, c2), "grid": (c1 % STEP, c2 % STEP), "K": (K1, K2), "cal": (c1, c2)}
        for m in METHODS:
            wcache = {}
            for bits in itertools.product((0, 1), repeat=4):
                cfg = {f: lev[f][bit] for f, bit in zip(FACTORS, bits)}
                starts = grid(cfg["range"], cfg["grid"], right)
                v, pool_kind, fb = signal(de, m, cfg["cal"])
                ck = (cfg["grid"], cfg["cal"])
                if ck not in wcache:
                    full = grid(c1, cfg["grid"], right)
                    wcache[ck] = (full, *window_scores(v, full, pool_kind))
                full, wfull, vfull = wcache[ck]
                msk = full >= cfg["range"]
                assert np.array_equal(full[msk], starts)
                r = evaluate(starts, wfull[msk], cfg["K"], a, b, c1, c2)
                code = "".join("AB"[x] for x in bits)
                rows.append({"pair": f"{short(e)}/{short(l)}", "early": e, "late": l, "group": pool[e]["group_id"],
                             "method": m, "config": code, **{f"f_{f}": cfg[f] for f in FACTORS},
                             "fallback": fb, "windows_finite": int(vfull[msk].all()), **r})

    def write(name, data):
        with (args.out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)

    write("verify_p0.csv", vp0)
    write("verify_pairs.csv", vpairs)
    write("arms.csv", rows)
    meta = {"python": sys.version.split()[0], "numpy": np.__version__,
            "script_sha256": sha(Path(__file__).read_bytes()),
            "inputs": {k: sha(Path(getattr(args, k)).read_bytes()) for k in ("aliases", "pool", "run", "p0arms")},
            "n_pairs": len(pairs), "n_rows": len(rows)}
    (args.out / "run_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print("DONE", len(rows), "p0 mismatch", sum(1 - r["same_selected"] for r in vp0))


if __name__ == "__main__":
    sys.exit(main())
