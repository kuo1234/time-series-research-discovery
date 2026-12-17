#!/usr/bin/env python3
"""Opus P0/P3: replay LAYER FP32 point-score caches on E1 (109 series), CPU only.

Run on lab (labels come from lab's S4 series archive; E==1 only).
Reads:  in/layer_cache/<key>.npz|json (copied read-only from kuo ~/layer_cache_s12_layer)
        pool.csv (S12_X/LAYER/pool.csv, 109 E==1 IDs / 9 groups)
Writes: out/verify.csv, out/arms.csv, out/events.csv, out/ledger.csv, out/gate_signals.csv,
        out/windows.f64.gz + out/windows_index.json (all candidate-window means per arm)
No GPU, no model, no E==0 IDs.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

W, STEP, NMS = 240, 60, 120
HERE = Path(__file__).resolve().parent
SERIES = Path.home() / "explore_2612/S7_SRC_RERUN/core/S4_BENCH/data/series"
SINGLES = ("B0", "B0max", "L4", "L6", "L8", "L10", "L12", "M5", "W6")
SECONDS = ("L4", "L6", "L8", "L10", "M5", "W6")
USABLE_KEY = {"L4": "L4", "L6": "L6", "L8": "L8", "L10": "L10", "M5": "M5", "W6": "L6", "L12": "L12"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def key(sid):
    return sha(sid.encode())[:24]


def load_series(sid):
    with np.load(SERIES / f"{key(sid)}.npz", allow_pickle=False) as f:
        if str(f["id"].item()) != sid:
            raise ValueError(f"series id mismatch {sid}")
        return f["x"].reshape(-1).astype(np.float64), f["label"].reshape(-1).astype(np.int64)


def load_x(sid):
    with np.load(SERIES / f"{key(sid)}.npz", allow_pickle=False) as f:
        if str(f["id"].item()) != sid:
            raise ValueError(f"series id mismatch {sid}")
        return f["x"].reshape(-1).astype(np.float64)


COHORT_SHA = None


def preflight(rows, cache, cohort):
    """Fail-fast before any label read (review 6 sec 5). Raises on the first failure."""
    import s7_p1 as b0
    co = {r["id"]: r for r in csv.DictReader(cohort.open())}
    if {r["id"] for r in rows} != {i for i, r in co.items() if r["E"] == "1"} or len(rows) != 109:
        raise SystemExit("PREFLIGHT FAIL: pool != fixed E1 roster (109)")
    out = {}
    for r in rows:
        sid, T, cut = r["id"], int(r["T"]), int(r["train_end"])
        if co[sid]["group"] != r["group_id"] or int(co[sid]["T"]) != T or int(co[sid]["train_end"]) != cut:
            raise SystemExit(f"PREFLIGHT FAIL: roster metadata {sid}")
        x = load_x(sid)
        meta = json.loads((cache / f"{key(sid)}.json").read_text())
        fp, tim = meta["fingerprint"], meta["timing_seconds"]
        npz = cache / f"{key(sid)}.npz"
        enc = np.arange(0, T - W + 1, STEP, dtype=np.int64)
        checks = {
            "T": len(x) == T,
            "input_sha": fp["input_sha256"] == sha(np.ascontiguousarray(x).tobytes()),
            "starts_sha": fp["starts_sha256"] == sha(enc.tobytes()),
            "cache_sha": meta["scores_sha256"] == sha(npz.read_bytes()),
        }
        with np.load(npz, allow_pickle=False) as f:
            checks["l12_parity"] = bool(np.array_equal(f["L12"], f["B0"])) and bool(tim["L12"]["parity_ok"])
            checks["finite"] = all(np.isfinite(f[k]).all() for k in f.files)
        refs = b0.reference_ids(len(enc))
        q = np.flatnonzero(enc + W > cut)
        legal = (np.abs(enc[refs][None, :] - enc[q][:, None]) >= W).sum(1)
        checks["legal_test_ge3"] = bool(len(q) and legal.min() >= 3)
        checks["legal_matches_record"] = all(tim[k]["legal_test_lt3"] == 0 for k in ("L4", "L6", "L8", "L10", "L12", "M5"))
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            raise SystemExit(f"PREFLIGHT FAIL {sid}: {bad}")
        out[sid] = {"legal_test_min_recomputed": int(legal.min()), "n_test_queries": int(len(q))}
    print("PREFLIGHT PASS", len(rows), flush=True)
    return out


def robust_prefix(values, cut):
    """Part V run_part_v.robust_prefix (verbatim rule)."""
    values = np.asarray(values, dtype=np.float64)
    finite = values[:cut][np.isfinite(values[:cut])]
    if not len(finite) or np.ptp(finite) == 0:
        return None, {"reason": "constant_or_empty"}
    med = np.median(finite)
    q1, q3 = np.quantile(finite, [0.25, 0.75])
    scale, reason = q3 - q1, "iqr"
    if not scale > 0:
        scale, reason = finite.std(), "std"
    if not scale > 0:
        scale, reason = 1.0, "one"
    return (values - med) / scale, {"reason": reason, "median": float(med), "scale": float(scale)}


def cand_starts(T, cut):
    right = T // STEP * STEP
    return np.arange(cut, right - W + 1, STEP, dtype=np.int64)


def window_scores(signal, starts, pool="mean"):
    """Per-window float64 direct mean (S7 s7_p1.py L1552-1559) or max. Windows containing a
    non-finite point get NaN (missing mask); they are ranked last and never selected."""
    v = np.asarray(signal, dtype=np.float64)
    out = np.empty(len(starts), dtype=np.float64)
    for j, s in enumerate(starts):
        w = v[s:s + W]
        if not np.isfinite(w).all():
            out[j] = np.nan
        else:
            out[j] = w.mean() if pool == "mean" else w.max()
    return out


def nms_order(starts, scores, tie="early", favour=None):
    """Greedy NMS over the whole list. Returns (kept indices in order, pre-NMS order).
    tie: "early" (main rule: earlier start first), "late", or "adverse" (windows in `favour`,
    i.e. event-overlapping, placed after every equal-score window). Missing windows excluded."""
    sc = np.where(np.isfinite(scores), scores, -np.inf)
    if tie == "early":
        order = np.lexsort((starts, -sc))
    elif tie == "late":
        order = np.lexsort((-starts, -sc))
    else:
        fav = np.zeros(len(starts), np.int64) if favour is None else np.asarray(favour, np.int64)
        order = np.lexsort((starts, fav, -sc))
    order = np.array([i for i in order if np.isfinite(scores[i])], dtype=np.int64)
    kept = []
    for i in order:
        s = int(starts[i])
        if all(abs(s - int(starts[j])) >= NMS for j in kept):
            kept.append(int(i))
    return kept, order


def events_of(y, cut):
    yy = np.asarray(y[cut:], bool)
    e = np.diff(np.r_[False, yy, False].astype(np.int8))
    return [(int(a) + cut, int(b) + cut) for a, b in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1))]


def segments(mask):
    mask = np.asarray(mask, bool)
    return int(mask[0]) + int(np.sum(mask[1:] & ~mask[:-1])) if len(mask) else 0


def prefix_window_scores(signal, cut):
    st = np.arange(0, cut - W + 1, STEP, dtype=np.int64)
    return window_scores(signal, st) if len(st) else np.empty(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=HERE / "pool.csv")
    ap.add_argument("--cache", type=Path, default=HERE / "in/layer_cache")
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cohort", type=Path, default=HERE / "cohort.csv")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(args.pool.open()))
    assert len(rows) == 109 and len({r["group_id"] for r in rows}) == 9, "pool"
    preinfo = preflight(rows, args.cache, args.cohort)  # stops before any label read
    if args.limit:
        rows = rows[:args.limit]

    verify, arms_out, ev_out, ledger, gates = [], [], [], [], []
    blob, index, off = bytearray(), {}, 0
    for n_done, r in enumerate(rows, 1):
        sid, g, T, cut = r["id"], r["group_id"], int(r["T"]), int(r["train_end"])
        x, y = load_series(sid)
        assert len(x) == T == len(y)
        meta = json.loads((args.cache / f"{key(sid)}.json").read_text())
        npz = args.cache / f"{key(sid)}.npz"
        npz_sha = sha(npz.read_bytes())
        with np.load(npz, allow_pickle=False) as f:
            pts = {k: f[k].astype(np.float64) for k in f.files}
        fp = meta["fingerprint"]
        enc_starts = np.arange(0, T - W + 1, STEP, dtype=np.int64)
        tim = meta["timing_seconds"]
        usable = {k: bool(tim["L12"]["parity_ok"]) if v == "L12" else bool(tim[v]["usable_ref"])
                  for k, v in USABLE_KEY.items()}
        starts = cand_starts(T, cut)
        K = math.ceil(len(starts) * 0.01)
        evs = events_of(y, cut)
        verify.append({
            "id": sid, "id_sha256": sha(sid.encode()), "group_id": g, "T": T, "train_end": cut,
            "input_sha_match": int(fp["input_sha256"] == sha(np.ascontiguousarray(x).tobytes())),
            "enc_starts_sha_match": int(fp["starts_sha256"] == sha(enc_starts.tobytes())),
            "n_views": meta["n_views"], "n_views_expected": len(enc_starts),
            "cache_sha_match": int(meta["scores_sha256"] == npz_sha),
            "l12_vs_b0_max_abs_recorded": tim["L12"]["b0_store_max_abs"],
            "l12_vs_b0_max_abs_recomputed": float(np.max(np.abs(pts["L12"] - pts["B0"]))),
            "l12_parity_ok": int(tim["L12"]["parity_ok"]),
            "legal_test_lt3": json.dumps({k: tim[k]["legal_test_lt3"] for k in ("L4", "L6", "L8", "L10", "L12", "M5")}),
            "n_cand": len(starts), "K": K, "n_events": len(evs),
            "cand_first": int(starts[0]) if len(starts) else -1,
            "cand_last": int(starts[-1]) if len(starts) else -1,
            "cand_starts_sha256": sha(starts.tobytes()),
            "fingerprint_version": fp["version"], "runner_sha256": fp["runner_sha256"],
            "weights_sha256": fp["weights_sha256"],
            "legal_test_min_recomputed": preinfo[sid]["legal_test_min_recomputed"],
            "window_mean": "direct_float64_per_window",
        })
        # ---- systems: point signals
        sig = {k: pts[k] for k in ("B0", "L4", "L6", "L8", "L10", "L12", "M5", "W6")}
        cal = {}
        z = {}
        for k in sig:
            z[k], cal[k] = robust_prefix(sig[k], cut)
        systems = {k: (sig[k], "mean") for k in sig}
        systems["B0max"] = (sig["B0"], "max")
        fusion_info = {}
        for s in SECONDS:
            ok = usable[s] and z["B0"] is not None and z[s] is not None
            for mode in ("mean", "max"):
                name = f"B0+{s}/{mode}"
                if ok:
                    fz = (z["B0"] + z[s]) / 2 if mode == "mean" else np.maximum(z["B0"], z[s])
                else:
                    fz = sig["B0"]
                systems[name] = (fz, "mean")
                fusion_info[name] = "" if ok else "fallback_B0"
        # ---- evaluate every system
        win = {}
        for name, (signal, pool) in systems.items():
            ws = window_scores(signal, starts, pool)
            win[name] = ws
            kept, order = nms_order(starts, ws)
            sel = kept[:K]
            sel_starts = starts[sel]
            ytest = y[cut:]
            # AP on test segment points (pool=max arm has no point signal of its own -> blank)
            apv = ""
            if pool == "mean" and ytest.any():
                apv = float(average_precision_score(ytest, signal[cut:]))
            pref = signal[:cut][np.isfinite(signal[:cut])]
            tau = float(np.quantile(pref, 0.99)) if len(pref) else float("nan")
            normal = ytest == 0
            fpm = (signal[cut:] > tau) & normal if math.isfinite(tau) else np.zeros(len(ytest), bool)
            hitmat = np.array([[s < b and s + W > a for (a, b) in evs] for s in sel_starts], bool).reshape(len(sel), len(evs))
            arms_out.append({
                "id": sid, "group_id": g, "system": name, "pool": pool, "K": K, "n_cand": len(starts),
                "n_events": len(evs), "hits": int(hitmat.any(0).sum()) if len(evs) else 0,
                "AP": apv, "fully_normal_selected": int((~hitmat.any(1)).sum()) if len(evs) else len(sel),
                "prefix_p99": tau, "fp_points": int(fpm.sum()), "fp_segments": segments(fpm),
                "fallback": fusion_info.get(name, ""),
                "selected": " ".join(map(str, sel_starts.tolist())),
                "usable": int(usable.get(name, True)),
            })
            kept_pos = {i: p for p, i in enumerate(kept)}
            pre_pos = {int(i): p for p, i in enumerate(order)}
            kth = kept[K - 1]
            for ei, (a, b) in enumerate(evs):
                ov = [i for i in range(len(starts)) if starts[i] < b and starts[i] + W > a]
                first_pre = min((pre_pos[i] for i in ov), default=None)
                kept_ov = sorted((kept_pos[i], i) for i in ov if i in kept_pos)
                post, fw = (kept_ov[0][0] + 1, int(kept_ov[0][1])) if kept_ov else (-1, -1)
                fav = np.array([starts[i] < b and starts[i] + W > a for i in range(len(starts))])
                tie_hits = {}
                for tie in ("late", "adverse"):
                    kt, _ = nms_order(starts, ws, tie, fav)
                    tie_hits[tie] = int(any(fav[i] for i in kt[:K]))
                ntie = int(np.sum(ws[np.isfinite(ws)] == ws[kth])) if np.isfinite(ws[kth]) else 0
                ev_out.append({
                    "hit_tie_late": tie_hits["late"], "hit_tie_adverse": tie_hits["adverse"],
                    "n_tied_with_kth": ntie, "n_missing_windows": int((~np.isfinite(ws)).sum()),
                    "id": sid, "group_id": g, "system": name, "event_id": ei + 1,
                    "event_start": a, "event_stop": b, "K": K,
                    "hit": int(0 < post <= K), "rank_before_nms": (first_pre + 1) if first_pre is not None else -1,
                    "rank_after_nms": post, "first_event_window": int(starts[fw]) if fw >= 0 else -1,
                    "first_event_score": float(ws[fw]) if fw >= 0 else "",
                    "kth_window": int(starts[kth]), "kth_score": float(ws[kth]),
                })
                # ledger for fusions: branch differences at (first event window, Kth window)
                if name.startswith("B0+") and fw >= 0 and not fusion_info[name]:
                    s2 = name[3:].split("/")[0]
                    zb = window_scores(z["B0"], starts[[fw, kth]])
                    zs = window_scores(z[s2], starts[[fw, kth]])
                    ledger.append({
                        "id": sid, "group_id": g, "system": name, "event_id": ei + 1, "K": K,
                        "post_fused": post, "event_window": int(starts[fw]), "kth_window": int(starts[kth]),
                        "delta_B0": float(zb[0] - zb[1]), "delta_second": float(zs[0] - zs[1]),
                        "delta_fused": float(ws[fw] - ws[kth]),
                    })
        # ---- gate signals (ViT-output-derived, label-free, per series x second branch)
        for s in SECONDS:
            zz = z[s]
            row = {"id": sid, "group_id": g, "second": s, "usable_ref": int(usable[s]),
                   "legal_test_lt3": tim[USABLE_KEY[s]]["legal_test_lt3"],
                   "calibration": cal[s]["reason"]}
            if zz is None:
                row.update(g2_prefix_lag1="", g3_prefix_split="", g4_legal_min=tim[USABLE_KEY[s]]["legal_min"])
            else:
                pw = prefix_window_scores(sig[s], cut)
                lag1 = float(np.corrcoef(pw[:-1], pw[1:])[0, 1]) if len(pw) > 3 and np.ptp(pw) > 0 else ""
                pre = sig[s][:cut]
                h = len(pre) // 2
                q1, q3 = np.quantile(pre, [0.25, 0.75])
                iq = (q3 - q1) if q3 > q1 else (pre.std() or 1.0)
                row.update(g2_prefix_lag1=lag1,
                           g3_prefix_split=float(abs(np.median(pre[:h]) - np.median(pre[h:])) / iq),
                           g4_legal_min=tim[USABLE_KEY[s]]["legal_min"])
            gates.append(row)
        # ---- archive window means
        for name, ws in win.items():
            b = np.ascontiguousarray(ws, dtype="<f8").tobytes()
            index[f"{sid}|{name}"] = {"offset": off, "n": len(ws), "sha256": sha(b), "cut": cut,
                                      "first": int(starts[0]), "step": STEP}
            blob += b
            off += len(b)
        print(n_done, sid, "events", len(evs), flush=True)

    def write(name, data):
        with (args.out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)

    write("verify.csv", verify)
    write("arms.csv", arms_out)
    write("events.csv", ev_out)
    write("ledger.csv", ledger)
    write("gate_signals.csv", gates)
    gz = gzip.compress(bytes(blob), mtime=0)
    (args.out / "windows.f64.gz").write_bytes(gz)
    (args.out / "windows_index.json").write_text(json.dumps(
        {"dtype": "<f8", "sha256_gz": sha(gz), "sha256_raw": sha(bytes(blob)), "records": index},
        sort_keys=True) + "\n")
    print("DONE", len(rows))


if __name__ == "__main__":
    sys.exit(main())
