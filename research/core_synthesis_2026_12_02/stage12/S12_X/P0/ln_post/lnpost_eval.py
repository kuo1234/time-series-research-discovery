#!/usr/bin/env python3
"""Evaluate ln_post arms (lab points) with the p0_analyze rules. CPU, lab only.

Writes ln_post/out/eval.csv (per series x arm: hit, rank_after_nms, K) and
ln_post/out/xmachine.csv (lab N12 vs S7 B0 store, lab X6 vs kuo LAYER L6: max |diff|,
reported only; never mixed in comparisons).
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import p0_analyze as P  # noqa: E402

ARMS = ["N12", "X12", "LN6", "X6", "cos-N12", "cos-X12", "cos-LN6", "cos-X6"]


def main():
    rows = list(csv.DictReader((HERE / "sample.csv").open()))
    out, xm = [], []
    for r in rows:
        sid, T, cut = r["id"], int(r["T"]), int(r["train_end"])
        meta = json.loads((HERE / "out/pts" / f"{P.key(sid)}.json").read_text())
        assert meta["ln12_identical"] and meta["ln12_vs_native_max_abs"] == 0.0, sid
        with np.load(HERE / "out/pts" / f"{P.key(sid)}.npz") as f:
            pts = {k: f[k].astype(np.float64) for k in f.files}
        with np.load(HERE.parent / "in/layer_cache" / f"{P.key(sid)}.npz") as f:
            kuo = {k: f[k].astype(np.float64) for k in ("B0", "L6")}
        xm.append({"id": sid, "lab_N12_vs_kuo_B0": float(np.max(np.abs(pts["N12"] - kuo["B0"]))),
                   "lab_X6_vs_kuo_L6": float(np.max(np.abs(pts["X6"] - kuo["L6"])))})
        _, y = P.load_series(sid)
        starts = P.cand_starts(T, cut)
        K = math.ceil(len(starts) * 0.01)
        (a, b), = P.events_of(y, cut)
        for arm in ARMS + ["N12max"]:
            sig = pts["N12"] if arm == "N12max" else pts[arm]
            ws = P.window_scores(sig, starts, "max" if arm == "N12max" else "mean")
            kept, _ = P.nms_order(starts, ws)
            post = next((p + 1 for p, i in enumerate(kept) if starts[i] < b and starts[i] + P.W > a), -1)
            out.append({"id": sid, "group_id": r["group_id"], "arm": arm, "K": K, "rank_after_nms": post,
                        "hit": int(0 < post <= K), "legal_min": meta["legal_min"].get(arm.replace("N12max", "N12"), "")})
    for name, data in (("eval.csv", out), ("xmachine.csv", xm)):
        with (HERE / "out" / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    print("ok", len(rows))


if __name__ == "__main__":
    main()
