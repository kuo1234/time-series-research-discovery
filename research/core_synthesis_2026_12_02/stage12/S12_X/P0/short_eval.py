#!/usr/bin/env python3
"""Evaluate SHORT's re-rendered branches (G120 = W120/S30, G60 = W60/S15; extra encodes) with the
p0_analyze rules, as the visual-cost control. CPU, lab. Inputs: in/short_points/<key>/{G120,G60}.npz
(copied read-only from kuo ~/short_gpu_20261217/points), in/layer_cache (B0). Writes out/short_events.csv.
Non-finite points (uncovered) make the branch unusable for that series -> fusion falls back to B0.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p0_analyze as P  # noqa: E402


def main():
    rows = list(csv.DictReader((HERE / "pool.csv").open()))
    out = []
    for r in rows:
        sid, T, cut = r["id"], int(r["T"]), int(r["train_end"])
        k = P.key(sid)
        with np.load(HERE / "in/layer_cache" / f"{k}.npz") as f:
            b0 = f["B0"].astype(np.float64)
        _, y = P.load_series(sid)
        starts = P.cand_starts(T, cut)
        K = math.ceil(len(starts) * 0.01)
        (a, b), = P.events_of(y, cut)
        zb, _ = P.robust_prefix(b0, cut)
        for g in ("G120", "G60"):
            p = HERE / "in/short_points" / k / f"{g}.npz"
            with np.load(p, allow_pickle=False) as f:
                pts = f["points"].astype(np.float64)
                meta = json.loads(str(f["meta_json"].item()))
            ok = bool(meta.get("usable_ref")) and np.isfinite(pts[cut:]).all()
            zg = P.robust_prefix(pts, cut)[0] if ok and np.isfinite(pts[:cut]).any() else None
            systems = {g: pts if ok else None,
                       f"B0+{g}/mean": (zb + zg) / 2 if (ok and zg is not None and zb is not None) else b0,
                       f"B0+{g}/max": np.maximum(zb, zg) if (ok and zg is not None and zb is not None) else b0}
            for name, sig in systems.items():
                if sig is None:
                    out.append({"id": sid, "group_id": r["group_id"], "system": name, "K": K,
                                "rank_after_nms": -1, "hit": 0, "usable": 0, "n_views": meta.get("n_views", 0)})
                    continue
                ws = P.window_scores(sig, starts)
                kept, _ = P.nms_order(starts, ws)
                post = next((q + 1 for q, i in enumerate(kept) if starts[i] < b and starts[i] + P.W > a), -1)
                out.append({"id": sid, "group_id": r["group_id"], "system": name, "K": K, "rank_after_nms": post,
                            "hit": int(0 < post <= K), "usable": int(ok), "n_views": meta.get("n_views", 0)})
    with (HERE / "out/short_events.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print("ok", len(out))


if __name__ == "__main__":
    main()
