"""Halo vs interior profile of stitched LMP and per-view structure around strong events (CONF2 + DEV6, exposed)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
import s3_eval as E

np.set_printoptions(precision=2, suppress=True, linewidth=180)
ds = sys.argv[1]
items, labels = E.load_dev6() if ds == "dev6" else E.load_cache(ds)
bases = E.bases_of(items)
bins = [(-240, -121), (-120, -61), (-60, -33), (-32, -9), (-8, -1), ("in", 0), (1, 8), (9, 32), (33, 60), (61, 120), (121, 240)]
for stype in ("SPIKE4_a5", "SHIFT128_a3"):
    prof = {str(b): [] for b in bins}
    for b in bases:
        n0 = np.concatenate([items[(b, c)]["lmp"] for c in ("N0", "N1")])
        q99 = np.quantile(n0, .99)
        med = np.median(n0)
        for pos in ("SAME", "NEAR", "FAR"):
            k = (b, f"S|{stype}|{pos}")
            if k not in items:
                continue
            ev = [e for e in labels[k]["events"] if e["cls"] == "strong"][0]
            a, e_ = ev["start"], ev["end"]
            s = (items[k]["lmp"] - med) / (q99 - med)   # 1.0 == normal q99
            t = np.arange(E.T)
            d = np.where(t < a, t - a, np.where(t >= e_, t - (e_ - 1), 0))
            for bb in bins:
                if bb[0] == "in":
                    sel = (t >= a) & (t < e_)
                    if stype.startswith("SHIFT"):
                        c = (a + e_) // 2
                        sel = (t >= c - 32) & (t < c + 32)
                else:
                    sel = (d >= bb[0]) & (d <= bb[1]) & ((t < a) | (t >= e_))
                if sel.any():
                    prof[str(bb)].append(np.mean(s[sel]))
    print(ds, stype, "stitched LMP in units of (normal q99 - median):")
    for bb in bins:
        v = np.array(prof[str(bb)])
        print(f"  {str(bb):>12}: mean {v.mean():6.2f}  p10 {np.quantile(v, .1):6.2f}  p90 {np.quantile(v, .9):6.2f}  n={len(v)}")
