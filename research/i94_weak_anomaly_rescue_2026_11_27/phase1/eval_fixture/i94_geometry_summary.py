"""Summarise geometry_dev.csv (encode-free, 30 DEV bases; render-based pixel counts on the first 6) into geometry_summary.csv."""
import sys, pandas as pd, numpy as np
df = pd.read_csv(sys.argv[1])
W = ["SPIKE4_a0.4", "BUMP16_a0.5", "SHIFT32_a0.4", "VAR64_a0.06"]
S = ["SPIKE4_a0.8", "SPIKE4_a5", "BUMP64_a3", "BUMP64_a0.8", "SHIFT128_a3", "SHIFT128_a1", "SHIFT64_a1", "SHIFT128_a8", "BUMP128_a8", "BUMP64_a8"]
w0 = df[(df.strong == "NONE") & (df.norm == "OWN") & df.weak.isin(W)].groupby("weak").weak_px.median().rename("weak_px_Wonly")
rows = []
for w in W:
    for s in S:
        d = df[(df.weak == w) & (df.strong == s)]
        if d.empty: continue
        g = lambda n, c: d[d.norm == n][c].median()
        rows.append({"weak": w, "strong": s, "kappa_med": g("OWN", "kappa"), "weak_px_Wonly": w0[w],
                     "weak_px_OWN": g("OWN", "weak_px"), "weak_px_D1": g("D1_SAFE", "weak_px"), "weak_px_FULLFIX": g("FULLFIX", "weak_px"),
                     "weak_px_changed_OWN": g("OWN", "weak_px_changed"), "weak_px_changed_FULLFIX": g("FULLFIX", "weak_px_changed"),
                     "strong_crop_D1": d[d.norm == "D1_SAFE"].strong_crop_frac.mean(), "strong_crop_FULLFIX": d[d.norm == "FULLFIX"].strong_crop_frac.mean(),
                     "strong_px_OWN": g("OWN", "strong_px"), "strong_px_D1": g("D1_SAFE", "strong_px"), "strong_px_FULLFIX": g("FULLFIX", "strong_px")})
out = pd.DataFrame(rows); out.to_csv(sys.argv[2], index=False)
print(out[out.weak == "SPIKE4_a0.4"].round(1).to_string())
print(out[out.weak == "BUMP16_a0.5"][["strong","kappa_med","weak_px_Wonly","weak_px_OWN","weak_px_D1","weak_px_FULLFIX"]].round(1).to_string())
