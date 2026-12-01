"""Summarise the D1-D4 diagnostics (diag/*.csv.gz) into diag/summary.txt.  usage: python diag_summary.py <diag_dir>"""
import sys
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
d = Path(sys.argv[1])
out = []
d1 = pd.read_csv(d / "d1_class_ap.csv.gz")
for st in ("VAL_EV", "E1", "E2"):
    x = d1[d1.set == st]
    out.append(f"## D1 {st}: mean AP by family x arm (seed-pooled)\n" +
               x.groupby(["fam", "arm"])[["ap_all", "ap_local_weak", "ap_local_strong"]].mean().unstack("arm").round(3).to_string())
x = d1[(d1.set == "VAL_EV") & (d1.fam == "FQT")]
out.append("## D1 VAL FQT kinds point AP\n" + x.groupby(["sub", "arm"]).ap_all.mean().unstack().round(3).to_string())
x = d1[(d1.set == "VAL_EV") & (d1.fam == "WS")]
out.append("## D1 VAL WS weak local AP per seed\n" + x.groupby(["arm", "seed"]).ap_local_weak.mean().round(3).to_string())
d2 = pd.read_csv(d / "d2_geometry.csv.gz")
out.append("## D2 geometry by set\n" + d2.groupby(["set", "arm"])[["rel", "cm_frac", "cos", "rho", "jac"]].mean().round(3).to_string())
out.append("## D2 geometry by generator (VAL_N, E1)\n" +
           d2[d2.set.isin(["VAL_N", "E1"])].groupby(["set", "sub", "arm"])[["rel", "cm_frac", "rho", "jac"]].mean().round(3).to_string())
d3 = pd.read_csv(d / "d3_column_profile.csv.gz")
d3 = d3[d3.fam == "WS"].copy()
d3["b"] = pd.cut(d3.dist, [0, 16, 40, 80, 120, 160, 240, 2000])
out.append("## D3 E1-WS mean token-distance change (adapted-base) by distance from weak centre\n" +
           d3.groupby(["arm", "view_has_weak", "b"], observed=False).ddist.mean().unstack("b").round(4).to_string())
d4 = pd.read_csv(d / "d4_loss_share.csv.gz")
out.append("## D4 per-event loss / gradient (train events)\n" +
           d4.groupby(["arm", "state", "family", "cls"])[["L", "loss_share", "grad_norm", "mean_pair_near", "mean_pair_far"]].mean().round(3).to_string())
g = d4[d4.state == "init"].groupby(["arm", "family"]).grad_norm.sum()
out.append("## D4 share of summed per-event gradient norm at init\n" + (g / g.groupby("arm").transform("sum")).round(3).to_string())
(d / "summary.txt").write_text("\n\n".join(out) + "\n")
print("\n\n".join(out))
