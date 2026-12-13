"""Matched-FP (label-aware DIAGNOSTIC) comparison of Stage 3 candidates and controls on exposed DEV6/CONF2.
Per (method, base): threshold set so that the pooled point FAR outside +-8 of events over the base's S+WS conditions
equals the target; also an episode-matched variant.  Not a legal operating point."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
import s3_eval as E
import s3_method as SM
from ea_ablate import SharpOnly, zfuse3

M = {k: E.BASELINES[k] for k in ("BASE_LMP", "ZFUSE_NUM")}
M.update(E.stage2_methods())
M["SHARP_ONLY_NL"] = SharpOnly("SHARP_ONLY_NL")
M["ZFUSE3"] = E.Fn("ZFUSE3", zfuse3)
M["OAEF_GT_omni"] = SM.OAEF("OAEF_GT_omni", attribution="gt", fusion="omni")
M["OAEF_GT_dense"] = SM.OAEF("OAEF_GT_dense", attribution="gt", fusion="dense")
M["OAEF_ST_omni"] = SM.OAEF("OAEF_ST_omni", attribution="stitch", fusion="omni")

if __name__ == "__main__":
    ds = sys.argv[1]
    items, labels = E.load_dev6() if ds == "dev6" else E.load_cache(ds)
    df, _, kept = E.outer_lobo(items, labels, M, keep_scores=True)
    out = []
    for tgt in (0.005, 0.01, 0.02):
        r = E.matched_fp(kept, labels, list(M), lambda c: c.startswith(("S|", "WS|")), tgt, match="point")
        r["target"] = f"pointFAR={tgt}"
        out.append(r)
    for tgt in (0.25, 0.5):
        r = E.matched_fp(kept, labels, list(M), lambda c: c.startswith(("S|", "WS|")), tgt, match="episodes")
        r["target"] = f"ep/1k={tgt}"
        out.append(r)
    R = pd.concat(out)
    R.to_csv(Path(__file__).resolve().parent / f"mfp_candidates_{ds}.csv.gz", index=False)
    cols = ["weak_local_ap", "weak_recall_1pct", "strong_coverage_1pct", "shift128_inner64_coverage_1pct",
            "far_point_1pct", "fa_ep_per_1k_1pct"]
    for tgt, sub in R.groupby("target"):
        ws = sub[sub.group == "WS"].groupby(["base", "method"])[cols].mean().groupby("method").mean()
        print("== WS matched", tgt)
        print(ws.loc[[m for m in M if m in ws.index]].round(3).to_string())
