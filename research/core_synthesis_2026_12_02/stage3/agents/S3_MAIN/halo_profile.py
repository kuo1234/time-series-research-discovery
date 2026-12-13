"""Exceedance rate at the legal outer-LOBO 1% threshold vs distance from the strong event (S-only conditions),
for BASE_LMP, the min-cover readout alone (GT ctx), stitched ctx with explaining-away, the full candidates and the
numeric-only control.  Post-hoc, exposed DEV6/CONF2.  Tests the prediction: halo reach ~W (240) for the stitch
average, ~stride (60) for minimum-cover attribution, ~0 outside explained events."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
import s3_eval as E
import s3_method as SM
from ea_ablate import SharpOnly

BINS = [(9, 16), (17, 32), (33, 60), (61, 120), (121, 240), (241, 2000)]
M = {"BASE_LMP": E.BASELINES["BASE_LMP"],
     "GT_ctx_only": SM.OAEF("GT_ctx_only", attribution="gt", sharp=(), explain=False, fusion="ctx"),
     "ST_EA_ctx": SM.OAEF("ST_EA_ctx", attribution="stitch", fusion="ctx"),
     "GT_EA_ctx": SM.OAEF("GT_EA_ctx", attribution="gt", fusion="ctx"),
     "OAEF_GT_omni": SM.OAEF("OAEF_GT_omni"),
     "OAEF_GT_dense": SM.OAEF("OAEF_GT_dense", fusion="dense"),
     "SHARP_ONLY_NL": SharpOnly("SHARP_ONLY_NL")}

if __name__ == "__main__":
    ds = sys.argv[1]
    items, labels = E.load_dev6() if ds == "dev6" else E.load_cache(ds)
    sel = {k: v for k, v in items.items() if k[1] in ("N0", "N1") or k[1].startswith("S|")}
    df, taus, kept = E.outer_lobo(sel, {k: labels[k] for k in sel}, M, keep_scores=True)
    tau = {(r.held, r.method): r.tau for r in taus.itertuples()}
    rows = []
    for (b, c, m), s in kept.items():
        if not c.startswith("S|"):
            continue
        ev = [e for e in labels[(b, c)]["events"] if e["cls"] == "strong"][0]
        a, e_ = int(ev["start"]), int(ev["end"])
        t = np.arange(E.T)
        d = np.where(t < a, a - t, np.where(t >= e_, t - (e_ - 1), 0))
        alarm = s > tau[(b, m)]
        for lo, hi in BINS:
            mk = (d >= lo) & (d <= hi)
            if mk.any():
                rows.append({"base": b, "cond": c, "stype": c.split("|")[1], "method": m, "bin": f"{lo}-{hi}",
                             "rate": float(alarm[mk].mean())})
    R = pd.DataFrame(rows)
    R.to_csv(Path(__file__).resolve().parent / f"halo_profile_{ds}.csv", index=False)
    T_ = R.groupby(["stype", "method", "bin"]).rate.mean().unstack("bin")[[f"{lo}-{hi}" for lo, hi in BINS]]
    print(T_.round(3).to_string())
