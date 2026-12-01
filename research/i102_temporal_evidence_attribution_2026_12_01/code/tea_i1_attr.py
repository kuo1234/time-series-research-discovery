"""tea_i1_attr.py -- I1 decomposition (PROTOCOL_I1.md):  s(c,c) - s(c-,c-) = REND + Q + R + I.

usage: python tea_i1_attr.py <phase1_factorial_dir> <i1_factorial_dir> <p1_meta_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tea_attr import COVER, partner, region_masks, spans, stitch, to_time
from tea_summary import summarise

ARMS = ("LMP_OEWK", "LMP_M0", "BASE_P")
REGS = ("H1", "H2", "H3", "HALO", "FAR", "WEAK")


def main():
    fdir, idir, mdir, out = (Path(x) for x in sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(idir.glob("*.npz")):
        base = f.stem
        Z1, Z0 = np.load(f), np.load(fdir / f"{base}.npz")
        meta = json.loads((mdir / f"{base}.json").read_text())
        for arm in ARMS:
            n0 = stitch(Z0[f"self|OEWK|{arm}|N0"].astype(float))
            q1, q3 = np.quantile(n0, [0.25, 0.75])
            iqr = q3 - q1
            for c in meta:
                if c.split("|")[0] not in ("S", "WS"):
                    continue
                p = partner(c)
                v = {"cc": Z0[f"self|OEWK|{arm}|{c}"], "pp": Z0[f"self|OEWK|{arm}|{p}"],
                     "tt": Z1[f"i1self|{arm}|{c}"], "ct": Z1[f"i1xq|{arm}|{c}"], "tc": Z1[f"i1xr|{arm}|{c}"]}
                v = {k: x.astype(float) / iqr for k, x in v.items()}
                s = {k: stitch(x) for k, x in v.items()}
                comp = {"orig": s["cc"] - s["pp"], "REND": s["tt"] - s["pp"], "evt": s["cc"] - s["tt"],
                        "Q": s["ct"] - s["tt"], "R": s["tc"] - s["tt"]}
                comp["I"] = comp["evt"] - comp["Q"] - comp["R"]
                masks, E = region_masks(meta[c]["labels"])
                ident = dict(base=base, cond=c, kind=c.split("|")[0], strong=c.split("|")[-2], pos=c.split("|")[-1],
                             arm=arm)

                def put(an, reg, q, val):
                    rows.append(dict(**ident, analysis=an, region=reg, quantity=q, value=float(val)))

                for reg in REGS:
                    m = masks[reg]
                    if m.any():
                        for k, x in comp.items():
                            put("I1", reg, k, x[m].mean())
                # B2': renderer-held within-time DiD (c vs c~)
                con = {}
                for k in ("cc", "tt"):
                    vt = to_time(v[k])
                    with np.errstate(all="ignore"):
                        con[k] = (np.nanmean(np.where(E[:, None] & COVER, vt, np.nan), 0)
                                  - np.nanmean(np.where(~E[:, None] & COVER, vt, np.nan), 0))
                did = con["cc"] - con["tt"]
                for reg in ("H1", "H2", "H3", "HALO", "WEAK"):
                    m = masks[reg] & np.isfinite(did)
                    if m.any():
                        put("B2i", reg, "DiD", did[m].mean())
                # weak event: peak and local contrast under each query/reference combination
                if c.startswith("WS"):
                    (a, b), = spans(meta[c]["labels"], "weak")
                    ring = np.zeros(1440, bool)
                    ring[max(0, a - 64):a - 16] = True
                    ring[b + 16:b + 64] = True
                    for k in ("cc", "pp", "tt", "ct", "tc"):
                        pk = s[k][max(0, a - 8):b + 8].max()
                        put("Ew", "WEAK", f"peak_{k}", pk)
                        put("Ew", "WEAK", f"contrast_{k}", pk - np.median(s[k][ring]))
    df = pd.DataFrame(rows)
    df.to_csv(out / "i1_rows.csv.gz", index=False)
    summarise(df, ["arm", "analysis", "quantity", "region"]).to_csv(out / "i1_summary.csv", index=False)
    summarise(df, ["arm", "analysis", "quantity", "region", "strong"]).to_csv(out / "i1_summary_by_strong.csv",
                                                                              index=False)
    summarise(df[df.kind == "WS"], ["arm", "analysis", "quantity", "region", "pos"]).to_csv(
        out / "i1_summary_ws_pos.csv", index=False)
    print(len(df), "rows")


if __name__ == "__main__":
    main()
