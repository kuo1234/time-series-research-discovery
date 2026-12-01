"""tea_eval.py -- Phase 2 operating-point evaluation (exploratory) on the 6 P1 bases x 24 conditions.

usage: python tea_eval.py <factorial_dir> <p1_meta_dir> <numeric_scores_dir> <out_dir>
Methods (all label-free scores; thresholds = LOBO pooled N0/N1 of the other 5 bases, same method, strict '>'):
  LMP        original ViT4TS LMP/OEWK (== SA BASE_LMP)        M0      LMP with median memory (== SA M0_LMP)
  TILE       TILE_P                                            ZFUSE   0.5 rz(LMP) + 0.5 rz(TILE)
  LMP_DIFF1  0.5 rz(LMP) + 0.5 rz(NUM_diff1) (#99 numeric fusion control)
  OVL_MED / OVL_MIN   median / min over covering views of the LMP per-window vectors (readout controls, not new)
  CWD        cross-window context deconvolution (tea_ctx), beta/kernel fitted on the other 5 bases, unlabeled
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import tea_ctx as cx
from tea_attr import to_time
from tea_core import I96_CODE  # noqa: F401  (puts vendor_i94 on sys.path)
import i94_eval as ev  # noqa: E402

FARS = (0.01, 0.02)


def ovl(v, how):
    vt = to_time(v)
    return np.nanmedian(vt, 0) if how == "med" else np.nanmin(vt, 0)


def base_scores(fz, numz, conds):
    out, raw = {}, {}
    for c in conds:
        v = fz[f"self|OEWK|LMP_OEWK|{c}"].astype(float)
        lmp = cx.stitch(v)
        tile = cx.stitch(fz[f"self|OEWK|TILE_P|{c}"].astype(float))
        rz = cx.robust_z
        d = dict(LMP=lmp, M0=cx.stitch(fz[f"self|OEWK|LMP_M0|{c}"].astype(float)), TILE=tile,
                 ZFUSE=0.5 * (rz(lmp) + rz(tile)), LMP_DIFF1=0.5 * (rz(lmp) + rz(numz[f"NUM_diff1|{c}"])),
                 OVL_MED=ovl(v, "med"), OVL_MIN=ovl(v, "min"))
        med = np.median(lmp)
        mad = np.median(np.abs(lmp - med)) * 1.4826
        raw[c] = ((v - med) / mad, cx.hot_of(tile))
        out[c] = d
    return out, raw


def main():
    fdir, mdir, ndir, out = (Path(x) for x in sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in fdir.glob("*.npz") if ".pending" not in p.name)
    meta = {n: json.loads((mdir / f"{n}.json").read_text()) for n in names}
    S, RAW = {}, {}
    for n in names:
        S[n], RAW[n] = base_scores(np.load(fdir / f"{n}.npz"), np.load(ndir / f"{n}.npz"), list(meta[n]))
    fits = {}
    for n in names:
        train = [RAW[m][c] for m in names if m != n for c in meta[m]]
        p = cx.fit(train)
        fits[n] = p
        for c in meta[n]:
            S[n][c]["CWD"] = cx.corrected(*RAW[n][c], p)
        print(n, p, flush=True)
    methods = list(next(iter(S[names[0]].values())).keys())
    rows = []
    for n in names:
        for mth in methods:
            calib = [S[m][c][mth] for m in names if m != n for c in ("N0", "N1")]
            thr = {f: ev.calibrate_threshold(calib, f)["tau"] for f in FARS}
            for c in meta[n]:
                r = ev.evaluate(S[n][c][mth], meta[n][c]["labels"], thresholds=thr, compute_vus=True)
                r["series_kind"] = r.pop("kind")
                rows.append(dict(base=n, cond=c, kind=c.split("|")[0], method=mth, **r))
    pd.DataFrame(rows).to_csv(out / "eval.csv.gz", index=False)
    (out / "cwd_fits.json").write_text(json.dumps(fits, indent=1))
    np.savez_compressed(out / "scores.npz", **{f"{m}|{n}|{c}": S[n][c][m] for n in names for c in meta[n] for m in methods})


if __name__ == "__main__":
    main()
