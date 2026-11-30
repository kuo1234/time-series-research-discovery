"""Independent REAL run (exposed Yahoo A3/A4 + NAB, 245 series of #96 Stage C).
usage: python run_real.py <vendor_dir> <real_dir> <out_csv>
Labels: anomalies.csv events [a,b] (timestamps, inclusive) -> points of the scored prefix [0,Tc) whose timestamp lies in [a,b].
Branches are computed on the whole series and cropped to Tc (PR #99 main contract); a prefix-local variant is also scored."""
import ast
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import indep as ip  # noqa: E402

BR = ("HAAR", "DIL", "FIR", "RICKER", "MORLET_E", "HAAR_E", "DIFF1")


def one(args):
    vendor, real, name, info, events = args
    sys.path.insert(0, vendor)
    import i94_eval as ev
    tag = info["dir"].strip("/").replace("/", "__")
    fr = pd.read_csv(Path(real) / "raw" / tag / f"{name}.csv")
    assert len(fr) == info["T"]
    Tc = info["Tc"]
    x = fr.value.to_numpy(float)
    ts = fr.timestamp.to_numpy()[:Tc]
    masks = []
    for a, b in events:
        m = (ts >= a) & (ts <= b)
        if m.any():
            masks.append(m)
    if not masks:
        return []
    y = np.any(masks, 0)
    buf = np.zeros(Tc, bool)
    for m in masks:
        idx = np.flatnonzero(m)
        buf[max(0, idx.min() - 16):idx.max() + 17] = True
    z = np.load(Path(real) / "scores" / f"{name}.npz")
    lmp, p = z["BASE_LMP"][:Tc], z["BASE_P"][:Tc]
    assert len(lmp) == Tc
    S = {"BASE_LMP": lmp, "BASE_P": p}
    full = ip.branch_scores(x)
    pre = ip.branch_scores(x[:Tc]) if Tc < len(x) else full
    for k in BR:
        S[k] = full[k][:Tc]
        S[f"LMP_{k}"] = ip.fuse(lmp, S[k])
        S[f"LMP_{k}_PFX"] = ip.fuse(lmp, pre[k][:Tc])
    rows = []
    for arm, s in S.items():
        r = dict(series=name, bench=info["bench"], arm=arm, n_pos=int(y.sum()), n_ev=len(masks),
                 ap=ev.ap_tieaware(y, s), vus=ev.vus_pr(y.astype(int), s, 16))
        for nm, (lo, hi) in {"short": (1, 4), "long": (65, 10 ** 9)}.items():
            bk = [m for m in masks if lo <= m.sum() <= hi]
            if bk:
                pos = np.any(bk, 0)
                take = pos | ~buf
                r[f"ap_{nm}"] = ev.ap_tieaware(pos[take], s[take])
        rows.append(r)
    return rows


def main():
    vendor, real, out = sys.argv[1:4]
    rs = json.loads((Path(real) / "stageC_series.json").read_text())
    labs = {}
    for name, info in rs.items():
        tag = info["dir"].strip("/").replace("/", "__")
        if tag not in labs:
            f = pd.read_csv(Path(real) / "raw" / tag / "anomalies.csv")
            assert not f.signal.duplicated().any()
            labs[tag] = dict(zip(f.signal, f.events.map(ast.literal_eval)))
    jobs = [(vendor, real, n, info, labs[info["dir"].strip("/").replace("/", "__")][n]) for n, info in sorted(rs.items())]
    with mp.get_context("spawn").Pool(12) as pool:
        rows = [r for rr in pool.imap_unordered(one, jobs) for r in rr]
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False, compression="gzip")
    print(df.shape, df.series.nunique())


if __name__ == "__main__":
    main()
