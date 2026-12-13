"""S3_MAIN exploration 5 (post-hoc, exposed): channel-appropriate normalisation.
context channel (LMP or GT_LMP): raw scale, pooled normal tail calibration (no per-series z: avoids halo-inflated MAD)
local channel (NUM): per-series robust-z, then pooled normal tail calibration (cross-family comparability)
fusion on calibrated surprise u = -log10 p: max (sparse), Stouffer on probit (dense), omnibus = max of both calibrated."""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
import s3_eval as E
from explore1 import TailCal
from explore3 import gt_lmp

rz = E.robust_z


def u2z(u):
    p = np.clip(10.0 ** (-u), 1e-300, 1.0)
    return norm.isf(p)


class ChanFuse(E.Method):
    def __init__(self, name, ctx_fn, loc_fn, mode):
        self.name, self.ctx_fn, self.loc_fn, self.mode = name, ctx_fn, loc_fn, mode

    def fit(self, normal):
        st = {"c": TailCal([self.ctx_fn(x) for x in normal]), "l": TailCal([self.loc_fn(x) for x in normal])}
        U = [(st["c"](self.ctx_fn(x)), st["l"](self.loc_fn(x))) for x in normal]
        st["dense"] = TailCal([(u2z(a) + u2z(b)) / np.sqrt(2) for a, b in U])
        st["sparse"] = TailCal([np.maximum(a, b) for a, b in U])
        return st

    def score(self, it, st):
        a, b = st["c"](self.ctx_fn(it)), st["l"](self.loc_fn(it))
        if self.mode == "ctx":
            return a
        if self.mode == "loc":
            return b
        d = st["dense"]((u2z(a) + u2z(b)) / np.sqrt(2))
        s = st["sparse"](np.maximum(a, b))
        return {"max": s, "dense": d, "omni": np.maximum(d, s)}[self.mode]


LMP = lambda it: it["lmp"]
GT = gt_lmp(0.25)
NUMZ = lambda it: rz(it["num"])
M = {k: E.BASELINES[k] for k in ("BASE_LMP", "NUM_knn1_m4", "ZFUSE_NUM")}
M.update(E.stage2_methods())
for cname, cf in (("LMP", LMP), ("GT", GT)):
    for mode in ("max", "dense", "omni"):
        n = f"CF_{cname}_NUMZ_{mode}"
        M[n] = ChanFuse(n, cf, NUMZ, mode)
M["CF_NUMZ_only"] = ChanFuse("CF_NUMZ_only", GT, NUMZ, "loc")

if __name__ == "__main__":
    ds = sys.argv[1]
    items, labels = E.load_dev6() if ds == "dev6" else E.load_cache(ds)
    df, _ = E.outer_lobo(items, labels, M)
    df.to_csv(Path(__file__).resolve().parent / f"explore5_{ds}.csv.gz", index=False)
    s = E.summary(df, methods=list(M))
    for g in ("WS", "S", "W", "BEN_LVL", "BEN_AMP", "N0"):
        print("==", g)
        print(E.fmt(s, g))
    for g in ("SCOPE|BUMP16_a0.5", "SCOPE|VAR64_a0.06", "SCOPE|FREQ96_a0.1"):
        if (s.group == g).any():
            print("==", g)
            print(E.fmt(s, g, cols=("weak_local_ap", "weak_recall_1pct", "far_point_1pct", "fa_ep_per_1k_1pct")))
