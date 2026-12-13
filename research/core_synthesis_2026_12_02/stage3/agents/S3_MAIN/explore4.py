"""S3_MAIN exploration 4 (post-hoc, exposed): omnibus (dense+sparse) evidence fusion.
Per-channel per-series standardization (robust-z or one-sided empirical null), then
  dense  = Stouffer mean  (z1+z2)/sqrt(2)
  sparse = max(z1, z2)
both mapped to normal-calibrated tail surprise (pooled other-base N0/N1), omnibus = max of the two."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
import s3_eval as E
from explore1 import TailCal
from explore2 import enull
from explore3 import gt_lmp

rz = E.robust_z


class Omni(E.Method):
    def __init__(self, name, lmp_fn, norm, mode="omni"):
        self.name, self.lmp_fn, self.norm, self.mode = name, lmp_fn, norm, mode

    def _z(self, it):
        return self.norm(self.lmp_fn(it)), self.norm(it["num"])

    def fit(self, normal):
        Z = [self._z(x) for x in normal]
        return {"dense": TailCal([(a + b) / np.sqrt(2) for a, b in Z]),
                "sparse": TailCal([np.maximum(a, b) for a, b in Z])}

    def score(self, it, st):
        a, b = self._z(it)
        d = st["dense"]((a + b) / np.sqrt(2))
        s = st["sparse"](np.maximum(a, b))
        return {"omni": np.maximum(d, s), "dense": d, "sparse": s}[self.mode]


LMP = lambda it: it["lmp"]
GT = gt_lmp(0.25)
M = {k: E.BASELINES[k] for k in ("BASE_LMP", "ZFUSE_NUM")}
M.update(E.stage2_methods())
for lname, lf in (("LMP", LMP), ("GT", GT)):
    for nname, nf in (("RZ", rz), ("EN", enull)):
        for mode in ("omni", "dense", "sparse"):
            n = f"{mode.upper()}_{nname}_{lname}"
            M[n] = Omni(n, lf, nf, mode)

if __name__ == "__main__":
    ds = sys.argv[1]
    items, labels = E.load_dev6() if ds == "dev6" else E.load_cache(ds)
    df, _ = E.outer_lobo(items, labels, M)
    df.to_csv(Path(__file__).resolve().parent / f"explore4_{ds}.csv.gz", index=False)
    s = E.summary(df, methods=list(M))
    for g in ("WS", "S", "W", "BEN_LVL", "BEN_AMP", "N0"):
        print("==", g)
        print(E.fmt(s, g))
