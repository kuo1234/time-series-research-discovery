"""S3_MAIN exploration 3 (post-hoc, exposed): view x time decomposition of LMP.
S_v(c) = b_v + e_v(c);  context evidence attributed by minimum cover over the views covering t (group testing),
local evidence = stitched column excess."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
import s3_eval as E
from explore1 import TailCal, UnionCal

STARTS, T, WIN = E.STARTS, E.T, E.WIN


def decompose(V, q=0.5):
    b = np.quantile(V, q, axis=1)                 # view baseline
    e = V - b[:, None]                            # column excess
    M = E.view_matrix(np.repeat(b[:, None], WIN, 1))
    ctx_min = np.nanmin(M, 0)
    ctx_mean = np.nanmean(M, 0)
    loc = E.stitch(e)
    return ctx_min, ctx_mean, loc


def gt_lmp(q=0.5, which="min"):
    def f(it):
        cmin, cmean, loc = decompose(it["lmp_views"], q)
        return (cmin if which == "min" else cmean) + loc
    return f


def loc_only(q=0.5):
    return lambda it: decompose(it["lmp_views"], q)[2]


def ctx_only(q=0.5):
    return lambda it: decompose(it["lmp_views"], q)[0]


M = {k: E.BASELINES[k] for k in ("BASE_LMP", "NUM_knn1_m4", "ZFUSE_NUM")}
M.update(E.stage2_methods())
for q in (0.25, 0.5):
    M[f"GT_LMP_q{q}"] = E.Fn(f"GT_LMP_q{q}", gt_lmp(q))
    M[f"CTXMIN_q{q}"] = E.Fn(f"CTXMIN_q{q}", ctx_only(q))
    M[f"LOC_q{q}"] = E.Fn(f"LOC_q{q}", loc_only(q))
M["MEANDECOMP_q0.5"] = E.Fn("MEANDECOMP_q0.5", gt_lmp(0.5, "mean"))   # == BASE_LMP up to stitch identity (sanity)
M["UNION_GT_NUM"] = UnionCal("UNION_GT_NUM", {"gt": gt_lmp(0.25), "num": lambda it: it["num"]})
M["UNION_LMP_NUM"] = UnionCal("UNION_LMP_NUM", {"lmp": lambda it: it["lmp"], "num": lambda it: it["num"]})

if __name__ == "__main__":
    ds = sys.argv[1]
    items, labels = E.load_dev6() if ds == "dev6" else E.load_cache(ds)
    df, _ = E.outer_lobo(items, labels, M)
    df.to_csv(Path(__file__).resolve().parent / f"explore3_{ds}.csv.gz", index=False)
    s = E.summary(df, methods=list(M))
    for g in ("WS", "S", "W", "BEN_LVL", "BEN_AMP", "N0"):
        print("==", g)
        print(E.fmt(s, g))
