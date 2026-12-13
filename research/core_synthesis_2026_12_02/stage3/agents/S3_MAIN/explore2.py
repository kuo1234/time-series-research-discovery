"""S3_MAIN exploration 2 (post-hoc, exposed DEV6/CONF2): one-sided 'empirical-null' per-series standardization
vs per-series robust-z, crossed with mean / max fusion."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
import s3_eval as E


def enull(s, lo=0.05, mid=0.30):
    """one-sided null fit: location = q_mid, scale from the lower tail (q_mid - q_lo); anomalies only raise scores,
    so the lower tail is (approximately) uncontaminated.  Normalised so a Gaussian gives unit scale."""
    from scipy.stats import norm
    s = np.asarray(s, float)
    qm, ql = np.quantile(s, [mid, lo])
    k = norm.ppf(mid) - norm.ppf(lo)
    sc = (qm - ql) / k
    if sc <= 1e-12:
        sc = np.std(s) + 1e-12
    return (s - qm) / sc - norm.ppf(mid)     # so the fitted null has median 0


def rz(s):
    return E.robust_z(s)


def make(norm_fn, agg):
    def f(it):
        a, b = norm_fn(it["lmp"]), norm_fn(it["num"])
        return 0.5 * (a + b) if agg == "mean" else np.maximum(a, b)
    return f


M = {**E.BASELINES}
M["ZFUSE_NUM"] = E.BASELINES["ZFUSE_NUM"]
M["RZ_MAX"] = E.Fn("RZ_MAX", make(rz, "max"))
M["EN_MEAN"] = E.Fn("EN_MEAN", make(enull, "mean"))
M["EN_MAX"] = E.Fn("EN_MAX", make(enull, "max"))
M["EN_LMP"] = E.Fn("EN_LMP", lambda it: enull(it["lmp"]))
M["EN_NUM"] = E.Fn("EN_NUM", lambda it: enull(it["num"]))
M["RZ_LMP"] = E.Fn("RZ_LMP", lambda it: rz(it["lmp"]))
M["RZ_NUM"] = E.Fn("RZ_NUM", lambda it: rz(it["num"]))

if __name__ == "__main__":
    ds = sys.argv[1]
    items, labels = E.load_dev6() if ds == "dev6" else E.load_cache(ds)
    df, _ = E.outer_lobo(items, labels, M)
    df.to_csv(Path(__file__).resolve().parent / f"explore2_{ds}.csv.gz", index=False)
    s = E.summary(df, methods=list(M))
    for g in ("WS", "S", "W", "BEN_LVL", "BEN_AMP", "N0"):
        print("==", g)
        print(E.fmt(s, g))
