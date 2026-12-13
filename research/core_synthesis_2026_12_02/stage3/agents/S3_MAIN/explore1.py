"""S3_MAIN exploration 1 (DEV6 / CONF2, exposed): simple numeric channels and calibrated union fusion.
Post-hoc exploration only."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
import s3_eval as E
import p2x_numeric as pn


class TailCal:
    """normal-only empirical tail transform with exponential extrapolation: s -> -log10 P_normal(S > s)."""
    def __init__(self, normal_values):
        v = np.sort(np.concatenate([np.ravel(a) for a in normal_values]))
        self.v, self.n = v, len(v)
        top = v[int(0.99 * self.n):]
        self.q = top[0]
        self.beta = max(np.mean(top - self.q), 1e-12)     # exponential tail scale above q99

    def __call__(self, s):
        s = np.asarray(s, float)
        n_gt = self.n - np.searchsorted(self.v, s, side="right")
        p = (n_gt + 1.0) / (self.n + 1.0)
        out = -np.log10(p)
        hi = s > self.q
        out[hi] = -np.log10(0.01) + (s[hi] - self.q) / self.beta / np.log(10)
        return out


class UnionCal(E.Method):
    def __init__(self, name, chans, agg="max"):
        self.name, self.chans, self.agg = name, chans, agg

    def fit(self, normal):
        return {c: TailCal([f(x) for x in normal]) for c, f in self.chans.items()}

    def score(self, item, st):
        Z = np.stack([st[c](f(item)) for c, f in self.chans.items()])
        return Z.max(0) if self.agg == "max" else Z.mean(0)


def val_z(it):
    return np.abs(pn.prep(it["raw"]))


def knn(m):
    return lambda it: np.asarray(pn.knn_profile(pn.prep(it["raw"]), m, 1), float)


def methods():
    lmp = lambda it: it["lmp"]
    num = lambda it: it["num"]
    M = {**E.BASELINES, **E.stage2_methods()}
    M.update({
        "VAL_Z": E.Fn("VAL_Z", val_z),
        "NUM_m16": E.Fn("NUM_m16", knn(16)),
        "NUM_m64": E.Fn("NUM_m64", knn(64)),
        "UNION_LMP_NUM": UnionCal("UNION_LMP_NUM", {"lmp": lmp, "num": num}),
        "MEANCAL_LMP_NUM": UnionCal("MEANCAL_LMP_NUM", {"lmp": lmp, "num": num}, agg="mean"),
        "UNION_LMP_NUM_VAL": UnionCal("UNION_LMP_NUM_VAL", {"lmp": lmp, "num": num, "val": val_z}),
        "UNION_NUM_VAL": UnionCal("UNION_NUM_VAL", {"num": num, "val": val_z}),
    })
    return M


if __name__ == "__main__":
    ds = sys.argv[1]
    items, labels = E.load_dev6() if ds == "dev6" else E.load_cache(ds)
    M = methods()
    df, taus = E.outer_lobo(items, labels, M)
    out = Path(__file__).resolve().parent / f"explore1_{ds}.csv.gz"
    df.to_csv(out, index=False)
    s = E.summary(df, methods=list(M))
    for g in ("WS", "S", "W", "BEN_LVL", "BEN_AMP", "N1"):
        print("==", g)
        print(E.fmt(s, g))
    for g in ("SCOPE|BUMP16_a0.5", "SCOPE|VAR64_a0.06", "SCOPE|FREQ96_a0.1"):
        if (s.group == g).any():
            print("==", g)
            print(E.fmt(s, g, cols=("weak_local_ap", "weak_recall_1pct", "far_point_1pct", "fa_ep_per_1k_1pct")))
