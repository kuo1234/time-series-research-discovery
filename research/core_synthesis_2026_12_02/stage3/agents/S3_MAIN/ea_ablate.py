"""Ablations / fair controls for EA (post-hoc, exposed DEV6/CONF2):
 - SHARP_ONLY: omnibus-calibrated max(num,lvl) without any ViT context
 - ZFUSE3: per-series robust-z mean of LMP, NUM, LVL (Stage-2-style equal-weight fusion incl. the level channel)
 - UNION3: pooled-calibrated max of LMP, NUMZ, LVL (no explaining-away, no GT)
 - EA variants with BASE_P instead of LMP as the ViT context source."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
import s3_eval as E
from explore1 import TailCal, UnionCal
from ea import EA, lvl_channel, numz, u2z


class SharpOnly(E.Method):
    def __init__(self, name, chans=("num", "lvl")):
        self.name, self.chans = name, chans

    def _raw(self, it):
        d = {}
        if "num" in self.chans:
            d["num"] = numz(it)
        if "lvl" in self.chans:
            d["lvl"] = lvl_channel(it)
        return d

    def fit(self, normal):
        R = [self._raw(x) for x in normal]
        return {k: TailCal([r[k] for r in R]) for k in R[0]}

    def score(self, it, st):
        r = self._raw(it)
        return np.max([st[k](r[k]) for k in r], 0)


def zfuse3(it):
    return (E.robust_z(it["lmp"]) + E.robust_z(it["num"]) + E.robust_z(lvl_channel(it))) / 3.0


class EAP(EA):
    """EA with BASE_P per-view vectors as the context source."""
    def _ctx(self, it, E_mask, b_norm_med):
        it2 = {**it, "lmp_views": it["p_views"], "lmp": it["basep"]}
        return super()._ctx(it2, E_mask, b_norm_med)

    def fit(self, normal):
        normal2 = [{**x, "lmp_views": x["p_views"], "lmp": x["basep"]} for x in normal]
        st = super().fit(normal)
        # recompute baseline medians on P views
        st["b_med"] = {"gt": float(np.median([np.quantile(x["p_views"], self.q, axis=1) for x in normal])),
                       "stitch": float(np.median([x["basep"] for x in normal]))}
        return st


M = {k: E.BASELINES[k] for k in ("BASE_LMP", "ZFUSE_NUM")}
M["SHARP_ONLY_NL"] = SharpOnly("SHARP_ONLY_NL")
M["LVL_ONLY"] = SharpOnly("LVL_ONLY", ("lvl",))
M["ZFUSE3"] = E.Fn("ZFUSE3", zfuse3)
M["UNION3"] = UnionCal("UNION3", {"lmp": lambda it: it["lmp"], "num": numz, "lvl": lvl_channel})
M["EA_GT_NL_omni"] = EA("EA_GT_NL_omni", ctx="gt", sharp=("num", "lvl"))
M["EA_ST_NL_omni"] = EA("EA_ST_NL_omni", ctx="stitch", sharp=("num", "lvl"))
M["EAP_GT_NL_omni"] = EAP("EAP_GT_NL_omni", ctx="gt", sharp=("num", "lvl"))

if __name__ == "__main__":
    ds = sys.argv[1]
    items, labels = E.load_dev6() if ds == "dev6" else E.load_cache(ds)
    df, _ = E.outer_lobo(items, labels, M)
    df.to_csv(Path(__file__).resolve().parent / f"ea_ablate_{ds}.csv.gz", index=False)
    s = E.summary(df, methods=list(M))
    for g in ("WS", "S", "W", "BEN_LVL", "BEN_AMP", "N0"):
        print("==", g)
        print(E.fmt(s, g))
    for g in ("SCOPE|BUMP16_a0.5", "SCOPE|VAR64_a0.06", "SCOPE|FREQ96_a0.1"):
        if (s.group == g).any():
            print("==", g)
            print(E.fmt(s, g, cols=("weak_local_ap", "weak_recall_1pct", "far_point_1pct", "fa_ep_per_1k_1pct")))
    sub = df[(df.group == "WS")]
    print(sub.groupby(["method", "position"])[["weak_local_ap", "weak_recall_1pct"]].mean().unstack(1).round(3).to_string())
