"""POST-HOC exploration on now-exposed CONF3 (+ CONF2/DEV6): ViT-anchored variants motivated by the CONF3 failure.
Not confirmatory.  Variants:
  EA_GT_CTX   : GT ctx with event-conditioned view exclusion; numeric evidence used ONLY to define explained events
  VIT_ANCHOR  : u_ctx(EA) + max(0, u_sharp - gate)   (sharp evidence contributes only beyond its normal 99.9% level)
  GT_ANCHOR   : u_ctx(GT, no EA) + max(0, u_sharp - gate)"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
import s3_eval as E
import s3_method as SM

E.ANY_EVENT_METRICS = True
E.METRICS = tuple(E.METRICS) + ("vus_pr_any", "event_recall_any", "local_ap_any", "coverage_any")


class Anchor(SM.OAEF):
    def __init__(self, name, explain=True):
        super().__init__(name, attribution="gt", explain=explain, fusion="ctx")

    def score(self, it, st):
        u_s = self._sharp_u(it, st)
        gate_u = float(st["gate"])
        m = self._mask(u_s, st) if self.explain else None
        u_c = st["ctx_cal"](self._ctx(it, m, st))
        return u_c + np.maximum(0.0, u_s - gate_u)


M = {k: E.BASELINES[k] for k in ("BASE_LMP",)}
M["GT_READOUT"] = SM.OAEF("GT_READOUT", attribution="gt", sharp=(), explain=False, fusion="ctx")
M["OAEF"] = SM.OAEF("OAEF", attribution="stitch", fusion="omni")
M["EA_GT_CTX"] = SM.OAEF("EA_GT_CTX", attribution="gt", fusion="ctx")
M["VIT_ANCHOR"] = Anchor("VIT_ANCHOR", explain=True)
M["GT_ANCHOR"] = Anchor("GT_ANCHOR", explain=False)

if __name__ == "__main__":
    import pandas as pd
    ds = sys.argv[1]
    items, labels = E.load_dev6() if ds == "dev6" else E.load_cache(ds)
    df, _ = E.outer_lobo(items, labels, M)
    df.to_csv(Path(__file__).resolve().parent / f"posthoc_anchor_{ds}.csv.gz", index=False)
    if ds == "conf3_ucr":
        u = df[df.condition == "UCR"]
        print(u.groupby("method")[["vus_pr_any", "local_ap_any", "event_recall_any", "far_point_1pct",
                                    "fa_ep_per_1k_1pct"]].mean().round(3).to_string())
    else:
        s = E.summary(df, methods=list(M))
        for g in ("WS", "S", "N0", "BEN_LVL"):
            print("==", g)
            print(E.fmt(s, g))
        for g in ("SCOPE|CTXPHASE96", "SCOPE|CTXFLAT64", "SCOPE|FREQ96_a0.1", "SCOPE|VAR64_a0.06"):
            if (s.group == g).any():
                print("==", g)
                print(E.fmt(s, g, cols=("weak_local_ap", "weak_recall_1pct", "far_point_1pct", "fa_ep_per_1k_1pct")))
