"""R3 self-audit 1 (post-hoc, 0 encode). Usage: python r3_self_audit_1.py <run_root with stage1/ stage2/>"""
import os, sys
import numpy as np, pandas as pd
from scipy.signal import detrend
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import r3_common as rc
R = sys.argv[1].rstrip("/") + "/"
rng = np.random.default_rng(7)
def ci(x):
    x = np.asarray(x, float); m = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    return round(float(x.mean()), 3), round(float(np.quantile(m, .025)), 3), round(float(np.quantile(m, .975)), 3)
p1 = pd.read_csv(R + "stage1/per_base_stage1.csv"); p2 = pd.read_csv(R + "stage2/per_base_stage2.csv")
print("== C1 strong-event guard incl. r=1, D - OWN")
s = p2[p2.wtype == "STRONG"]
for D in ("D1", "D2"):
    for arm in ("M0", "OEWK", "REF"):
        for r in (1, 4, 16):
            x = s[(s.D == D) & (s.arm == arm) & (s.r == r)]
            print(D, arm, "r", r, "dER_s", ci(x.ERs_S_D - x.ERs_S_OWN), "dAP_s", ci(x.APs_S_D - x.APs_S_OWN))
print("== C2 ER/AP(WS) - ER/AP(FULLFIX) and presence-only ER(FULLFIX) - ER(W), OEWK")
for wt in rc.WTYPES:
    for d in rc.DISTS:
        for r in rc.RATIOS:
            x = p1[(p1.arm == "OEWK") & (p1.wtype == wt) & (p1.d == d) & (p1.r == r)]
            print(wt, d, "r", r, "ER", ci(x.ER_WS - x.ER_FULLFIX), "AP", ci(x.AP_WS - x.AP_FULLFIX), "presence", ci(x.ER_FULLFIX - x.ER_W))
print("== C3 D1 fixture facts")
rows = []
for g in rc.GENERATORS:
    for sd in rc.BASE_SEEDS:
        x0 = rc.base_series(g, sd); rb = rc.range_b(x0); ev = rc.events(g, sd); tw = ev["t_w"]
        W = rc.add_weak(x0, "SPIKE4", ev, rb); y = detrend(W); lo, hi = np.quantile(y, [0.005, 0.995])
        z = 0.1 + 0.8 * (y[tw - 2:tw + 2] - lo) / (hi - lo)
        WS = rc.add_strong(W, 16, ev["t_s"]["FAR"], ev["sign_s"], rb); y2 = detrend(WS); lo2, hi2 = np.quantile(y2, [0.005, 0.995])
        z2 = 0.1 + 0.8 * (y2[tw - 2:tw + 2] - lo2) / (hi2 - lo2)
        rows.append({"cW": bool(((z > 1) | (z < 0)).any()), "cWS": bool(((z2 > 1) | (z2 < 0)).any()), "q": (hi2 - lo2) / (hi - lo)})
df = pd.DataFrame(rows)
print("weak SPIKE4 partly off-canvas under D1: W", int(df.cW.sum()), "/30; WS r16 FAR", int(df.cWS.sum()), "/30")
print("D1 quantile-range change WS/W (r16 FAR): median", round(df.q.median(), 4), "max", round(df.q.max(), 4))
