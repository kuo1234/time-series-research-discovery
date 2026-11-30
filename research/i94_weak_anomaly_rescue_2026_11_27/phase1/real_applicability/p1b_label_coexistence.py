"""P1b (LABELLED, offline description only): per-event visibility under upstream OWN min-max rendering, for all 680 series.
h_px = 240*max|y-local median|/R_full (detrended). Not used to choose any renderer/reference."""
import sys, numpy as np, pandas as pd
from scipy.signal import detrend
sys.path.insert(0, "."); import i94_common as C
rows = []
for b, s, k in C.registry():
    x = C.load_values(s, k); assert np.isfinite(x).all()
    T = len(x)
    if T < C.WIN: continue
    try: ev = C.load_events(s, k)
    except Exception as e: ev = []
    y = detrend(x); Rf = y.max() - y.min(); lo, hi = np.quantile(y, [0.005, 0.995]); Rq = max(hi - lo, 1e-9 * Rf)
    for i, (e0, e1) in enumerate(ev):
        a, bb = max(0, e0 - 60), min(T, e1 + 61); ctx = np.concatenate([y[a:e0], y[e1 + 1:bb]]); m = np.median(ctx) if len(ctx) else np.median(y)
        amp = float(np.abs(y[e0:e1 + 1] - m).max())
        rows.append(dict(benchmark=b, series=s, T=T, ev=i, s=e0, e=e1, length=e1 - e0 + 1, amp=amp, h_px=240 * amp / Rf, amp_over_Rq=amp / Rq))
    if not ev: rows.append(dict(benchmark=b, series=s, T=T, ev=-1))
pd.DataFrame(rows).to_csv("p1b_events.csv", index=False); print(len(rows))
