"""P1 label-free scale-risk census (#94). Reads ONLY the 'value' column. Usage: python3 p1_census.py <out_csv>"""
import sys, json, hashlib, numpy as np, pandas as pd, time
from scipy.signal import detrend
sys.path.insert(0, "."); import i94_common as C
EPS = 1e-9; PX = 240
def dstat(a):
    return dict(zip(["p5","p25","p50","p75","p95"], np.quantile(a, [.05,.25,.5,.75,.95]))) if len(a) else {}
rows = []
for b, s, k in C.registry():
    x = C.load_values(s, k); T0 = len(x)
    nan = int(np.isnan(x).sum()); x = x[np.isfinite(x)]; T = len(x)
    r = dict(benchmark=b, series=s, T_raw=T0, T=T, n_nonfinite=nan)
    if T < C.WIN:
        r.update(status="too_short"); rows.append(r); continue
    y = detrend(x)
    Rf = float(y.max() - y.min())
    vals, cnts = np.unique(x, return_counts=True); r["mode_share"] = float(cnts.max() / T); r["n_unique"] = int(len(vals))
    r["R_full_detrended"] = Rf; r["R_raw"] = float(x.max() - x.min())
    if Rf <= 1e-12 * max(1.0, np.abs(x).max()):
        r.update(status="flat"); rows.append(r); continue
    lo, hi = np.quantile(y, [0.005, 0.995]); Rq = float(hi - lo)
    med = float(np.median(y)); mad = float(np.median(np.abs(y - med))); Rm = 6 * 1.4826 * mad
    q25, q75 = np.quantile(y, [.25, .75]); iqr = float(q75 - q25)
    r.update(status="ok", R_q=Rq, R_mad=Rm, iqr=iqr,
             ratio_q=(Rf / Rq if Rq > EPS * Rf else np.inf), ratio_mad=(Rf / Rm if Rm > EPS * Rf else np.inf),
             degen_q=bool(Rq <= EPS * Rf), degen_mad=bool(Rm <= EPS * Rf),
             tail_share=float(1 - min(Rq, Rf) / Rf),                       # canvas share spent beyond q0.5/q99.5
             bulk_px_own=float(PX * min(Rq, Rf) / Rf),                      # pixels occupied by q0.5..q99.5 band under OWN min-max
             bulk_px_mad=float(PX * min(Rm, Rf) / Rf),
             top_tail_share=float((y.max() - hi) / Rf), bot_tail_share=float((lo - y.min()) / Rf))
    sig = 1.4826 * mad if mad > EPS * Rf else (iqr / 1.349 if iqr > EPS * Rf else np.nan)
    if np.isfinite(sig):
        z = np.abs(y - med) / sig
        r.update(frac_z5=float((z > 5).mean()), frac_z10=float((z > 10).mean()), n_z10=int((z > 10).sum()),
                 max_z=float(z.max()))
    else:
        r.update(frac_z5=np.nan, frac_z10=np.nan, n_z10=np.nan, max_z=np.nan)
    # window level
    st = C.starts(T); wr, wq, wd1, wd1q, wtail, wz = [], [], [], [], [], []
    Rq_eff = Rq if Rq > EPS * Rf else Rf     # D1 safe fallback (-> OWN)
    for s0 in st:
        w = y[s0:s0 + C.WIN]
        ext = (w.max() - w.min()) / Rf
        wr.append(PX * ext)                                              # OWN-rendered vertical extent (px)
        wq.append(PX * (np.quantile(w, .95) - np.quantile(w, .05)) / Rf) # typical (5-95%) extent, OWN, px
        z1 = np.clip(0.1 + 0.8 * (w - lo) / Rq_eff, 0, 1) if Rq > EPS * Rf else (w - y.min()) / Rf
        wd1.append(PX * (z1.max() - z1.min()))                           # D1-rendered extent (px, clipped to canvas)
        wd1q.append(PX * (np.quantile(z1, .95) - np.quantile(z1, .05)))
        wtail.append(bool(((w > hi) | (w < lo)).any() and (w.max() >= hi + 0.1 * Rf or w.min() <= lo - 0.1 * Rf)))
    wr, wq, wd1, wd1q = map(np.array, (wr, wq, wd1, wd1q))
    r.update(n_win=len(st), win_ext_own_med=float(np.median(wr)), win_ext_own_p10=float(np.quantile(wr, .1)),
             win_typ_own_med=float(np.median(wq)), win_typ_own_p10=float(np.quantile(wq, .1)),
             win_ext_d1_med=float(np.median(wd1)), win_typ_d1_med=float(np.median(wd1q)),
             frac_win_ext_own_lt12=float((wr < 12).mean()), frac_win_ext_own_lt24=float((wr < 24).mean()),
             frac_win_typ_own_lt12=float((wq < 12).mean()), frac_win_typ_own_lt24=float((wq < 24).mean()),
             frac_win_typ_d1_lt12=float((wd1q < 12).mean()),
             frac_win_with_tail_pt=float(np.mean(wtail)),
             wmax_over_wmed_ext=float(wr.max() / max(np.median(wr), 1e-9)))
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(sys.argv[1], index=False)
print(len(df), df.status.value_counts().to_dict())
