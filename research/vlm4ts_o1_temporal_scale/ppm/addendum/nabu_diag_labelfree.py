"""PPM addendum 1, NABU diagnostic, LABEL-FREE (Reviewer PR #62 comment 6660730641, Q2). Reads raw values only, never
labels or anomalies.csv. No encodes and no change to PPM. Per series: frozen est_period P, the top ACF peaks, a
harmonic check, stride/patch relations, and the PPM admissible-reference geometry at P-scale (15x15 grid, |i-j|>3).
Usage: python nabu_diag_labelfree.py <RUN> <OUT> <series_list.txt>"""
import sys, json, math, pathlib, numpy as np, pandas as pd
from scipy.signal import detrend
RUN, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
names = [l.strip() for l in open(sys.argv[3]) if l.strip()]
DATA = RUN / "e_confirm" / "data" / "raw"; W, S, TOL, n = 240, 60, 2, 15
def acf(x):
    y = detrend(x); y = y - y.mean(); a = np.correlate(y, y, "full")[len(y) - 1:]; return a / (a[0] + 1e-12)
def peaks(a, lo, hi):
    return [(l, float(a[l])) for l in range(lo + 1, hi - 1) if a[l] > a[l - 1] and a[l] >= a[l + 1]]
rows = []
for f in names:
    x = pd.read_csv(DATA / f"{f}.csv")["value"].to_numpy(float); T = len(x); N = int((T - W) / S) + 1
    a = acf(x); hi = min(T // 3, 1000)
    pk = peaks(a, 16, hi); strong = [p for p in pk if p[1] > 0.2]
    P = max(strong, key=lambda p: p[1])[0] if strong else None                # frozen rule
    allpk = sorted(peaks(a, 2, hi), key=lambda p: -p[1])[:5]
    r = {"series": f, "T": T, "windows": N, "P": P, "acf_at_P": (round(float(a[P]), 3) if P else None),
         "top5_peaks_lag2plus": json.dumps([(int(l), round(v, 3)) for l, v in allpk]),
         "n_strong_peaks_ge16": len(strong)}
    if P:
        sub = [l for l, v in pk if l < P and P % l <= 1 and v >= 0.5 * a[P]]            # smaller strong divisor -> P may be a harmonic multiple
        r["smaller_divisor_peak"] = int(min(sub)) if sub else None
        short = [(l, v) for l, v in peaks(a, 2, 16) if v > 0.2]                         # sub-patch periodicity the estimator cannot see
        r["subpatch_peak"] = (int(max(short, key=lambda p: p[1])[0]) if short else None)
        r["P_over_patch"] = round(P / 16, 2); r["P_over_stride"] = round(P / S, 2); r["gcd_60_P"] = math.gcd(60, P)
        col = np.arange(n); cnt = []; zero_pairs = 0; tot_pairs = 0; win_with_any = []
        for dj in range(-(N - 1), N):
            if abs(dj) <= 3: continue
            rr = np.mod(dj * S + 16 * (col[None, :] - col[:, None]), P); m = (rr <= TOL) | (rr >= P - TOL)
            c = m.sum(1); cnt.append(c); zero_pairs += int((c == 0).sum()); tot_pairs += n
        cnt = np.array(cnt)                                                             # (num dj, 15 query columns)
        r["mean_admissible_ref_cols_per_window"] = round(float(cnt.mean()), 3)
        r["frac_window_pairs_no_admissible_col"] = round(zero_pairs / tot_pairs, 3)
        r["min_admissible_windows_per_query_col"] = int((cnt > 0).sum(0).min())
        r["admissible_fraction_vs_all_cols"] = round(float(cnt.mean()) / n, 3)
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "nabu_diag_labelfree.csv", index=False); print("done", len(rows))
