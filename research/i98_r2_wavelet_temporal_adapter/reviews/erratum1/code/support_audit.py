"""P0-4: actual temporal support of every representation in reviews/rejudge1/code/indep.py (nominal width w -> computed support).
Method: feed a unit impulse (long zero series, impulse at the centre) to the SAME `indep.bank` code, read the response of each
representation as a function of the output index t relative to the impulse. For the linear filters this is the (time-reversed) kernel;
for MORLET_E / HAAR_E it is the response envelope of the nonlinear energy map (the impulse response of the modulus / of sqrt-rolling-mean).
Reported per (representation, w):
    n_nonzero  number of non-zero taps (|r| > 1e-12 max|r|)
    span       last-first+1 of non-zero taps  (= the 'support' quoted by the Reviewer)
    eff99      width of the shortest contiguous window holding 99% of sum r^2
    rms_width  sqrt(sum r^2 (t-c)^2 / sum r^2), c = energy centroid
    centre     energy centroid c (output offset t-p; 0 = the filter is centred on the window centre index t)
usage: python support_audit.py <indep_dir> <out_csv>"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
import indep as ip

N = 1601
p = N // 2
x = np.zeros(N); x[p] = 1.0
B = ip.bank(x)
rows = []
for name, M in B.items():
    for j, w in enumerate(ip.WIDTHS):
        r = M[:, j]
        a = np.abs(r); nz = np.flatnonzero(a > 1e-12 * a.max())
        e = r ** 2; cs = np.cumsum(e) / e.sum()
        # shortest window with >=99% energy
        best = N
        lo = 0
        c = np.concatenate([[0.0], np.cumsum(e)]) / e.sum()
        for lo in range(N):
            hi = np.searchsorted(c, c[lo] + 0.99, side="left")
            if hi <= N:
                best = min(best, hi - lo)
        t = np.arange(N) - p
        cen = float((e * t).sum() / e.sum())
        rows.append(dict(rep=name, w=w, n_nonzero=len(nz), span=int(nz.max() - nz.min() + 1), eff99=int(best),
                         rms_width=float(np.sqrt((e * (t - cen) ** 2).sum() / e.sum())), centre=cen))
df = pd.DataFrame(rows)
df.to_csv(sys.argv[2], index=False)
print(df.to_string())
