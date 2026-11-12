import numpy as np, pandas as pd, sys
from sklearn.metrics import average_precision_score as AP
from scipy.signal import detrend
f = sys.argv[1] if len(sys.argv) > 1 else "exp_point/scores.npz"
D = dict(np.load(f)); fam, X, LAB, MAG = D.pop("fam"), D.pop("X"), D.pop("LAB"), D.pop("MAG")
N, T = X.shape

def prep(x):
    y = detrend(x); return (y-y.min())/(y.max()-y.min())
def resid_z(x):
    y = detrend(x); yp = np.pad(y, 4, mode="edge")
    nb = np.stack([yp[4+o:4+o+len(y)] for o in (-4, -3, -2, -1, 1, 2, 3, 4)])
    r = y - np.median(nb, 0); return r/(np.median(np.abs(r-np.median(r)))*1.4826+1e-9)
def rz(s):  # robust z within series
    return (s-np.median(s))/(np.median(np.abs(s-np.median(s)))*1.4826+1e-9)

DIFF = []; RES = []
for x in X:
    xn = prep(x); d = np.abs(np.diff(xn, prepend=xn[0])); DIFF.append(d+np.r_[d[1:], 0]); RES.append(np.abs(resid_z(x)))
D["DIFF(no CLIP)"] = np.array(DIFF); D["RESZ(no CLIP)"] = np.array(RES)
D["FUSE max(LINE,RESZ)"] = np.array([np.maximum(rz(a), rz(b)) for a, b in zip(D["LINE"], D["RESZ(no CLIP)"])])
D["FUSE max(RGB,RESZ)"] = np.array([np.maximum(rz(a), rz(b)) for a, b in zip(D["RGB"], D["RESZ(no CLIP)"])])

def ewma(s): return pd.Series(s).ewm(span=16).mean().values
rows = []
for k, S in D.items():
    for i in range(N):
        y = LAB[i]; s = S[i]; se = ewma(s); n = y.sum()
        r = dict(arm=k, fam=fam[i], AP_raw=AP(y, s), AP_ewma=AP(y, se))
        if fam[i] == "point":
            top = np.argsort(-s)[:2*n]; hit = np.isin(np.where(y)[0], top)
            for m in (3, 4, 6, 10):
                sel = MAG[i][y == 1] == m
                if sel.any(): r[f"hit{m}"] = hit[sel].mean()
        rows.append(r)
R = pd.DataFrame(rows)
tab = R.groupby(["arm", "fam"])[["AP_raw", "AP_ewma"]].mean().unstack("fam")
tab.columns = [f"{a}_{b}" for a, b in tab.columns]
hits = R[R.fam == "point"].groupby("arm")[[c for c in R.columns if c.startswith("hit")]].mean()
out = tab.join(hits).round(3).sort_values("AP_raw_point", ascending=False)
print(out.to_string())
out.to_csv(f.replace(".npz", "_summary.csv"))

# temporal blur: mean normalised score profile around 10-sigma spikes
prof = {}
for k in ["LINE", "LINE_SHIFT", "LINE_L3", "RGB", "RESID", "CWT"]:
    P = []
    for i in np.where(fam == "point")[0]:
        s = rz(D[k][i])
        for p in np.where((LAB[i] == 1) & (MAG[i] == 10))[0]:
            if 30 <= p < T-30: P.append(s[p-30:p+31])
    P = np.mean(P, 0); prof[k] = P
    half = P.max()/2; w = (P >= half).sum()
    print(f"{k:12s} peak offset {P.argmax()-30:+d}  FWHM {w} pts")
np.save(f.replace(".npz", "_profiles.npy"), prof)
