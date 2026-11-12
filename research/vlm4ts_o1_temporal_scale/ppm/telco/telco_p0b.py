"""PPM TELCO P0b: LABEL-FREE audit and render preparation. Label files are not present on kuo at this step.
Input: TELCO_data_{train,val,test}.csv (owner-provided IEEE DataPort release, CC BY 4.0).
Writes <OUT>/render/data/raw/TELCO_TS<k>.csv (timestamp, value) for the official TEST split, plus datasets_multivariate.csv.
No anomalies.csv is written, so the upstream renderer produces zero masks.
Duplicate test: exact / affine 8-gram fractions vs the read universe (E-LAYER B0v3 rule, threshold 0.3). The read universe
is every CSV under $RUN/{VLM4TS,e_confirm,e_enc,e_expand,e_expand_attempt2_corrupt,e_align_a4,elayer_B/b0v3/render}/data/raw
plus all TSB-AD-U zip members.
Usage: python telco_p0b.py <RUN> <OUT> <dir with TELCO_data_*.csv>"""
import sys, io, json, zipfile, pathlib, hashlib, numpy as np, pandas as pd
from scipy.signal import detrend
RUN, OUT, SRC = (pathlib.Path(a).resolve() for a in sys.argv[1:4]); OUT.mkdir(parents=True, exist_ok=True)
G, THR, P64 = 8, 0.3, np.uint64(1099511628211); W, S = 240, 60
def grams(v):
    v = np.asarray(v, float)
    if len(v) < G: return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    sw = np.lib.stride_tricks.sliding_window_view(v, G); rng = sw.max(1) - sw.min(1); keep = rng > 0; sw, rng = sw[keep], rng[keep]
    ex = np.rint(sw * 1e6).astype(np.int64).view(np.uint64); af = np.rint((sw - sw[:, :1]) / rng[:, None] * 1e3).astype(np.int64).view(np.uint64)
    def h(a):
        out = np.full(a.shape[0], np.uint64(14695981039346656037))
        with np.errstate(over="ignore"):
            for j in range(G): out = (out ^ a[:, j]) * P64
        return out
    return np.unique(h(ex)), np.unique(h(af))
def est_period(x, lo=16):          # frozen PPM rule
    hi = min(len(x) // 3, 1000); y = detrend(x); y = y - y.mean(); ac = np.correlate(y, y, "full")[len(y) - 1:]; ac = ac / (ac[0] + 1e-12); a = ac[lo:hi]
    pk = [l for l in range(1, len(a) - 1) if a[l] > a[l - 1] and a[l] >= a[l + 1] and a[l] > 0.2]
    return (int(lo + max(pk, key=lambda l: a[l])), round(float(a[max(pk, key=lambda l: a[l])]), 3)) if pk else (None, None)
summ = {"files": {}}
for s in ("train", "val", "test"):
    b = (SRC / f"TELCO_data_{s}.csv").read_bytes(); summ["files"][s] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
D = {s: pd.read_csv(SRC / f"TELCO_data_{s}.csv") for s in ("train", "val", "test")}
assert all(list(d.columns) == ["time"] + [f"TS{k}" for k in range(1, 13)] for d in D.values()), "unexpected columns"
RE, RA, nread = [], [], 0
for d in ["VLM4TS", "e_confirm", "e_enc", "e_expand", "e_expand_attempt2_corrupt", "e_align_a4", "elayer_B/b0v3/render"]:
    p0 = RUN / d / "data" / "raw"
    for p in (sorted(p0.glob("*.csv")) if p0.exists() else []):
        if p.name in ("anomalies.csv", "datasets_multivariate.csv"): continue
        try: v = pd.read_csv(p)["value"].to_numpy(float)
        except Exception: continue
        e, a = grams(v); RE.append(e); RA.append(a); nread += 1
z = zipfile.ZipFile(RUN / "e_expand" / "dl" / "TSB-AD-U.zip")
for n in [n for n in z.namelist() if n.endswith(".csv")]:
    df = pd.read_csv(io.BytesIO(z.read(n))); vc = "Data" if "Data" in df.columns else df.columns[0]
    e, a = grams(df[vc].to_numpy(float)); RE.append(e); RA.append(a); nread += 1
RE = np.unique(np.concatenate(RE)); RA = np.unique(np.concatenate(RA)); summ["n_read_series_hashed"] = nread
rd = OUT / "render" / "data" / "raw"; rd.mkdir(parents=True, exist_ok=True); rows = []; names = []
te = D["test"]; ts = pd.to_datetime(te["time"]); dt = ts.diff().dropna()
summ["test_span"] = [str(ts.min()), str(ts.max())]; summ["test_regular_5min"] = bool((dt == pd.Timedelta("5min")).all())
for k in range(1, 13):
    c = f"TS{k}"; v = te[c].to_numpy(float); e, a = grams(v)
    fe = float(np.isin(e, RE).mean()) if len(e) else None; fa = float(np.isin(a, RA).mean()) if len(a) else None
    full = np.concatenate([D[s][c].to_numpy(float) for s in ("train", "val", "test")]); ef, af = grams(full)
    P, acfP = est_period(v); name = f"TELCO_TS{k}"
    status = "DUP_READ" if ((fe or 0) > THR or (fa or 0) > THR) else "ELIGIBLE"
    rows.append({"name": name, "T": len(v), "windows": int((len(v) - W) / S) + 1, "nan": int(np.isnan(v).sum()), "P": P, "acf_P": acfP,
                 "frac_zero_diff": round(float((np.diff(v) == 0).mean()), 3), "n_unique": int(len(np.unique(v))),
                 "n_grams_exact": int(len(e)), "exact_frac": fe, "affine_frac": fa,
                 "fullseries_exact_frac": float(np.isin(ef, RE).mean()), "fullseries_affine_frac": float(np.isin(af, RA).mean()), "status": status})
    if status == "ELIGIBLE":
        pd.DataFrame({"timestamp": ts.dt.strftime("%Y-%m-%d %H:%M:%S"), "value": v}).to_csv(rd / f"{name}.csv", index=False); names.append(name)
with open(rd / "datasets_multivariate.csv", "w") as fh: fh.write(f'TELCO,"{tuple(names)}"\n')
summ["series"] = rows; summ["n_eligible"] = len(names); summ["labels_present_on_host"] = False
(OUT / "telco_p0b.json").write_text(json.dumps(summ, indent=1)); print(json.dumps({k: v for k, v in summ.items() if k != "series"}))
for r in rows: print(r["name"], r["P"], r["acf_P"], r["exact_frac"], r["affine_frac"], r["status"])
