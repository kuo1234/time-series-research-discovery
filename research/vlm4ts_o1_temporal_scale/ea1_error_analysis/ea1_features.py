"""EA-1 series features (read-only; outputs a feature table only, no raw values)."""
import sys, json, ast, pathlib, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import ex_sets
RUN = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2])

def runs_from(ev, ts):
    out = []
    for a, b in ev:
        ia, ib = (int(a), int(b)) if ts is None else (int(np.searchsorted(ts, a)), int(np.searchsorted(ts, b, side="right")) - 1)
        out.append((max(ia, 0), ib))
    return out

def feats(x, ev):
    x = np.asarray(x, float); T = len(x); s = x.std() or 1.0; z = (x - x.mean()) / s
    zz = z[:50000]; n = len(zz); L = int(max(5, min(n // 4, 2000)))
    f = np.fft.rfft(zz - zz.mean(), 2 * n); ac = np.fft.irfft(f * np.conj(f))[:L + 1]; ac = ac / ac[0]
    d = np.diff(x); r = {}
    r["logT"] = float(np.log10(T)); r["acf_peak"] = float(ac[4:].max()) if L > 4 else np.nan
    r["rough"] = float(d.std() / s); r["nonstat"] = float(pd.Series(x).rolling(240, min_periods=60).mean().std() / s)
    r["spiky"] = float(pd.Series(d).kurt())
    lab = np.zeros(T, bool)
    for a, b in ev: lab[a:b + 1] = True
    lens = [b - a + 1 for a, b in ev]
    r["n_events"] = len(ev); r["med_len"] = float(np.median(lens)) if lens else np.nan; r["anom_frac"] = float(lab.mean())
    med = np.median(x[~lab]); mad = np.median(np.abs(x[~lab] - med)) * 1.4826 or (x[~lab].std() or 1.0)
    rz = np.abs(x - med) / mad
    r["amp_ratio"] = float(rz[lab].max() / (np.quantile(rz[~lab], 0.999) or 1.0)) if lab.any() else np.nan
    return r

rows = []
for G in ("P", "X", "Z"):
    dd = ex_sets.data_dir(RUN, G)
    an = pd.read_csv(dd / "anomalies.csv"); col = [c for c in an.columns if c != "signal"][0]
    evs = {r.signal: (json.loads(r[col]) if str(r[col]).strip().startswith("[[") else ast.literal_eval(str(r[col]))) for _, r in an.iterrows()}
    for ds, f in ex_sets.members(RUN, G):
        df = pd.read_csv(dd / f"{f}.csv"); x = df["value"].to_numpy(float)
        ts = df["timestamp"].to_numpy() if G == "P" else None
        ev = runs_from(evs.get(f, []), ts)
        rows.append(dict(group=G, dataset=ds, family=ex_sets.family(ds), series=f"{G}_{f}" if G == "Z" else f, **feats(x, ev)))
OUT.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(OUT / "ea1_features.csv", index=False); print("EA1_OK", len(rows))
