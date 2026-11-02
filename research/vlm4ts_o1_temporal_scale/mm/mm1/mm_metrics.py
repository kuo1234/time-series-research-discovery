"""MM-1 metrics (local, CPU). Usage: python mm_metrics.py <out_dir> <raw_dir> <res_dir>"""
import json, sys, pathlib, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); import mm_common as mc
OUT, RAW, RES = (pathlib.Path(a) for a in sys.argv[1:4]); RES.mkdir(parents=True, exist_ok=True)
T = 1680; SPAN = max(1, int(0.01 * T)); rng_seed = 20261031
an = pd.read_csv(OUT / "anomalies.csv"); EV = {r.signal: json.loads(r.events) for r in an.itertuples()}

def raw_baselines(x):
    z = mc.preprocess(x); d = np.abs(np.diff(z, prepend=z[0])); P, _ = mc.period_estimate(x)
    if P is None:
        tm = pd.Series(z).rolling(31, center=True, min_periods=1).median().values
    else:
        tm = np.empty(T)
        for t in range(T):
            ks = [t + int(round(k * P)) for k in range(-int(T / P) - 1, int(T / P) + 2) if k != 0]
            ks = [u for u in ks if 0 <= u < T]; tm[t] = np.median(z[ks])
    return {"N0_diff": d, "N0_tmpl": np.abs(z - tm)}

rows = []
for f in EV:
    S = dict(np.load(OUT / "scores" / f"{f}.npz")); x = pd.read_csv(RAW / f"{f}.csv")["value"].values
    S.update(raw_baselines(x)); bg, s, *rest = f.split("_"); typ = rest[0]; R = int(rest[1][1:]) if len(rest) > 1 else 0
    y = np.zeros(T, int)
    for a, b in EV[f]: y[a:b + 1] = 1
    for arm, v in S.items():
        v = np.asarray(v, float)[:T]; e = pd.Series(v).ewm(span=SPAN).mean().values
        r = {"series": f, "bg": bg, "seed": int(s[1:]), "type": typ, "R": R, "arm": arm, "bg_mean": float(v[y == 0].mean()),
             "bg_sd": float(v[y == 0].std())}
        if y.sum():
            r.update(ap_raw=average_precision_score(y, v), ap_ewma=average_precision_score(y, e), auroc=roc_auc_score(y, v),
                     zgap=float((v[y == 1].mean() - v[y == 0].mean()) / (v[y == 0].std() + 1e-12)))
        rows.append(r)
df = pd.DataFrame(rows); df.to_csv(RES / "mm1_per_series_arm.csv", index=False)
MULTI, SINGLE = ["P40", "P120", "P80", "P100"], ["P30", "P60"]

def paired(a, b, q, metric="ap_ewma"):
    d = df[q & df.arm.isin([a, b])].pivot_table(index=["series", "seed"], columns="arm", values=metric)
    d = (d[a] - d[b]).reset_index(); per_seed = d.groupby("seed")[0].mean().values
    g = np.random.default_rng(rng_seed); bs = [g.choice(per_seed, len(per_seed)).mean() for _ in range(10000)]
    return {"mean": round(float(d[0].mean()), 4), "ci": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)], "n": int(len(d))}

A = df.type != "CLEAN"; H = {}
cl = df[df.type == "CLEAN"].pivot_table(index=["bg", "seed"], columns="arm", values="bg_mean")
ratio = (cl["M0"] / cl["PHO_med"]).groupby("bg").mean() if "PHO_med" in cl else None
H["H1_ratio_M0_over_PHO"] = {k: round(float(v), 4) for k, v in ratio.items()}
H["H1_pass"] = bool(sum(ratio[b] > 1.05 for b in MULTI) >= 3 and all(0.97 <= ratio[b] <= 1.03 for b in SINGLE))
H["H2_multi"] = paired("PHO_med", "M0", A & df.bg.isin(MULTI)); H["H2_single"] = paired("PHO_med", "M0", A & df.bg.isin(SINGLE))
H["H2_pass"] = H["H2_multi"]["mean"] > 0 and H["H2_multi"]["ci"][0] > 0 and abs(H["H2_single"]["mean"]) < 0.02
h3 = df[A & df.arm.isin(["PH_med", "PHO_med"]) & (df.bg != "AR")].pivot_table(index="series", columns="arm", values="ap_ewma")
H["H3_mean_absdiff"] = round(float((h3.PH_med - h3.PHO_med).abs().mean()), 4); H["H3_pass"] = H["H3_mean_absdiff"] < 0.02
H["H4"] = paired("AP_k1_self", "AP_k1_ovl", (df.type == "SPIKE") & (df.R == 1)); H["H4_pass"] = H["H4"]["mean"] <= -0.10
h5 = {R: paired("AP_k1_ovl", "M0", (df.type == "SPIKE") & (df.R == R)) for R in (1, 4, 12)}; H["H5"] = h5
H["H5_pass"] = h5[12]["mean"] < 0 and (h5[12]["mean"] - h5[1]["mean"]) < 0
H["H6"] = {t: paired("M1", "M0", df.type == t) for t in ("SPIKE", "LEVEL", "PHASE")}
H["H6_pass"] = all(abs(v["mean"]) < 0.01 for v in H["H6"].values())
H["H7_multi"] = paired("AP_med_self", "M0", A & df.bg.isin(MULTI)); H["H7_pass"] = H["H7_multi"]["mean"] > 0
(RES / "mm1_hypotheses.json").write_text(json.dumps(H, indent=1))
tab = df[A].groupby(["arm", "type", "R"]).ap_ewma.mean().unstack(["type", "R"]).round(3); tab.to_csv(RES / "mm1_ap_ewma_by_type_R.csv")
tab2 = df[A].groupby(["arm", "bg"]).ap_ewma.mean().unstack("bg").round(3); tab2.to_csv(RES / "mm1_ap_ewma_by_bg.csv")
print(json.dumps(H, indent=1))
