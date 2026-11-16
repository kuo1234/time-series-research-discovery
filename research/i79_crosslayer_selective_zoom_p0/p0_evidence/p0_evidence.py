"""Issue #79 P0 evidence (CPU, zero encode, committed CSVs only; no new label read).
Inputs (all committed in the repo):
  E-READ  research/independent_review_2026_11_14/eread/results/{dev,hold}/eread_per_series_arm_*.csv   (PR #77 @ ef74fb0)
          research/independent_review_2026_11_14/eread/results/addendum_{A,B}/*.csv
          research/independent_review_2026_11_14/eread/results/run/info.json, eread/p11_series_manifest.csv
  PXD-1   research/discovery_2026-11-10/experiments/results/pxd1_per_series_arm.csv           (branch research/discovery-2026-11-10 @ 173c4e6)
  E-CAUSE research/ecause_2026_11_14/results/{dev,confirm}/cf_metrics_*.csv.gz                 (PR #78 @ 3a68735)
All per-series/per-base metric values were computed by those studies from labels that were ALREADY READ;
this script only re-aggregates them. Everything here is EXPLORATORY and POST-HOC.
Usage: python p0_evidence.py <P77_dir> <DISC_dir> <P78_dir> <OUT_dir>
"""
import sys, os, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
P77, DISC, P78, OUT = sys.argv[1:5]; os.makedirs(OUT, exist_ok=True)
KEY = ["benchmark", "series"]; YAH = ["A1", "A2", "A3", "A4"]

def piv(df, armmap, v):
    s = df[df.arm.isin(armmap)].copy(); s["a"] = s.arm.map(armmap)
    assert not s.duplicated(KEY + ["a"]).any()
    return s.pivot_table(index=KEY, columns="a", values=v, aggfunc="first")

er = pd.concat([pd.read_csv(f"{P77}/eread/results/{h.lower()}/eread_per_series_arm_{h}.csv").assign(half=h) for h in ("DEV", "HOLD")])
er = er[er.labeled]
AM = {"FINAL|OEWK|LMP|TOP25|MEAN": "INC", "FINAL|OEWK|P|TOP25|MEAN": "FINP", "B9|OEWK|P|TOP25|MEAN": "B9P",
      "B6|OEWK|P|TOP25|MEAN": "B6P", "B3|OEWK|P|TOP25|MEAN": "B3P", "DIFF": "DIFF", "CHRONOS": "CHR", "MP": "MP", "ORIG": "ORIG"}
px = pd.read_csv(f"{DISC}/experiments/results/pxd1_per_series_arm.csv").rename(columns={"M1": "AP"})
def cat(h, kind): return pd.concat([pd.read_csv(f"{P77}/eread/results/addendum_{kind}/add{kind}_{x}{h}.csv") for x in ("DEV", "HOLD")])
W = {}
for v in ("VUS", "AP"):
    b = cat("", "B") if False else pd.concat([pd.read_csv(f"{P77}/eread/results/addendum_B/addB_{x}.csv") for x in ("DEV", "HOLD")]); b = b[b.labeled]
    a = pd.concat([pd.read_csv(f"{P77}/eread/results/addendum_A/addA_{x}_DIFF.csv") for x in ("DEV", "HOLD")]); a = a[a.labeled]
    c = pd.concat([pd.read_csv(f"{P77}/eread/results/addendum_A/addA_{x}_CHRONOS.csv") for x in ("DEV", "HOLD")]); c = c[c.labeled]
    W[v] = (piv(er, AM, v)
            .join(piv(px, {"T60_PONLY": "T60P"}, v), how="left")
            .join(piv(b, {"Z2_DENSE_MEAN": "INC+T60", "Z2_DEPTH_MEAN": "INC+B6", "Z3_MEAN": "INC+T60+B6", "INC": "INCb"}, v), how="left")
            .join(piv(a, {"DUAL_MEAN": "INC+DIFF"}, v), how="left").join(piv(c, {"DUAL_MEAN": "INC+CHR"}, v), how="left"))
    assert W[v].notna().all().all() and np.allclose(W[v]["INC"], W[v]["INCb"])
V, A = W["VUS"], W["AP"]
half = er.drop_duplicates(KEY).set_index(KEY)["half"]

# (1) series-level ORACLE envelopes: best of {incumbent, second view} chosen per series with labels (non-deployable upper bound)
PAIRS = {"INC": ["INC"], "everywhere INC+T60": ["INC+T60"], "oracle{INC,INC+T60}": ["INC", "INC+T60"],
         "oracle{INC,INC+B6}": ["INC", "INC+B6"], "oracle{INC,B6P}": ["INC", "B6P"], "oracle{INC,B3P}": ["INC", "B3P"],
         "everywhere INC+DIFF": ["INC+DIFF"], "oracle{INC,INC+DIFF}": ["INC", "INC+DIFF"], "oracle{INC,INC+CHR}": ["INC", "INC+CHR"],
         "oracle{INC,INC+T60,INC+DIFF}": ["INC", "INC+T60", "INC+DIFF"]}
rows = []
for met, M in (("VUS", V), ("AP", A)):
    for h in ("ALL", "DEV", "HOLD"):
        Mh = M if h == "ALL" else M[half.reindex(M.index) == h]
        for name, cols in PAIRS.items():
            g = Mh[cols].max(axis=1).groupby(level="benchmark").mean()
            rows.append(dict(metric=met, half=h, arm=name, ALL11_eq=g.mean(), YAHOO4_eq=g[YAH].mean(),
                             NONYAHOO7_eq=g.drop(YAH).mean(), **{f"bm_{k}": x for k, x in g.items()}))
pd.DataFrame(rows).to_csv(f"{OUT}/T1_series_level_oracle_envelopes.csv", index=False)

# (2) series-level co-occurrence: is the series-level gain of the depth view associated with the series-level gain of the zoom view?
# NOTE: both sides are LABEL-BASED performance differences, i.e. this is a necessary-condition screen, not a router.
rows = []
for met, M in (("VUS", V), ("AP", A)):
    gz = M["INC+T60"] - M["INC"]
    preds = {"B6P-FINP (depth only)": M["B6P"] - M["FINP"], "B3P-FINP (depth only)": M["B3P"] - M["FINP"],
             "FINP-INC (scale only, no depth)": M["FINP"] - M["INC"], "B6P-INC": M["B6P"] - M["INC"],
             "(INC+B6)-INC": M["INC+B6"] - M["INC"], "DIFF-INC": M["DIFF"] - M["INC"]}
    for pn, p in preds.items():
        rb = {b: spearmanr(p.xs(b, level="benchmark"), gz.xs(b, level="benchmark")).statistic for b in M.index.get_level_values(0).unique()}
        rows.append(dict(metric=met, predictor=pn, pooled=spearmanr(p, gz).statistic, within_mean11=np.mean(list(rb.values())),
                         within_yahoo4=np.mean([rb[b] for b in YAH]), within_non7=np.mean([rb[b] for b in rb if b not in YAH]), **{f"bm_{k}": x for k, x in rb.items()}))
pd.DataFrame(rows).to_csv(f"{OUT}/T2_series_level_gain_cooccurrence.csv", index=False)


# (1b) why the oracle envelopes in T1 are NOT router ceilings: the gain E[max(INC, X)] - E[INC] = E[(X-INC)+] grows with
# the spread of the per-series difference. Report mean, SD and E[(X-INC)+] per second view (benchmark-equal, ALL11).
rows = []
for met, M in (("VUS", V), ("AP", A)):
    for x in ("INC+T60", "B6P", "B3P", "INC+B6", "INC+DIFF", "INC+CHR"):
        d = M[x] - M["INC"]; g = d.groupby(level="benchmark")
        rows.append(dict(metric=met, view=x, mean_diff=g.mean().mean(), sd_diff=g.std().mean(), oracle_gain=d.clip(lower=0).groupby(level="benchmark").mean().mean()))
pd.DataFrame(rows).to_csv(f"{OUT}/T1b_oracle_gain_vs_spread.csv", index=False)

# (2b) shared-term control for T2: predictors of the form (X - INC) share -INC with the outcome (INC+T60) - INC.
# Report the -INC placebo and rank-partial correlations controlling for INC (within benchmark, 11-benchmark mean).
def _partial(x, y, z):
    rx, ry, rz = (pd.Series(a).rank().to_numpy() for a in (x, y, z)); C = np.c_[np.ones_like(rz), rz]
    res = lambda a: a - C @ np.linalg.lstsq(C, a, rcond=None)[0]
    return float(np.corrcoef(res(rx), res(ry))[0, 1])
rows = []
for met, M in (("VUS", V), ("AP", A)):
    gz = M["INC+T60"] - M["INC"]
    for name, p, ctrl in (("-INC alone (placebo)", -M["INC"], False), ("B6P-FINP", M["B6P"] - M["FINP"], False),
                          ("B6P-FINP | INC", M["B6P"] - M["FINP"], True), ("B3P-FINP | INC", M["B3P"] - M["FINP"], True),
                          ("FINP-INC | INC", M["FINP"] - M["INC"], True), ("B6P-INC | INC", M["B6P"] - M["INC"], True)):
        rb = []
        for bm in M.index.get_level_values(0).unique():
            pp, gg = p.xs(bm, level=0).to_numpy(), gz.xs(bm, level=0).to_numpy()
            rb.append(_partial(pp, gg, M["INC"].xs(bm, level=0).to_numpy()) if ctrl else spearmanr(pp, gg).statistic)
        rows.append(dict(metric=met, predictor=name, within_mean11=float(np.mean(rb))))
pd.DataFrame(rows).to_csv(f"{OUT}/T2b_shared_term_controls.csv", index=False)

# (3) redundancy of the depth view and the zoom view at score-fusion level
rows = []
for met, M in (("VUS", V), ("AP", A)):
    d = pd.DataFrame({"zoom_gain=(INC+T60)-INC": M["INC+T60"] - M["INC"], "depth_gain=(INC+B6)-INC": M["INC+B6"] - M["INC"],
                      "depth_on_top_of_zoom=(INC+T60+B6)-(INC+T60)": M["INC+T60+B6"] - M["INC+T60"]})
    g = d.groupby(level="benchmark").mean(); g.loc["ALL11_eq"] = g.mean(); g["metric"] = met; rows.append(g.reset_index())
    frac = pd.DataFrame({"zoom_help>0.02": (d.iloc[:, 0] > .02), "zoom_hurt<-0.02": (d.iloc[:, 0] < -.02)}).groupby(level="benchmark").mean(); frac["n"] = d.groupby(level="benchmark").size()
    frac["metric"] = met; frac.reset_index().to_csv(f"{OUT}/T3b_zoom_help_hurt_fraction_{met}.csv", index=False)
pd.concat(rows).to_csv(f"{OUT}/T3_depth_vs_zoom_redundancy.csv", index=False)

# (4) E-CAUSE synthetic fixture: "routing score itself" (coarse B6 view, one pass) vs zoom tile, by regime and metric
REG = {"R_PT": ["SPK1_HI", "SPK4_HI"], "R_PT_LO": ["SPK1_LO", "SPK4_LO"], "R_SHAPE4": ["STK4", "REV4"],
       "R_MID": ["SPK16_HI", "SPK16_LO", "STK16", "REV16"], "R_LONG": ["SPK64_HI", "SPK64_LO", "STK64", "REV64"]}
CON = [("zoom(FINAL tile V4) - coarse B6", "B|FINAL|OEWK|P|V4", "A|B6|OEWK|P|V4"),
       ("zoom(FINAL tile V1) - coarse B6", "B|FINAL|OEWK|P|V1", "A|B6|OEWK|P|V4"),
       ("zoom(B6 tile V4) - coarse B6", "B|B6|OEWK|P|V4", "A|B6|OEWK|P|V4"),
       ("coarse B6 - incumbent", "A|B6|OEWK|P|V4", "A|FINAL|OEWK|LMP|V4"),
       ("coarse B6 - coarse FINAL(P)", "A|B6|OEWK|P|V4", "A|FINAL|OEWK|P|V4"),
       ("zoom(FINAL tile V4) - incumbent", "B|FINAL|OEWK|P|V4", "A|FINAL|OEWK|LMP|V4")]
def contrast(df, a, b, met, cls, B=4000, seed=79):
    s = df[df.cls.isin(cls) & df.arm.isin([a, b])].pivot_table(index=["family", "seed", "cls"], columns="arm", values=met)
    d = (s[a] - s[b]).groupby(level=["family", "seed"]).mean(); rng = np.random.default_rng(seed)
    arrs = [d.xs(f, level="family").values for f in d.index.get_level_values("family").unique()]
    bs = [np.concatenate([rng.choice(x, len(x)) for x in arrs]).mean() for _ in range(B)]
    return d.mean(), *np.percentile(bs, [2.5, 97.5]), int((d > 0).sum()), len(d)
rows = []
for st in ("DEV", "CONFIRM"):
    df = pd.read_csv(f"{P78}/results/{st.lower()}/cf_metrics_{st}.csv.gz")
    for nm, a, b in CON:
        for rg, cl in REG.items():
            for met in ("AP", "EVT", "APT"):
                m, lo, hi, pos, n = contrast(df, a, b, met, cl)
                rows.append(dict(set=st, contrast=nm, regime=rg, metric=met, delta=m, ci_lo=lo, ci_hi=hi, n_pos=pos, n=n))
t4 = pd.DataFrame(rows); t4.to_csv(f"{OUT}/T4_ecause_coarseB6_vs_zoom_posthoc.csv", index=False)
chk = t4[(t4.set == "CONFIRM") & (t4.contrast == "zoom(FINAL tile V4) - incumbent") & (t4.regime == "R_PT") & (t4.metric == "AP")].delta.item()
assert abs(chk - 0.332) < 0.0015, chk   # parity with ECAUSE_REPORT.md §3.5 (+0.332)

# (5) cost arithmetic (constants from the code: W=240, STEP=60, tile=60 disjoint) + measured E-READ encode time
man = pd.read_csv(f"{P77}/eread/p11_series_manifest.csv"); man["n_coarse"] = (man["T"] - 240) // 60 + 1
assert (man.n_coarse == man.n_win).all(); man["n_tile"] = man["T"] // 60
info = pd.DataFrame(json.load(open(f"{P77}/eread/results/run/info.json"))).T.astype(float)
rows = []
N, F = man.n_coarse.sum(), man.n_tile.sum()
for rho in (0.05, 0.10, 0.20):
    k = np.ceil(rho * man.n_tile); bank = np.minimum(np.maximum(0, 16 - k), man.n_tile - k)
    rows.append(dict(rho=rho, coarse_images=int(N), fine_everywhere_V1=int(F), selected_tiles=int(k.sum()), total_over_coarse=(N + k.sum()) / N,
                     dual_everywhere_over_coarse=(N + F) / N, with_16tile_bank_over_coarse=(N + k.sum() + bank.sum()) / N,
                     series_with_lt8_selected=float((k < 8).mean()), yahoo_series_with_lt8_selected=float((k[man.benchmark.isin(YAH)] < 8).mean())))
pd.DataFrame(rows).to_csv(f"{OUT}/T5_cost_arithmetic.csv", index=False)
json.dump(dict(series=len(info), windows=int(info.n.sum()), encode_s=float(info.encode_s.sum()), total_s=float(info.total_s.sum()),
               encode_ms_per_window=float(info.encode_s.sum() / info.n.sum() * 1000), encode_share=float(info.encode_s.sum() / info.total_s.sum())),
          open(f"{OUT}/T5b_measured_eread_timing.json", "w"), indent=1)
print("P0_EVIDENCE_DONE", OUT)
