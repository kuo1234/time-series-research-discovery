"""Add simple numeric-control measurements to a completed remote probe."""
import pathlib, pandas as pd, numpy as np, json
out=pathlib.Path.home()/"tsad_next_round_20261113/real_probe/run2"
raw=pathlib.Path.home()/"vlm4ts_phase_r/g1_nab/VLM4TS_Adet/data/raw/exchange-2_cpc_results.csv"
x=pd.read_csv(raw).value.to_numpy(float)
from scipy.signal import detrend
x=detrend(x);x=(x-x.min())/(x.max()-x.min())
d=pd.read_csv(out/"probe_scores.csv")
rows=[]
for r in d.drop_duplicates("probe").itertuples():
    y=x.copy(); a,b=int(r.span_start),int(r.span_end)
    y[a:b]=np.linspace(y[a-1],y[b],b-a+2)[1:-1]
    # First-difference and rolling-median residual controls, measured in the
    # edited interval plus its two boundary differences.
    dlo=max(0,a-1); dhi=min(len(x)-1,b)
    d1=np.diff(x);d1y=np.diff(y)
    before_d1=float(np.mean(np.abs(d1[dlo:dhi+1])))
    after_d1=float(np.mean(np.abs(d1y[dlo:dhi+1])))
    medx=pd.Series(x).rolling(31,center=True,min_periods=1).median().to_numpy()
    medy=pd.Series(y).rolling(31,center=True,min_periods=1).median().to_numpy()
    rb=float(np.mean(np.abs(x[a:b]-medx[a:b])))
    ra=float(np.mean(np.abs(y[a:b]-medy[a:b])))
    rows.append({"probe":r.probe,"center":int(r.center),"firstdiff_abs_mean_before":before_d1,
                 "firstdiff_abs_mean_after":after_d1,"firstdiff_delta_after_minus_before":after_d1-before_d1,
                 "rolling_median31_abs_resid_before":rb,"rolling_median31_abs_resid_after":ra,
                 "rolling_median31_resid_delta_after_minus_before":ra-rb,
                 "waveform_abs_l1_total":float(np.abs(y-x).sum())})
s=pd.DataFrame(rows);s.to_csv(out/"numeric_controls.csv",index=False)
scores=pd.read_csv(out/"probe_scores.csv")
summ={"probe_count":int(len(s)),"source_count":1,"arms":{},"numeric_controls":rows,
      "interpretation":"Exploratory one-series counterfactual assay. Negative detector score_drop means score increased after repair. P-only mean final-token score; no B3 support, no three-scale stitch, one target and eight sham placements."}
for arm,g in scores.groupby("arm"):
    target=float(g[g.probe=="target"].score_drop.iloc[0]); sh=g[g.probe.str.startswith("sham")].score_drop.to_numpy()
    summ["arms"][arm]={"target_score_drop":target,"sham_mean_score_drop":float(sh.mean()),
                       "sham_median_score_drop":float(np.median(sh)),
                       "target_minus_sham_median_gap":float(target-np.median(sh)),
                       "sham_min":float(sh.min()),"sham_max":float(sh.max()),
                       "max_abs_noop_delta":float(g.noop_delta.abs().max()),
                       "max_render_pixel_error":float(g.render_max_abs.max())}
(out/"summary.json").write_text(json.dumps(summ,indent=2))
print(json.dumps(summ,indent=2))
