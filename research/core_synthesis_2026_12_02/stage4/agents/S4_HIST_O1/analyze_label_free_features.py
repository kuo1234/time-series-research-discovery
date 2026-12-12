#!/usr/bin/env python3
"""Exploratory association analysis: E-EXPAND X per-series scores x exposed raw-data features."""
import hashlib,json,platform
from pathlib import Path
import numpy as np,pandas as pd
import scipy
from scipy.stats import spearmanr,pearsonr
OUT=Path(__file__).resolve().parent
ROOT=Path('/Users/kuo/Desktop/code/tsrd-core/research')
SEED=20261206
np.random.seed(SEED)  # fixed for replay; this descriptive analysis uses no RNG.
score_path=ROOT/'vlm4ts_o1_temporal_scale/e_expand/results/ex_per_series.csv'
feat_path=OUT/'eexpand_X_label_free_features.csv'
ex=pd.read_csv(score_path).query("group == 'X'")
ft=pd.read_csv(feat_path)
check=ex[['series','T']].merge(ft[['series','T']],on='series',suffixes=('_score','_feature'),validate='one_to_one')
assert len(check)==188 and (check.T_score==check.T_feature).all(), 'X feature/result sequence lengths differ'
d=ex.drop(columns=['events','label_points','stratum']).merge(
    ft.drop(columns=['T']),on='series',how='inner',validate='one_to_one'
)
d['d_FIXED_MP']=d['VUS|FIXED']-d['VUS|MP']
d['d_FIXED_SubPCA']=d['VUS|FIXED']-d['VUS|SubPCA']
d['d_FIXED_DIFF']=d['VUS|FIXED']-d['VUS|DIFF']
d['period_rank1_minus_vus_win']=d['find_length_rank1']-d['vus_win']
d['period_default125']=d.find_length_rank1.eq(125)
d['T_bin']=pd.cut(d['T'],bins=[0,5000,20000,100000,1e7],labels=['≤5k','5k–20k','20k–100k','>100k']).astype(str)
d['period_ratio_bin']=pd.cut(d.period240_rank1,bins=[-1,0.10,0.25,0.5,1,2,1e6],labels=['≤.10','.10–.25','.25–.5','.5–1','1–2','>2'])

features=['T','find_length_rank1','period240_rank1','robust_iqr','robust_range_p99_p01','diff_mad','level_jump_over_iqr']
contrasts=['d_FIXED_MP','d_FIXED_SubPCA','d_FIXED_DIFF']
rows=[]
for f in features:
  for c in contrasts:
    z=d[[f,c,'family']].replace([np.inf,-np.inf],np.nan).dropna()
    if len(z)<4: continue
    rp=float(spearmanr(z[f],z[c]).statistic)
    rr=float(pearsonr(z[f],z[c]).statistic) if z[f].nunique()>1 and z[c].nunique()>1 else np.nan
    # Descriptive within-family association after subtracting each family mean; no inferential p-values.
    zr=z.copy()
    zr[f]=zr[f]-zr.groupby('family')[f].transform('mean')
    zr[c]=zr[c]-zr.groupby('family')[c].transform('mean')
    within=float(pearsonr(zr[f],zr[c]).statistic) if zr[f].nunique()>1 and zr[c].nunique()>1 else np.nan
    rows.append(dict(feature=f,contrast=c,n=len(z),spearman_pooled=rp,pearson_pooled=rr,pearson_within_family_centered=within))
assoc=pd.DataFrame(rows)
assoc.to_csv(OUT/'eexpand_X_feature_associations.csv',index=False)

strata=[]
for keycols in [['family'],['T_bin'],['period_ratio_bin'],['family','period_ratio_bin']]:
    for key,grp in d.groupby(keycols,observed=False,dropna=False):
      if len(grp)==0: continue
      if not isinstance(key,tuple): key=(key,)
      rec={'group_by':'+'.join(keycols)}
      rec.update({c:v for c,v in zip(keycols,key)})
      for c in contrasts:
        vals=grp[c].dropna().to_numpy(float)
        rec.update({f'{c}_n':len(vals),f'{c}_mean':float(vals.mean()) if len(vals) else np.nan,
                    f'{c}_median':float(np.median(vals)) if len(vals) else np.nan,
                    f'{c}_wins':int((vals>1e-12).sum()),f'{c}_losses':int((vals< -1e-12).sum())})
      rec.update({'median_T':float(grp['T'].median()),'median_period':float(grp['find_length_rank1'].median()),
                  'default_period125_pct':float(grp['period_default125'].mean())})
      strata.append(rec)
pd.DataFrame(strata).to_csv(OUT/'eexpand_X_feature_strata.csv',index=False)
d.to_csv(OUT/'eexpand_X_joined_success_failure_features.csv',index=False)

meta={'scope':'Exploratory descriptive joins only; 188 previously exposed X series. The raw-data feature file contains no label fields; VUS is an already-computed outcome from the committed per-series CSV. No p-values/CIs or model calls.',
      'scores_sha256':hashlib.sha256(score_path.read_bytes()).hexdigest(),'features_sha256':hashlib.sha256(feat_path.read_bytes()).hexdigest(),
      'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'seed':SEED,'randomness':'none; deterministic associations and group summaries','runner_sha256':hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),'n_joined':len(d),
      'period_alignment':{'metric_window_column':'vus_win','raw_find_length_rank1_equals_vus_win':int((d.find_length_rank1==d.vus_win).sum()),'n':len(d),'median_abs_difference':float(d.period_rank1_minus_vus_win.abs().median())},
      'outputs':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [OUT/'eexpand_X_feature_associations.csv',OUT/'eexpand_X_feature_strata.csv',OUT/'eexpand_X_joined_success_failure_features.csv']}}
(OUT/'feature_analysis_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
print('rows joined',len(d),'period rank1 quantiles',d.find_length_rank1.quantile([0,.25,.5,.75,1]).to_dict(),'default125%',d.period_default125.mean(),'rank1==stored VUS win',int((d.find_length_rank1==d.vus_win).sum()))
print('\nassociations')
print(assoc.to_string(index=False))
print('\nfamily and strata')
print(pd.DataFrame(strata).to_string(index=False))
