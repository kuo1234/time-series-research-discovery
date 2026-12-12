#!/usr/bin/env python3
"""Read-only descriptive recomputation from committed per-series result CSVs.
No model forward, raw series, or new labels are opened by this script. Some
inputs contain already-computed label-derived metrics and strata.
"""
from __future__ import annotations
import hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('/Users/kuo/Desktop/code/tsrd-core/research')
OUT = Path(__file__).resolve().parent
SEED = 20261206
np.random.seed(SEED)  # fixed for replay; this deterministic summary uses no RNG.
FILES = {
    'e_expand': ROOT/'vlm4ts_o1_temporal_scale/e_expand/results/ex_per_series.csv',
    'e_enc': ROOT/'vlm4ts_o1_temporal_scale/e_enc/results/ee_per_series.csv',
    'p3': ROOT/'vlm4ts_o1_temporal_scale/mm/p3_holdout_run/out/p3_per_series_arm.csv',
    'paper11': ROOT/'vlm4ts_o1_temporal_scale/paper11_scale_p0/result/p11sc_per_series_arm.csv',
    'mm2': ROOT/'vlm4ts_o1_temporal_scale/mm/mm2/results/mm2_per_series.csv',
    'qb': ROOT/'qb_numeric_baseline_2026_11_21/result/qb_per_series_arm_DEV.csv',
    'qbf': ROOT/'qbf_numeric_fusion_2026_11_22/run/metrics/qbf_per_series_arm_DEV.csv',
}

def hashfile(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def paired_summary(df, left, right, keycols, metric, study, groupcol=None):
    if 'arm' in df.columns:
        a=df[df.arm==left][keycols+[metric]].rename(columns={metric:'left'})
        b=df[df.arm==right][keycols+[metric]].rename(columns={metric:'right'})
        m=a.merge(b,on=keycols,validate='one_to_one')
    else:
        a_col = f'{metric}|{left}' if f'{metric}|{left}' in df.columns else left
        b_col = f'{metric}|{right}' if f'{metric}|{right}' in df.columns else right
        m=df[keycols+[a_col,b_col]].rename(columns={a_col:'left',b_col:'right'})
    if groupcol is not None and groupcol not in m.columns:
        m=m.merge(df[keycols+[groupcol]].drop_duplicates(),on=keycols,validate='one_to_one')
    m=m.dropna(subset=['left','right']).copy()
    m['delta']=m.left-m.right
    rows=[]
    groups=[('ALL',m)] if groupcol is None else list(m.groupby(groupcol,dropna=False))
    for g,x in groups:
        d=x.delta.to_numpy(float)
        rows.append(dict(study=study,contrast=f'{left}-{right}',group_by=groupcol or 'all',group=str(g),n=len(d),mean_delta=float(np.mean(d)),median_delta=float(np.median(d)),left_mean=float(x.left.mean()),right_mean=float(x.right.mean()),wins=int((d>1e-12).sum()),losses=int((d< -1e-12).sum()),ties=int((np.abs(d)<=1e-12).sum())))
    return rows,m

def main():
    data={k:pd.read_csv(v) for k,v in FILES.items()}
    summaries=[]; extremes=[]; detail=[]

    # E-EXPAND X, exact pairwise wins against strong numerical methods.
    ex=data['e_expand'].query("group == 'X'").copy()
    for base in ['MP','SubPCA','POLY','IForest','DIFF','CHRONOS','TIMESFM']:
        for gcol in [None,'family','stratum']:
            rows,m=paired_summary(ex,'FIXED',base,['series'],'VUS','E-EXPAND X',gcol)
            summaries.extend(rows)
    comp=['MP','SubPCA','POLY','IForest','DIFF','CHRONOS','TIMESFM']
    ex['best_numeric']=ex[[f'VUS|{c}' for c in comp]].max(axis=1)
    ex['best_numeric_arm']=ex[[f'VUS|{c}' for c in comp]].idxmax(axis=1).str.replace('VUS|','',regex=False)
    ex['delta_vs_best_numeric']=ex['VUS|FIXED']-ex['best_numeric']
    for _,r in ex.sort_values('delta_vs_best_numeric').head(12).iterrows():
        extremes.append(dict(study='E-EXPAND X',series=r.series,family=r.family,stratum=r.stratum,T=int(r['T']),events=int(r.events),label_points=int(r.label_points),left='FIXED',right=r.best_numeric_arm,left_vus=r['VUS|FIXED'],right_vus=r.best_numeric,delta=r.delta_vs_best_numeric,comparison='vs best of MP/SubPCA/POLY/IForest/DIFF/Chronos/TimesFM (per-series oracle; descriptive)'))
    for _,r in ex.sort_values('delta_vs_best_numeric',ascending=False).head(12).iterrows():
        extremes.append(dict(study='E-EXPAND X',series=r.series,family=r.family,stratum=r.stratum,T=int(r['T']),events=int(r.events),label_points=int(r.label_points),left='FIXED',right=r.best_numeric_arm,left_vus=r['VUS|FIXED'],right_vus=r.best_numeric,delta=r.delta_vs_best_numeric,comparison='vs best of MP/SubPCA/POLY/IForest/DIFF/Chronos/TimesFM (per-series oracle; descriptive)'))
    bins=pd.cut(ex['T'],bins=[0,5000,20000,100000,1e7],labels=['≤5k','5k–20k','20k–100k','>100k'])
    ex['T_bin']=bins.astype(str)
    for base in comp:
        rows,_=paired_summary(ex,'FIXED',base,['series'],'VUS','E-EXPAND X', 'T_bin')
        summaries.extend(rows)
    # exact baseline family and labelled strata for the headline methods
    for base in ['MP','SubPCA','POLY','DIFF','CHRONOS']:
        rows,_=paired_summary(ex,'FIXED',base,['series'],'VUS','E-EXPAND X', 'family')
        rows += paired_summary(ex,'FIXED',base,['series'],'VUS','E-EXPAND X', 'stratum')[0]
        summaries.extend(rows)

    # E-ENC Z: CLIP comparison and controls, per-family / event-length stratum.
    ee=data['e_enc'].query("group == 'Z'").copy()
    for base in ['PIX','RVIT','SubPCA','DIFF','CHRONOS','TIMESFM']:
        for gcol in [None,'family','stratum']:
            rows,_=paired_summary(ee,'FIXED',base,['series'],'VUS','E-ENC Z',gcol)
            summaries.extend(rows)

    # P3 UCR/WSD: preserve each family, calculate Pearson/Spearman and oracle.
    p3=data['p3'].pivot(index=['family','oid','T','n_events'],columns='arm',values='VUS').reset_index()
    for fam,x in p3.groupby('family'):
        for base in ['M0','MP','POLY','AP_k1_ovl','AP_med_self']:
            d=x.AP_k3_ovl-x[base]
            summaries.append(dict(study='P3 '+fam,contrast=f'AP_k3_ovl-{base}',group_by='family',group=fam,n=len(x),mean_delta=d.mean(),median_delta=d.median(),left_mean=x.AP_k3_ovl.mean(),right_mean=x[base].mean(),wins=int((d>1e-12).sum()),losses=int((d< -1e-12).sum()),ties=int((np.abs(d)<=1e-12).sum())))
        best=np.maximum(x.AP_k3_ovl,x.MP)
        summaries.append(dict(study='P3 '+fam,contrast='oracle max(OEWK,MP)',group_by='family',group=fam,n=len(x),mean_delta=float(np.mean(best-x.AP_k3_ovl)),median_delta=float(np.median(best-x.AP_k3_ovl)),left_mean=float(best.mean()),right_mean=float(x.AP_k3_ovl.mean()),wins=int((x.MP>x.AP_k3_ovl).sum()),losses=int((x.AP_k3_ovl>x.MP).sum()),ties=int((np.abs(x.AP_k3_ovl-x.MP)<=1e-12).sum())))
        corrp=float(x.AP_k3_ovl.corr(x.MP,method='pearson'))
        corrs=float(x.AP_k3_ovl.corr(x.MP,method='spearman'))
        detail.append(dict(study='P3 '+fam, n=len(x), mean_OEWK=float(x.AP_k3_ovl.mean()),mean_MP=float(x.MP.mean()),mean_M0=float(x.M0.mean()),oracle_OEWK_MP=float(best.mean()),pearson_OEWK_MP=corrp,spearman_OEWK_MP=corrs, n_MP_better=int((x.MP>x.AP_k3_ovl).sum()), n_OEWK_better=int((x.AP_k3_ovl>x.MP).sum()),median_T=float(x['T'].median()),median_events=float(x.n_events.median())))
        for _,r in x.assign(delta_OEWK_MP=x.AP_k3_ovl-x.MP).sort_values('delta_OEWK_MP').head(8).iterrows():
            extremes.append(dict(study='P3 '+fam,series=r.oid,family=fam,stratum='',T=int(r['T']),events=int(r.n_events),label_points='',left='OEWK(AP_k3_ovl)',right='MP',left_vus=r.AP_k3_ovl,right_vus=r.MP,delta=r.delta_OEWK_MP,comparison='per-series VUS; low tail'))
        for _,r in x.assign(delta_OEWK_MP=x.AP_k3_ovl-x.MP).sort_values('delta_OEWK_MP',ascending=False).head(8).iterrows():
            extremes.append(dict(study='P3 '+fam,series=r.oid,family=fam,stratum='',T=int(r['T']),events=int(r.n_events),label_points='',left='OEWK(AP_k3_ovl)',right='MP',left_vus=r.AP_k3_ovl,right_vus=r.MP,delta=r.delta_OEWK_MP,comparison='per-series VUS; high tail'))

    # Paper11: repeated benchmark/source views, not independent samples.
    p11=data['paper11']
    pv=p11.pivot(index=['benchmark','series','T','stratum'],columns='arm',values='VUS').reset_index()
    for base in ['FIXED','DIFF','MP','SubPCA','POLY','CHRONOS']:
        d=pv.FULL-pv[base]
        summaries.append(dict(study='Paper11',contrast=f'FULL-{base}',group_by='all_series_weighted',group='ALL11_series_weighted',n=len(d),mean_delta=float(d.mean()),median_delta=float(d.median()),left_mean=float(pv.FULL.mean()),right_mean=float(pv[base].mean()),wins=int((d>1e-12).sum()),losses=int((d< -1e-12).sum()),ties=int((np.abs(d)<=1e-12).sum())))
        for gcol in ['benchmark','stratum']:
            for g,x in pv.groupby(gcol,dropna=False):
                d=x.FULL-x[base]
                summaries.append(dict(study='Paper11',contrast=f'FULL-{base}',group_by=gcol,group=str(g),n=len(d),mean_delta=float(d.mean()),median_delta=float(d.median()),left_mean=float(x.FULL.mean()),right_mean=float(x[base].mean()),wins=int((d>1e-12).sum()),losses=int((d< -1e-12).sum()),ties=int((np.abs(d)<=1e-12).sum())))

    # Q-B and Q-BF direct descriptive recomputations from archived per-series VUS.
    # Report both sequence-weighted and benchmark-equal means; neither replaces
    # the sealed inferential/bootstrap results in the source documents.
    qb=data['qb'].pivot(index=['benchmark','series'],columns='arm',values='VUS')
    qbf=data['qbf'].pivot(index=['benchmark','series'],columns='arm',values='VUS')
    qbf_pairs=[('MIX','INC'),('MIX','FP'),('MIX','A16_RAW'),('MIX','A240_RAW')]
    qb_pairs=[('FP','A16_RAW'),('FP','A16_ZN'),('INC','B16_RAW'),('INC','B16_ZN'),
              ('INC','B60_RAW'),('INC','B60_ZN'),('INC','B240_RAW'),('INC','B240_ZN')]
    for study,p,pairs in [('Q-B',qb,qb_pairs),('Q-BF',qbf,qbf_pairs)]:
        for left,right in pairs:
            if left not in p.columns or right not in p.columns:
                continue
            z=p[[left,right]].dropna()
            d=z[left]-z[right]
            by_benchmark=z.reset_index().groupby('benchmark',dropna=False).apply(
                lambda g: (g[left]-g[right]).mean(), include_groups=False
            )
            detail.append(dict(study=study,contrast=f'{left}-{right}',n_series=len(d),
                mean_delta_series_weighted=float(d.mean()),median_delta=float(d.median()),
                mean_delta_benchmark_equal=float(by_benchmark.mean()),n_benchmarks=len(by_benchmark),
                n_left_better=int((d>1e-12).sum()),n_right_better=int((d< -1e-12).sum()),
                n_ties=int((np.abs(d)<=1e-12).sum())))

    pd.DataFrame(summaries).drop_duplicates().to_csv(OUT/'per_series_group_recompute.csv',index=False)
    pd.DataFrame(extremes).to_csv(OUT/'per_series_extremes.csv',index=False)
    pd.DataFrame(detail).to_csv(OUT/'per_series_key_checks.csv',index=False)
    manifest={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'seed':SEED,'randomness':'none; deterministic paired arithmetic and summaries','runner_sha256':hashfile(Path(__file__).resolve()),'inputs':{k:{'path':str(v),'sha256':hashfile(v),'rows':int(len(data[k]))} for k,v in FILES.items()},'outputs':{p.name:hashfile(p) for p in [OUT/'per_series_group_recompute.csv',OUT/'per_series_extremes.csv',OUT/'per_series_key_checks.csv']},'scope':'Existing committed per-series result CSVs only; no model forward, raw series, or new label access. Inputs contain already-computed label-derived metrics and strata.'}
    (OUT/'recompute_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'manifest':str(OUT/'recompute_manifest.json'),'key_checks':detail},indent=2,ensure_ascii=False))

if __name__=='__main__': main()
