"""Independent PR104 audit of published per-series metrics, no model/label access.

Usage: python recompute_review.py [repository_path] [output_directory]
Only committed metric CSVs are read. Repository files are never changed.
"""
from pathlib import Path
import sys, json, hashlib, subprocess
import numpy as np
import pandas as pd

REPO = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'repo'
OUT = Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).parent/'review_outputs'
REVISION = '0b152cfddc3fbf884ba24d8c2f5c9cfd86290e92'
actual_revision = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
if actual_revision != REVISION:
    raise RuntimeError(f'Expected revision {REVISION}; found {actual_revision}')
ROOT = REPO/'research/core_synthesis_2026_12_02/stage5/agents'
OUT.mkdir(parents=True,exist_ok=True)
STRATA=['ALL','UCR','MULTI','NONUCR','UCR_SHORT','UCR_LONG','MULTI_SHORT','MULTI_LONG']
rows=[]
verification=[]
input_hashes={}

def read(rel):
    p=ROOT/rel
    input_hashes[str(p.relative_to(REPO))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return pd.read_csv(p)

def subset(d,s):
    if s=='ALL': return d
    if s in ['UCR','MULTI','NONUCR']: return d[d.stratum.eq(s)]
    st,half=s.rsplit('_',1)
    return d[d.stratum.eq(st)&d.event_length_half.eq(half)]

def contrast(d,ac,bc,rng,stage,s,method,metric='VUS_PR',scope='ALL'):
    g=d.groupby('group',sort=True)[[ac,bc]].mean()
    assert g.notna().all().all()
    x=(g[ac]-g[bc]).to_numpy(dtype=float)
    boots=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1)
    lo,hi=np.percentile(boots,[2.5,97.5])
    r=dict(stage=stage,scope=scope,contrast=method,stratum=s,metric=metric,
           sequences=len(d),groups=len(x),A_mean_group=g[ac].mean(),B_mean_group=g[bc].mean(),
           difference=x.mean(),ci_low_2_5=lo,ci_high_97_5=hi,
           positive_groups=int((x>0).sum()),negative_groups=int((x<0).sum()))
    rows.append(r)
    return r

def compare_published(r,p):
    keys=['difference','ci_low_2_5','ci_high_97_5']
    verification.append(dict(stage=r['stage'],scope=r['scope'],contrast=r['contrast'],stratum=r['stratum'],metric=r['metric'],
         **{k+'_recomputed_minus_published':float(r[k]-p[k]) for k in keys}))

for stage,seed,comparisons in [
 ('P1',202712080101,[('M4','PCW_x30',STRATA),('M1','PCW_x30',STRATA),('M3','M1',STRATA),('M2','M1',STRATA),('M4','M3',STRATA)]),
 ('P2',202712080201,[('M5b','PCW_x30',STRATA),('M5','M4',STRATA),('M6','M4',STRATA),('M5b','M6',STRATA),('M5b','M5',STRATA),('M5b','PCW_k3',['UCR']),('M5b','RAW_k3',['ALL'])])]:
    df=read(f'S5_{stage}/results/S5_{stage}_PER_SERIES_OOF_METRICS.csv')
    pub=read(f'S5_{stage}/results/S5_{stage}_GROUP_BOOTSTRAP.csv')
    assert not df.duplicated(['series','method']).any()
    assert df.groupby('group').fold.nunique().max()==1
    rng=np.random.default_rng(seed)
    for a,b,strata in comparisons:
        for s in strata:
            sub=subset(df,s)
            for metric in ['VUS_PR','AUC_PR']:
                w=sub.pivot(index=['series','group'],columns='method',values=metric).reset_index()
                r=contrast(w,a,b,rng,stage,s,a+'-'+b,metric)
                p=pub[pub.contrast.eq(a+'-'+b)&pub.stratum.eq(s)&pub.metric.eq(metric)].iloc[0]
                compare_published(r,p)

df=read('S5_P3/results/D3_D4_PER_SERIES.csv')
pub=read('S5_P3/results/D3_D4_GROUP_BOOTSTRAP.csv')
rng=np.random.default_rng(202712080301)
for a in ['R','D4']:
    for b in ['PCW_x30','PCW_k3','M5','RAW_k3']:
        for s in STRATA:
            r=contrast(subset(df,s),a+'_VUS_PR',b+'_VUS_PR',rng,'P3_DEV_A',s,a+'-'+b)
            p=pub[pub.contrast.eq(a+'-'+b)&pub.stratum.eq(s)].iloc[0]
            compare_published(r,p)

devb=read('S5_P3/results/DEV_B_PER_SERIES_METRICS.csv')
pub=read('S5_P3/results/DEV_B_GROUP_BOOTSTRAP.csv')
proto={'G6d6389bc3b33','G79bab158ebeb','G7f61bb3c10e6','Gc47be4b1840e'}
rng=np.random.default_rng(202712080301)
for scope,d in [('ALL_DEV_B',devb),('EXCLUDE_PROTO4',devb[~devb.group.isin(proto)])]:
    for s in STRATA[:4]:
        r=contrast(subset(d,s),'R_VUS_PR','PCW_x30_VUS_PR',rng,'P3_DEV_B',s,'R-PCW_x30',scope=scope)
        p=pub[pub.scope.eq(scope)&pub.stratum.eq(s)].iloc[0]
        compare_published(r,p)

d1=read('S5_P3/results/D1_PER_SERIES.csv')
d1rows=[]
for s in STRATA:
    d=subset(d1,s)
    for arm in ['RAW_k3','RAW_x30','PCW_k3','PCW_x30']:
        a,b='expert_'+arm+'_VUS_PR','lab_'+arm+'_VUS_PR'
        g=d.groupby('group',sort=True)[[a,b]].mean()
        d1rows.append(dict(stratum=s,arm=arm,groups=len(g),expert_mean=g[a].mean(),lab_mean=g[b].mean(),difference=(g[a]-g[b]).mean()))
pd.DataFrame(d1rows).to_csv(OUT/'D1_recomputed.csv',index=False)

details={}
for s in STRATA[:4]:
    d=subset(devb,s).copy()
    d['delta']=d.R_VUS_PR-d.PCW_x30_VUS_PR
    g=d.groupby('group').delta.mean()
    loo=(g.sum()-g)/(len(g)-1)
    details[s]={'series_n':len(d),'groups_n':len(g),'series_equal_delta':d.delta.mean(),
                'group_equal_delta':g.mean(),'group_sd':g.std(ddof=1),
                'positive':int((g>0).sum()),'negative':int((g<0).sum()),
                'zero':int((g==0).sum()),'leave_one_group_out_min':loo.min(),'leave_one_group_out_max':loo.max(),
                'worst_groups':g.nsmallest(5).to_dict(), 'best_groups':g.nlargest(5).to_dict()}
g=devb.groupby('group').stratum.nunique()
mixed=devb[devb.group.isin(g[g>1].index)].astype(object)
details['mixed_stratum_groups']=mixed.where(pd.notna(mixed), None).to_dict('records')
rec=pd.DataFrame(rows)
v=pd.DataFrame(verification)
rec.to_csv(OUT/'recomputed_contrasts.csv',index=False)
v.to_csv(OUT/'published_vs_recomputed.csv',index=False)
(OUT/'devb_sensitivity_descriptive.json').write_text(json.dumps(details,indent=2,allow_nan=False)+'\n')
(OUT/'input_sha256.json').write_text(json.dumps(input_hashes,indent=2)+'\n')
metadata=dict(revision=REVISION,numpy_version=np.__version__,pandas_version=pd.__version__,
    level_of_reproduction='Reaggregation of committed per-series metrics; no raw inference or sealed-label access',
    n_boot=10000,recomputed_contrasts=len(rec),
    max_abs_difference=float(v.filter(like='recomputed_minus').abs().max().max()),
    outputs_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob('*')) if p.name!='reproduction_metadata.json' and p.is_file()})
(OUT/'reproduction_metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
print('RECOMPUTED CONTRASTS',len(rec),'MAX ERROR',v.filter(like='recomputed_minus').abs().max().max())
print(rec[(rec.stage.eq('P3_DEV_B'))|(rec.stratum.eq('ALL')&rec.metric.eq('VUS_PR'))].to_string(index=False))
print('DEV_B DESCRIPTIVE SENSITIVITY',json.dumps(details,indent=2))
print('D1',pd.DataFrame(d1rows).query("stratum in ['ALL','UCR']").to_string(index=False))
