"""Rebuild pooled counts and source-wise F1 for every arm, including unsuccessful controls."""
import gzip,json,sys,hashlib
from pathlib import Path as P
import pandas as pd
import numpy as np
root=P(sys.argv[1]);a=root/'alarm';dest=root/sys.argv[2];dest.mkdir();alpha=['0.1','0.01','0.001']
roster=pd.read_csv(a/'roster.csv',keep_default_na=False,dtype=str);assert len(roster)==2438 and not roster.duplicated(['split','key']).any();roster.loc[roster.split!='REAL','source']='F'+roster.family
r=roster[roster.split=='REAL'];keep=r.overlap=='0';u=r.panel=='U350';e=r.panel=='New472';members={'U279':r[u&keep],'New248':r[e&keep],'Full822':r[u|e],'Full527':r[(u|e)&keep],'Other327':r[u&~r.source.isin(['Stock','TAO','TODS'])],'U_noYAHOO':r[u&(r.source!='YAHOO')],'Old129':r[r.dual=='1']}
extra=pd.concat([v.assign(panel=k) for k,v in members.items()]);lookup=pd.concat([roster,extra])[['split','key','panel','source']];assert not lookup.duplicated(['panel','key']).any()
maincols='tp fp fn tp11 fp11 fn11 boxes points fp_points normal T positive N covered no_event all_missed normal_peaks repeat seeds P Pmulti matched_pairs valid wrong_long dense one_N one_C one_P one_M short_N short_C short_P short_M long_N long_C long_P long_M near1 near2 near4 near12 five win_points'.split()
axes=['split','panel','source','arm','smooth','alpha'];sums=[];first=True;count=0
with gzip.open(dest/'events.csv.gz','wt',compresslevel=3,newline='') as f:
 for t in pd.read_csv(a/'alarms.csv.gz',dtype={'alpha':str,'seed_rep':str},chunksize=60000):
  count+=len(t);evt=[c for c in t if c in ('run','split','panel','key','arm','smooth','alpha','seed_rep','N','covered','P','Pmulti','five','win_points','near1','near2','near4','near12','wrong_long','matched_pairs','valid') or c.endswith(('_N','_C','_P','_M','_kept','_lost','_new','_neither'))];t[evt].to_csv(f,index=False,header=first);first=False
  g=t[['split','key','arm','smooth','alpha']+maincols].merge(lookup,on=['split','key'],how='inner');g['files']=1;g['window_files']=g.five.notna().astype(int);g['clean_active']=((g.no_event==1)&(g.boxes>0)).astype(int);sums.append(g.groupby(axes,sort=False).sum(numeric_only=True))
assert count==json.loads((a/'receipt.json').read_bytes())['rows']['alarms'];print('EVENTS',count,flush=True)
x=pd.concat(sums).groupby(level=axes).sum().reset_index();del sums
x.loc[x.window_files==0,['five','win_points']]=np.nan
for suf,label in [('','author'),('11','match')]:
 tp=x['tp'+suf];fp=x['fp'+suf];fn=x['fn'+suf];x[label+'_zero']=(2*tp+fp+fn==0).astype(int);x[label+'_F1']=(2*tp/(2*tp+fn+fp)).fillna(0);x[label+'_precision']=tp/(tp+fp);x[label+'_recall']=tp/(tp+fn)
 x[label+'_duplicate']=tp-x.tp11
x.to_csv(dest/'source.csv',index=False);print('SOURCES',len(x),flush=True)
# Alpha selection is within source, separately for author and one-to-one.
b=x[x.alpha.isin(alpha)].copy();b['order']=b.alpha.map(dict(zip(alpha,range(3))));g=axes[:-1];b=b.sort_values(g+['order']);grp=b.groupby(g,sort=False);b['n_alpha']=grp.alpha.transform('size')
for l in ['author','match']:
 m=l+'_F1';b[l+'_max']=grp[m].transform('max').where(b.n_alpha.eq(3));b[l+'_tied']=b[m].eq(b[l+'_max']);b[l+'_chosen']=b[l+'_tied']&b.groupby(g)[l+'_tied'].cumsum().eq(1)
b[g+['alpha','n_alpha']+[k for k in b if k.startswith(('author','match_'))]].to_csv(dest/'f1_by_source.csv',index=False)
group=[c for c in axes if c!='source'];s=x.groupby(group,sort=True);t=s[maincols+['files','window_files','clean_active']].sum();t.loc[t.window_files==0,['five','win_points']]=np.nan;t['sources']=s.size();t[['author_F1','match_F1']]=s[['author_F1','match_F1']].mean();t=t.reset_index();mx=b[b.alpha=='0.1'].groupby(group[:-1])[['author_max','match_max']].mean().reset_index();t=t.merge(mx,on=group[:-1],how='left');t.loc[~t.alpha.isin(alpha),['author_max','match_max']]=np.nan;t['empty_per_10k']=10000*t.fp/t['T'];t['normal_pct']=100*t.fp_points/t.normal;t['short_primary_rate']=t.short_P/t.short_N;t['short_multi_rate']=t.short_M/t.short_N;t['zero_event_activation']=t.clean_active/t.no_event;t['fragmentation']=t.wrong_long/t.long_N;t.to_csv(dest/'summary.csv',index=False)
for panel in ['U350','U279']:
 for name in ['N0','M2']:
  for smooth in ['Bi','CAP240']:
   q=t[(t.panel==panel)&(t.arm==name+'_P0')&(t.smooth==smooth)&(t.alpha=='0.1')];assert len(q)==1
   for l in ['author','match']:
    ref=json.loads(P('out/checks.json').read_bytes())['panels'][panel][name+'_'+smooth+'_'+l];assert abs(q.iloc[0][l+'_max']-ref)<1e-9
# V5: all files and the strictly matched active subset, separately.
v=pd.read_csv(a/'outside.csv.gz').drop(columns=['panel','row_id','seed_rep']).merge(lookup,on=['split','key']);s=[]
for scope,y in [('all',v),('abstain_selected',v[(v.active==1)&(v.budget=='K')])]:
 h=y.groupby(['panel','arm','budget']);z=h.sum(numeric_only=True,min_count=1);z['files']=h.size();s.append(z.reset_index().assign(subset=scope))
pd.concat(s).to_csv(dest/'outside_summary.csv',index=False)
# V7: present reported image costs once per key, not once per arm.
meta=json.loads(P('out/OLD_maps.json').read_bytes());cert=json.loads(P('out/score7.json').read_bytes());assert len(cert['files'])==129;records=[]
for k,d in cert['files'].items():
 p=P('private/OLD/score7')/(k+'.json');assert hashlib.sha256(p.read_bytes()).hexdigest()==d;m=meta['files'][k]
 for r in json.loads(p.read_bytes()):
  assert r['key']==k;records.append(dict(**r,split='REAL',panel='Old129',run=roster.run.iloc[0],cache_sha=m['sha'],encode_images_shared=m['images'],encode_seconds_shared=m['seconds'],replay_mae=m['mae'],replay_max=m['mx'],replay_corr=m['corr'],bit_exact=m['exact'],embedding_dim=896,blocks=12))
v=pd.DataFrame(records);v['smooth']=v.smooth.fillna('Bi');v.to_csv(dest/'layer_phase.csv.gz',index=False);assert not v.duplicated(['key','arm','smooth']).any();print('DONE',len(t),len(v))
with (dest/'receipt.json').open('x') as f:json.dump({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.iterdir() if p.name!='receipt.json'},f,sort_keys=True)
