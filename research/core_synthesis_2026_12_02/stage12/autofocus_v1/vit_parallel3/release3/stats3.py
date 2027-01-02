"""Rebuild comparisons from anonymous public tables. Python 3.12 / NumPy 1.26 / pandas 2.3."""
from pathlib import Path
import csv,gzip,json,sys,hashlib
import numpy as np,pandas as pd
assert __debug__
root,dest=map(Path,sys.argv[1:3]);dest.mkdir()
def read(path,**kw):return pd.read_csv(root/(path+'.csv.gz'),**kw)
def writer(name,cols,compress=False):
 f=(gzip.open(dest/(name+'.csv.gz'),'xt',compresslevel=3) if compress else (dest/(name+'.csv')).open('x'));files.append(f);w=csv.writer(f,lineterminator='\n');w.writerow(cols.split());return w.writerow
files=[];pair=writer('paired','panel family mode arm ref metric estimate reference delta lower upper leave_min leave_max valid denom direction stable role',True);leave=writer('leave_one','panel family mode arm ref metric dropped delta',True);order=writer('bootstrap_order','panel block source files draw_sha256');src=writer('by_source','panel arm source files VUS delta_sum wins losses ties net_share positive_share');local=writer('local','panel curve sm budget arm K short one long pair normal repeat window11 near1 near2 near4 near12 size2_5 size6_60');rand=writer('random','panel group metric n mean min max');gates=writer('gates','panel test condition passed');match=writer('matched_risk','panel arm sm risk j_ref limit denominator base_short j value short status gap');sens=writer('sensitivity','panel arm n NONE AP full Bi CAP240 source_equal negative_sum');flow=writer('flows','panel arm ref s11 s10 s01 s00 l11 l10 l01 l00');alarm=writer('alarm','panel arm sm alpha TP FP FN TP11 FP11 FN11 points wrong fragments Cs C1 Cl Cp Ps P1 Pl Pp all_missed active');hs=writer('handoff','panel arm H0_views K visible ready moved H1_short H1_one H1_long H1_pairs H2_short H2_one H2_long H2_pairs lost_long max11 safe_short offered11 long_kept possible joint')
ro=pd.read_csv(root/'roster.csv').set_index('key').join(read('stats/counts').set_index('key').drop(columns='split'));assert ro.index.is_unique and len(ro)==3590
old=ro.scope=='old';new=ro.scope=='extra';un=ro.overlap==0;panels=dict(U350=old,U279=old&un,Minus3=old&~ro.source.isin(['Exathlon','YAHOO','WSD']),Other327=old&~ro.source.isin(['Stock','TAO','TODS']),New472=new,New248=new&un,REST150=old&un&(ro['T']>20000),Old129=old&un&(ro['T']<=20000),NoYahoo=old&(ro.source!='YAHOO'),Tuning48=ro.scope=='tune')
for s in ['DEV3','CHECK3','SHIFT3']:panels[s]=ro.split==s
for l in ['4800_0','4800_1','30000_0']:panels['STRESS3_'+l]=ro.variant.str.endswith('_'+l)
print({p:int(m.sum()) for p,m in panels.items()});assert panels['REST150'].sum()==150
r=read('rank/rank',usecols='key arm smooth VUS-PR AP full fast250'.split());r=r.join(ro[['variant','source','scope']],on='key');r['VUS']=r['VUS-PR'].fillna(r.fast250)
a=read('alarm/alarms',dtype={'alpha':str});a['active']=(a.points>0).astype(int)
w=read('local/windows',usecols=lambda x:x!='hit_ids');h=read('handoff/availability');flow0=read('local/four');flow0=flow0[(flow0.curve=='M2')&(flow0.sm=='Bi')&(flow0.budget=='K')];basecols='K short one long pair normal repeat window11 near1 near2 near4 near12 size2_5 size6_60'.split()
main=(w.sm=='Bi')&(w.budget=='K');m0=w.loc[main&(w.curve=='M2')];a0=a[(a.sm=='Bi')&(a.alpha=='0.1')];raw=r[r.smooth=='NONE']
def desc(frame,groups,cols,how='sum'):
 x=frame.join(ro[['source','variant','scope']],on='key') if 'scope' not in frame else frame
 return x.groupby(['scope','variant',*groups],sort=True)[cols].agg(how)
variant=desc(raw,['arm'],['VUS','AP','full'], 'mean').join(desc(raw,['arm'],['VUS'],'count').rename(columns={'VUS':'valid'})).join(desc(a0,['arm'],['active','FP','wrong','Cs','Cl','Ps','Pl']));variant.to_csv(dest/'by_variant.csv');desc(m0,['arm'],basecols).to_csv(dest/'variant_local.csv');desc(ro.reset_index(),[],['T','N','short','one','long','pairs','normal']).to_csv(dest/'variant_denoms.csv')
summary={};check={}
for panel,mask in panels.items():
 q=ro[mask];idx=q.index;syn=q.split.iloc[0]!='REAL';names=sorted(q.source.unique());ng=len(names)
 if syn:
  groups=q.groupby('block').source.first();assert list(groups.index)==list(range(len(groups)));g=np.array([names.index(x) for x in groups]);ids=q.block.to_numpy()
 else:g=np.arange(ng);ids=np.array([names.index(x) for x in q.source])
 n=len(g);rng=np.random.default_rng(4218402);wt=np.zeros((10000,n),int)
 for sl in ([np.flatnonzero(g==j) for j in range(ng)] if syn else [np.arange(n)]):np.add.at(wt,(np.arange(10000)[:,None],rng.choice(sl,(10000,len(sl)))),1)
 draw=hashlib.sha256(wt.astype('<i4').tobytes()).hexdigest();weights=np.vstack([np.ones(n),wt,g[None,:]!=np.arange(ng)[:,None]]);print(panel,len(q),draw[:9],flush=True)
 for j in range(n):order([panel,j,names[g[j]],int((ids==j).sum()),draw])
 def agg(v):
  v=np.asarray(v,float);out=np.zeros((n,*v.shape[1:]));np.add.at(out,ids,v);return out
 def sums(v):return weights@agg(v)
 def ratio(x,y):return np.divide(x,y,out=np.full_like(x,np.nan),where=y>0)
 def comp(kind,mode,arm,ref,metric,u,v,den,sign=1,role='explore'):
  d=u-v;ds=d[1:10001];valid=int(np.isfinite(ds).sum());ok=ng>=2 and np.isfinite(d).all();ci=np.percentile(ds,[2.5,97.5]) if ok else [np.nan]*2;l=d[10001:];st=bool(ok and min(d[0]*sign,min(ci)*sign,max(ci)*sign,min(l*sign))>0);tag=[panel,kind,mode,arm,ref,metric]
  pair([*tag,u[0],v[0],d[0],*ci,min(l) if ok else np.nan,max(l) if ok else np.nan,valid,den,sign, int(st) if ok else 'INSUFFICIENT',role]);
  for name,t in zip(names,l):leave([*tag,name,t])
  return dict(delta=float(d[0]),lo=float(ci[0]),hi=float(ci[1]),worst=float(min(l)),stable=st) if ok else dict(stable=False,status='INSUFFICIENT')
 def sub(df):return df[df.key.isin(idx)]
 def gate(test,label,passed):
  gates([panel,test,label,int(passed)]);check.setdefault(test,[]).append(bool(passed))
 qc=sub(r);qa=sub(a);qw=sub(w);out=summary[panel]={};refs=['M2','W2_L4']+(['N0'] if 'N0' in set(qc.arm) else []);core=panel in ['U350','U279','CHECK3','SHIFT3'];real=panel in ['U350','U279'];rawq=qc[qc.smooth=='NONE'].pivot(index='key',columns='arm',values='VUS').loc[idx];valid=rawq.M2.notna();den=sums(valid);assert rawq.notna().eq(valid,axis=0).all().all()
 for mode,col in [('NONE','VUS'),('NONE','full'),('NONE','AP'),('Bi','VUS'),('CAP240','VUS')]:
  t=qc[qc.smooth==mode].pivot(index='key',columns='arm',values=col).loc[idx].dropna(axis=1,how='all');vals=sums(t.fillna(0))/den[:,None];vv=dict(zip(t.columns,vals.T));out[mode+'_'+col]={a0:float(vv[a0][0]) for a0 in ['M2','W2_L4','R1','MASS','UP4']}
  for arm,x in vv.items():
   for ref in refs+(['MASS','UP4','SHIFT'] if arm=='R1' else []):
    if arm==ref:continue
    primary=panel=='U350' and mode=='NONE' and col=='VUS' and arm=='R1' and ref in refs
    role=('primary' if ref=='M2' else 'ordered_not_reached') if primary else ('diagnostic' if arm.startswith('PERM') else 'explore')
    z=comp('rank',mode,arm,ref,col,x,vv[ref],int(den[0]),role=role)
    if arm=='R1' and mode=='NONE' and col=='VUS':
     out['vs_'+ref]=z
     if ref=='M2':
      if panel=='U350':gate('primary','stable_vs_M2',z['stable'])
      if panel in ['CHECK3','SHIFT3']:gate('transfer','stable_vs_M2',z['stable'])
      if panel=='U279':gate('transfer','lower_positive',z['lo']>0)
      if panel in ['Minus3','New248']:gate('transfer','positive',z['delta']>0)
    if real and arm=='R1' and ref=='M2' and (mode!='NONE' or col!='VUS'):gate('transfer',mode+col,x[0]>=vv[ref][0])
 for arm in rawq:
  delta=rawq[arm]-rawq.M2;grouped=delta.groupby(q.source);net=delta.sum();gain=grouped.sum().clip(lower=0).sum();m=rawq[arm].groupby(q.source).mean()
  for name,v in grouped:
   src([panel,arm,name,v.count(),m[name],v.sum(),(v>1e-12).sum(),(v< -1e-12).sum(),(v.abs()<=1e-12).sum(),v.sum()/net if abs(net)>1e-12 else '',max(0,v.sum())/gain if gain>1e-12 else ''])
  sens([panel,arm,int(den[0]),rawq[arm].mean(),*(out[k].get(arm,'') if arm in out[k] else qc.loc[(qc.arm==arm)&(qc.smooth==mode),col].mean() for k,mode,col in [('NONE_AP','NONE','AP'),('NONE_full','NONE','full'),('Bi_VUS','Bi','VUS'),('CAP240_VUS','CAP240','VUS')]),m.mean(),grouped.sum().clip(upper=0).sum()])
 def random(group,metric,arr):
  if len(arr):assert len(arr)==20;rand([panel,group,metric,len(arr),np.mean(arr),min(arr),max(arr)])
 random('PERM','fast250',[rawq[k].mean() for k in rawq if k.startswith('PERM')]);random('PERM','AP',qc[qc.arm.str.startswith('PERM')].groupby('arm').AP.mean().tolist())
 for key,gg in qw.groupby(['curve','sm','budget','arm']):local([panel,*key,*gg[basecols].sum()])
 flows=sub(flow0).groupby(['arm','ref'])[list(flow0.columns[7:])].sum();
 for key,row in flows.iterrows():flow([panel,*key,*row]);
 for key,row in sub(h).groupby('arm')[list(h.columns[3:])].sum().iterrows():
  hs([panel,key,*row]);assert row.max11>=row.H1_short+row.H1_long and row.safe_short>=row.H1_short and row.long_kept==row.H1_long
  if real:gate('H',key+'_room',row.max11>row.H1_short+row.H1_long)
  if key=='L1_SAFE':out['H']=[int(row.H1_short),int(row.H2_short),int(row.safe_short),int(row.max11)]
 df=qw[(qw.sm=='Bi')&(qw.budget=='K')&(qw.curve=='M2')].groupby('arm')[basecols].sum();out['local']={k:df.loc[k].to_dict() for k in ['A','C','D','L1_SAFE','L2_GUARD_LOCK2']}
 for tag in ['RAND','L1_RAND','L2_RAND']:
  for col in ['short','long','normal','repeat']:random(tag,col,df.loc[df.index.str.startswith(tag),col].tolist())
 if core:
  for col in ['one','pair','window11','normal']:gate('L1',col,(df.loc['L1_SAFE',col]-df.loc['A',col])*(-1 if col=='normal' else 1)>=0)
  lost=int(flows.loc[('L1_SAFE','A'),'l10']);out['long_lost']=lost;gate('L1','lost_long_zero',lost==0)
  for col in ['short','long','one','pair','normal']:gate('L2','vs_D_'+col,(df.loc['L2_GUARD_LOCK2',col]-df.loc['D',col])>=0 if col!='normal' else df.loc['L2_GUARD_LOCK2',col]<df.loc['D',col])
  gate('L2','vs_C_short',df.loc['L2_GUARD_LOCK2','short']>df.loc['C','short']);gate('L2','vs_C_normal',df.loc['L2_GUARD_LOCK2','normal']<=df.loc['C','normal'])
 for (sm,bd),gg in qw.groupby(['sm','budget']):
  mode=sm+'_'+bd
  for col,de in [('short','short'),('long','long'),('normal','K'),('repeat','K'),('one','one'),('pair','pairs'),('window11','N')]:
   d0=sums(q[de]) if de!='K' else None
   if col=='short' and mode!='Bi_K':gg=gg[gg.arm.isin(['A','C','D','L1_SAFE','L2_GUARD_LOCK2'])]
   if col=='long' and mode=='Bi_K':gg=gg[gg.arm.isin(['A','B','C','D','L1_SAFE','L2_GUARD_LOCK2'])]
   t=gg.pivot(index='key',columns=['curve','arm'],values=col).loc[idx];units=gg.pivot(index='key',columns=['curve','arm'],values='K').loc[idx] if de=='K' else None
   vs=sums(t);ds=sums(units) if de=='K' else np.broadcast_to(d0[:,None],vs.shape);res=dict(zip(t.columns,ratio(vs,ds).T));base=res['M2','A']
   for (curve,arm),x in res.items():
    if curve=='M2' and arm=='A' or 'RAND' in arm:continue
    if mode!='Bi_K' and arm not in ('L1_SAFE','D','L2_GUARD_LOCK2'):continue
    if col!='short' and arm not in ['L1_SAFE','D','C','L2_GUARD_LOCK2','A','B']:continue
    for control in (['A','C','D'] if arm=='L2_GUARD_LOCK2' else ['A']):
     z=comp('local',mode,curve+':'+arm,'M2:'+control,col,x,res['M2',control],int(ds[0,t.columns.get_loc((curve,arm))]),-1 if de=='K' else 1,'secondary' if (curve,arm,col,mode)==('M2','L1_SAFE','short','Bi_K') else 'explore')
     if core and curve=='M2' and arm=='L1_SAFE' and col=='short':
      if mode=='Bi_K':gate('L1','short_stable',z['stable']);out['short_effect']=z
      else:gate('L1',mode+'_short',x[0]>=base[0])
   if bd=='K' and col=='short':out['interaction_'+sm]=comp('E',mode,'R1:SAFE-A','M2:SAFE-A',col,res['R1','L1_SAFE']-res['R1','A'],res['M2','L1_SAFE']-base,d0[0]);
 def fscore(x):
  den=2*x[...,0]+x[...,1]+x[...,2];return np.divide(2*x[...,0],den,out=np.zeros_like(den),where=den>0)
 def f1(x):
  if not syn:
   z=fscore(x);return weights@np.column_stack((z[:,0],z.max(1)))/weights.sum(1)[:,None]
  out=np.zeros((len(weights),2));groups=np.zeros(len(out))
  for j in range(ng):
   sel=g==j;u=weights[:,sel];z=fscore((u@x[sel].reshape(-1,9)).reshape(-1,3,3));out[:,0]+=z[:,0];out[:,1]+=z.max(1);groups+=u.sum(1)>0
  return out/groups[:,None]
 for key,row in qa.groupby(['arm','sm','alpha'])[list(a.columns[5:])].sum().iterrows():alarm([panel,*key,*row])
 for sm,tab in qa.groupby('sm'):
  res={};ts=sums(q['T']);ns=sums(q.normal);names9='author_fixed author_max 11_fixed 11_max empty_per_10k normal_rate FN missed_files fragments'.split()
  for arm,gg in tab.groupby('arm'):
   gg=gg.set_index(['alpha','key'])[list(a.columns[5:])];cube=agg(np.stack([gg.loc[j].loc[idx].to_numpy() for j in ['0.1','0.01','0.001']],axis=1));risk=weights@cube[:,0,[1,7,2,17,8]];risk[:,0]*=10000/ts;risk[:,1]/=ns;res[arm]=np.column_stack([f1(cube[:,:,:3]),f1(cube[:,:,3:6]),risk]);
   if real and arm=='R1':
    for ref in ['M2','N0']:
     cand=gg.loc['K_'+ref].loc[idx];refrow=tab[(tab.arm==ref)&(tab.alpha=='0.1')].set_index('key').loc[idx];assert cand.points.equals(refrow.points)
     for m in ['Cs','Cl','Ps','Pl']:gate('alarm',sm+'_equal_'+ref+m,cand[m].sum()>=refrow[m].sum())
  for arm,rr in res.items():
   for ref in refs:
    if ref==arm:continue
    for i,col in enumerate(names9):
     z=comp('alarm',sm,arm,ref,col,rr[:,i],res[ref][:,i],int(([ng]*4+[ts[0],ns[0],q.N.sum(),len(q),q.long.sum()])[i]),1 if i<4 else -1)
     if arm=='R1' and real and ref in ['M2','N0'] and i!=8:gate('alarm',sm+ref+col,z['stable'] if i in (1,4,5) else z['delta']*(1 if i<4 else -1)>=0)
  if sm=='Bi':out['alarm']={n:res[n][0].tolist() for n in refs+['R1']}
 if panel=='U350':assert abs(out['alarm']['M2'][1]-.5826128577048081)<1e-9
print('risk grids',flush=True)
from collections import defaultdict
lookup={k:[p for p,m in panels.items() if m[k]] for k in ro.index};grids=defaultdict(lambda:np.zeros((61,3),dtype='i8'))
with gzip.open(root/'alarm/grid.csv.gz','rt') as f:
 for s,k,arm,sm,line in __import__('itertools').islice(csv.reader(f),1,None):
  vals=np.fromstring(line.replace(';',','),sep=',',dtype='i8').reshape(61,3)
  for p in lookup[k]:grids[p,arm,sm]+=vals
for (p,arm,sm),x in sorted(grids.items()):
 ref=grids[p,'M2',sm];q=ro[panels[p]]
 for c,den in enumerate([q['T'].sum(),q.normal.sum()]):
  for j in [0,20,40]:
   limit=ref[j,c];opts=np.flatnonzero(x[:,c]<=limit);b=max(opts,key=lambda z:(x[z,2],-x[z,c],z)) if len(opts) else None
   match([p,arm,sm,c,j+20,limit,den,ref[j,2],*(['','','','unreachable',''] if b is None else [b+20,x[b,c],x[b,2],'matched' if (limit-x[b,c])*20<=limit else 'within_cap_only',limit-x[b,c]])])
for f in files:f.close()
(dest/'summary.json').write_text(json.dumps(summary,allow_nan=False,indent=1,default=lambda v:v.item()));print({k:(len(v),sum(v),all(v)) for k,v in check.items()})
