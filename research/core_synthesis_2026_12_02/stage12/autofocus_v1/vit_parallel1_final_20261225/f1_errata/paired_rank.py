"""Post-seal main contrasts. Do not import prediction code or select arms from results."""
import os,json,hashlib,sys,time,gzip,csv,itertools
from pathlib import Path as P
from collections import defaultdict
import numpy as np,pandas as pd
load=lambda p:json.loads(P(p).read_bytes())
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
ALPHA=['0.1','0.01','0.001']
ARMS={'N0_P0','M2_P0','M2_HEIGHT','M2_P2','V6_RANK','V6_FULL','V6_HEIGHT','V6_NO_D','V6_NO_T','V6_NO_SPLIT','V6_PEAK','V6_BOX','V3_D','V3_T','V3_DT','V2_SPREAD_MARK','V2_SPREAD_SAFE','V2_SPREAD_MID','V4_BOTH_P2','V4_BOTH_HEIGHT','V4_BOTH_SPREAD'}
def tables(stage,kind):
 real=stage=='REAL';paths=[P(f'private/shard{i}') for i in range(2)] if real else [P('private')/stage/'experiment'];seen=set()
 for q in paths:
  cert=load((q if real else q/'out')/(kind+'.json'));assert cert['code']==sha('code/'+('rank_eval' if kind=='rank' else 'alarms')+'.py')
  for k,h in cert['files'].items():
   assert k not in seen;seen.add(k);p=q/kind/k/'result.json.gz';assert sha(p)==h;t=json.loads(gzip.decompress(p.read_bytes()));assert t['code']==cert['code'];yield k,t['tables']
 assert len(seen)==dict(REAL=870,DEV=224,CHECK=896,SHIFT=448)[stage]
def sources(stage):
 if stage=='REAL':
  p=P('../vec870/private/list.csv');assert sha(p)==load('../vec870/out/roster.json')['list_sha'];return pd.read_csv(p,index_col='key',usecols=['key','source','scope','overlap'])
 p=P('private')/stage/'truth.json';assert sha(p)==load('out/'+stage+'_input.json')['truth'];return pd.DataFrame.from_dict({k:dict(source=str(r['family']),base=r['base'],variant=r['variant']) for k,r in load(p).items()},orient='index')
def panels(s):
 if 'variant' in s:return {stage:s}
 old=s.scope=='old';extra=s.scope=='extra';clean=s.overlap==0
 return {'U350':s[old],'U279':s[old&clean],'New472':s[extra],'New248':s[extra&clean],'Full822':s[old|extra],'Full527':s[(old|extra)&clean],'Other327':s[old&~s.source.isin(['Stock','TAO','TODS'])],'U_noYAHOO':s[old&(s.source!='YAHOO')]}
def ingest(stage,kind):
 rows=[];s=sources(stage);m='files' if kind=='rank' else 'alarms';checks=0
 if stage=='REAL' and kind=='alarm':baseline=pd.read_csv('out/replay.csv.gz',dtype={'alpha':str}).set_index(['key','method','smooth','alpha'])
 for k,t in tables(stage,kind):
  for r in t[m]:
   if kind=='alarm':
    if r['arm'] not in ARMS:continue
    assert r['tp11']+r['fn11']==r['N'] and r['tp11']+r['fp11']==r['boxes'] and r['covered']+r['fn']==r['N']
    if stage=='REAL' and int(k[1:])<=350 and r['arm'] in ('M2_P0','N0_P0') and r['alpha'] in ALPHA:
     b=baseline.loc[(k,r['arm'][:2],r['smooth'],r['alpha'])];assert all(b[a]==r[c] for a,c in zip(['tp','fp','fn','tp1','fp1','fn1','parents','N','C','P','single'],['tp','fp','fn','tp11','fp11','fn11','boxes','short_N','short_C','short_P','one_P']));checks+=1
   elif r['arm'] not in ('N0','M2','V4_BOTH','V4_UP','V4_DOWN','VEC'):continue
   rows.append(dict(key=k,**r))
 if stage=='REAL' and kind=='alarm':assert checks==4200
 x=pd.DataFrame(rows);assert set(x.key)==set(s.index);return x,s,checks

def div(a,b):return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b!=0)
class Sampling:
 def __init__(self,s):
  self.s=s;self.syn='variant' in s;labels=s.source+'_'+s.base.astype(str) if self.syn else s.source;self.blocks=sorted(labels.unique());self.ids=pd.Categorical(labels,categories=self.blocks).codes;self.members=np.eye(len(self.blocks))[self.ids].T;self.names=sorted(s.source.unique());self.groups=np.array([[labels.iloc[i] in self.blocks and s.source.iloc[i]==name for i in range(len(s))] for name in self.names],int);self.clusters=np.array([self.names.index(s.source.loc[labels==name].iloc[0]) for name in self.blocks]);n=len(self.blocks);rng=np.random.default_rng(4218402);self.draw=np.zeros((10000,n),int)
  for i in (range(len(self.names)) if self.syn else [None]):
   ix=np.flatnonzero(self.clusters==i) if self.syn else np.arange(n);inds=rng.choice(ix,size=(10000,len(ix)));np.add.at(self.draw,(np.arange(10000)[:,None],inds),1)
  self.keep=self.clusters[None,:]!=np.arange(len(self.names))[:,None];self.weights=np.vstack([np.ones(n),self.draw,self.keep]);assert (self.draw.sum(1)==n).all()
 def values(self,a,metric,den=None,factor=1):
  if metric.startswith('F1'):
   suf='11' if '11' in metric else '';Z=[];valid=[]
   if not self.syn:
    # Compute one F1 per source first. Repeated sources must count repeatedly.
    values=[]
    assert self.blocks==self.names
    for alpha in (ALPHA if 'max' in metric else ALPHA[:1]):
     tp,fp,fn=(self.members @ a[alpha][['tp'+suf,'fp'+suf,'fn'+suf]].to_numpy()).T
     values.append(np.nan_to_num(div(2*tp,2*tp+fp+fn)))
    return div(self.weights @ np.maximum.reduce(values),self.weights.sum(1))
   for source in range(len(self.names)):
    w=self.weights*(self.clusters==source);vals=[]
    for alpha in (ALPHA if 'max' in metric else ALPHA[:1]):
     q=a[alpha];v=w@(self.members@q[['tp'+suf,'fp'+suf,'fn'+suf]].to_numpy());num=2*v[:,0];vals.append(np.nan_to_num(div(num,num+v[:,1]+v[:,2])))
    Z.append(np.maximum.reduce(vals));valid.append(w.sum(1)>0)
   return div((np.array(Z)*valid).sum(0),np.sum(valid,0))
  a=a['0.1'];x=a[metric].to_numpy(float);denom=a[den].to_numpy(float) if den else np.isfinite(x).astype(float);v=self.weights@(self.members@np.stack([np.nan_to_num(x),denom],axis=1));return factor*div(v[:,0],v[:,1])

def analyse(panel,s,x,kind):
 sampler=Sampling(s);t=x[x.key.isin(s.index)];d={};res=[];leave=[]
 for (arm,sm),g in t.groupby(['arm','smooth']):
  if kind=="rank":
   if len(g)==len(s):d[arm,sm]={"0.1":g.set_index("key").loc[s.index]}
   continue
  d[arm,sm]={a:q.set_index('key').loc[s.index] for a,q in g.groupby('alpha') if len(q)==len(s)}
 def compare(arm,base,sm,metric,rule='protect',den=None,sign=1,scale=1,budget='0.1'):
  if (base,sm) not in d or (arm,sm) not in d:return
  a,b=d[arm,sm],d[base,sm]
  if budget not in a or budget not in b:return
  if budget!='0.1':a,b=({'0.1':t[budget]} for t in [a,b])
  l,r=[sampler.values(v,metric,den,scale) for v in [a,b]];delta=sign*(l-r);boot=delta[1:10001];loo=delta[10001:];valid=int(np.isfinite(boot).sum());lower,upper=np.nanpercentile(boot,[2.5,97.5]);enough=valid==10000 and len(loo)>=2 and np.isfinite(delta).all();stable=enough and min(delta[0],lower,loo.min())>0;ok=stable if rule=='stable' else delta[0]>0 if rule=='gain' else delta[0]>=0
  key=dict(panel=panel,left=arm,right=base,smooth=sm,budget=budget,metric=metric,denominator=den or 'file_or_source',sign=sign,scale=scale);res.append(dict(**key,left_value=l[0],right_value=r[0],delta=delta[0],lower=lower,upper=upper,valid=valid,loo_min=loo.min(),loo_max=loo.max(),stable=stable,rule=rule,verdict='INSUFFICIENT' if not enough else 'PASS' if ok else 'FAIL',risk='RISK_UNCERTAIN' if not enough or lower<0 else ''))
  for src,v in zip(sampler.names,loo):leave.append(dict(**key,omitted=src,delta=v))
 if kind=='alarm':
  for sm in ['Bi','CAP240']:
   for base in ['M2_P0','N0_P0']:
    for metric in ['F1max','F1fixed','F111max','F111fixed']:compare('V6_FULL',base,sm,metric,'stable' if metric=='F1max' else 'protect')
    for metric,den,rule,sign,factor in [('fp','T','stable',-1,10000),('fp_points','normal','stable',-1,100),('fn',None,'protect',-1,1),('all_missed',None,'protect',-1,1),('short_C','short_N','protect',1,1),('short_P','short_N','stable',1,1),('one_P','one_N','gain',1,1),('matched_pairs','dense','gain',1,1),('valid','dense','gain',1,1),('long_C','long_N','protect',1,1),('long_P','long_N','protect',1,1),('wrong_long','long_N','protect',-1,1)]:compare('V6_FULL',base,sm,metric,rule,den,sign,factor)
    for budget in ['K_N0','K_M2']:
     for m in ['short_C','short_P']:compare('V6_RANK',base,sm,m,'protect' if budget=='K_N0' else 'sensitivity','short_N',budget=budget)
   compare('V6_FULL','V6_HEIGHT',sm,'short_M','gain','short_N');compare('V4_BOTH_SPREAD','V4_BOTH_HEIGHT',sm,'short_M','gain','short_N');compare('V4_BOTH_SPREAD','V4_BOTH_P2',sm,'short_M','sensitivity','short_N')
   if panel in ['U350','U279']:
    for n in ['N0','M2']:
     for mode,metric in [('author','F1max'),('match','F111max')]:
      ref=load('out/checks.json')['panels'][panel][f'{n}_{sm}_{mode}'];assert abs(sampler.values(d[n+'_P0',sm],metric)[0]-ref)<=1e-9
 else:
  for sm in ['NONE','Bi','CAP240']:
   for ref in ['N0','M2','V4_UP','V4_DOWN']:
    for metric in ['VUS-PR','AP','full']:
     rule='sensitivity' if ref.startswith('V4') or metric=='full' or (sm!='NONE' and metric=='AP') else 'stable' if metric=='VUS-PR' and sm=='NONE' else 'protect';compare('V4_BOTH',ref,sm,metric,rule)
   if panel in ['U350','U279']:
    for n in ['M2','N0']:assert abs(d[n,sm]['0.1']['VUS-PR'].mean()-load('out/checks.json')['panels'][panel][n+'_'+sm])<=1e-9
 return res,leave
if __name__=='__main__':
 stage,kind=sys.argv[1:];dest=P('post')/(stage+'_'+kind);dest.mkdir();x,s,checks=ingest(stage,kind);print('INGEST',len(x),checks);x.to_csv(dest/'main.csv.gz',index=False);rows=[];drops=[]
 for panel,q in panels(s).items():
  a,b=analyse(panel,q,x,kind);rows+=a;drops+=b;print(panel,len(a))
 pd.DataFrame(rows).to_csv(dest/'paired.csv',index=False);pd.DataFrame(drops).to_csv(dest/'leave_one.csv',index=False);meta=dict(time=time.time(),checks=checks,code=sha(__file__),files={p.name:sha(p) for p in dest.iterdir()});(dest/'receipt.json').write_text(json.dumps(meta));print('DONE',stage,kind,len(rows))
