from core import *
import gzip
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.special import ndtri
from multiprocessing import get_context
from sklearn.metrics import average_precision_score
sig=lock('report',['report.py']);verify_old();r=roster();pr=load(O/'pred_seal.json');done=load(O/'done.json');ac=load(O/'access.json');assert done['access']==sha(O/'access.json') and ac['prediction']==sha(O/'pred_seal.json') and pr['time']<ac['time']<done['time']
assert set(done['files'])==set(pr['files'])==set(r[r.scope!='old'].index)
oldfiles=load(V/'out/pred_seal.json')['files'];old=V/'out';read=lambda p:pd.read_csv(p,float_precision='round_trip');prior=read(old/'files.csv').set_index('key');assert set(prior.index)==set(oldfiles)
b0=M/'scores_official.csv';assert sha(b0)=='a5dff71afbe9a494d66cd29cd40d2f495b3cc41682a4de93cd76d2cf27d366a8';hist=read(b0).set_index(read(b0).columns[0]);rc0=read(old/'receipts.csv.gz');box0=read(old/'paired_boxes.csv.gz');scores0=read(old/'scores.csv.gz');off0=read(old/'official.csv')
def count(s,e,L,R):
 I=[];J=[]
 for i,(x,z) in enumerate(zip(np.searchsorted(e,L,'right'),np.searchsorted(s,R))):I.extend([i]*(z-x));J.extend(range(x,z))
 if not I:return 0
 g=csr_matrix((np.ones(len(I)),(I,J)),shape=(len(L),len(s)));return int((maximum_bipartite_matching(g,perm_type='column')>=0).sum())
def audit(k):
 oldkey=k in oldfiles;p=(V if oldkey else Path('.'))/'private/curves'/(k+'.json');assert sha(p)==(oldfiles if oldkey else pr['files'])[k];j=load(p);assert j['T']==r.at[k,'T'] and j['private_sha']==sha(p.with_suffix('.npz'))
 d=dict(key=k,scope=r.at[k,'scope'],T=int(r.at[k,'T']),source=r.at[k,'source'],overlap=int(r.at[k,'overlap']),B=j['B'],accept=j['accept'],device=j.get('device','old'))
 if oldkey:
  for c in ['M2','VEC','N_short','N_one','events','positives','AP_M2','AP_VEC','boost']:d[c]=prior.at[k,c]
  d['B0']=hist.at[r.at[k,'file'],'B0'];assert abs(d['M2']-hist.at[r.at[k,'file'],'AF'])<1e-9;return d,None,None
 res=P/'done'/(k+'.json.gz');assert done['files'][k]==sha(res);t=json.loads(gzip.decompress(res.read_bytes()));d.update(t['official']);assert t['receipt']==pr['files'][k]
 for c in ['N_short','N_one','events','positives']:d[c]=t[c]
 y=np.load(P/'truth'/(k+'.npz'))['y'].astype(bool);assert y.sum()==d['positives'] and len(y)==d['T'];s,e=np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2).T;assert len(s)==d['events'];short=e-s<=60
 with np.load(p.with_suffix('.npz')) as a:
  vals={}
  for arm in ['M2','VEC','B0']:
   h=next(row for row in j['rows'] if row['arm']==arm)['score_sha'];x=a[h];assert ah(x,'<f8')==h and np.isfinite(x).all();vals[arm]=x
   if arm=='B0':continue
   d['AP_'+arm]=average_precision_score(y,x);ew=lambda v:pd.Series(v,dtype=float).ewm(span=max(1,len(y)//100)).mean().values;H=(ew(x)+ew(x[::-1])[::-1])/2;mask=H>H.mean()+ndtri(.9)*H.std();l,b=np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2).T
   if arm=='M2':assert mask.sum()==j['B']
   peak=np.array([i+np.argmax(x[i:h]) for i,h in zip(l,b)],dtype=int)
   for v in [v for v in t['handoff'] if v['arm']==arm]:
    w=np.minimum(b-l,v['width']);u=np.maximum(l,np.minimum(peak-w//2,b-w));z=u+w;assert v['slots']==len(l) and v['points']==w.sum() and v['empty']==sum(not y[i:h].any() for i,h in zip(u,z))
    for g in range(5):
     for name,sel in [('short',short),('long',~short),('one',(e-s)==1)]:assert v[name+str(g)]==count(s[sel],e[sel],np.maximum(l,u-g),np.minimum(b,z+g))
  assert (vals['VEC']>=vals['M2']).all();d['boost']=int((vals['VEC']>vals['M2']).sum());assert d['boost']<=j['active']
 return d,t,j['rows']
print('START report',stamp());
with get_context('fork').Pool(8) as pool:results=pool.map(audit,list(r.index),chunksize=1)
files=pd.DataFrame([u[0] for u in results]).set_index('key');files['delta']=files.VEC-files.M2;assert len(files)==870 and files['T'].sum()==33768217
sc=[];bo=[];of=[];rc=[]
for row,t,j in results:
 if t is None:continue
 for metric,z in zip(t['metrics'],j,strict=True):
  assert metric.pop('top')==z['top_sha'] and all(metric[n]==z[n] for n in ['key','arm','rep','changed','eligible']) and metric['points']==row['B'];rc.append(z)
  if z['arm'] in t['official']:
   val=metric['vus'];o=t['official'][z['arm']];assert abs(val-o)<1e-9;of.append(dict(key=z['key'],arm=z['arm'],fast=val,official=o,error=abs(val-o)))
  if z['arm']!='B0':sc.append(metric)
 bo+=t['handoff']
cat=lambda a,b:pd.concat([a,pd.DataFrame(b)],ignore_index=True);scores=cat(scores0,sc);off=cat(off0,of);box=cat(box0,bo);receipts=cat(rc0,rc);assert len(scores)==56550 and not scores.duplicated(['key','arm','rep']).any() and off.error.max()<1e-9 and len(off)==2260 and len(box)==5220
avg=scores.groupby(['key','arm']).mean(numeric_only=True).drop(columns=['rep']);assert len(avg)==870*18 and avg.points.groupby(level=0).nunique().max()==1 and (avg.short-avg.gain+avg.loss).groupby(level=0).std().max()<1e-9
oldmask=files.scope=='old';extra=files.scope=='extra';tune=files.scope=='tune';clean=files.overlap==0
scopes={'New472':extra,'New248':extra&clean,'Full822':~tune,'Full527':~tune&clean,'U350':oldmask,'U279':oldmask&clean,'Tuning48':tune,'All870':files['T']>0}
assert [int(m.sum()) for m in scopes.values()]==[472,248,822,527,350,279,48,870]
for name in ['New472','Full822','U350','All870']:
 for src in sorted(files.loc[scopes[name],'source'].unique()):scopes[name+'_'+src]=scopes[name]&(files.source==src)
for dev in ['secondary','primary']:
 use=extra&(files.device==dev)
 if use.any():scopes['New_'+dev]=use
stats=[];controls=[];handoff=[];leave=[]
for name,mask in scopes.items():
 a=files[mask];ks=a.index;d=a.delta;grp=a.groupby('source').delta.agg(['sum','count']);draw=np.random.default_rng(4218402).integers(len(grp),size=(10000,len(grp)));dist=grp['sum'].values[draw].sum(1)/grp['count'].values[draw].sum(1);lo,hi=np.quantile(dist,[.025,.975]) if len(grp)>1 else [np.nan,np.nan]
 stats.append(dict(scope=name,files=len(a),sources=len(grp),B0=a.B0.mean(),M2=a.M2.mean(),VEC=a.VEC.mean(),delta=d.mean(),equal_delta=a.groupby('source').delta.mean().mean(),low=lo,high=hi,drop_two=d.drop(d.nlargest(2).index).mean(),wins=(d>1e-9).sum(),losses=(d< -1e-9).sum(),changed=(a.boost>0).sum(),AP_M2=a.AP_M2.mean(),AP_VEC=a.AP_VEC.mean()))
 if len(grp)>1:
  for src in grp.index:leave.append(dict(scope=name,omit=src,delta=d[a.source!=src].mean()))
 for arm in sorted(avg.index.get_level_values('arm').unique()):
  u=avg.xs(arm,level='arm').loc[ks];controls.append(dict(scope=name,arm=arm,files=len(a),vus=u.vus.mean(),delta=(u.vus-a.M2).mean(),**u.drop(columns='vus').sum().to_dict()))
 for (arm,w),g in box[box.key.isin(ks)].groupby(['arm','width']):
  z=g.drop(columns='width').sum(numeric_only=True);handoff.append(dict(scope=name,arm=arm,width=w,**z.to_dict(),proximity=np.mean([z['short'+str(i)] for i in range(5)])))
summary=pd.DataFrame(stats);assert abs(summary.set_index('scope').at['U350','VEC']-.6814336133722468)<1e-9
outputs={'files.csv':files.reset_index(),'official.csv':off,'scores.csv.gz':scores,'receipts.csv.gz':receipts,'boxes.csv.gz':box,'handoff.csv':handoff,'summary.csv':summary,'controls.csv':controls,'leave.csv':leave}
for n,v in outputs.items():pd.DataFrame(v).to_csv(O/n,index=False)
save(O/'score_seal.json',dict(time=stamp(),code=sig,done=sha(O/'done.json'),outputs={n:sha(O/n) for n in outputs}));print(summary.head(8).to_string(index=False));print('DONE report',stamp())
