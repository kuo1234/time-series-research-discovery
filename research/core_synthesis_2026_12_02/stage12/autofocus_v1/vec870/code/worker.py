from pathlib import Path as P
import os,sys,json,hashlib,datetime,inspect,gzip,time
import numpy as np,pandas as pd
from scipy.special import ndtri
from multiprocessing import get_context
import fastvus
from TSB_AD.evaluation.basic_metrics import generate_curve

def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ah(x,t):return hashlib.sha256(np.asarray(x,t).tobytes()).hexdigest()
def read(p):return json.loads(P(p).read_bytes())
def bounds(m):return np.flatnonzero(np.diff(np.r_[0,m,0])).reshape(-1,2).T
def hit(m,l,r):
 c=np.r_[0,np.cumsum(m,dtype='i4')];return c[r]>c[l]
def ranked(x,n):
 m=np.zeros(len(x),bool);m[np.argsort(-x,kind='stable')[:n]]=True;return m
def interval(d,y,s,e):
 T=len(d);ew=lambda x:pd.Series(x,dtype=float).ewm(span=max(1,T//100),adjust=True).mean().to_numpy();H=(ew(d)+ew(d[::-1])[::-1])/2
 l,r=bounds(H>H.mean()+ndtri(.9)*H.std());p=np.array([i+d[i:j].argmax() for i,j in zip(l,r)],dtype=int);one=e-s==1;short=e-s<=60
 def links(x,z,sel):
  start=ans=0
  for i,j in zip(np.searchsorted(e[sel],x,'right'),np.searchsorted(s[sel],z)):
   h=max(i,start)
   if h<j:ans+=1;start=h+1
  return ans
 for width in (3,5,9):
  w=np.minimum(r-l,width);u=np.clip(p-w//2,l,r-w);v=u+w;stats=dict(width=width,slots=len(u),points=int(w.sum()),empty=int((~hit(y,u,v)).sum()))
  for g in range(5):
   x=np.maximum(u-g,l);z=np.minimum(v+g,r)
   for n,sel in [('short',short),('one',one),('long',~short)]:stats[n+str(g)]=links(x,z,sel)
  yield stats

def run(k):
 dst=P('done')/(k+'.json.gz');meta=shard[k];receipt=P('inbox')/(k+'.json');curves=receipt.with_suffix('.npz');assert sha(receipt)==meta['receipt']
 if dst.exists():
  done=json.loads(gzip.decompress(dst.read_bytes()));assert done['receipt']==meta['receipt'] and done['script']==sha(__file__);return
 j=read(receipt);assert j['key']==k and sha(curves)==j['private_sha']
 with np.load(curves) as z:out=dict(z)
 assert all(ah(v,'<f8')==h for h,v in out.items()) and len(j['rows'])==66
 with np.load(P('truth')/(k+'.npz')) as z:y=z['y'].astype(int);w=int(z['w'])
 assert ah(y,'i1')==meta['label'] and w==meta['w'] and len(y)==j['T']
 s,e=bounds(y);short=e-s<=60;base=ranked(out[j['rows'][0]['score_sha']],j['B']);before=hit(base,s,e);cache={};metrics=[];handoff=[];official={}
 assert j['rows'][0]['arm']=='M2'
 for t in j['rows']:
  h=t['score_sha'];d=out[h];arm=t['arm']
  if h not in cache:
   q=ranked(d,j['B']);assert ah(q,'i1')==t['top_sha'];a,b=bounds(q);now=hit(q,s,e);z=(d-d.min())/np.ptp(d) if np.ptp(d) else d*0
   v=float(fastvus.vus_pr(z,y,w));assert np.isfinite(v)
   cache[h]=dict(vus=v,short=int((now&short).sum()),one=int((now&(e-s==1)).sum()),long=int((now&~short).sum()),gain=int((now&~before&short).sum()),loss=int((~now&before&short).sum()),FP=int((~hit(y,a,b)).sum()),segments=len(a),normal=int(q[y==0].sum()),swap=int((q&~base).sum()),top=t['top_sha'])
  assert cache[h]['top']==t['top_sha']
  if arm in ['M2','VEC','B0']:
   if arm!='M2' and h==j['rows'][0]['score_sha']:o=official['M2']
   else:
    z=(d-d.min())/np.ptp(d) if np.ptp(d) else d*0;o=float(generate_curve(y,z,w,'opt',250)[-1])
   assert abs(o-cache[h]['vus'])<1e-9,(k,arm,o,cache[h]['vus']);official[arm]=o
   if arm!='B0':
    for row in interval(d,y,s,e):handoff.append(dict(key=k,arm=arm,**row))
  metrics.append(dict(key=k,arm=arm,rep=t['rep'],changed=t['changed'],eligible=t['eligible'],points=j['B'],**cache[h]))
 payload=dict(key=k,receipt=meta['receipt'],script=sha(__file__),metrics=metrics,handoff=handoff,official=official,positives=int(y.sum()),events=len(s),N_short=int(short.sum()),N_one=int((e-s==1).sum()))
 tmp=dst.with_suffix('.tmp');tmp.write_bytes(gzip.compress(json.dumps(payload,allow_nan=False).encode(),mtime=0));os.replace(tmp,dst);print('OK',k,flush=True)
if __name__=='__main__':
 assert sha(inspect.getfile(generate_curve))=='1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707' and sha(fastvus.__file__)=='73898e1ccace3e8c12109b8f59ff87dff1d6fc35d2a69f89ff201dd0c39eee4d'
 packet=read('job.json');shard=packet['jobs'];assert packet['worker']==sha(__file__)
 with get_context('fork').Pool(int(os.environ.get('NCPU','10'))) as pool:pool.map(run,sorted(shard,key=lambda k:-shard[k]['cost']),chunksize=1)
 print('DONE',len(shard))
