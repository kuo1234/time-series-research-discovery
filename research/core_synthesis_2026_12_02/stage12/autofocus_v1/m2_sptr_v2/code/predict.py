from core import *
import gzip,itertools
from functools import lru_cache
from scipy.stats import rankdata
from multiprocessing import get_context
@lru_cache(None)
def sequences(m,n):return np.asarray(list(itertools.combinations_with_replacement(range(m),n)))
def project(p,l,r,w):
 # Isotonic L1 after removing mandatory spacing. A lexicographically first
 # optimum has each block at a clipped observed breakpoint.
 p=np.sort(p);j=np.arange(len(p));t=p-w//2-j*w;u=np.clip(t,l,r-len(p)*w)
 if np.all(u[1:]>=u[:-1]):return u+j*w
 v=np.unique(u);c=v[sequences(len(v),len(t))];return c[abs(c-t).sum(1).argmin()]+j*w
def run(k):
 z=read_sp(k);T=int(meta.at[k,'T']);l,r,p0=z['l'],z['r'],z['p0'];origin=z['start']
 tok=get_npz(S/'private'/(k+'.token.npz'),tokens[k]);vc=get_npz(VC/'private'/(k+'.fine.npz'),vec[k]);f=MP/'private'/(k+'.json.gz');assert sha(f)==mp[k]
 m=json.loads(gzip.decompress(f.read_bytes()))['M2'];jj=m['Bi']['0.1'];assert len(jj['parents'])==len(l)
 g,st=data(k);idx=np.searchsorted(st+60,np.arange(T),'right');rel=np.arange(T)-st[idx];c=rel//4;assert np.array_equal(st[idx]+4*c,origin)
 w60=np.sort(g.reshape(-1,15,15).astype(float),1)[:,-4:].mean(1)[idx,c]
 def robust(v):
  med=np.median(v,0);return (v-med)/np.maximum(1.4826*np.median(abs(v-med),0),.001)
 stable=np.sort(np.stack([robust(v) for v in vc['halves']]),0)[1][idx,c]
 curves=[curve(*data(k,w),T,w) for w in ([480,240] if T>=2640 else [240])];d=rd.fuse(curves+[curve(g,st,T)]);assert ah(d,'<f8')==rec.loc[(k,'H'),'raw_sha']
 dr=rankdata(d)/T;sr=rankdata(stable)/T
 values=dict(CONS=np.minimum(dr,sr),W60=w60,STABLE=stable,HIGH=vc['high'],ADAPT=vc['ADAPT'],SHIFT=np.minimum(dr,np.roll(sr,T//2)))
 assert all(np.isfinite(x).all() for x in values.values())
 def local(t,u,v,rev=False):
  s=origin[t];start=max(s,u);end=min(s+4,v);off=np.arange(start,end)-s
  if rev:off=3-off
  return start+tok['dual'][idx[t],s-st[idx[t]]+off].argmax()
 result={};rows=[];rng=np.random.default_rng([20261231,int(k[1:])]);parents=[]
 for budget in budgets:
  packs={}
  for i,(u,v,p) in enumerate(zip(l,r,p0)):
   J=jj['parents'][i];assert (J['a'],J['b'],J['p'])==(u,v,p) and J['ps']==jj['out']['P2'][i][-1]
   seeds=[p] if budget=='ONE' else J['ps'];K=len(seeds);assert 1<=K<=min(4,v-u) and p in seeds
   h=sorted([p]+[m['l'][j] for j in J['L'][:K-1]]);assert len(h)==K
   arms=dict(RAW=seeds,DUAL=[local(t,u,v) for t in seeds]);assert arms['DUAL'][seeds.index(p)]==z['pk_DUAL'][i]
   if budget=='MULTI':arms.update(HEIGHT=h,HEIGHT_DUAL=[local(t,u,v) for t in h])
   edges=[u]+[(x+y)//2+1 for x,y in zip(seeds,seeds[1:])]+[v]
   for name,value in values.items():
    chosen=[x+value[x:y].argmax() for x,y in zip(edges,edges[1:])];arms[name]=[local(t,x,y) for t,x,y in zip(chosen,edges,edges[1:])]
    if name=='CONS':arms['CONS_SEED']=chosen;arms['CONS_REV']=[local(t,x,y,True) for t,x,y in zip(chosen,edges,edges[1:])]
   for width in widths:
    w=min(width,(v-u)//K);start={arm:project(pp,u,v,w) for arm,pp in arms.items()}
    for b in range(20):start['RND%02d'%b]=u+np.sort(rng.choice(v-u-K*(w-1),K,replace=False))+np.arange(K)*(w-1)
    for arm,x in start.items():
     assert len(x)==K and u<=x[0] and x[-1]+w<=v and (np.diff(x)>=w).all()
     if width==1 and arm=='RAW':assert np.array_equal(x,seeds)
     packs.setdefault((width,arm),[]).extend([[i,t,t+w] for t in x])
  for (width,arm),q in packs.items():
   ar=np.asarray(q,dtype='<i8');result[f'{budget}_{width}_{arm}']=ar;rows.append(dict(key=k,budget=budget,width=width,arm=arm,slots=len(ar),points=(ar[:,2]-ar[:,1]).sum(),interval_sha=ah(ar,'<i8')))
 f=P/(k+'.npz');assert not f.exists();np.savez_compressed(f,**result);return k,sha(f),rows
if __name__=='__main__':
 print('START predict',stamp());save(O/'freeze.json',dict(time=stamp(),code=seal('predict'),parents={str(p):h for p,h in links.items()},numpy=np.__version__,pandas=pd.__version__))
 with get_context('fork').Pool(8) as pool:out=pool.map(run,keys,chunksize=1)
 rows=[r for _,_,rr in out for r in rr];assert len(rows)==129*310;write(rows,'receipts.csv.gz');save(O/'pred_seal.json',dict(time=stamp(),freeze=sha(O/'freeze.json'),files={k:h for k,h,_ in out},receipts=sha(O/'receipts.csv.gz')));print('DONE predict',stamp(),len(rows))
