from core import *
from multiprocessing import get_context
from legacy import *
import gzip
from scipy.stats import rankdata
N=Path('../m2_n0_cpu_v1');MP=Path('../m2_multipeak_cpu_v1');oldvec=Path('../m2_vec_v1');SP=Path('../m2_sptr_v1')
def pin(p,h):assert sha(p)==h,p.name;return load(p)['files']
npins=pin(N/'out/pred_seal.json','447127dea5180f1942bb14d5b16a4e731c0d6d5169d9fe3a5a2355cabfa0955a');mpins=pin(MP/'out/pred_seal.json','6920d3061bfb30dc303502167ff09cf1cba426be1c4fbb131f5d3590ccbc9589');assert sha(SP/'out/replay.csv')=='841233a233737d32f6d38f36581479ff9395a45f655a89ea9053622531d9c741'
token=pd.read_csv(SP/'out/replay.csv',index_col='key').private_sha;fine=pd.read_csv(oldvec/'out/replay.csv',index_col='key').private_sha
assert set(cohort)==set(npins)==set(mpins) and set(panel)==set(token.index)==set(fine.index)
def stable(h,T):
 st=np.unique(np.r_[np.arange(0,T-59,60),T-60]);assert h.shape==(8,len(st),15) and np.isfinite(h).all();m=np.median(h,axis=1,keepdims=True);z=(h-m)/np.maximum(1.4826*np.median(abs(h-m),axis=1,keepdims=True),.001);idx=np.searchsorted(st+60,np.arange(T),'right');return np.sort(z,axis=0)[1][idx,(np.arange(T)-st[idx])//4]
def replay(k,d):
 p=N/'private'/(k+'.npz');q=MP/'private'/(k+'.json.gz');assert sha(p)==npins[k] and sha(q)==mpins[k];old=json.loads(gzip.decompress(q.read_bytes()))
 with np.load(p) as x:
  assert np.array_equal(x['M2_NONE'],d);n0=x['N0_NONE'];b0=x['B0_new_NONE']
  for name,v in [('N0',n0),('M2',d)]:
   l,r=natural(v);z=norm(v);pr=prominence(v,z,l,r);assert np.array_equal(l,old[name]['l']) and np.array_equal(pr,old[name]['pr'])
   for s in ['Bi','CAP240']:
    h=hcurve(v,s);assert np.array_equal(x[name+'_'+s],h)
    for a in ['0.1','0.01','0.001']:
     b=np.flatnonzero(np.diff(np.r_[0,h>thresh(h,a),0])).reshape(-1,2);o=old[name][s][a]['out'];g=[];p3=[]
     for i,(u,w) in enumerate(b):
      p,L,R,Q,ps=select(v,z,h,u,w,l,pr);assert o['P2'][i]==[u,w,i,ps] and o['P0'][i]==[u,w,i,[p]];g.append((u,w,p))
      if h[u:w].max()>thresh(h,'.01') or v[p]>thresh(v,'.01'):
       level=thresh(h,a);hi=np.flatnonzero(h[u:w]>=level+.5*(h[u:w].max()-level))+u
       p3+=split(max(u,min(ps[0],hi[0])-2),min(w,max(ps[-1],hi[-1])+3),i,ps,[valley(v,z,t,j) for t,j in zip(ps,ps[1:])])
     assert len(o['P2'])==len(b) and o['P3']==p3 and np.array_equal(x[f'{name}_{s}_{a}0'],np.asarray(g).reshape(-1,3))
 return n0,b0

def one(k):
 p=P/'inputs'/(k+'.npz');flag=p.with_suffix('.json')
 if flag.exists():assert load(flag)['lock']==sig and load(flag)['sha']==sha(p);return k,sha(flag)
 d,v,cs,B=base(k);T=len(d);assert np.isfinite(d).all() and T==meta.at[k,'T'];out=dict(d=d,vec=v,**{'w'+str(n):x for n,x in cs.items()})
 if k in npins:out['n0'],out['b0']=replay(k,d)
 if k in panel:
  path=oldvec/'private'/(k+'.fine.npz');ref=fine[k];f=SP/'private'/(k+'.token.npz');assert sha(f)==token[k]
  with np.load(f) as z:out['dual']=z['dual']
 else:
  path=parent(k)/'private/fine'/(k+'.fine.npz');ref=load(path.parent/(k+'.json'))['private_sha'];assert k in cohort or ref==original(k)[1]['fine']
 assert sha(path)==ref
 with np.load(path) as z:out['stable']=stable(z['halves'],T)
 b=Path('../m3_37/private')/(k+'.json');assert sha(b)==orig[k];out['ex']=np.array(load(b)['answers']['BASE'][0],int)
 for w in cs:
  if k in cohort:
   pp=M/'maps'/str(w)/(meta.at[k,'file']+'.npz');assert sha(pp)==maps[str(pp.relative_to(M))]
   with np.load(pp) as z:st=z['st'];g=z['x30']
  else:
   pp=raw(k) if w==60 else F/'private/maps'/(k+'.npz')
   with np.load(pp) as z:st=z['st' if w==60 else 's'+str(w)];g=z['old' if w==60 else 'x'+str(w)]
  assert np.array_equal(rd.stitch(rd.columns(g,w),st,T,w),cs[w]);out['s'+str(w)]=st
 assert all(np.isfinite(x).all() for x in out.values());atomic(p,**out);save(flag,dict(key=k,T=T,lock=sig,sha=sha(p),m2=ah(d,'<f8'),fine=ref,dual=k in panel,n0=k in npins,scales=list(cs),time=stamp()));return k,sha(flag)
if __name__=='__main__':
 sig=lock('inventory_lock',['legacy.py','inventory.py']);orig=pin(Path('../m3_37/out/pred.json'),'78e5e8daf64898f12a71e4bdb94601b43a1abadcb95b0201b1d70d4b274d88f1');files={}
 with get_context('fork').Pool(5) as pool:
  for group in [panel,extra,[k for k in keys if k not in cohort]]:
   for k,h in pool.imap_unordered(one,group):
    files[k]=h
    if len(files)%50==0:print(len(files),stamp())
   save(O/f'input_{len(files)}.json',dict(files=files,time=stamp(),lock=sig));print('SEALED',len(files),stamp())
