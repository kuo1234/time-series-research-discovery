from core import *
r=roster();sig=lock('coarse',['coarse.py','secondary.py','gpu.py']);control=['u0039','u0051'];src=P/'remote';dest=P/'maps'
def ready(k):
 h=src/(k+'.sha');p=src/(k+'.npz');return h.exists() and p.exists() and h.read_text().strip()==sha(p)
def read(k):
 T=int(r.at[k,'T']);o={}
 with np.load(src/(k+'.npz'),allow_pickle=False) as z:
  for w in ([240,480] if T>=2640 else [240]):
   s=z[f's{w}'];x=z[f'x{w}'];exp=np.arange(0,T-w+1,120 if w==480 else 60);exp=np.unique(np.r_[exp,T-w]);assert np.array_equal(s,exp) and x.dtype==np.float16 and x.shape==(len(s),225) and np.isfinite(x).all();o[f's{w}']=s;o[f'x{w}']=x
 return o
checks=[];end=time.time()+240
while not all(ready(k) for k in control) and time.time()<end:time.sleep(4)
for k in control:
 if not ready(k):break
 inp=read(k)
 for w in (240,480):
  s=inp[f's{w}'];x=inp[f'x{w}'];T=int(r.at[k,'T'])
  with np.load(M/'maps'/str(w)/(r.at[k,'file']+'.npz')) as z:assert np.array_equal(s,z['st']);a=z['x30']
  diff=np.abs(x.astype(float)-a);curve=lambda m:rd.stitch(rd.columns(m,w),s,T,w);c=1. if np.array_equal(curve(x),curve(a)) else float(np.corrcoef(curve(x),curve(a))[0,1]);c=c if np.isfinite(c) else -1
  checks.append(dict(key=k,width=w,mae=float(diff.mean()),maximum=float(diff.max()),correlation=c,passed=bool(diff.max()<=.02 and diff.mean()<=.001 and c>=.995)))
use=len(checks)==4 and all(t['passed'] for t in checks);print('CHECK',use,checks,flush=True);decision=O/'coarse_check.json'
if not decision.exists():save(decision,dict(secondary=use,checks=checks,time=stamp()))
use=load(decision)['secondary'];pending=list(r[r.scope!='old'].sort_values('T',kind='stable').index);last=time.monotonic();start=last
while pending:
 for k in pending.copy():
  flag=dest/(k+'.json');p=flag.with_suffix('.npz')
  if flag.exists():assert load(flag)['sha']==sha(p);pending.remove(k);continue
  if use and ready(k):
   obj=read(k);atomic(p,**obj);save(flag,dict(key=k,sha=sha(p),device='secondary',seal=sig));pending.remove(k);last=time.monotonic();print('ACCEPT',k,len(pending),stamp())
 if not pending:break
 # Allow the second GPU to continue without depending on a client connection. Take over on lost heartbeat.
 if not use or time.monotonic()-last>900 or time.monotonic()-start>10800:
  from gpu import compute
  k=pending.pop();p=dest/(k+'.npz');a={}
  for w in ([240,480] if r.at[k,'T']>=2640 else [240]):
   o=compute(k,w);a[f'x{w}']=o['x30'];a[f's{w}']=o['st']
  atomic(p,**a);save(p.with_suffix('.json'),dict(key=k,sha=sha(p),device='primary',seal=sig));print('FALLBACK',k,len(pending),stamp())
 else:time.sleep(6)
print('DONE coarse',stamp())
