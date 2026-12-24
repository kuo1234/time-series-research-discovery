import numpy as np
from scipy.signal import fftconvolve
from scipy.special import ndtri
import pandas as pd

def p0(d):
 def e(x):return pd.Series(x).ewm(span=max(1,len(x)//100),adjust=True).mean().to_numpy()
 h=(e(d)+e(d[::-1])[::-1])/2
 runs=np.flatnonzero(np.diff(np.r_[False,h>h.mean()+ndtri(.9)*h.std(),False])).reshape(-1,2)
 return [[int(a),int(b),int(a+d[a:b].argmax())] for a,b in runs]

def grid(a,b,p):
 for w in (60,240,960):
  l,r=a//w,(b-1)//w
  if r-l<12:break
 if r-l<12:return w,list(range(l,r+1)),False,[],[]
 x=np.linspace(l,r,12);v=np.rint(x).astype(int).tolist();q=p//w
 alt=sorted(set(v+[q]));floor=sorted(set(x.astype(int).tolist()+[q]))
 if q not in v:v[min(range(1,11),key=lambda i:abs(v[i]-q))]=q
 assert len(set(v))==12 and sorted(v)==v and {q,l,r}<=set(v)
 return w,v,True,alt,floor

def far(z,w,j):
 n=len(z);a=w*(j-1);size=3*w;gap=max(size,n//10)
 if a<0 or a+size>n:return None
 if n<size+2*gap:return []
 q=z[a:a+size].copy();m=np.ones(size);m[w:2*w]=0;q*=m
 cost=fftconvolve(z*z,m[::-1],'valid')-2*fftconvolve(z,q[::-1],'valid')+np.dot(q,q)
 cost=np.round(np.maximum(0,cost),9);at=np.arange(len(cost));dist=np.abs(at-a);ok=dist>=gap;out=[]
 for _ in range(2):
  if not ok.any():break
  ids=np.flatnonzero(ok & (cost==cost[ok].min()));i=int(ids[dist[ids].argmin()]);out.append(i);ok&=np.abs(at-i)>=gap
 return out

def propose(d,z,parents):
 n=len(d);z=z-z.mean();G=set();ends=set();alts=[set(),set()];rows=[]
 for a,b,p in parents:
  w,v,partial,alt,floor=grid(a,b,p);rows.append([a,b,p,w,partial,v]);ends.update([(w,v[0]),(w,v[-1])]);G.update((w,i) for i in v)
  if w==960:
   for s,u in zip(alts,[alt,floor]):s.update(i for i in (u or v) if w*(i+1)<=n)
 top={(60,int(i)) for i in np.argsort(-d[:n//60*60].reshape(-1,60).max(1),kind='stable')[:16]}
 pool=G|top;valid=[(w,i) for w,i in pool if w*(i+1)<=n]
 def order(c):
  w,i=c;return (0 if c in top else 1 if c in ends else 2,-d[i*w:i*w+w].max(),i*w,w)
 cells=[]
 for w,i in sorted(valid,key=order):
  a=i*w;b=a+w;p=int(a+d[a:b].argmax());refs=far(z,w,i)
  cells.append([w,i,p,(w,i) in top,(w,i) not in G,not any(l<b and r>a for l,r,_ in parents),refs])
 return dict(n=n,parents=rows,cells=cells,tails=len(pool)-len(valid),rounded=len(alts[0]),floor=len(alts[1]))

def tests():
 rng=np.random.default_rng(340);nr=0
 for _ in range(300):
  w=int(rng.integers(2,15));n=int(rng.integers(9*w,28*w));j=int(rng.integers(1,n//w-1));a=(j-1)*w;z=rng.integers(-6,7,n).astype(float);g=max(3*w,n//10)
  costs=[]
  for i in range(n-3*w+1):
   if abs(a-i)>=g:
    f=z[i:i+3*w]-z[a:a+3*w];costs.append((sum(f[:w]**2)+sum(f[-w:]**2),abs(i-a),i))
  refs=[]
  for _,_,i in sorted(costs):
   if all(abs(i-r)>=g for r in refs):refs.append(i)
   if len(refs)==2:break
  assert refs==far(z,w,j);nr+=1
 for b in range(1,15001):
  w,v,part,*_=grid(0,b,b//2);assert len(v)<=12 and v[0]==0 and v[-1]==(b-1)//w and b//2//w in v and part==((b-1)//960>=12)
 return [nr,15000]
