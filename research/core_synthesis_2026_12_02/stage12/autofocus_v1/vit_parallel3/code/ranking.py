"""VP3 registered R1 and R2, blind to labels and source metadata."""
from common import *
from scipy.ndimage import maximum_filter1d

FRACTIONS=(.025,.05,.10)
clip=lambda x:np.clip(x,0,1)

def isolated(d,x):
 risk=np.zeros(len(d));detail=[]
 for p in FRACTIONS:
  k=max(1,int(np.ceil(p*len(d))));P=top(d,k);Q=top(x,k);n=len(bounds(P));segments=np.asarray(bounds(Q));a,b=segments.T
  sums=np.r_[0,np.cumsum(P)];is_new=sums[np.maximum(0,a-2)]==sums[np.minimum(len(d),b+2)]
  flags=np.zeros(len(d)+1,int);flags[a[is_new]]=1;flags[b[is_new]]=-1;mask=flags[:-1].cumsum().astype(bool)
  g=clip((len(a)-n)/max(1,n));risk+=mask*(.5+.5*g)/3;detail.append((k,n,len(a),float(g),mask))
 return risk,detail

def protect(d,q,q12,c):
 u=updates(d,q,c)[0];x=d+u;r,parts=isolated(d,x)
 a=1-.75*r*(1-clip((np.maximum(q12,c)-.75)/.20));inc=a*u
 assert np.all((.25<=a)&(a<=1)) and np.all((d<=d+inc)&(d+inc<=x))
 return inc,u,r,parts,a

def conditional(x,q):
 z=rank(x);bins=(10*q).astype(int)
 for b in range(10):
  ids=bins==b
  if ids.sum()>=20:z[ids]=rank(x[ids])
 return z

def run(k,z,g,m,perm):
 d=z['d'].astype(float);f,c=features(z);q=m['L4'];q12=m['L12'];inc,u,r,parts,a=protect(d,q,q12,c);orig=d+u-updates(d,q,c)[1];h=hcurve(d,'Bi');budget=int((h>thresh(h,.1)).sum());hard=len(bounds(top(orig,budget)))<=len(bounds(top(d,budget)))
 mass=lambda y: d+u*(y.sum()/u.sum()) if u.sum() else d
 out=dict(M2=d,W2_L4=orig,UP4=d+u,R1=d+inc,MASS=mass(inc),HARD=orig if hard else d,GEOM=d+u*(1-.75*r),NO12=d+u*(1-.75*r*(1-clip((c-.75)/.2))),SHIFT=d+protect(d,np.roll(q,len(d)//2),q12,c)[0]);assert abs((out['MASS']-d).sum()-inc.sum())<1e-9*max(1,u.sum())
 if 'n0' in z:out['N0']=z['n0']
 groups=[np.flatnonzero((10*rank(d)).astype(int)==j) for j in range(10)] if perm else []
 if perm:
  for j in range(20):
   rs=rng(k,j);v=d.copy()
   for ix in groups:v[ix]+=inc[rs.permutation(ix)]
   out['PERM%02d'%j]=v
 cond=conditional(g['layer4'],q12);rev=conditional(g['layer12'],q);rnd=cond.copy();rs=rng(k,42)
 for b in range(10):
  ix=np.flatnonzero((10*q12).astype(int)==b);rnd[ix]=cond[rs.permutation(ix)]
 qs={name:m[name] for name in ['FIX4','PATCH4','L8','L12','NATIVE']};qs.update(MEAN=(q+q12)/2,COND=(q+cond)/2,REVERSE=(q12+rev)/2,COND_SHUFFLE=(q+rnd)/2)
 for n,s in qs.items():out[n]=d+updates(d,s,c)[0]
 for name,rad,deep in [('CONTEXT',4,q12),('CTX0',0,q12),('CTX8',8,q12),('CTX_SHIFT',4,np.roll(q12,len(q12)//2))]:
  v=maximum_filter1d(deep,size=rad*2+1,mode='nearest');add=u*(.5+.5*clip((v-.6)/.3));out[name]=d+add;qs[name]=v
  if name=='CONTEXT':out['CTX_MASS']=mass(add)
 assert all(x.shape==d.shape and np.isfinite(x).all() for x in out.values());return out,qs,dict(risk=r,discount=a,q4=q,q12=q12,qC=c,new=np.vstack([v[-1] for v in parts]),levels=np.array([v[:-1] for v in parts]),total=u.sum(),valid=inc.sum(),zero=not u.any())
