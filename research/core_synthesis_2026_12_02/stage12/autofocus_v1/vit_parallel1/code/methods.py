"""Label-free fixed parallel-20261224.1 operators. Integer half-open intervals."""
from legacy import *
import hashlib,itertools
from scipy.stats import rankdata
from functools import lru_cache
from types import SimpleNamespace
@lru_cache(None)
def sequences(m,n):return np.asarray(list(itertools.combinations_with_replacement(range(m),n)))
def project(p,l,r,w):
 # Isotonic L1 after removing mandatory spacing. A lexicographically first
 # optimum has each block at a clipped observed breakpoint.
 p=np.sort(p);j=np.arange(len(p));t=p-w//2-j*w;u=np.clip(t,l,r-len(p)*w)
 if np.all(u[1:]>=u[:-1]):return u+j*w
 v=np.unique(u);c=v[sequences(len(v),len(t))];return c[abs(c-t).sum(1).argmin()]+j*w
ALPHAS=('0.1','0.01','0.001')
rank=lambda x:(rankdata(x)-.5)/len(x)
def rng(k,j):return np.random.default_rng([4218402,int(hashlib.sha256(k.encode()).hexdigest()[:8],16),j])
def bounds(x):return np.flatnonzero(np.diff(np.r_[0,x,0])).reshape(-1,2).tolist()
def features(z):
 f=rank(z['w60']);c=rank(z['w240']);return np.minimum(f,rank(z['stable'])),np.maximum(c,rank(z['w480'])) if 'w480' in z else c

def updates(d,f,c):
 clip=lambda a:np.clip(a,0,1);s=d.std();return .5*s*clip((f-.90)/.10)*(.5+.5*clip((c-.70)/.30)),.25*s*clip((.80-np.maximum(f,c))/.30)*clip((rank(d)-.75)/.20)
def rescore(k,z,f,c):
 d=z['d'];up,down=updates(d,f,c);x=d+up-down;out={'M2':d,'V4_BOTH':x,'V4_UP':d+up,'V4_DOWN':d-down}
 for n in ['vec','n0','b0']:
  if n in z:out[n.upper()]=z[n]
 for name,q in [('SHIFT',np.roll(f,len(f)//2)),('Q60',rank(z['w60']))]:
  a,b=updates(d,q,c);out['V4_'+name]=d+a-b
 dec=(10*rank(d)).astype(int);groups=[np.flatnonzero(dec==j) for j in range(10)];delta=x-d
 for rep in range(20):
  r=rng(k,rep);v=d.copy()
  for ix in groups:v[ix]+=delta[r.permutation(ix)]
  out['V4_RAND%02d'%rep]=v
 h=hcurve(d,'Bi');B=(h>thresh(h,.1)).sum();ix=np.flatnonzero(top(d,B));v=d.copy();v[ix[np.argsort(-x[ix],kind='stable')]]=np.sort(d[ix])[::-1]
 # Ties at B must not move a point across the quota.
 if not np.array_equal(top(v,B),top(d,B)):
  border=d[ix].min();ix=ix[d[ix]>border];v=d.copy();v[ix[np.argsort(-x[ix],kind='stable')]]=np.sort(d[ix])[::-1]
 assert np.array_equal(top(v,B),top(d,B));out['V4_INSIDE']=v
 return out

def context(d,f,c):
 l,r=natural(d);z=norm(d);return SimpleNamespace(d=d,r=rank(d),f=f,c=c,z=z,l=l,pr=prominence(d,z,l,r),shift=np.roll(f,len(d)//2))
def parents(ctx,h,ab,alpha):
 out=[];d=ctx.d;z=ctx.z;qh=thresh(h,.01);qd=thresh(d,.01);level=thresh(h,alpha) if alpha in ALPHAS else None
 for i,(a,b) in enumerate(ab):
  p,L,R,Q,ps=select(d,z,h,a,b,ctx.l,ctx.pr);H=[int(ctx.l[j]) for j in L];prom=[int(ctx.l[j]) for j in Q+[v for v in R if v not in set(Q)]];mh=h[a:b].max();t=h[a:b].min() if level is None else level;hi=np.flatnonzero(h[a:b]>=t+.5*(mh-t))+a
  out.append(SimpleNamespace(i=i,a=a,b=b,p=int(p),H=H,prom=prom,p2=list(map(int,ps)),mh=mh,weak=mh<=qh,gate=mh>qh or d[p]>qd,u=int(max(a,min(ps[0],hi[0])-2)),v=int(min(b,max(ps[-1],hi[-1])+3))))
 return out

def choose(ctx,w,mode,k,rs=None):
 pool=w.H.copy();a=[w.p];d=ctx.d
 if mode=='P2':return w.p2
 if mode=='P0':return a
 if mode=='P1':return sorted(a+pool[:3])
 if mode=='HEIGHT':return sorted(a+pool[:k-1])
 if mode=='PROM_FILL':return sorted(a+w.prom[:k-1])
 if mode=='RAND':return sorted(a+rs.choice(sorted(pool),k-1,replace=False).tolist()) if k>1 else a
 q={'DONLY':ctx.r,'SHIFT':ctx.shift}.get(mode,ctx.f)
 while len(a)<k:
  def key(t):
   u=min(1.,min(abs(t-p) for p in a)/12);score=.50*ctx.r[t]+.30*q[t];score=score/.8 if mode=='NO_DIST' else score+.2*u
   return -score,-d[t],t
  t=min(pool,key=key);pool.remove(t);a.append(t)
 return sorted(a)
def entry(i,a,b,ps,d,reselect=False):
 assert a<b and ps and ps==sorted(set(ps)) and a<=ps[0]<=ps[-1]<b
 p=int(a+d[a:b].argmax());before=ps
 if reselect and p not in ps:
  q=min(ps,key=lambda j:(-d[j],j));ps=sorted([j for j in ps if j!=q]+[p])
 return (i,int(a),int(b),p,ps,before)
def peak_arms(ctx,pp,key):
 for prefix in ['K','K2']:
  for m in (['P0','P1','P2'] if prefix=='K' else ['PROM_FILL'])+['HEIGHT','SPREAD','DONLY','SHIFT','NO_DIST']+['RAND%02d'%j for j in range(20)]:
   res=[];rs=rng(key,int(m[-2:])) if m.startswith('RAND') else None
   for w in pp:
    K=len(w.p2) if prefix=='K' else min(2,1+len(w.H));ps=choose(ctx,w,'RAND' if rs else m,K,rs);assert w.p in ps and (m in ['P0','P1'] or len(ps)==K);res.append(entry(w.i,w.a,w.b,ps,ctx.d))
   yield 'V1_'+prefix+'_'+m,res

def shoulder(ctx,pp,key):
 plans=[]
 for w in pp:
  t=np.r_[w.a:w.p-3,w.p+4:w.b] if len(w.p2)==1 and w.b-w.a>=9 else np.array([],int);j=None
  if len(t):
   v=ctx.f[t];ids=t[v==v.max()];q=int(ids[ctx.d[ids].argmax()]);j=q if ctx.f[q]>=.95 else None
  plans.append((w,t,j))
 for mode in ['SPREAD','HEIGHT','FAR']+['RAND%02d'%j for j in range(20)]:
  rs=rng(key,int(mode[4:])) if mode.startswith('RAND') else None;out=[]
  for w,t,j in plans:
   ps=w.p2
   if j is not None:
    p=int(rs.choice(t)) if rs else int(t[ctx.d[t].argmax()]) if mode=='HEIGHT' else int(t[abs(t-w.p).argmax()]) if mode=='FAR' else j;ps=sorted([p,w.p])
   out.append(entry(w.i,w.a,w.b,ps,ctx.d))
  yield 'V1C_'+mode,out

def dual_arms(z,rows):
 st=z['s60'];dual=z['dual']
 for mode in ['RAW','DUAL','REVERSE','LOCK','MID']:
  out=[];windows=[]
  for i,a,b,p,seeds,_ in rows:
   edges=[a]+[(u+v)//2+1 for u,v in zip(seeds,seeds[1:])]+[b];ps=[]
   for j,t in enumerate(seeds):
    idx=int(np.searchsorted(st+60,t,'right'));s=int(st[idx]);col=s+(t-s)//4*4;lo=max(edges[j],col);hi=min(edges[j+1],col+4);assert lo<=t<hi
    if mode=='RAW' or mode=='LOCK' and t==p:x=t
    elif mode=='MID':x=min(range(lo,hi),key=lambda u:(abs(u-col-1.5),u))
    else:x=min(range(lo,hi),key=lambda u:(-float(dual[idx,(col-s+3-(u-col)) if mode=='REVERSE' else u-s]),abs(t-u),u))
    ps.append(x)
   assert len(set(ps))==len(seeds) and (mode!='LOCK' or p in ps);w=min(5,(b-a)//len(ps));loc=project(ps,a,b,w);assert (np.diff(loc)>=w).all() and loc[0]>=a and loc[-1]+w<=b
   windows.extend((int(x),int(x+w)) for x in loc);out.append((i,a,b,ps[seeds.index(p)],ps,seeds))
  yield mode,out,windows

def safe(ctx,p,q,mode):
 z=ctx.z;h=0.;v=None
 if q<=p+1:return None,'adjacent',h
 if min(z[p],z[q])<1:return None,'z',h
 if mode!='Z' and any(max(ctx.f[t],ctx.c[t])<.85 for t in [p,q]):return None,'support',h
 v=p+1+int(z[p+1:q].argmin());h=float(min(z[p],z[q])-z[v]);level=z[v]+.25*h
 if h<.75:return None,'depth',h
 ok=lambda j:z[j]<=level and (mode=='Z' or ctx.f[j]<.75)
 if not ok(v):return None,'fine',h
 a,b=v,v+1
 while a>p+1 and ok(a-1):a-=1
 while b<q and ok(b):b+=1
 w=min(8,b-a);u=max(a,min(b-w,v-w//2))
 if w>=2 and 2*w<=q-p-1:return (u,u+w),'safe',h
 if mode=='TINY' and b-a<=4 and h>=1.5 and ctx.f[v]<.5:return (v,v+1),'tiny',h
 return None,'width',h

def cutset(ctx,ps,mode):
 result=[]
 for p,q in zip(ps,ps[1:]):
  if mode in ['S_ONLY','P3','OLD_MID']:
   _,_,h,flag,a,b,u=valley(ctx.d,ctx.z,p,q);cut=None if flag!='cut' else (a,b) if mode!='OLD_MID' else (u,u+b-a)
  else:cut,flag,h=safe(ctx,p,q,mode)
  result.append([p,q,cut,flag,h])
 if mode not in ['S_ONLY','P3','OLD_MID']:
  for x in sorted([x for x in result if x[2]],key=lambda x:-x[4])[2:]:x[2]=None;x[3]='limit'
 return result

def splitrows(ctx,rows,mode,rs=None,cache=None,final=False):
 out=[];audit=[]
 for i,a,b,p,ps,_ in rows:
  cuts=[];items=cache[i] if cache is not None else cutset(ctx,ps,mode)
  for l,r,cut,why,h in items:
   if cut:
    u,v=cut;w=v-u
    if mode in ('MID','RAND'):
     u=(l+1+(r-l-1-w)//2) if mode=='MID' else int(rs.integers(l+1,r-w+1));v=u+w
    assert l<u<v<=r;cuts.append((u,v))
   audit.append((i,l,r,h,why,(u,v) if cut else None))
  parts=[(x,y) for x,y in zip([a]+[v for u,v in cuts],[u for u,v in cuts]+[b])];new=[entry(i,x,y,[s for s in ps if x<=s<y],ctx.d,final) for x,y in parts]
  assert sum(len(v[4]) for v in new)==len(ps) and (not final or p in [v[3] for v in new]);out.extend(new)
 return out,audit

def suppression(ctx,pp,rows,mode,drop=None):
 result=[];audit=[];f,c=(ctx.r,ctx.r) if mode=='DONLY' else (ctx.f,ctx.c)
 for i,a,b,p,ps,_ in rows:
  w=pp[i];u,v=a,b;reason='keep';delok=b-a<=60 and len(w.p2)==1 and len(ps)==1 and w.weak and ctx.r[p]<.98 and f[a:b].max()<.90 and c[a:b].max()<.90
  if mode in ['G','GT']:delete=not w.gate
  elif drop is not None:delete=i in drop
  else:delete=mode in ('D','DT','DONLY') and delok
  if delete:audit.append((i,'drop',a,b,a,a));continue
  if mode=='GT':u,v=w.u,w.v
  if mode in ('T','DT','DONLY','SYM'):
   peaks=w.p2+ps;cap=min(30,(b-a)//10);weak=lambda t:max(ctx.r[t],f[t],c[t])<.60 and min(abs(t-j) for j in peaks)>2
   while u-a<cap and weak(u):u+=1
   while b-v<cap and weak(v-1):v-=1
   if mode=='SYM':
    n=u-a+b-v;u=a+n//2;v=b-(n-n//2)
    if n and (u>max(a,min(peaks)-2) or v<min(b,max(peaks)+3)):u=a;v=b;reason='shortfall'
  result.append(entry(i,u,v,ps,ctx.d));audit.append((i,reason if (a,b)==(u,v) else 'trim',a,b,u,v))
 return result,audit
