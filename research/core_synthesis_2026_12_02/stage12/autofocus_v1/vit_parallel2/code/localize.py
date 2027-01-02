"""Blind W1–W4. Stable slot order is selection order, not temporal order."""
from common import *
from types import SimpleNamespace as NS
from maps3 import cellids

def layer_scores(z,g):
 T=len(z['d']);st=g['s60'];i,c=cellids(st,T);halves=g['hz'][:2,i,c];a,b,d=[rank(g['layer'+n]) for n in ('4','8','12')];native=rank(g['native']);qs=rank(g['qstable']);m={'L4':a,'L8':b,'L12':d,'NATIVE':native,'L4_8':(a+b)/2,'L4_12':(a+d)/2,'L8_12':(b+d)/2,'MED':np.median([a,b,d],0),'FIX4':rank(g['fixed4']),'FIX8':rank(g['fixed8']),'PATCH4':rank(g['patch4']),'SHIFT4':np.roll(a,T//2),'HALF0':halves[0],'HALF1':halves[1]}
 for n in ('L4','L8','L12','NATIVE'):m[n+'_S']=np.minimum(qs,m[n])
 return m

def seed_order(w,ctx,n,mode,q=None,rs=None):
 if mode=='P0':return [w.p]
 if mode=='P2':return [w.p]+w.prom[:n-1]
 if mode=='HEIGHT':return [w.p]+w.H[:n-1]
 if mode=='RAND':return [w.p]+list(map(int,rs.choice(sorted(w.H),n-1,replace=False))) if n>1 else [w.p]
 pool=w.H.copy();ps=[w.p];q=ctx.r if mode=='DONLY' else ctx.shift if mode=='SHIFT' else ctx.f if q is None else q
 while len(ps)<n:
  def key(t):
   score=.5*ctx.r[t]+.3*q[t];score=score/.8 if mode=='NO_DIST' else score+.2*min(1.,min(abs(t-v) for v in ps)/12)
   return -score,-ctx.d[t],t
  t=min(pool,key=key);pool.remove(t);ps.append(t)
 return ps

def proposals(k,z,g,ctx,pp,qs,budget,full):
 K=[len(w.p2) if budget=='K' else min(2,1+len(w.H)) for w in pp]
 def chooseall(m,q=None,rs=None):
  v=[seed_order(w,ctx,n,m,q,rs) for w,n in zip(pp,K)];assert all(len(x)==n and x[0]==w.p and len(set(x))==n for x,n,w in zip(v,K,pp));return v
 for name in ['DONLY','P2','HEIGHT','SPREAD','NO_DIST','SHIFT']:
  seq=chooseall(name)
  if name=='DONLY':original=seq
  if name=='P2' and budget=='K':assert all(sorted(s)==w.p2 for s,w in zip(seq,pp))
  yield name,seq
 if not full:return
 for r in range(20):yield 'RAND%02d'%r,chooseall('RAND',rs=rng(k,r))
 if budget!='K':return
 for name,q in qs.items():
  if not name.startswith('HALF'):yield name,chooseall(name,q)
 # Same score-decile shuffle. Only the natural peak positions must be looked up.
 dec=(10*ctx.r).astype(int);groups=[np.flatnonzero(dec==j) for j in range(10)]
 for rep in range(20):
  rs=rng(k,rep);v=qs['L4'].copy()
  for ix in groups:v[ix]=qs['L4'][rs.permutation(ix)]
  yield 'L4RAND%02d'%rep,chooseall('L4',v)
 options=[];permitted=[];top=[]
 for i,(w,s) in enumerate(zip(pp,original)):
  if len(s)<2:continue
  x=s[-1];y=min((u for u in w.H if u not in s[:-1]),key=lambda t:(-(.5*ctx.r[t]+.3*qs['L4'][t]+.2*min(1.,min(abs(t-a) for a in s[:-1])/12)),-ctx.d[t],t))
  if x==y:continue
  top.append((i,y))
  if ctx.r[y]>=ctx.r[x]-.05:permitted.append((i,y))
  if ctx.r[y]>=ctx.r[x]-.05 and qs['L4'][y]-qs['L4'][x]>=.2 and all(qs[m][y]>qs[m][x] for m in ['HALF0','HALF1']):options.append((i,y))
 def replace(q):
  v=[l.copy() for l in original]
  for i,y in q:v[i][-1]=y
  return v
 yield 'SWITCH',replace(options);yield 'SWITCH_ALL',replace(top);yield 'SWITCH_D',replace(permitted)
 for r in range(20):yield 'SWITCH_RAND%02d'%r,replace([top[i] for i in rng(k,r).permutation(len(top))[:len(options)]])

def prepare(g):
 b=np.maximum(g['dual'].reshape(-1,15,4),0);return b/(b.sum(-1,keepdims=True)+1e-12)

def refine(w,seeds,g,b,mode,rs=None):
 ps=sorted(seeds);ed=edges(w,ps);slots=[];st=g['s60']
 for order,t in enumerate(seeds):
  j=ps.index(t);l,r=ed[j:j+2];i,s,c,a,u=windows(st,t,l,r);col=(c-s)//4;x=t;why='keep';load=g['dual'][i,c-s:c-s+4];ids=np.arange(a,u);offset=ids-c
  def best(v):
   if not np.isfinite(v).all() or np.ptp(v[offset])==0:return t
   return int(min(ids,key=lambda t0:(-v[t0-c],abs(t0-t),t0)))
  if mode=='RAW' or (order==0 and mode not in ('DUAL2','DUAL')):why='raw' if mode=='RAW' else 'primary'
  elif mode in ('LOCK','DUAL'):
   _,_,_,a,u=windows(st,t,l,r,3);ids=np.arange(a,u);offset=ids-c;x=best(load)
  elif mode=='ONE':
   _,_,_,a,u=windows(st,t,l,r,1);ids=np.arange(a,u);offset=ids-c;x=best(load)
  elif mode in ('LOCK2','DUAL2'):x=best(load)
  elif mode=='MID':x=int(min(ids,key=lambda h:(abs(h-c-1.5),abs(h-t),h)))
  elif mode=='REV':x=best(load[::-1])
  elif mode=='OPPOSITE':
   h=2*t-best(load);x=h if a<=h<u else t;why='opposite' if x==h else 'unavailable'
  elif mode.startswith('JITTER'):x=int(rs.choice(ids))
  else:
   refs=g['refconv' if mode=='CONV' else 'neg' if mode=='WRONG' else 'ref4'][i,col]
   if mode.startswith('REFRAND'):
    avail=np.arange(len(st)) if len(st)<=1500 else np.linspace(0,len(st)-1,1500,dtype=int);refs=rs.choice(avail[abs(st[avail]-s)>=60],8,replace=False)
   if len(refs)==8 and np.all(abs(st[refs]-s)>=60):
    def residual(rr):
     e=b[i,col]-np.median(b[rr,col],axis=0);v=np.maximum(e,0) if mode=='POS' else np.maximum(-e,0) if mode=='NEG' else abs(e);return v[::-1] if mode=='RES_REV' else v
    v=residual(refs);x=best(v);why='agree'
    h1,h2=residual(refs[::2]),residual(refs[1::2])
    if any(not np.isfinite(vv).all() or np.ptp(vv[offset])==0 for vv in [load,v,h1,h2]):x=t;why='flat'
    elif best(h1)!=best(h2):x=t;why='disagree'
   else:why='missing'
  assert a<=x<u and (order or x==w.p or mode in ('DUAL','DUAL2'))
  if mode not in ('DUAL','LOCK'):assert abs(x-t)<=2
  slots.append([order,t,x,i,s,col,(t-s)%4,l,r,a,u,why])
 width=min(5,(w.b-w.a)//len(ps));sorted_slots=sorted(slots,key=lambda r:r[1]);points=[s[2] for s in sorted_slots];assert points==sorted(set(points));loc=project(points,w.a,w.b,width);assert (np.diff(loc)>=width).all() and loc[0]>=w.a and loc[-1]+width<=w.b
 for h,v in zip(sorted_slots,loc):h.extend([int(v),int(v)+width])
 return slots

def local(k,z,g,ctx,pp,qs,budget,full):
 b=prepare(g);out={};generators={};anchors=[]
 for method,groups in proposals(k,z,g,ctx,pp,qs,budget,full):
  if not full and method not in ('DONLY','SPREAD','HEIGHT','P2'):continue
  modes=['RAW','LOCK2']
  if method in ('DONLY','SPREAD','HEIGHT','P2'):modes+=['DUAL2','LOCK','DUAL','ONE','MID','REV','OPPOSITE']
  if method=='DONLY' and full:modes+=['JITTER%02d'%r for r in range(20)]+['RES','POS','NEG','CONV','WRONG','RES_REV']+['REFRAND%02d'%r for r in range(20)]
  for mode in modes:
   rs=rng(k,int(mode[-2:])) if mode[-2:].isdigit() else None;rows=[]
   for w,seeds in zip(pp,groups):rows.append((w.i,refine(w,seeds,g,b,mode,rs)))
   out[method+'_'+mode]=rows
  if method in ('DONLY','SPREAD'):generators[method]=groups
 return out,generators

def simulation(k,pp,ctx,groups,z,g,qs):
 i,c=cellids(g['s60'],len(ctx.d));hz=g['hz'];r60=rank(z['w60']);plans={};ledger=[]
 for mode in ['SAFE','SINGLE','RECOVERY','NO_HALF','NO_COARSE']:plans[mode]=[]
 for w,seeds in zip(pp,groups):
  ps=sorted(seeds);safe_set=cutset(ctx,ps,'SAFE');choices=[]
  for l,r,cut,why,h in safe_set:
   if cut is None:continue
   u,v=cut;cols=[j for j in range(max(l+1,u-3),min(r-3,v)) if j==int(g['s60'][i[j]])+4*c[j] and i[j]==i[j+3]]
   starts=[j for j in cols if np.median(qs['L4'][j:j+4])<=.5 and np.median(r60[j:j+4])<=.5];ok=[j for j in starts if (hz[:,i[j],c[j]]<=0).sum()>=6];end=min(ctx.f[l],ctx.f[r])>=.85 and (i[l],c[l])!=(i[r],c[r]);halves=all((hz[:,i[t],c[t]]>=1).sum()>=6 for t in (l,r));coarse=np.median(ctx.c[u:v])<.8
   item=(w.i,l,r,u,v);plans['SAFE'].append(item);flags=dict(SINGLE=True,RECOVERY=end and halves and bool(ok) and coarse,NO_HALF=end and bool(starts) and coarse,NO_COARSE=end and halves and bool(ok));choices.append((-min(ctx.f[l],ctx.f[r]),l,item,flags));ledger.append((item,flags,ok[:1]))
  for mode in ['SINGLE','RECOVERY','NO_HALF','NO_COARSE']:
   accepted=[x for x in choices if x[3][mode]]
   if accepted:plans[mode].append(min(accepted)[2])
 plans['MARK']=[]
 for r in range(-1,20):
  rs=rng(k,max(0,r));repl=[]
  for j,l,t,u,v in plans['RECOVERY']:
   n=v-u;a=l+1+(t-l-1-n)//2 if r<0 else int(rs.integers(l+1,t-n+1));repl.append((j,l,t,a,a+n))
  plans['MID' if r<0 else 'RAND%02d'%r]=repl
  if r>=0:plans['FEWER%02d'%r]=[plans['SAFE'][j] for j in rs.permutation(len(plans['SAFE']))[:len(repl)]]
 return plans,ledger
