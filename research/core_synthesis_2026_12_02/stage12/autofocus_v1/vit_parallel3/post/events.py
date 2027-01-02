"""Only opened predictions may enter this program. All rows remain private."""
from worker import *
import riskgrid
from scipy.ndimage import distance_transform_edt
from scipy.special import ndtri
sig=sha(__file__)

def hand_limit(rows,ids,long,pairs):
 edges={};orig=set();offered={}
 for j,(_,order,t,x,l,h,ready,adopted,visible) in enumerate(rows):
  opts=set(ids[l:h]) if ready else set();opts.discard(-1);before=int(ids[t]);orig.add(before)
  for e in opts:offered.setdefault(int(e),[]).append(j)
  if before>=0:opts.add(before)
  for e in opts:edges.setdefault(int(e),[]).append(j)
 def solve(graph,mandatory):
  # Augmenting from mandatory events first preserves them even when slots move.
  owner={}
  def assign(e,used):
   for j in graph.get(e,[]):
    if j in used:continue
    used.add(j)
    if j not in owner or assign(owner[j],used):owner[j]=e;return True
   return False
  for e in sorted(mandatory):assert assign(e,set())
  for e in sorted(set(graph)-mandatory):assign(e,set())
  return set(owner.values())
 allhit=solve(edges,set());safe=solve({e:v for e,v in edges.items() if e not in long or e in orig},orig&long);assert len(allhit)>=len(orig-{-1});return dict(total=len(allhit),short_safe=len(safe-long),offered=len(solve(offered,set())),long_kept=len(long&orig),possible=sorted(edges),joint=[e for e in pairs if e in edges and e+1 in edges and len(set(edges[e]+edges[e+1]))>=2])

def run(k):
 start=time.monotonic();y,w,p=read(k,jobs);T=len(y);ev=intervals(y);N=len(ev);ids=np.full(T,-1,int);short=set();one=set();pairs=[];left,right=np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2).T
 for j,(a,b) in enumerate(ev):
  ids[a:b]=j
  if b-a<=60:
   short.add(j)
   if j-1 in short and a-ev[j-1][1]<240:pairs.append(j-1)
  if b-a==1:one.add(j)
 long=set(range(N))-short;v=pickle.loads(gzip.decompress((p/'views.pkl.gz').read_bytes()));loc=[];alarms=[];dense=[];positive=np.flatnonzero(y);ex=[];handoff={};risk=readz(p/'risk.npz');ycs=np.r_[0,np.cumsum(y)];det=distance_transform_edt(~y.astype(bool)) if N else np.full(T,np.inf);bins=np.searchsorted([2,12,60],det).astype(int)+2 if N else np.full(T,6);bins[y>0]=1
 for a,b in ev:bins[a:min(a+2,b)]=0;bins[max(a,b-2):b]=0
 def hitids(ps):return set(ids[np.asarray(ps,dtype=int)].tolist())-{-1}
 def sums(s):return [len(short&s),len(one&s),len(long&s),sum(i in s and i+1 in s for i in pairs)]
 for (curve,sm,bd),detail in v['detail'].items():
  grid=detail['grid'];counts=None
  for arm,groups in detail['slots'].items():
   ps=[];wins=[]
   for i,rows in groups:
    a,b,t,n=grid[i];assert len(rows)==n and rows[0][2]==t
    for row in rows:
     j,u,x,_,_,_,_,l,r,lo,hi,_,wl,wr=row;assert a<=l<=lo<=x<hi<=r<=b and lo<=u<hi and abs(u-x)<=2 and a<=wl<wr<=b;ps.append(x);wins.append((wl,wr))
   assert len(set(ps))==len(ps);count=(len(ps),sum(b-a for a,b in wins));assert counts in [None,count];counts=count;hits=hitids(ps);normal=sum(ids[t]<0 for t in ps);repeated=len(ps)-len(hits)-normal;assert repeated>=0 and len(ps)==normal+repeated+len(short&hits)+len(long&hits)
   ts=np.sort(ps);near=[]
   for radius in [1,2,4,12]:near.append(int((np.searchsorted(ts,right+radius)>np.searchsorted(ts,left-radius)).sum()))
   loc.append([curve,sm,bd,arm,*count,*sums(hits),normal,repeated,match(wins,ev),sorted(hits),near])
 for n,rows in v['handoff']['groups'].items():
  orig=hitids([u[2] for u in rows]);after=hitids([u[7] for u in rows]);handoff[n]=dict(limit=hand_limit(rows,ids,long,pairs),before=sums(orig),after=sums(after),lost_long=len((orig-after)&long),visible=sum(u[8] for u in rows))
 with np.load(p/'scores.npz') as scores:
  d=scores['M2'];base=hcurve(d,'Bi');B=int((base>thresh(base,.1)).sum());caps=[B//2,B,min(2*B,T)]+[int(np.ceil(T*f)) for f in [.025,.05,.1]];baseorder=np.argsort(np.argsort(-d,kind='stable'),kind='stable');deep=(risk['q4']>=.90).astype(int)*(1+(risk['q12']>=.90).astype(int));cross=bins*6+deep*2+(risk['risk']>0).astype(int)
  probes=np.asarray([ev[i][0] for i in sorted(one)],int);states=[]
  for cap in caps:
   bl,br=np.asarray(bounds(baseorder<cap),int).reshape(-1,2).T;states.append((bl,br))
  for n in scores.files:
   x=scores[n];order=np.argsort(np.argsort(-x,kind='stable'),kind='stable')
   for level,cap in enumerate(caps):
    bl,br=states[level];Q=order<cap;ql,qr=np.asarray(bounds(Q),int).reshape(-1,2).T;split=int(((np.searchsorted(ql,br)-np.searchsorted(qr,bl,side='right'))>1).sum())
    before=baseorder<cap;after=order<cap;gain=after&~before;loss=before&~after;assert gain.sum()==loss.sum();a=hitids(np.flatnonzero(before));b=hitids(np.flatnonzero(after));ex.append([n,level,cap,int(gain.sum()),int(y[gain].sum()),int(y[loss].sum()),len(ql),*sums(a-b),*sums(b-a),np.bincount(cross[gain],minlength=42).tolist(),np.bincount(cross[loss],minlength=42).tolist(),split,int((baseorder[probes]-order[probes]).sum())])
   if n.startswith('PERM'):continue
   for sm in ['Bi','CAP240']:
    h=hcurve(x,sm);mu=h.mean();sd=h.std();masks={al:h>thresh(h,al) for al in ALPHAS}
    rr=riskgrid.counts(h,positive,left,right);dense.append([n,sm,rr])
    for ref in ['M2','N0']:
     if ref in scores:
      hh=hcurve(scores[ref],sm);masks['K_'+ref]=top(h,int((hh>thresh(hh,.1)).sum()))
    for al,mask in masks.items():
     ab=bounds(mask);lr=np.asarray(ab,int).reshape(-1,2);l,r=lr.T;cum=np.r_[0,np.cumsum(mask)];covered=set(np.flatnonzero(cum[right]>cum[left]).tolist());peaks=[a+int(x[a:b].argmax()) for a,b in ab];tp=int((np.searchsorted(left,r)-np.searchsorted(right,l,side='right')).sum());fp=int((ycs[r]==ycs[l]).sum());m=match(ab,ev);assert m<=min(N,len(ab));frags=int(((np.searchsorted(l,right)-np.searchsorted(r,left,side='right')>1)&(right-left>60)).sum());alarms.append([n,sm,al,tp,fp,N-len(covered),m,len(ab)-m,N-m,int(mask.sum()),int(mask.sum()-y[mask].sum()),frags,*sums(covered),*sums(hitids(peaks))])
     if al in ALPHAS:assert [fp,int(mask.sum()-y[mask].sum()),len(short&covered)]==rr[ALPHAS.index(al)*20].tolist()
     if al=='0.1' and (n,sm,'K') in v['detail']:assert [(a,b,t) for a,b,t,_ in v['detail'][n,sm,'K']['grid']]==list(zip(l,r,peaks))
 write(root/'event'/k,dict(N=N,T=T,short=len(short),long=len(long),one=len(one),pairs=len(pairs),local=loc,handoff=handoff,exchange=ex,alarms=alarms,dense=dense,bin_population=np.bincount(cross,minlength=42).tolist()),sig,start)
launch(run,'event',sig,sys.argv[3])
