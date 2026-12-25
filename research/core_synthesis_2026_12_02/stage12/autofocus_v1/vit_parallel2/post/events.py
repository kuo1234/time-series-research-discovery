"""Post-seal audit. Private result rows; never export positions or raw keys."""
from worker import *
from collections import defaultdict,Counter
sig=sha(__file__)
def run(k):
 start=time.monotonic();y,w,p=read(k,jobs);v=pickle.loads(gzip.decompress((p/'views.pkl.gz').read_bytes()));ev=intervals(y);T=len(y);N=len(ev);eid=np.full(T,-1,int);short=set();long=set();single=set();pairs=[]
 with np.load(p/'scores.npz') as z:d=z['M2']
 for j,(a,b) in enumerate(ev):
  eid[a:b]=j;(short if b-a<=60 else long).add(j)
  if b-a==1:single.add(j)
  if j in short and j-1 in short and a-ev[j-1][1]<240:pairs.append(j-1)
 def ids(points):return {int(eid[t]) for t in points if y[t]}
 def count(s):return [len(s&short),len(s&single),len(s&long),sum(i in s and i+1 in s for i in pairs)]
 def bit(s):return sorted(s)
 def boxes(ab):
  covers=Counter();empty=neg=0
  for a,b in ab:
   touched=set(eid[a:b]);touched.discard(-1);empty+=int(not touched);neg+=b-a-int(y[a:b].sum());covers.update(touched)
  m=match(ab,ev);return dict(tp=sum(covers.values()),fp=empty,fn=N-len(covers),tp11=m,fp11=len(ab)-m,fn11=N-m,normal=neg,active=int(bool(ab)),c=bit(covers),C=count(set(covers)),fragmented=bit({j for j in long if covers[j]>1}))
 alarms={};loc=[];factor=[];cuts=[];cells=[];reject=[];gate=jobs['gate'];H=v['handoff'];assert len(H['selected'])<=64 and len(H['H1'])==len(H['H2'])==len(H['slots'])
 for (sm,alpha),grid in v['grids'].items():
  ab=[(a,b) for a,b,_,_ in grid];r=boxes(ab);r['P']=count(ids(t for a,b,t,n in grid));alarms[sm,alpha]=r
  if alpha in ALPHAS:
   h=hcurve(d,sm);assert [list(a) for a in ab]==bounds(h>thresh(h,alpha))
   if gate:
    for arm,keys in {**gate['arms'],'STRESS':gate['stress'],'KEEP':[]}.items():reject.append([sm,alpha,arm,k in gate['eligible'],k in keys,len(r['c']) if k in keys else 0])
  for budget in ['K','K2']:
   detail=v['detail'][sm,alpha,budget];bits={};cost=None
   for arm,rows in detail.items():
    assert len(rows)==len(grid);ps=[];wins=[];shift=0;normal=0;raw=[];feasible=[]
    for i,slots in rows:
     a,b,t,n=grid[i];assert slots[0][1]==t and (len(slots)==n if budget=='K' else 1<=len(slots)<=2)
     for j,row in enumerate(slots):
      order,u,x,idx,s,c,ph,l,h,lo,hi,why,wl,wr=row;assert order==j and a<=l<=lo<=x<hi<=h<=b and lo<=u<hi and a<=wl<wr<=b and wr-wl==min(5,(b-a)//len(slots));assert abs(u-x)<= (3 if arm.endswith(('_DUAL','_LOCK')) else 2)
      if j==0 and not arm.endswith(('_DUAL','_DUAL2')):assert x==t
      ps.append(x);raw.append(u);shift+=abs(x-u);wins.append((wl,wr));normal+=int(not y[x]);feasible.append((lo,hi))
    value=len(ps),sum(b-a for a,b in wins);assert cost is None or cost==value;cost=value;assert len(set(ps))==len(ps);hitset=ids(ps);before=ids(raw);bits[arm]=hitset
    loc.append([sm,alpha,budget,arm,*cost,*count(hitset),normal,len(ps)-normal-len(hitset),shift,match(wins,ev),match(wins,[ev[j] for j in sorted(short)]),match(feasible,ev),bit(hitset-before),bit(before-hitset),bit(hitset)])
   if alpha=='0.1' and budget=='K':
    for base in ['DONLY','SPREAD']:
     a,b,c,e=[bits[n] for n in [base+'_RAW','L4_RAW',base+'_LOCK2','L4_LOCK2']];factor.append([sm,base,bit(e-(a|b|c)),bit((b|c)-e),len(e&short)-len(c&short)-len(b&short)+len(a&short)])
  if alpha!='0.1':continue
  for method,(plans,ledger) in v['cuts'][sm].items():
   seeds=v['detail'][sm,alpha,'K'][method+'_RAW']
   for arm,items in plans.items():
    by=defaultdict(list);audit=[];valid=[];arg=[]
    for i,t,u,l,h in items:by[i].append((l,h,t,u))
    children=[]
    for i,(a,b,peak,n) in enumerate(grid):
     left=a;z=sorted(by[i]);xs=[s[1] for s in seeds[i][1]]
     for j,(l,h,t,u) in enumerate(z):
      right=z[j+1][0] if j+1<len(z) else b;assert left<=t<l<h<=u<right;children.append((left,l));a1=int(eid[t]);a2=int(eid[u]);normal=int((y[l:h]==0).sum());audit.append([i,j,h-l,a1,a2,normal]);
      for aa,bb,bag in [(a1,a2,valid),(eid[left+d[left:l].argmax()],eid[h+d[h:right].argmax()],arg)]:
       if aa in pairs and bb==aa+1 and l<=ev[bb][0] and h>=ev[aa][1] and normal:bag.append(int(aa))
      left=h
     children.append((left,b))
    q=boxes(children);assert len(children)==len(grid)+len(items);cuts.append([sm,method,arm,audit,valid,arg,q])
 outside=set(range(N))-set(alarms['Bi','0.1']['c']);main=ids(H['H1']);view=ids(r['raw_seed'] for r in H['slots'] if r['visible']);offers=[r['offer'] for r in H['slots'] if r['offer'] and r['offer'][0]<=r['proposed']<r['offer'][1]]
 for pool,data in v['external'].items():
  avail=data['pool'];topset=ids(t for _,t in data['selected']['TOP']);cap=[(60*j,60*j+60) for j in avail];targets=[ev[j] for j in sorted(short&outside)]
  for arm,sel in data['selected'].items():
   assert len(sel)==min(16,len(avail));points=[t for j,t in sel];wins=[(60*j,60*j+60) for j,t in sel];near=[(max(j*60,t-2),min(j*60+60,t+3)) for j,t in sel];s=ids(points);cells.append([pool,arm,len(sel),*count(s),*count(s&outside),len(sel)-sum(y[t] for t in points),sum(not y[a:b].any() for a,b in wins),match(wins,ev),match(near,ev),match(wins,targets),match(near,targets),bit(s-topset),bit(topset-s),min(16,match(cap,targets))])
 out=dict(N=N,short=len(short),single=len(single),long=len(long),pairs=len(pairs),T=T,alarms=[[sm,a,r] for (sm,a),r in alarms.items()],local=loc,factor=factor,cuts=cuts,cells=cells,reject=reject,handoff=dict(status='INTERFACE_ONLY',answers='NOT_RUN',slots=len(H['slots']),sent=len(H['selected']),visible=count(view),offer=match(offers,ev),base=count(main)))
 write(root/'event'/k,out,sig,start)
launch(run,'event',sig,sys.argv[3])
