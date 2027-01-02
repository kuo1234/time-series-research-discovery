from base import *
import bisect
A0,B0,C0,D0,E0='DONLY_RAW','L4_RAW','DONLY_LOCK2','L4_LOCK2','DONLY_RES'
main=(A0,B0,C0,D0,E0)
def assign(windows,ev):
 # interval scheduling with an earliest-deadline heap, returns unique event IDs
 windows=sorted(windows);q=[];a=set();i=0
 for j,(u,v) in enumerate(ev):
  while i<len(windows) and windows[i][0]<v:heapq.heappush(q,windows[i][1]);i+=1
  while q and q[0]<=u:heapq.heappop(q)
  if q:heapq.heappop(q);a.add(j)
 return a
def detail(s,k,uid,w,t,y,v,meta):
 ev=intervals(y);N=len(ev);assert N==t['N'];short={i for i,(a,b) in enumerate(ev) if b-a<=60};long=set(range(N))-short;events=[anon(uid,'e',j) for j in range(N)];assert len(set(events))==N
 ids=np.full(len(y),-1,int)
 for j,(a,b) in enumerate(ev):ids[a:b]=j
 def e(j):return events[j] if j>=0 else 'NORMAL'
 def add(n,c,*x):w.add(n,c,s,uid,*x)
 ab={(sm,al):z for sm,al,z in t['alarms']};mark=ab['Bi','0.1'];grid=v['grids']['Bi','0.1'];cov=set(mark['c']);peak={int(ids[p]) for a,b,p,n in grid if y[p]};assert len(peak&short)==mark['P'][0]
 H=v['handoff'];assert H['answers']=='NOT_RUN' and len(H['H1'])==len(H['H2'])==len(H['slots']);vis={(z['parent_id'],z['slot_id']):z for z in H['slots']};assert all(z['fallback']==z['raw_seed'] and abs(z['accepted']-z['raw_seed'])<=2 for z in H['slots'])
 # HMAC replaces file, parent and event identity, and does not preserve temporal ordering.
 parents=[anon(uid,'b',i) for i in range(len(grid))];parids=sorted(range(len(grid)),key=lambda i:parents[i]);order=sorted(range(N),key=lambda j:events[j]);den=t['short'];details=v['detail']['Bi','0.1','K'];seen={};before={};near={};reach={};pos={};within={};pairids=[j for j in order if j+1 in short and j in short and ev[j+1][0]-ev[j][1]<240];assert len(pairids)==t['pairs']
 for sm,alpha,budget,n,*r in t['local']:
  add('local/windows','smooth alpha budget arm slots points short single long pair normal repeat move all_match short_match feasible new lost',sm,alpha,budget,n,*r[:12],len(r[12]),len(r[13]))
  if sm=='Bi' and alpha=='0.1' and budget=='K':
   seen[n]=set(r[-1]);assert len(seen[n]&short)==r[2]
   if n.startswith(('DONLY_RES','DONLY_POS','DONLY_NEG','DONLY_CONV','DONLY_WRONG','DONLY_REFRAND')):
    why=collections.Counter(row[11] for _,group in details[n] for row in group if row[0]);add('local/residual','arm eligible_refs agree flat disagree missing other short normal move',n,sum(why.values())-why['missing'],*[why[tag] for tag in ('agree','flat','disagree','missing')],sum(vv for tag,vv in why.items() if tag not in ('agree','flat','disagree','missing')),r[2],r[6],r[8])
 for n in main:
  rows=details[n];raw=[];points=[];wins=[];feas=[];counted=set();bypar={};slots=[]
  for i,g in rows:
   a,b,p,num=grid[i];assert len(g)==num and g[0][1]==g[0][2]==p;bypar[i]=set();adopt={x:j for j,x in enumerate(sorted(row[2] for row in g))}
   for row in g:
    j,u,x,idx,st,col,ph,l,h,lo,hi,why,wl,wr=row;assert a<=lo<=x<hi<=b and abs(x-u)<=2
    old,new=int(ids[u]),int(ids[x]);raw.append(u);points.append(x);wins.append((wl,wr));feas.append((lo,hi) if j else (p,p+1));bypar[i].add(new);vv=vis.get((i,j)) if n in (A0,C0,E0) else None
    if vv is not None:assert vv['raw_seed']==u
    if n==C0:assert vv['proposed']==x
    slots.append([parents[i],j,adopt[x],num,ph,h-l,hi-lo,x-u,e(old),e(new),int(new<0),int(new>=0 and new in counted),int(new>=0 and new not in counted),why,wr-wl,int(vv['visible']) if vv is not None else 'NA'])
    counted.add(new)
  assert counted-{-1}==seen[n];before[n]=raw;pos[n]=sorted(points);within[n]=bypar
  for row in sorted(slots):add('local/slots','arm box seed_order adopted_time_order K phase responsibility feasible displacement before after normal repeat first reason width H1_visible',n,*row)
  near[n]=[{i for i,(a,b) in enumerate(ev) if bisect.bisect_left(pos[n],b+r)>bisect.bisect_left(pos[n],a-r)} for r in (1,2,4,12)]
  reach[n]=(assign(feas,ev),assign(wins,ev));assert len(reach[n][1])==match(wins,ev)
 assert before[A0]==before[C0]==before[E0]==H['H1'] and before[B0]==before[D0];assert len(set(H['H2']))==len(H['H2']);assert len(H['selected'])<=64
 for j in order:
  a,b=ev[j];kind=['one','2_5','6_60','long'][bisect.bisect_left([1,5,60],b-a)];m=[int(j in seen[n]) for n in main];add('alarm/events','eid length_bin C P A B C_lock D RES transition_A_C transition_C_D',events[j],kind,int(j in cov),int(j in peak),*m,str(m[0])+str(m[2]),str(m[2])+str(m[3]))
  for n in main:add('local/near','eid arm near1 near2 near4 near12 reachable11 window11',events[j],n,*[int(j in q) for q in near[n]+list(reach[n])])
 for n in sorted(seen):
  add('local/layer','arm short new_vs_C lost_vs_C exclusive_D interaction',n,len(seen[n]&short),len((seen[n]-seen[C0])&short),len((seen[C0]-seen[n])&short),len((seen[D0]-seen[A0]-seen[B0]-seen[C0])&short) if n==D0 else 'NA',sum(f*len(seen[g]&short) for f,g in zip((1,-1,-1,1),main)) if n==D0 else 'NA')
 xmeta=meta.get(k,{});variant=xmeta.get('variant','REAL')
 if variant in ('X4','X5'):
  for i,(a,b) in enumerate(xmeta['physical']):
   for n in main:
    x=min(pos[n],key=lambda x:(abs(2*x-a-b+1),x),default=-1000);m=a-(variant=='X5')*(-1)**i;new=m+(-1)**i;cross='W60' if m//60!=new//60 else 'patch' if m//4!=new//4 else 'same';add('local/physical','arm width variant cross direction offset',n,b-a,variant,cross,(-1)**i,x-a if a-12<=x<b+12 else 'MISS')
 labels=['1_4','5_12','13_32','33_59','60_119','120_239'];shared={};ends=[b for a,b,p,n in grid]
 for j in pairids:
  i=bisect.bisect_right(ends,ev[j+1][0]);shared[j]=i if i<len(grid) and grid[i][0]<ev[j][1] else -1
 def pair(j):return labels[bisect.bisect_left([4,12,32,59,119],ev[j+1][0]-ev[j][1])]
 valid={};attempted={};argmax={}
 for sm,method,n,items,val,arg,q in t['cuts']:
  grid0=v['grids'][sm,'0.1'];base=ab[sm,'0.1'];f=set(q['fragmented']);orig=set(base['fragmented']);Y=set(base['c']);X=set(q['c']);add('split/counterfactual','smooth method arm cuts valid argmax tp fp fn tp11 fp11 fn11 normal shortC oneC longC fragmented frag_gain frag_lost lostC',sm,method,n,len(items),len(set(val)),len(set(arg)),*[q[x] for x in ('tp','fp','fn','tp11','fp11','fn11','normal')],*q['C'][:3],len(f),len(f-orig),len(orig-f),len(Y-X))
  if not items:continue
  for i,j,width,l,r,normal in items:
   a,b=grid0[i][:2];kind=min(2,len(set(ids[a:b])-{-1}));add('split/cuts','smooth method arm box parent_events_cap2 cut_order width left_event right_event removed_normal removed_anomaly',sm,method,n,anon(uid,'b' if sm=='Bi' else 'cap',i),kind,j,width,e(l),e(r),normal,width-normal)
  if sm=='Bi' and method=='DONLY':valid[n]=set(val);argmax[n]=set(arg);attempted[n]={u[0] for u in items}
 for j in pairids:
  i=shared[j];why='NO_COMMON_BOX' if i<0 else 'SINGLE_SLOT' if grid[i][3]<2 else 'NO_SAFE_CUT' if i not in attempted.get('SAFE',()) else 'RECOVERY_VETO' if i not in attempted.get('RECOVERY',()) else 'ATTEMPT'
  add('split/pairs','first second gap common multi reason A B C_lock D RES same_root_A same_root_C safe_valid recovery_valid mid_valid recovery_argmax',e(j),e(j+1),pair(j),int(i>=0),int(i>=0 and grid[i][3]>=2),why,*[int({j,j+1}<=seen[n]) for n in main],*[int(i>=0 and {j,j+1}<=within[n][i]) for n in [A0,C0]],*[int(j in valid.get(n,())) for n in ('SAFE','RECOVERY','MID')],int(j in argmax.get('RECOVERY',())))
 for sm,alpha,n,eligible,blocked,lost in t['reject']:
  q=ab[sm,alpha];add('rank/reject','smooth alpha arm eligible reject has_event active_before active_after lost lost_short lost_single lost_long all_miss_before all_miss_after',sm,alpha,n,int(eligible),int(blocked),int(N>0),q['active'],0 if blocked else q['active'],lost,*[h*int(blocked) for h in q['C'][:3]],int(N>0 and not q['c']),int(N>0 and (blocked or not q['c'])))
 for pool,n,*r in t['cells']:
  vv=v['external'][pool];sel=vv['selected'];add('outside/cells','pool arm k short single long pair out_short out_single out_long out_pair normal empty all_match near_match out_match out_near new lost replacements',pool,n,*r[:15],len(r[15]),len(r[16]),len(set(map(tuple,sel[n]))-set(map(tuple,sel['TOP']))))
  if n=='TOP':add('outside/capacity','pool legal K missed_short oracle_short11',pool,len(vv['pool']),r[0],len(short-cov),r[17])
 add('outside/handoff','queue_id parent_id H1_id H2_id slots cells visible offers legal_changes H1_short H2_geometry_short',anon(uid,H['views']),anon(uid,H['H0']),anon(uid,H['H1']),anon(uid,H['H2']),len(H['slots']),len(H['selected']),sum(z['visible'] for z in H['slots']),sum(z['offer'] is not None for z in H['slots']),sum(x!=y for x,y in zip(H['H1'],H['H2'])),len(seen[A0]&short),len(set(hit(H['H2'],ev))&short))
def part(job):
 s,j=job;a,b,seen,meta=ctx[s];w=Writer(root/('loc'+s+str(j)))
 for it,k in enumerate(sorted(seen,key=lambda k:key(s,k))[j::2]):
  if it%40==0:cool()
  t,secs=result(seen[k]);uid=key(s,k);y,_=truth(s,k,a);p=B/s/'pred'/k;assert sha(p/'seal.json')==b['files'][k] and sha(p/'views.pkl.gz')==load(p/'seal.json')['files']['views.pkl.gz'];v=pickle.loads(gzip.decompress((p/'views.pkl.gz').read_bytes()));detail(s,k,uid,w,t,y,v,meta);w.add('stats/events_time','wall_seconds',s,uid,secs)
 w.close();print(s,j,w.count,flush=True);return w.folder
if __name__=='__main__':
 ctx={s:(*sealed(s),read(s,'event'),load(B/s/'truth.json') if s!='REAL' else {}) for s in stages}
 with get_context('fork').Pool(8) as pool:folders=pool.map(part,[(s,i) for s in stages for i in range(2)])
 dump(root/'locCounts.json',merge(folders))
