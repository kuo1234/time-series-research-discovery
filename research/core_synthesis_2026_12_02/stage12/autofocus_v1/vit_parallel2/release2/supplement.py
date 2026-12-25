from base import *
from grid import digest
from explore import adopt
# Independent post-seal shadow audit. Never update a proposal or an alarm.
def part(s):
 a,b=sealed(s);seen=read(s,'event');w=Writer(root/('supp'+s));syn=load(B/s/'truth.json') if s!='REAL' else {};shards={k:tag for tag,keys in load(O/'preflight.json')['groups'].items() for k in keys};maps={tag:load(O/(tag+'_maps.json'))['files'] for tag in (set(shards.values()) if s=='REAL' else [s])};idx={};flags=collections.Counter();flip={}
 for it,k in enumerate(sorted(seen,key=lambda k:key(s,k))):
  if it%25==0:cool()
  y,_=truth(s,k,a);ev=intervals(y);uid=key(s,k);p=B/s/'pred'/k;assert sha(p/'seal.json')==b['files'][k];seal=load(p/'seal.json');assert all(sha(p/n)==val for n,val in seal['files'].items());v=pickle.loads(gzip.decompress((p/'views.pkl.gz').read_bytes()));h=v['handoff'];tag=shards[k] if s=='REAL' else s;rec=maps[tag][k];fp=B/tag/'maps'/(k+'.npz');assert sha(fp)==rec['sha']==seal['cache'];
  with np.load(fp) as g:
   ids=g['ref4'];st=g['s60'];freq=np.bincount(ids.ravel().astype(int),minlength=len(st));assert (abs(st[ids]-st[:,None,None])>=60).all();w.add('local/references','views queries picked distinct peak_reuse unused',s,uid,len(st),len(st)*15,ids.size,int(sum(freq>0)),int(freq.max()),int(sum(freq==0)))
  with np.load(p/'scores.npz') as z:d=z['M2']
  grid=v['grids']['Bi','0.1'];assert seal['queue']==h['views'] and seal['h0']==h['H0'];idx[uid]=[h['H0'],digest(h['H1']),digest(h['H2']),h['views']]
  if not syn:
   f=old/'private/handoff/M2'/(k+'.json.gz');assert sha(f)==h0[k]['M2']['sha'];orig=json.loads(gzip.decompress(f.read_bytes()));assert digest(orig)==h['H0'] and h['selected']==orig['selected'] and orig['curves']['d']['array']==hashlib.sha256(d.astype('<f8').tobytes()).hexdigest();assert [(p0['interval'][0],p0['interval'][1],p0['peak']) for p0 in orig['parents']]==[q[:3] for q in grid]
  for z in h['slots']:
   l,r=z['offer'] or (0,0);t=z['raw_seed'];x=z['proposed'];ss=(t,x,l,r,z['locked']);assert adopt(ss,x,set())==z['accepted'] and all(adopt(ss,bad,set())==t for bad in (None,True,t+3,t-3,r,l-1,'bad',1.1)) and adopt(ss,x,{x})==t;flags['slots']+=1;flags['eligible']+=int(l<=x<r and not z['locked']);flags['moved']+=int(z['accepted']!=t)
  flags['cells']+=len(h['selected']);flags['files']+=1
  pairs={j for j in range(len(ev)-1) if ev[j][1]-ev[j][0]<=60 and ev[j+1][1]-ev[j+1][0]<=60 and ev[j+1][0]-ev[j][1]<240};eid=np.full(len(y),-1,int)
  for j,(u,r) in enumerate(ev):eid[u:r]=j
  for sm in ('Bi','CAP240'):
   grid=v['grids'][sm,'0.1'];
   for method,(plans,ledger) in v['cuts'][sm].items():
    raw=v['detail'][sm,'0.1','K'][method+'_RAW'];blocks={i:[r[1] for r in rows] for i,rows in raw}
    for arm,items in plans.items():
     if arm not in ['RECOVERY','SAFE','MID','SINGLE','NO_HALF','NO_COARSE']:continue
     acts=collections.defaultdict(list);valid=[set(),set(),set()];
     for i,t,u,l,r in items:acts[i].append((l,r,t,u))
     for i,cuts in acts.items():
      a0,b0,_,_=grid[i];ps=blocks[i];cuts.sort();spans=list(zip([a0]+[z[1] for z in cuts],[z[0] for z in cuts]+[b0]));child=[entry(i,a1,b1,sorted(t for t in ps if a1<=t<b1),d,True) for a1,b1 in spans]
      for j,(l,r,t,u) in enumerate(cuts):
       if y[l:r].all():continue
       for bucket,(left,right) in zip(valid,[([t],[u]),([child[j][3]],[child[j+1][3]]),(child[j][4],child[j+1][4])]):
        ids=set(eid[right]);bucket.update(int(q) for q in eid[left] if q in pairs and q+1 in ids and l<=ev[q+1][0] and r>=ev[q][1])
     w.add('split/reselect','smooth method arm cuts adjacent_seed argmax reselected',s,uid,sm,method,arm,len(items),*map(len,valid))
     if syn and sm=='Bi' and method=='DONLY':
      z=syn[k];va=z['variant'];f=z['family'];b0=z['base']
      if va in ('D0','D1','D4','D5','X2','X3'):flip[f,b0,va,arm]=(uid,z['physical'],[(l,r) for i,t,u,l,r in items])
 if syn:
  for (fam,b0,variant,arm),(uid,ps,cuts) in flip.items():
   if variant not in ('D0','D5','X3'):continue
   other={'D0':'D1','D5':'D4','X3':'X2'}[variant];k2,_,ctrl=flip[fam,b0,other,arm];gaps=[(t[1],t[2]) for t in ps] if variant=='D0' else [(ps[0][1],ps[1][0])]
   for l,r in gaps:
    def action(arr):return int(any(a<r and b>l for a,b in arr))
    w.add('split/matched','counterpart variant arm gap_width cut_gap cut_continuous flip',s,uid,k2,variant,arm,r-l,action(cuts),action(ctrl),action(cuts)-action(ctrl))
 w.close();return w.folder,dict(flags,index_sha256=digest(idx))
if __name__=='__main__':
 from explore import h0
 with get_context('fork').Pool(4) as pool:q=pool.map(part,stages)
 dump(root/'supCounts.json',merge([f for f,_ in q]));dump(pub/'outside/handoff_checks.json',dict(status='INTERFACE_OK',answers='NOT_RUN',join='NOT_RUN',invalid_reply_cases_per_slot=9,stages=dict(zip(stages,[v for _,v in q]))));print('DONE')
