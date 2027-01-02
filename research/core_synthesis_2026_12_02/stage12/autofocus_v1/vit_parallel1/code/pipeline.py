from methods import *
import os,json,sys,time,gzip,pickle,traceback
from pathlib import Path as P
from multiprocessing import get_context
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
load=lambda p:json.loads(P(p).read_bytes())
def save(p,x):
 p=P(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,sort_keys=True,allow_nan=False));os.replace(t,p)
def outside(k,z,ctx):
 d=ctx.d;h=hcurve(d,'Bi');parent=h>thresh(h,.1);n=len(d)//60
 def mx(a):return a[:n*60].reshape(-1,60).max(1)
 good=np.flatnonzero(~mx(parent));avail=[int(i) for i in good if i>0 and i<n-1];scores=mx(d);fine=mx(ctx.f);shift=mx(ctx.shift);order=lambda a,pool:sorted(pool,key=lambda i:(-a[i],i));base=z['ex'].tolist();assert base==order(scores,avail)[:len(base)]
 pool=[i for i in avail if i not in base];methods={'KEEP':base};extra={};q=order(fine,pool);m=order(scores,pool);u=order(shift,pool);sep=[i for i in q if all(abs(i-j)>=2 for j in base)];spread=sep+[i for i in q if i not in set(sep)]
 for name,v in [('NEXT',m),('MAX_QF',q),('SHIFT',u),('SPREAD',spread)]+[('RAND%02d'%i,rng(k,i).permutation(pool).tolist()) for i in range(20)]:
  if name!='SPREAD':methods[name]=base[:-1]+v[:1] if len(base)>=2 and v else base
  if name!='SHIFT':extra[name]=v[:4]
 methods['ABSTAIN']=base
 if len(base)>=2 and q and fine[q[0]]-fine[base[-1]]>=.10 and scores[q[0]]>=.8*scores[base[-1]]:methods['ABSTAIN']=base[:-1]+q[:1]
 used=set(j for v in list(methods.values())+list(extra.values()) for j in v);peaks={};add={}
 for j in used:
  a=j*60;b=a+60;p=a+int(d[a:b].argmax());ids=ctx.l[slice(*np.searchsorted(ctx.l,[a,b]))];second=sorted((int(t) for t in ids if t!=p),key=lambda t:(-d[t],t))[:1];peaks[j]=[p]+second;add[j]=[t for t in peaks[j] if ctx.f[t]>=.98 and ctx.c[t]>=.90]
 return dict(methods=methods,extra=extra,peaks=peaks,add=add,pool=len(pool))
def fixed(ctx,h,ab,alpha,k,z,detail):
 pp=parents(ctx,h,ab,alpha);rows={};audit={};win={};d=ctx.d
 def put(name,rr):
  assert all(x[2]<y[1] for x,y in zip(rr,rr[1:]));rows[name]=rr
 def selectrows(mode):return [entry(w.i,w.a,w.b,choose(ctx,w,mode,len(w.p2)),d) for w in pp]
 for m in ['P0','P2','HEIGHT','SPREAD']:put(m,selectrows(m))
 if detail:
  for name,v in itertools.chain(peak_arms(ctx,pp,k),shoulder(ctx,pp,k)):put(name,v)
  if 'dual' in z:
   for name in list(rows):
    if not name.startswith('V1_K'):continue
    for mode,rr,windows in dual_arms(z,rows[name]):
     tag='V1B_'+name[3:]+'_'+mode;put(tag,rr);win[tag]=windows
  for m in ['P2','HEIGHT','SPREAD']:
   rr=rows[m];safe_cache={i:cutset(ctx,ps,'SAFE') for i,_,_,_,ps,_ in rr}
   for mode in ['MARK','S_ONLY','MID','SAFE','Z','TINY']+['RAND%02d'%j for j in range(20)]:
    tag='V2_'+m+'_'+mode;rand=mode.startswith('RAND')
    if mode=='MARK':put(tag,rr);continue
    v,a=splitrows(ctx,rr,'RAND' if rand else mode,rng(k,int(mode[-2:])) if rand else None,safe_cache if mode in ('MID','SAFE') or rand else None);put(tag,v);audit[tag]=a
  for mode in ['D','T','DT','DONLY','SYM','G','GT']:
   tag='V3_'+mode;v,a=suppression(ctx,pp,rows['P2' if mode in ('G','GT') else 'P0'],mode);put(tag,v);audit[tag]=a
  for mode in ['P3','OLD_MID']:
   rr,a=splitrows(ctx,rows['V3_GT'],mode);put(mode,rr);audit[mode]=a
  lost=set(range(len(pp)))-{r[0] for r in rows['V3_D']};buckets=defaultdict(list)
  for w in pp:buckets[int(np.searchsorted([5,15,30,60,120,240],w.b-w.a))].append(w.i)
  for m in ['H_COUNT']+['RAND%02d'%j for j in range(20)]:
   if m=='H_COUNT':drop=set(sorted(range(len(pp)),key=lambda i:(pp[i].mh,i))[:len(lost)])
   else:
    rs=rng(k,int(m[-2:]));drop=set()
    for _,ix in sorted(buckets.items()):drop.update(rs.choice(ix,len(set(ix)&lost),replace=False).tolist())
   assert len(drop)==len(lost);v,a=suppression(ctx,pp,rows['P0'],m,drop);put('V3_'+m,v);audit['V3_'+m]=a
 for name,mode,split_it,peaks in [('FULL','DT',True,'SPREAD'),('HEIGHT','DT',True,'HEIGHT'),('NO_D','T',True,'SPREAD'),('NO_T','D',True,'SPREAD'),('NO_SPLIT','DT',False,'SPREAD')]:
  v,a=suppression(ctx,pp,rows[peaks],mode);audit['COMPOSE_'+name]=a
  if split_it:v,a=splitrows(ctx,v,'SAFE',final=True);audit['SPLIT_'+name]=a
  put('FINAL_'+name,v)
 return rows,audit,win
from collections import defaultdict
def simulate(k,z):
 f,c=features(z);scores=rescore(k,z,f,c);scores['qF']=f;scores['qC']=c;boxes={};audits={};windows={};external=None
 for name in ['M2','V4_BOTH','N0']:
  if name not in scores:continue
  d=scores[name];ctx=context(d,f,c) if name!='N0' else context(d,rank(d),rank(d))
  if name=='M2' and 'ex' in z:external=outside(k,z,ctx)
  for s in ['Bi','CAP240']:
   if s=='CAP240' and len(d)//100<=240:
    for obj in (boxes,audits,windows):
     for (n,sm,a),g in list(obj.items()):
      if n==name and sm=='Bi':obj[n,s,a]=g
    continue
   h=hcurve(d,s);targets={a:h>thresh(h,a) for a in ALPHAS}
   for other in ['N0','M2']:
    if other in scores:
     ref=hcurve(scores[other],s);targets['K_'+other]=top(h,int((ref>thresh(ref,.1)).sum()))
   for a,mask in targets.items():
    ix=name,s,a;rows,audit,win=fixed(ctx,h,bounds(mask),a,k,z,name=='M2' and a in ALPHAS)
    if name!='M2':rows={m:v for m,v in rows.items() if m in ['P0','P2','HEIGHT','SPREAD'] or m.startswith('FINAL_')}
    boxes[ix]=rows;audits[ix]=audit;windows[ix]=win
 return scores,dict(boxes=boxes,audit=audits,windows=windows,outside=external)
def one(k):
 start=time.monotonic();p=P('inputs')/(k+'.npz');dest=P('pred')/k;dest.mkdir(exist_ok=True);r=dest/'seal.json';assert sha(p)==jobs[k]
 if r.exists():
  rec=load(r);assert rec['input']==jobs[k] and rec['code']==codehash and all(sha(dest/n)==h for n,h in rec['files'].items());return k,sha(r)
 with np.load(p) as f:z=dict(f)
 scores,details=simulate(k,z);assert all(np.isfinite(v).all() and v.dtype==np.float64 for v in scores.values());np.savez(dest/'scores.npz',**scores)
 with gzip.open(dest/'views.pkl.gz','wb',compresslevel=2) as fp:pickle.dump(details,fp,protocol=5)
 save(r,dict(input=jobs[k],code=codehash,time=time.time(),seconds=time.monotonic()-start,arms=len(scores)-2,files={n:sha(dest/n) for n in ['scores.npz','views.pkl.gz']}));return k,sha(r)
def codeid():return {p.name:sha(p) for p in [P(__file__),P(__file__).with_name('methods.py'),P(__file__).with_name('legacy.py')]}
if __name__=='__main__':
 jobs=load('manifest.json');codehash=codeid();pins=load('launch.json');assert codehash==pins['code'] and sha('manifest.json')==pins['manifest'];out={}
 with get_context('fork').Pool(int(os.environ.get('NCPU','4'))) as pool:
  for k,h in pool.imap_unordered(one,sorted(jobs,key=lambda k:-(P('inputs')/(k+'.npz')).stat().st_size)):
   out[k]=h
   if len(out)%10==0:print('PRED',len(out),time.time())
 assert set(out)==set(jobs);save('out/pred_seal.json',dict(time=time.time(),code=codehash,files=out));print('DONE',len(out),time.time())
