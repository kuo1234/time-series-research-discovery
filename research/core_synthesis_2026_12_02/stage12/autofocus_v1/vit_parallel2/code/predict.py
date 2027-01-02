"""No truth or label manifests here. Only immutable image-derived inputs and geometry."""
from common import *
import explore,localize as loc

n0=None
def read(k):
 cache,inp,baseline,geom=registry[k];assert sha(cache)==inp['sha'];g=readz(cache)
 if baseline:
  p=old/'private/inputs'/(k+'.json');assert sha(p)==pins[k];p=p.with_suffix('.npz');assert sha(p)==baseline;z=readz(p);assert np.array_equal(z['s60'],g['s60'])
 else:z=g
 assert sha(geom[0])==geom[1];x=np.load(geom[0],allow_pickle=False)
 if not baseline:
  if n0 is not None:
   p=geom[0].parent.parent/'n0'/geom[0].name;assert sha(p)==n0['files'][k];g['n0']=np.load(p,allow_pickle=False).astype(float);assert g['n0'].shape==g['d'].shape and np.isfinite(g['n0']).all()
  from scipy.signal import detrend
  x=detrend(x.astype(float));x=(x-x.min())/np.ptp(x) if np.ptp(x) else np.zeros_like(x)
 return z,g,x

def inputs(stages):
 global pins
 assert sha(old/'out/input_870.json')=='2de072d446e315850cd24e26eef2305cb1bfe6bbe248281e98a50fb8357c11e2';pins=load(old/'out/input_870.json')['files'];items={}
 for stage in stages:
  root=B/stage;cert=wait(O/(stage+'_maps.json'));s=load(O/(stage+'_input.json'));assert cert['input']==sha(O/(stage+'_input.json')) and cert['code']==sha('code/maps3.py') and s['input']==sha(root/'input.json') and load(B/'gpu3'/(stage+'.json'))['code']==sha('code/gpu3.py');jobs=load(root/'input.json');assert set(jobs)==set(cert['files'])
  for k,j in cert['files'].items():
   p=old/'private/inputs'/(k+'.json');baseline=load(p)['sha'] if k[0]=='u' else None;assert k not in items;items[k]=(root/'maps'/(k+'.npz'),j,baseline,(root/'x'/(k+'.npy'),jobs[k]))
 return items

def one(k):
 start=time.monotonic();z,g,x=read(k);d=z['d'];f,c=features(z);ctx=context(d,f,c);qs=loc.layer_scores(z,g);dest=target/k;dest.mkdir();detail={};grids={};cuts={}
 for sm in ['Bi','CAP240']:
  h=hcurve(d,sm);levels={a:h>thresh(h,a) for a in ALPHAS}
  for n in ['M2','N0']:
   if n=='N0' and 'n0' not in z:continue
   b=hcurve(z['n0'] if n=='N0' else d,sm);levels['K_'+n]=top(h,int((b>thresh(b,.1)).sum()))
  for alpha,mask in levels.items():
   ab=bounds(mask);pp=parents(ctx,h,ab,alpha);key=(sm,alpha);grids[key]=[(w.a,w.b,w.p,len(w.p2)) for w in pp];full=alpha=='0.1'
   for budget in ['K','K2']:
    out,choices=loc.local(k,z,g,ctx,pp,qs,budget,full);detail[sm,alpha,budget]=out
    for tag in ['DONLY','SPREAD']:
     for w,ss in zip(pp,choices[tag]):assert sorted(ss)==choose(ctx,w,tag,len(ss))
    if budget=='K' and full:
     cuts[sm]={m:loc.simulation(k,pp,ctx,seq,z,g,qs) for m,seq in choices.items()}
     if sm=='Bi':handoff=explore.handoff(k,x,d,pp,out['DONLY_LOCK2'])
 ext=explore.diversify(k,x,d,g,qs['L4']);scores=explore.curves(k,z,g,f,c,qs);assert np.array_equal(d,scores['M2']);scores_path=dest/'scores.npz';np.savez(scores_path,**scores);views=dest/'views.pkl.gz'
 with gzip.open(views,'xb',compresslevel=2) as file:pickle.dump(dict(detail=detail,grids=grids,cuts=cuts,external=ext,handoff=handoff),file,protocol=5)
 rec=dict(files={p.name:sha(p) for p in (views,scores_path)},key=k,cache=registry[k][1]['sha'],T=len(d),views=len(g['s60']),maximum=float(max(g['z4'])),d=float(max(d)),q60=float(max(rank(z['w60']))),queue=handoff['views'],h0=handoff['H0'],slots=len(handoff['slots']),visible=sum(t['visible'] for t in handoff['slots']),moved=sum(a!=b for a,b in zip(handoff['H1'],handoff['H2'])),seconds=time.monotonic()-start,arms=len(scores),time=stamp());dump(dest/'seal.json',rec);return k,sha(dest/'seal.json')

def reject(recs,cal):
 def ok(v):return cal['length'][0]<=v['T']<=cal['length'][1] and cal['views'][0]<=v['views']<=cal['views'][1]
 def block(keys):
  keys=sorted(keys);a=[k for k in keys if recs[k]['maximum']<=cal['Q']];n=len(a);ans={'Q':a,'D':[k for k in keys if recs[k]['d']<=cal['D']],'Q60':[k for k in keys if (recs[k]['q60'],hashlib.sha256(k.encode()).hexdigest())<=tuple(cal['q60_tie'])], 'Q60_MATCH':sorted(keys,key=lambda k:(recs[k]['q60'],hashlib.sha256(k.encode()).hexdigest()))[:n]};name=hashlib.sha256(json.dumps(keys).encode()).hexdigest()
  for i in range(20):ans['RAND%02d'%i]=[keys[j] for j in rng(name,i).permutation(len(keys))[:n]]
  return ans
 eligible=[k for k,v in recs.items() if ok(v)];return dict(eligible=eligible,arms=block(eligible),stress=block(recs)['Q'])

def predict(stage):
 global registry,target,n0
 n0=None
 batches=['OLD','REST','OVER','NEW','EXTRA','TUNE'] if stage=='REAL' else [stage];formal=stage not in ('OLD','DEV2')
 if formal:
  frozen=load(O/'freeze.json');assert frozen['status']=='FROZEN' and frozen['required_before_freeze']['code_hashes']==signature()
 npin=B/stage/'n0/seal.json'
 if stage.endswith('2') and npin.exists():
  n0=load(npin);assert n0['code']==sha('code/frozen_n0.py') and n0['weights']=='8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba' and n0['files'].keys()==load(B/stage/'input.json').keys()
 target=B/stage/'pred';target.mkdir(parents=True);sig=signature();files={}
 for batch in batches:
  registry=inputs([batch]);print('PREDICT',stage,batch,len(registry),stamp());workers=2 if batch=='REST' else 4
  with get_context('fork').Pool(workers,maxtasksperchild=8) as pool:
   for k,h in pool.imap_unordered(one,sorted(registry)):
    files[k]=h
    if len(files)%25==0:print('PRED',stage,len(files),stamp())
  dump(O/(stage+'_'+batch+'_pred.json'),dict(files={k:files[k] for k in registry},time=stamp(),cache=sha(O/(batch+'_maps.json'))))
 assert len(files)==dict(OLD=129,REAL=870,DEV2=320,CHECK2=1280,SHIFT2=640)[stage]
 recs={k:load(target/k/'seal.json') for k in files};cal=load(O/'qrule.json') if formal else None
 gate=reject(recs,cal) if cal and cal["status"]=="VALID" else {};assert not formal or sig==signature();dump(O/(stage+'_pred.json'),dict(files=files,n0=sha(npin) if n0 else None,code=sig,gate=gate,calibration=cal,time=stamp(),freeze=sha(O/'freeze.json') if formal else None));print('SEALED',stage,len(files),stamp())
if __name__=='__main__':
 for s in sys.argv[1:]:predict(s)
