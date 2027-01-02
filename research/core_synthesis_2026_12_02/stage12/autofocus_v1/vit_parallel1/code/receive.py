from pipeline import *
import io,tarfile,re,readout as rd
def stable(h,T):
 st=np.unique(np.r_[np.arange(0,T-59,60),T-60]);assert h.shape==(8,len(st),15) and np.isfinite(h).all();m=np.median(h,axis=1,keepdims=True);z=(h-m)/np.maximum(1.4826*np.median(abs(h-m),axis=1,keepdims=True),.001);idx=np.searchsorted(st+60,np.arange(T),'right');return np.sort(z,axis=0)[1][idx,(np.arange(T)-st[idx])//4]
def inputs(stage):
 root=P('private')/stage;arc=P('private/gpu')/(stage+'.tar');path=arc.with_suffix('.json');cert=load(path);m=load('out/'+stage+'_input.json');assert sha(root/'input.json')==m['input'];jobs=load(root/'input.json');assert set(jobs)==set(cert['records']) and len(jobs)==m['files'] and sha(arc)==cert['archive'] and cert['layers']==12 and cert['code']==sha('code/gpu.py')
 with tarfile.open(arc,'r:') as t:
  mem=t.getmembers();assert len(mem)==len(jobs) and set(x.name for x in mem)=={k+'.npz' for k in jobs} and all(x.isfile() and 0<x.size<=8000000 for x in mem)
  for k,h in sorted(jobs.items()):
   assert re.fullmatch('u[0-9]{4}' if stage=='OLD' else 's[0-9]{5}',k);rec=cert['records'][k];b=t.extractfile(k+'.npz').read();assert rec['input']==h and rec['code']==cert['code'] and hashlib.sha256(b).hexdigest()==rec['sha']
   with np.load(io.BytesIO(b),allow_pickle=False) as a:g=dict(a)
   assert all(np.isfinite(x).all() for x in g.values());yield k,g,rec

def reconstruct(stage):
 assert stage in ['OLD','DEV','CHECK','SHIFT'];root=P('private')/stage;dest=root/'maps';dest.mkdir(exist_ok=True);records={};old=stage=='OLD';path=P('out')/(stage+'_maps.json');assert not path.exists()
 if old:pins=load('out/input_129.json')['files']
 for k,g,rec in inputs(stage):
  T=int(g['s60'][-1])+60;z=dict(stable=stable(g['halves'],T));scales=[60] if old else ([480] if T>=2640 else [])+[240,60];r={}
  for w in scales:
   s=str(w);st=g['s'+s];assert np.array_equal(st,np.unique(np.r_[np.arange(0,T-w+1,60 if w!=480 else 120),T-w]));z['s'+s]=st;z['w'+s]=rd.stitch(rd.columns(g['x'+s],w),st,T,w)
  if old:
   q=P('private/inputs')/(k+'.json');assert sha(q)==pins[k] and sha(q.with_suffix('.npz'))==load(q)['sha']
   with np.load(q.with_suffix('.npz')) as data:x=data['w60']
   y=z['w60'];r=dict(mae=float(abs(x-y).mean()),mx=float(abs(x-y).max()),corr=float(np.corrcoef(x,y)[0,1]) if np.ptp(x)*np.ptp(y)>0 else float(np.array_equal(x,y)),exact=bool(np.array_equal(x,y)));z.update(g)
  else:
   assert T==len(np.load(root/'x'/(k+'.npy'),allow_pickle=False));z['d']=rd.fuse([z['w'+str(w)] for w in scales]);assert np.isfinite(z['d']).all()
  p=dest/(k+'.npz');np.savez(p,**z);records[k]=dict(T=T,images=rec['images'],seconds=rec['seconds'],sha=sha(p),**r)
 save(path,dict(code=sha(__file__),gpu=sha('private/gpu/'+stage+'.json'),input=sha('out/'+stage+'_input.json'),time=time.time(),files=records));print('MAPS',stage,len(records),sum(x['images'] for x in records.values()),sha(path))
 if old:print('REPLAY',sum(x['exact'] for x in records.values()),*[f(x[n] for x in records.values()) for n,f in [('mae',max),('mx',max),('corr',min)]])
if __name__=='__main__':
 for stage in sys.argv[1:]:reconstruct(stage)
