from common import *
import ranking,location,localize,grid,tarfile,io

def inputs(stage):
 root=B/stage;meta=load(O/(stage+'_input.json'))
 if stage=='REAL':
  assert sha(root/'blind.json')==meta['input'];return load(root/'blind.json')
 cert=load(O/(stage+'_maps.json'));assert cert['input']==sha(O/(stage+'_input.json')) and cert['code']==sha('code/maps3.py' if stage=='DEV3' else 'code/confirmmaps.py');assert sha(root/'input.json')==meta['input'];keys=load(root/'input.json');assert keys.keys()==cert['files'].keys();return {k:dict(features=v['sha'],image=keys[k]) for k,v in cert['files'].items()}

def read(k):
 j=jobs[k];p=root/('features' if stage=='REAL' else 'maps')/(k+'.npz');assert sha(p)==j['features'];g=readz(p)
 if stage=='REAL':
  q=root/'base'/(k+'.npz');assert sha(q)==j['base'];z=readz(q);p=root/'index'/(k+'.json.gz');assert sha(p)==j['index'];base=json.loads(gzip.decompress(p.read_bytes()));assert base['curves']['d']['array']==hashlib.sha256(z['d'].astype('<f8').tobytes()).hexdigest()
 else:z=g;base=None
 return z,g,base

def one(k):
 start=time.monotonic();z,g,base=read(k);m=localize.layer_scores(z,g);scores,qs,risk=ranking.run(k,z,g,m,stage in ['DEV3','CHECK3']);d=scores['M2'];allviews={}
 if stage=='DEV3' and visual:
  p=B/'global3'/stage/(k+'.npz');assert sha(p)==visual[k]['sha'] and visual[k]['input']==jobs[k]['image'];v=readz(p);scores.update(v)
  for n in ['R3','R4']:scores[n+'_HYBRID']=d+updates(d,rank(v[n]),features(z)[1])[0]
 for sm in ('Bi','CAP240'):
  for bd in ('K','K2'):
   allviews['M2',sm,bd]=location.select(k,z,g,d,m,qs,sm,bd)
  for arm in ['W2_L4','R1']:allviews[arm,sm,'K']=location.select(k,z,g,scores[arm],m,qs,sm,'K',False)
 main=allviews['M2','Bi','K']
 if base is None:
  from scipy.signal import detrend
  p=root/'x'/(k+'.npy');assert sha(p)==jobs[k]['image'];x=np.load(p,allow_pickle=False)
  if stage!='STRESS3':x=detrend(x.astype(float));x=(x-x.min())/np.ptp(x) if np.ptp(x) else np.zeros_like(x)
  base=grid.build(d,x,[entry(i,a,b,[t],d) for i,(a,b,t,n) in enumerate(main['grid'])])
 h=location.handoff(base,main);dest=target/k;dest.mkdir();np.savez(dest/'scores.npz',**scores);np.savez_compressed(dest/'risk.npz',**risk)
 with gzip.open(dest/'views.pkl.gz','xb',compresslevel=2) as f:pickle.dump(dict(detail=allviews,handoff=h),f,protocol=5)
 assert all(v.shape==d.shape and np.isfinite(v).all() for v in scores.values());rec=dict(key=k,T=len(d),cache=jobs[k]['features'],files={n:sha(dest/n) for n in ('scores.npz','views.pkl.gz','risk.npz')},arms=sorted(scores),seconds=time.monotonic()-start,time=stamp());dump(dest/'seal.json',rec);return k,sha(dest/'seal.json')

def visual_cache():
 folder=B/'global3';p=folder/'DEV3.json';j=wait(p);assert j['code']==sha('code/globaldev.py') and sha(folder/'DEV3.tar')==j['archive'] and j['records'].keys()==jobs.keys();dest=folder/'DEV3';dest.mkdir(exist_ok=True)
 with tarfile.open(folder/'DEV3.tar') as t:
  for k,h in j['records'].items():
   path=dest/(k+'.npz');m=t.getmember(path.name);assert m.isfile() and 0<m.size<2000000
   if not path.exists():path.write_bytes(t.extractfile(m).read())
   assert sha(path)==h['sha']
 return j['records']
if __name__=='__main__':
 stage=sys.argv[1];root=B/stage;pilot=len(sys.argv)>2 and sys.argv[2]=='smoke';assert not pilot or stage in ('REAL','DEV3');jobs=inputs(stage);target=root/('smoke' if pilot else 'pred');target.mkdir(exist_ok=pilot);visual={};freeze=None
 if not pilot:
  if stage=='DEV3':visual=visual_cache()
  else:
   assert load(O/'freeze.json')['status']=='FROZEN' and load(O/'freeze.json')['required_before_freeze']['code_hashes']==signature();freeze=sha(O/'freeze.json')
 keys=list(jobs);records={};t=stamp()
 if pilot:keys=keys[:8]
 with get_context('fork').Pool(3 if stage=='REAL' else 4,maxtasksperchild=15) as pool:
  for k,v in pool.imap_unordered(one,keys):
   records[k]=v
   if len(records)%20==0:print(stage,len(records),stamp())
 assert records.keys()==set(keys);dump(O/(stage+('_smoke' if pilot else '_pred')+'.json'),dict(files=records,code=signature(),start=t,time=stamp(),freeze=freeze,gate=None));print('SEALED',stage,len(records))
