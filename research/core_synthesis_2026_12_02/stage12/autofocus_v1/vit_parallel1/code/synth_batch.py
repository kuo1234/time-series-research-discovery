from pipeline import *
import subprocess as sp
from TSB_AD.utils.slidingWindows import find_length_rank
stage,job=sys.argv[1:];assert stage in ['DEV','CHECK','SHIFT'];root=P('private')/stage;target=root/'experiment';code=P('code').resolve();inp=load('out/'+stage+'_input.json');assert sha(root/'input.json')==inp['input'];files=load(root/'input.json');assert load('out/'+stage+'_validation.json')['input']==sha('out/'+stage+'_input.json')
if stage!='DEV':
 f=load('out/freeze.json');assert f['status']=='FROZEN' and all(sha(code/n)==h for n,h in f['artifacts_to_fill_before_freeze']['code_hashes'].items())

def execute(name,ncpu):
 sp.run([sys.executable,'-u',str(code/(name+'.py'))],cwd=target,check=True,env=dict(os.environ,NCPU=str(ncpu),CUDA_VISIBLE_DEVICES=''))
if job=='predict':
 maps=load('out/'+stage+'_maps.json');n0=load(root/'n0/seal.json');assert n0['code']==sha('code/frozen_n0.py') and n0['runner']=='8a57ccf10a5e9fb2d8387d0aa5e10e8f2b02b6789376099d53e6e7804e6002e3' and n0['weights']=='8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba';assert set(maps['files'])==set(n0['files'])==set(files) and maps['input']==sha('out/'+stage+'_input.json');target.mkdir();manifest={}
 for name in ['inputs','pred','out','truth','alarm','rank']:(target/name).mkdir()
 for k,h in files.items():
  a=root/'maps'/(k+'.npz');b=root/'n0'/(k+'.npy');assert sha(a)==maps['files'][k]['sha'] and sha(b)==n0['files'][k] and sha(root/'x'/b.name)==h
  with np.load(a) as g:z=dict(g)
  n=np.load(b);assert n.shape==z['d'].shape and np.isfinite(n).all() and n.dtype==np.float64 and np.array_equal(z['d'],__import__('readout').fuse([z[t] for t in ('w480','w240','w60') if t in z]));p=target/'inputs'/a.name;np.savez(p,**z,n0=n);manifest[k]=sha(p)
 save(target/'manifest.json',manifest);save(target/'launch.json',dict(manifest=sha(target/'manifest.json'),code=codeid(),time=time.time(),maps=sha('out/'+stage+'_maps.json'),N0=sha(root/'n0/seal.json'),lock=sha('out/real_lock.json' if stage=='DEV' else 'out/freeze.json')));execute('pipeline',5)
elif job=='open':
 seal=target/'out/pred_seal.json';r=load(seal);assert set(r['files'])==set(files) and r['code']==codeid()
 for k,h in r['files'].items():
  q=target/'pred'/k;assert sha(q/'seal.json')==h and all(sha(q/n)==v for n,v in load(q/'seal.json')['files'].items())
 opened=time.time();assert opened>=r['time'] and sha(root/'truth.json')==inp['truth'];truth=load(root/'truth.json');cert={}
 for k,h in files.items():
  p=root/'x'/(k+'.npy');q=root/'truth'/(k+'.npz');assert sha(p)==h and sha(q)==truth[k]['sha'];x=np.load(p);w=int(find_length_rank(x.reshape(-1,1),rank=1));y=np.load(q)['y'];assert len(y)==len(x) and w>0;dst=target/'truth'/q.name;np.savez(dst,y=y,w=w);cert[k]=sha(dst)
 save(target/'score_input.json',dict(seal=sha(seal),truth=cert,time=opened));print('RELEASED',stage,len(cert))
elif job in ['rank_eval','alarms']:execute(job,{'alarms':4,'rank_eval':int(os.environ.get('SYN_WORKERS',5))}[job])
else:raise ValueError(job)
