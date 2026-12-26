"""Run only with the existing private READOUT01.1 score archive. Exports aggregate checks only."""
from pathlib import Path
import numpy as np,hashlib,math,json
p=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256((p/path).read_bytes()).hexdigest()
def load(f,h):
 assert sha(f)==h;return json.loads((p/f).read_bytes())
if not __debug__:raise RuntimeError('verification disabled')
freeze='ceaca84be81a8dfed968f276520f3b892269aa22efaa7b9593803c7b79a87bbf'
f=load('freeze.json',freeze);assert all(sha(k)==h for k,h in f['code'].items())
s=load('sealed.json','65509b4b36fecd320f3eed834b5c09afb259a72d5114b41de452601f317a27dd')
o=load('opened.json','f9ef1393418cf5aac3d44e8e1968ac0f6dd5db3fd6359571b1dd83f0d4eb2dd2')
r=load('private_results.json','2ad438cf5b698c0e726948465d83b80992ec5c57031d79b93ae9c648742c1141')
a=load('summary.json','a40bcc09de417d2288d0566a9cc69cd89912c80437c2e8dd357eb3edfafbb126')
n=load('native_ok.json','c8e68465864b4292c6511ffa5a2447e8aceb4aa47f2aad284dc11484c9ae9180')
pre=load('prepared.json',s['input']);meta=load('private.json',pre['private']);j=load('jobs.json',pre['jobs'])
assert o['seal']==n['seal']==a['seal']==sha('sealed.json') and f['time']<=pre['time']<=s['time']<=o['time']<=a['time']<=n['started']<=n['end']
assert s['pin']==a['pin']==pre['pin']==freeze and n['script']==sha('native.py') and len(meta)==350 and s['records'].keys()==meta.keys()==r.keys()==j.keys()
assert sum(v['count'] for v in s['records'].values())==754509 and len(list((p/'native').glob('*.json')))==700
errors=[];worker=[]
for k in sorted(meta):
 for name,i in [('T_clip',2),('M_keep',3)]:
  t=json.loads((p/'native'/(k+'_'+name+'.json')).read_bytes());expected=r[k][0][i][0]
  assert t['key']==[s['records'][k]['sha'],meta[k]['label'],name,n['script'],expected] and math.isfinite(t['value']) and math.isfinite(t['seconds']) and t['seconds']>=0
  errors.append(abs(t['value']-expected));worker.append(t['seconds'])
assert len(errors)==n['count']==700 and max(errors)==n['max_error']<=1e-9 and abs(sum(worker)-n['worker_s'])<1e-7
assert max(v[1] for v in r.values())==a['replay_error']<=1e-9
res={}
for label in ['U350','U279']:
 keys=sorted(k for k,m in meta.items() if label=='U350' or not m['overlap']);assert len(keys)==int(label[1:]);groups=sorted(set(meta[k]['ds'] for k in keys));g=len(groups)
 vals=np.asarray([r[k][0] for k in keys]);assert vals.shape==(len(keys),5,2) and np.isfinite(vals).all()
 assert np.allclose(vals.mean(0),[a[label]['means'][t] for t in ['T_raw','T_keep','T_clip','M_keep','M_clip']],rtol=0,atol=1e-12)
 t,b,c,d,e=vals[:,:,0].T;assert max(abs(b-t))==a[label]['max_affine']==0
 indices=[[i for i,k in enumerate(keys) if meta[k]['ds']==s] for s in groups]
 counts=np.array(list(map(len,indices)));draws=np.random.default_rng(0).integers(g,size=(10000,g));D=counts[draws].sum(1);err=[]
 for name,delta in dict(original=e-t,both_keep=d-b,both_clip=e-c,T_clip_effect=c-b,M_clip_effect=e-d,interaction=(e-c)-(d-b),affine_check=b-t).items():
  sums=np.array([math.fsum(delta[idx]) for idx in indices]);dist=sums[draws].sum(1)/D;lo,hi=np.percentile(dist,[2.5,97.5]);omit=min((math.fsum(sums)-sums)/(len(keys)-counts));err.append(max(abs(np.array([delta.mean(),lo,hi,omit])*100-a[label]['pp'][name])))
 assert max(err)<1e-10
 res[label]=dict(files=len(keys),sources=g,contrasts=len(err),max_error_pp=float(max(err)))
summary=dict(panels=res,pictures_per_configuration=754509,draws=10000,seed=0,native_checks=len(errors),native_max_error=max(errors),verifier=sha('audit.py'))
print(summary)
with (p/'audit.json').open('x') as out:json.dump(summary,out,sort_keys=True,allow_nan=False)
