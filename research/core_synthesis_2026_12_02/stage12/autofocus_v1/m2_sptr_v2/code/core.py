import numpy as np, pandas as pd, hashlib,json,datetime,os,re
from pathlib import Path
P=Path('private');O=Path('out');R=Path('../m2_patchref_v1');X=Path('../m2_outside_cpu_v1');M=Path(os.environ['M'])
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ah(x,t):return hashlib.sha256(np.asarray(x,t).tobytes()).hexdigest()
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def load(p):return json.loads(Path(p).read_bytes())
def save(p,obj):
 with p.open('x') as f:json.dump(obj,f,sort_keys=True,allow_nan=False)
def write(rows,name):
 path=O/name;assert not path.exists();pd.DataFrame(rows).to_csv(path,index=False)
def ranked(x,n):
 assert np.isfinite(x).all();m=np.zeros(len(x),bool);m[np.argsort(-x,kind='stable')[:int(n)]]=1;return m
pins={R/'out/replay.csv':'590fcb9955aedeaad8724ff3f2125f8715fd63dee39997143891cf90f8c4b61d',R/'out/dist_seal.json':'7413c9fdfbbd2b856def75b84ad9f0590ef76832ae2ac921b94a1dbfde4ba2cd',X/'out/receipts.csv.gz':'a42997912164fca21747a6f3032c0facd2f80ec1b671a90eebe265a912a35c1a',M/'roster.csv':'1f39444b0050ac00c3b097f068063c02d83c0079d53375dcc010ac2019dffee8',M.parent/'eva_export/maps.sha256':'35ec250d219ab78bb5e1be04c684d1ad75a05ea9cd27e09203b266c26142056c',M/'code/readout.py':'b2959176cd50832ff7153d7dbf33327de34917e44aa0fa2a2c2fd30e4da72938',M/'code/af350.py':'a2b4655f92cee59614c4491960c9efd93077384a6776350544e328ce4d548c36'}
for p,h in pins.items():assert sha(p)==h,p.name
import readout as rd
assert sha(rd.__file__)==pins[M/'code/readout.py']
a=pd.read_csv(R/'out/replay.csv',usecols=['key','views','T','cache_sha','prior_sha']).set_index('key');assert a.index.is_unique and len(a)==23 and all(re.fullmatch('u[0-9]{4}',k) for k in a.index)
rec=pd.read_csv(X/'out/receipts.csv.gz',dtype={'alpha':str});rec=rec[(rec.smooth=='Bi')&(rec.alpha=='0.1')].set_index(['key','arm'])
B=rec.xs('H',level='arm').points.to_dict();names=pd.read_csv(M/'roster.csv',usecols=['key','file']).set_index('key').file
maps={l[66:]:l[:64] for l in (M.parent/'eva_export/maps.sha256').read_text().splitlines()}
def data(k,w=60):
 p=M/'maps'/str(w)/(names[k]+'.npz');assert sha(p)==maps[str(p.relative_to(M))]
 with np.load(p) as z:return z['x30'],z['st']
def cache(k):
 assert k in a.index;p=R/'private'/(k+'.npy');assert sha(p)==a.at[k,'cache_sha'];n=a.at[k,'views'];v=np.load(p,mmap_mode='r');assert v.shape==(n,225,n,15) and v.dtype=='<f2';return v
def curve(g,st,T,w=60):return rd.stitch(rd.columns(g,w),st,T,w)
V=Path(os.environ['OLD']);Z=Path('../m2_rrm_v1');ro=V/'out/roster.csv';assert sha(ro)=='079af8f9d3cc85c5c96bbc619d41dc083a1f84cea5392f69a20a0e5fea13cd58'
meta=pd.read_csv(ro,usecols=['key','T','overlap','input_sha256']).set_index('key');meta=meta[(meta['T']<=20000)&(meta.overlap==0)].sort_index();keys=meta.index.tolist();assert len(keys)==129 and set(a.index)<=set(keys)
def bounds(y):return np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2).T
def seal(*scripts):return {n:sha(n) for n in ['PLAN.md','code/run.sh','code/core.py']+['code/'+s+'.py' for s in scripts]}
S=Path('../m2_sptr_v1');MP=Path('../m2_multipeak_cpu_v1');VC=Path('../m2_vec_v1')
widths=(5,1,3,9,17);budgets=('ONE','MULTI');gaps=(0,1,2,3,4,8)
links={S/'out/pred_seal.json':'97bf0ab944fb681384471fc3aff5660a717448e30e4231b75fa685ef970a1a90',S/'out/replay.csv':'841233a233737d32f6d38f36581479ff9395a45f655a89ea9053622531d9c741',MP/'out/pred_seal.json':'6920d3061bfb30dc303502167ff09cf1cba426be1c4fbb131f5d3590ccbc9589',VC/'out/replay.csv':'fdf0639c34919b9a5117b24abd73af802a8c8f4f85405857700b92856328c88c'}
for f,h in links.items():assert sha(f)==h
sp=load(S/'out/pred_seal.json')['files'];mp=load(MP/'out/pred_seal.json')['files'];tokens=pd.read_csv(S/'out/replay.csv').set_index('key').private_sha;vec=pd.read_csv(VC/'out/replay.csv').set_index('key').private_sha
def get_npz(p,h):
 assert sha(p)==h
 with np.load(p,allow_pickle=False) as t:return dict(t)
def read_sp(k):return get_npz(S/'private'/(k+'.npz'),sp[k])
