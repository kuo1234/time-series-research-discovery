from pathlib import Path
import numpy as np,pandas as pd,json,hashlib,os,time,datetime
import readout as rd
P=Path('private');O=Path('out');M=Path(os.environ['M']);V=Path('../vec350');U=Path(os.environ['U_DATA'])
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ah(x,t):return hashlib.sha256(np.asarray(x,t).tobytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def save(p,v):
 p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,sort_keys=True,allow_nan=False));os.replace(tmp,p)
def lock(n,s):
 p=O/(n+'.json');obj=dict(plan=sha('PLAN.md'),code={k:sha('code/'+k) for k in ['core.py','env.sh','readout.py']+s});
 if not p.exists():save(p,dict(time=stamp(),**obj))
 assert all(load(p)[k]==v for k,v in obj.items());return sha(p)
def atomic(path,**arr):
 tmp=path.with_suffix('.part.npz');np.savez(tmp,**arr);os.replace(tmp,path)
F=Path('../vec870');assert sha(F/'out/roster.json')=='2f62d14419dcc224c9ee232e2d331f1f0042b715b251a9ae2a53b869f345482e' and sha(F/'private/list.csv')==load(F/'out/roster.json')['list_sha']
assert sha(F/'out/pred_seal.json')=='d8bcc78c1d05a01c35282094bced09c44e3f37a7494f6219fb8e6d07f31f4bd0' and sha(V/'out/pred_seal.json')=='5fa3f68d4bf13322eac243016dd37cafad7e8e5bb06fa9b7992f24ae6ccaddb8'
ps={**load(V/'out/pred_seal.json')['files'],**load(F/'out/pred_seal.json')['files']};meta=pd.read_csv(F/'private/list.csv',usecols=['file','key','T','input_sha']).set_index('key');assert len(meta)==870 and set(ps)==set(meta.index)
keys=list(meta.sort_values('T',kind='stable').index)
def parent(k):return V if int(k[1:])<=350 else F
def original(k):
 p=parent(k)/'private/curves'/(k+'.json');assert sha(p)==ps[k];return p.with_suffix('.npz'),load(p)
def raw(k):
 p=parent(k)/'private/raw'/(k+'.npz');return p if p.with_suffix('.json').exists() else Path('../m3_01/private/raw')/(k+'.npz')
def curve(g,st,T):return rd.stitch(rd.columns(g,60),st,T,60)
def ranked(x,n):
 z=np.zeros(len(x),bool);z[np.argsort(-x,kind='stable')[:n]]=True;return z
manifest=M.parent/'eva_export/maps.sha256';assert sha(manifest)=='35ec250d219ab78bb5e1be04c684d1ad75a05ea9cd27e09203b266c26142056c'
maps={l[66:]:l[:64] for l in manifest.read_text().splitlines()}
path=Path('../m2_vec_v1/out/replay.csv');assert sha(path)=='fdf0639c34919b9a5117b24abd73af802a8c8f4f85405857700b92856328c88c';panel=list(pd.read_csv(path,usecols=['key']).key);assert len(set(panel))==129
oldfeat=Path('../m3_01/out/feature_seal.json');assert sha(oldfeat)=='60e4e7ae952786f2dbe5a8803e2c6a84755abdb65a8baea7e617e52a278927f7';rawsig=load(oldfeat)['files']
def base(k):
 p,j=original(k);assert sha(p)==j['private_sha'];ids={r['arm']:r['score_sha'] for r in j['rows'] if r['rep']==0};T=j['T'];cs={}
 with np.load(p) as z:
  d,v,x=[z[ids[h]] for h in ['M2','VEC','W60']]
 for w in ([480,240] if T>=2640 else [240]):
  if parent(k)==V:
   f=meta.at[k,'file'];p=M/'maps'/str(w)/(f+'.npz');assert sha(p)==maps[str(p.relative_to(M))];cs[w]=rd.curve(M/'maps',f,w)
  else:
   p=F/'private/maps'/(k+'.npz');assert sha(p)==j['coarse_sha']
   with np.load(p) as z:cs[w]=rd.stitch(rd.columns(z['x'+str(w)],w),z['s'+str(w)],T,w)
 cs[60]=x;assert np.array_equal(rd.fuse(list(cs.values())),d);return d,v,cs,j['B']
cohort=[k for k in keys if int(k[1:])<=350];extra=[k for k in cohort if k not in panel]
assert len(cohort)==350 and len(extra)==221 and len(set(panel))==129
