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
def roster():
 assert sha(P/'list.csv')==load(O/'roster.json')['list_sha'];return pd.read_csv(P/'list.csv').set_index('key')
def verify_old():
 assert sha(V/'out/pred_seal.json')=='5fa3f68d4bf13322eac243016dd37cafad7e8e5bb06fa9b7992f24ae6ccaddb8' and sha(V/'out/score_seal.json')=='2881900d128c01578fb233c6328e2448e199984c8bdfc2489045d84fb4c33fb0'
 for file,digest in load(V/'out/score_seal.json')['tables'].items():assert sha(V/'out'/file)==digest
