from pathlib import Path as P
import numpy as np,hashlib,json,sys,time,os
from multiprocessing import get_context
base=P(__file__).resolve().parent
os.chdir(base)
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(P(p).read_bytes())
def write(p,d):
 with open(p,'x') as f:json.dump(d,f,sort_keys=True,allow_nan=False)
def init():
 assert sha('freeze.json')==sys.argv[1]
 for p,h in load('freeze.json')['code'].items():assert sha(p)==h

def data(q,k):
 p=P('blind')/k/(q+'.npz');assert sha(p)==jobs[k][q]
 with np.load(p,allow_pickle=False) as z:
  T=int(z['T']);w=int(z['w']);st=z['st'];g=z['x30']
 assert w==(240 if q=='tta' else int(q)) and g.shape==(len(st),225) and np.isfinite(g).all()
 assert st[0]==0 and st[-1]+w==T and (np.diff(st)>=0).all()
 return T,w,st,g
init();jobs=load('jobs.json') if P('jobs.json').exists() else {}
