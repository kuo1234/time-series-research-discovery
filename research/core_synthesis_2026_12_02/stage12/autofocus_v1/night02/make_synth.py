from pathlib import Path as P
import sys,hashlib,json
sys.path.insert(0,str(P(__file__).resolve().parent))
import numpy as np
import synth
x,meta=synth.make();assert x.shape==(120,60) and np.isfinite(x).all() and 0<=x.min()<=x.max()<=1
with open('images.npz','xb') as f:np.savez(f,x=x,seedpos=np.array([m['seedpos'] for m in meta]))
with open('key.json','x') as f:json.dump(meta,f,sort_keys=True)
for p in ['images.npz','key.json']:print(p,hashlib.sha256(P(p).read_bytes()).hexdigest())
