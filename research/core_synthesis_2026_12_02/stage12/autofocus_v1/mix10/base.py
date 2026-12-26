import os,hashlib,json,sys,io,csv,time
from pathlib import Path as P
import numpy as np
if not __debug__:raise RuntimeError('checks required')
os.umask(0o077)
def sha(b):return hashlib.sha256(b).hexdigest()
def file(p):return sha(P(p).read_bytes())
def read(p,h):
    raw=P(p).read_bytes();assert sha(raw)==h;return raw
def get(p,h):return json.loads(read(p,h))
def put(p,x):
    with P(p).open('x') as f:json.dump(x,f,allow_nan=False,sort_keys=True,default=lambda v:v.tolist())
    return file(p)
def array(p,h):
    with np.load(io.BytesIO(read(p,h)),allow_pickle=False) as f:return dict(f)
