from pipeline import *
import resource
def init():
 j=load('score_input.json');assert j['seal']==sha('out/pred_seal.json');s=load('out/pred_seal.json');assert set(j['truth'])==set(s['files']) and s['code']==codeid()
 for k,h in s['files'].items():
  q=P('pred')/k/'seal.json';assert sha(q)==h and load(q)['code']==s['code']
 return j
def read(k,j):
 p=P('truth')/(k+'.npz');assert sha(p)==j['truth'][k];src=P('pred')/k;r=load(src/'seal.json');assert all(sha(src/a)==h for a,h in r['files'].items())
 with np.load(p) as z:y=z['y'].astype(int);w=int(z['w'])
 return y,w,src
def write(p,tables,code,start):
 payload=dict(code=code,tables=tables,time=time.time(),seconds=time.monotonic()-start,maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);tmp=p/'result.tmp';tmp.write_bytes(gzip.compress(json.dumps(payload,allow_nan=False,default=lambda x:x.tolist()).encode(),compresslevel=2,mtime=0));os.replace(tmp,p/'result.json.gz')
