import n0,sys,hashlib,json,time,torch,numpy as np,os,subprocess
from pathlib import Path as P
from concurrent.futures import ThreadPoolExecutor
stage=sys.argv[1];root=P('private')/stage;dest=root/'n0';dest.mkdir(exist_ok=True)
sha=n0.C.sha_file;assert sha(root/'input.json')==json.loads(P('out/'+stage+'_input.json').read_bytes())['input'];jobs=json.loads((root/'input.json').read_bytes());old=n0.load_old();eu=old.trial.load_eu(n0.C.env('NF_EU'));model=n0.C.env('VIT_MODEL');assert sha(model)==n0.WEIGHTS;old.predict.cuda_setup();wt=old.encode.load(model,'cuda');assert all(t.dtype==torch.float32 for t in wt.values() if t.is_floating_point());files={}
with torch.inference_mode(),ThreadPoolExecutor(1) as renderer:
 for k,h in jobs.items():
  p=root/'x'/(k+'.npy');assert sha(p)==h;out=dest/p.name
  if not out.exists():
   x=np.load(p);raw=n0.encode_series(old,x,wt,renderer);a=n0.n0_a(old,eu,raw,len(x));assert np.isfinite(a).all() and a.shape==x.shape;tmp=out.with_suffix('.tmp.npy');np.save(tmp,a);os.replace(tmp,out)
  files[k]=sha(out)
  if len(files)%20==0:print(stage,len(files),time.time())
with (dest/'seal.json').open('x') as f:json.dump(dict(files=files,time=time.time(),code=sha(P(__file__)),weights=sha(model),evaluator=sha(n0.C.env('NF_EU')),runner=sha(P(n0.__file__))),f,sort_keys=True)
print('DONE',stage,len(files))
