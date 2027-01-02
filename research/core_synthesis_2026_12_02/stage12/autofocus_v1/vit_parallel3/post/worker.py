from common import *
import resource,traceback
stage=sys.argv[1];root=B/'batch'/stage
jobs=load(root/'manifest.json');assert jobs['stage']==stage and jobs['opened']>=jobs['sealed']
assert all(sha(p)==h for p,h in jobs['code'].items())
assert sha(root/'manifest.json')==sys.argv[2]
def read(k,j):
 p=root/'labels'/(k+'.npz');assert sha(p)==j['truth'][k];src=root/'pred'/k;assert sha(src/'seal.json')==j['files'][k];r=load(src/'seal.json');assert r['key']==k and all(sha(src/a)==h for a,h in r['files'].items());v=readz(p);assert v['y'].shape==(r['T'],) and np.isin(v['y'],[0,1]).all() and int(v['w'])>0;return v['y'].astype(int),int(v['w']),src
def write(p,tables,code,start):
 v=dict(code=code,tables=tables,time=stamp(),seconds=time.monotonic()-start,maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);f=p/'result.json.gz';assert not f.exists();q=p/'result.part';q.write_bytes(gzip.compress(json.dumps(v,allow_nan=False,default=lambda a:a.tolist()).encode(),compresslevel=2,mtime=0));os.replace(q,f)
def safe_run(k):
 try:
  d=dest/k;d.mkdir(exist_ok=True);p=d/'result.json.gz'
  if not p.exists():task(k)
  assert json.loads(gzip.decompress(p.read_bytes()))['code']==sig
  return k,sha(p),None
 except Exception as exc:
  traceback.print_exc();return k,None,type(exc).__name__
def launch(fn,kind,code,n):
 global sig,dest,task
 task=fn;sig=code;dest=root/kind;dest.mkdir(exist_ok=True);out={};err={}
 order=sorted(jobs['truth'],key=lambda k:-(root/'pred'/k/'scores.npz').stat().st_size)
 with get_context('fork').Pool(int(n),maxtasksperchild=12) as pool:
  for i,(k,h,e) in enumerate(pool.imap_unordered(safe_run,order),1):
   if e:err[k]=e
   else:out[k]=h
   if i==1 or i%10==0 or e:print(stage,kind,i,len(err),stamp())
 dump(dest/'receipt.json',dict(status='FAILED' if err else 'DONE',code=sig,manifest=sys.argv[2],time=stamp(),files=out,errors=err));print('TERMINAL',stage,kind,len(out),len(err))
