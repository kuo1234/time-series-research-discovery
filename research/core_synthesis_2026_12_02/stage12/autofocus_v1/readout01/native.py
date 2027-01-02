from pathlib import Path as P
import sys,os,time,json,hashlib,traceback
sys.path.insert(0,str(P(__file__).resolve().parent))
from lib import *
import TSB_AD.evaluation.basic_metrics as tsb
assert sha(__file__)==sys.argv[3]
assert sha(tsb.__file__)=='1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707'
assert sha('private_results.json')=='2ad438cf5b698c0e726948465d83b80992ec5c57031d79b93ae9c648742c1141' and sha('summary.json')=='a40bcc09de417d2288d0566a9cc69cd89912c80437c2e8dd357eb3edfafbb126'
s=load('sealed.json');meta=load('private.json');fast=load('private_results.json');dest=P('native');dest.mkdir(exist_ok=True)
assert s['pin']==sys.argv[1] and sha('sealed.json')==load('summary.json')['seal']==load('opened.json')['seal'] and s['input']==sha('prepared.json') and sha('private.json')==load('prepared.json')['private']
assert meta.keys()==fast.keys()==s['records'].keys() and len(meta)==350
r=P(sys.argv[2]);arms={'M_keep':3,'T_clip':2}
def one(task):
 k,name=task;destfile=dest/(k+'_'+name+'.json');rec=s['records'][k];label=meta[k];expected=fast[k][0][arms[name]][0];key=[rec['sha'],label['label'],name,sys.argv[3],expected]
 if not destfile.exists():
  while int(next(t.split()[1] for t in P('/proc/meminfo').read_text().splitlines() if t.startswith('MemAvailable:')))<16*1024**2 or float(P('/proc/pressure/memory').read_text().split()[1].split('=')[1])>1:time.sleep(10)
  p=P('pred')/(k+'.npz');q=r/'out/y'/label['file'];assert sha(p)==rec['sha'] and sha(q)==label['label']
  with np.load(q,allow_pickle=False) as z,np.load(p,allow_pickle=False) as data:y=z['y'].astype(int);w=int(z['w']);x=data[name]
  assert x.shape==y.shape and np.isfinite(x).all() and 0<y.sum()<len(y) and w>0
  z=(x-x.min())/np.ptp(x) if np.ptp(x) else x*0;t=time.monotonic();v=float(tsb.generate_curve(y,z,w,'opt',250)[-1]);duration=time.monotonic()-t
  tmp=destfile.with_suffix('.part');write(tmp,dict(key=key,value=v,seconds=duration));tmp.rename(destfile)
 a=load(destfile);assert a['key']==key and np.isfinite(a['value']);return k,name,abs(a['value']-expected),a['seconds']
try:
 start=time.time();tasks=[(k,n) for k in sorted(meta,key=lambda i:-s['records'][i]['count']) for n in arms];errors=[];seconds=0
 with get_context('fork').Pool(4,maxtasksperchild=15) as pool:
  for k,n,d,t in pool.imap_unordered(one,tasks):
   errors.append(d);seconds+=t
   if len(errors)%20==0 or len(errors)==1:print('VERIFIED',len(errors),max(errors),time.time(),flush=True)
 assert len(errors)==700 and max(errors)<=1e-9
 write('native_ok.json',dict(count=len(errors),max_error=max(errors),seal=sha('sealed.json'),upstream=sha(tsb.__file__),script=sys.argv[3],worker_s=seconds,started=start,end=time.time()))
except Exception as e:
 traceback.print_exc();write('native_blocked.json',dict(error=type(e).__name__,time=time.time()));raise
