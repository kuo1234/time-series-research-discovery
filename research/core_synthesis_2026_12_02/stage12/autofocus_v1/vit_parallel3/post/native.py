from worker import *
from worker import root,jobs
save=dump
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_curve,auc
from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.evaluation.basic_metrics import generate_curve
from scipy.ndimage import distance_transform_edt
import fastvus,inspect,resource
assert sha(inspect.getfile(generate_curve))=='1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707' and sha(inspect.getfile(get_metrics))=='13957d15d3ebb2b743a4bebfa3a68af31e82a58ecc568557b4081ad90e38094d'
sig=sha(__file__)
# Work units for long inputs are unique curves, not whole series. Coordinator
# writes the final receipt. Traces never contain timing arrays.
import collections

def curve(x,sm):
 if sm=='NONE':return x
 a=hcurve(x,sm)
 if sm=='CAP240' and len(x)//100<=240:assert np.array_equal(a,hcurve(x,'Bi'))
 return a

def digest(x):return hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()

def evaluate(x,y,w,diagnostic):
 t0=time.monotonic();assert np.isfinite(x).all();z=(x-x.min())/np.ptp(x) if np.ptp(x) else np.zeros_like(x);metrics={};status='NO_CLASS'
 if 0<y.sum()<len(y):
  metrics['AP']=float(average_precision_score(y,z));fast=float(fastvus.vus_pr(z,y,w))
  if diagnostic:metrics['fast250']=fast;status='DIAGNOSTIC_ONLY'
  else:
   metrics.update({a:float(v) for a,v in get_metrics(z,y,slidingWindow=w,pred=None,version='opt',thre=250).items()});metrics.update(full=float(fastvus.vus_pr(z,y,w,len(y))),check=abs(fast-metrics['VUS-PR']));assert metrics['check']<=1e-9;status='OK'
  assert all(np.isfinite(t) for t in metrics.values())
 return dict(status=status,seconds=float(time.monotonic()-t0),**metrics)

def dispatch(t):
 k,n,sm,h=t;p=root/'pred'/k;q=root/'labels'/(k+'.npz');assert sha(q)==jobs['truth'][k];a=readz(q);w=int(a['w']);y=a['y'].astype(int)
 with np.load(p/'scores.npz') as scores:x=curve(scores[n],sm)
 assert digest(x)==h;return k,h,evaluate(x,y,w,False)

def spec(k):
 y,w,p=read(k,jobs);keys={};entries=[]
 with np.load(p/'scores.npz') as scores:
  names=sorted(scores.files,key=lambda n:(n not in ['R1','M2','W2_L4','N0','MASS','UP4'],n))
  for n in names:
   diagnostic=n.startswith('PERM');x=scores[n];assert len(x)==len(y)
   for sm in (['NONE'] if diagnostic else ['NONE','Bi','CAP240']):
    a=curve(x,sm);h=digest(a);entries.append(dict(arm=n,smooth=sm,hash=h,T=len(y),w=w,constant=int(np.ptp(a)==0),diagnostic=diagnostic));keys.setdefault((h,diagnostic),(n,sm))
 return keys,entries

def finalize(k,start,entries,metrics):
 rows=[];seen=set()
 for r in entries:
  key=(r['hash'],r['diagnostic']);v=metrics[key];rows.append(dict(**r,**v,cache_hit=key in seen));seen.add(key)
 write(root/'rank'/k,dict(files=rows,worker_seconds=sum(v['seconds'] for v in metrics.values())),sig,start)

def small(k):
 start=time.monotonic();keys,entries=spec(k);m={};a=readz(root/'labels'/(k+'.npz'));y=a['y'].astype(int);w=int(a['w'])
 with np.load(root/'pred'/k/'scores.npz') as scores:
  for (h,diag),(n,sm) in keys.items():m[h,diag]=evaluate(curve(scores[n],sm),y,w,diag)
 finalize(k,start,entries,m)

def small_wrapped(k):
 try:small(k);return k,None,None
 except Exception as exc:
  traceback.print_exc();return k,None,type(exc).__name__

if __name__=='__main__':
 folder=root/'rank';folder.mkdir(exist_ok=True);workers=int(sys.argv[3]);assert workers<=18;done={};errors={};pending=[]
 for k in jobs['files']:
  dest=folder/k;dest.mkdir(exist_ok=True);p=dest/'result.json.gz'
  if p.exists():assert json.loads(gzip.decompress(p.read_bytes()))['code']==sig;done[k]=sha(p)
  else:pending.append(k)
 def length(k):return load(root/'pred'/k/'seal.json')['T']
 pending.sort(key=lambda k:-length(k));long=[k for k in pending if length(k)>18000];short=pending[len(long):]
 def collect(k):
  done[k]=sha(folder/k/'result.json.gz')
  if len(done)==1 or len(done)%5==0:print('NATIVE',stage,len(done),len(jobs['files']),stamp())
 if long:
  with get_context('fork').Pool(min(workers,12),maxtasksperchild=8) as pool:
   for k in long:
    t0=time.monotonic();keys,entries=spec(k);assert not any(diag for h,diag in keys);m={};cache=folder/k;todo=[]
    for (h,diag),(n,sm) in keys.items():
     item=cache/(h+'.json')
     if item.exists():
      v=load(item);assert (v['code'],v['parent'],v['curve'])==(sig,sys.argv[2],h);m[h,False]=v['row']
     else:todo.append((k,n,sm,h))
    for _,h,v in pool.imap_unordered(dispatch,todo):
     dump(cache/(h+'.json'),dict(code=sig,parent=sys.argv[2],curve=h,row=v));m[h,False]=v
     if len(m)%5==0:print('CURVES',stage,len(done),len(m),len(keys),stamp())
    finalize(k,t0,entries,m);collect(k)
 if short:
  with get_context('fork').Pool(workers,maxtasksperchild=5) as pool:
   for k,h,e in pool.imap_unordered(small_wrapped,short):
    if e:errors[k]=e
    else:collect(k)
 assert set(done)|set(errors)==set(jobs['files']);dump(folder/'receipt.json',dict(status='FAILED' if errors else 'DONE',code=sig,manifest=sys.argv[2],time=stamp(),files=done,errors=errors));print('TERMINAL',stage,len(done),len(errors))
