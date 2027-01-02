from common import *
from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.evaluation.basic_metrics import generate_curve
import inspect,fastvus,resource
assert sha(inspect.getfile(generate_curve))=='1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707' and sha(inspect.getfile(get_metrics))=='13957d15d3ebb2b743a4bebfa3a68af31e82a58ecc568557b4081ad90e38094d'
r=P('../vit_parallel2/private/batch/DEV2');m=load(r/'manifest.json');j=load(r/'rank/receipt.json');assert j['manifest']==sha(r/'manifest.json')
def one(arg):
 k,n=arg;p=r/'rank'/k/'result.json.gz';assert sha(p)==j['files'][k];row,=[v for v in json.loads(gzip.decompress(p.read_bytes()))['tables']['files'] if v['arm']==n and v['smooth']=='NONE'];q=r/'labels'/(k+'.npz');assert sha(q)==m['truth'][k];z=readz(q);y=z['y'].astype(int);w=int(z['w']);p=r/'pred'/k;assert sha(p/'seal.json')==m['files'][k] and sha(p/'scores.npz')==load(p/'seal.json')['files']['scores.npz'];
 with np.load(p/'scores.npz') as f:x=f[n]
 assert hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()==row['hash'];x=(x-x.min())/np.ptp(x) if np.ptp(x) else np.zeros_like(x);t=time.monotonic();a=get_metrics(x,y,slidingWindow=w,pred=None,version='opt',thre=250);delta=max(abs(a[h]-row[h]) for h in a);assert delta<=1e-9;return time.monotonic()-t,delta,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
if __name__=='__main__':
 todo=[(k,n) for k in sorted(m['files']) if np.ptp(readz(r/'labels'/(k+'.npz'))['y']) for n in ('M2','W2_L4')][:100];assert len(todo)==100;t=time.monotonic()
 with get_context('fork').Pool(6) as p:times,err,mem=zip(*p.map(one,todo))
 v=dict(n=100,workers=6,wall=time.monotonic()-t,worker_seconds=sum(times),largest_RSS_kB=max(mem),maxdiff=max(err),scope='VP2_DEV2 cost only',code=sha(__file__),time=stamp());dump(O/'cost.json',v);print(v)
