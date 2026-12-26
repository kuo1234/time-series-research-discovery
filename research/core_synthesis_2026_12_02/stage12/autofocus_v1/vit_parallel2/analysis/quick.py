from verified import *
import fastvus
from sklearn.metrics import average_precision_score
assert sha('code/fastvus.py')=='73898e1ccace3e8c12109b8f59ff87dff1d6fc35d2a69f89ff201dd0c39eee4d'
def one(k):
 cool();q=dest/(k+'.json');p=B/s/'pred'/k;assert sha(p/'seal.json')==b['files'][k];v=load(p/'seal.json');assert sha(p/'scores.npz')==v['files']['scores.npz'];y,w=truth(s,k,a);vals={};ok=0<y.sum()<len(y)
 if ok:
  with np.load(p/'scores.npz') as z:
   for arm in ['M2','R','W2_L4']:
    x=z[arm];u=(x-x.min())/np.ptp(x) if np.ptp(x)>0 else np.zeros_like(x);vals[arm]=[float(fastvus.vus_pr(u,y,w)),float(average_precision_score(y,u))]
 dump(q,dict(vals=vals,seal=b['files'][k],code=sha(__file__),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss));return k,vals
if __name__=='__main__':
 for s in sys.argv[1:]:
  a,b=sealed(s);dest=A/(s+'_quick');dest.mkdir();seen={}
  with get_context('fork').Pool(3,maxtasksperchild=24) as pool:
   for k,v in pool.imap_unordered(one,sorted(b['files'])):
    seen[k]=v
    if len(seen)%100==0:print(s,len(seen),stamp())
  assert set(seen)==set(b['files']);print(s,len(seen),'DONE',stamp());dump(A/(s+'_quick.json'),seen)
  if s=='REAL':assert abs(np.mean([seen['u%04d'%i]['M2'][0] for i in range(1,351)])-.6775200208320329)<1e-9
