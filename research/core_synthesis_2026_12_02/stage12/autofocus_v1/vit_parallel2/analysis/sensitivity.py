from infer import *
import fastvus
s='REAL';a,b=sealed(s);path=A/'sensitivity';raw=load(A/'REAL_quick.json');arms=['M2','W2_L4','R']
def run(k):
 cool();p=B/s/'pred'/k;assert sha(p/'seal.json')==b['files'][k] and sha(p/'scores.npz')==load(p/'seal.json')['files']['scores.npz'];y,w=truth(s,k,a);v={};assert raw[k]
 with np.load(p/'scores.npz') as f:
  for n in arms:
   x=f[n];v[n]={}
   for m in ['full','Bi','CAP240']:
    z=x if m=='full' else hcurve(x,m);z=(z-z.min())/np.ptp(z) if np.ptp(z) else np.zeros_like(z);v[n][m]=float(fastvus.vus_pr(z,y,w,len(y) if m=='full' else 250))
 dump(path/(k+'.json'),dict(v=v,parent=b['files'][k],code=sha(__file__),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss));return k,v
if __name__=='__main__':
 if sys.argv[1]=='compute':
  path.mkdir();order=sorted(b['files'])[:822];seen=set()
  with get_context('fork').Pool(2,maxtasksperchild=15) as pool:
   for k,v in pool.imap_unordered(run,order):
    seen.add(k)
    if len(seen)%50==0:print(len(seen),stamp())
  assert set(order)==seen;print('DONE',len(seen),stamp())
 for name,m in panels(s).items():
  if name not in ['U350','U279','New248','New472']:continue
  if not all((path/(k+'.json')).exists() for k in m.index):continue
  q=[load(path/(k+'.json')) for k in m.index];assert all(t['parent']==b['files'][k] and t['code']==sha(__file__) for k,t in zip(m.index,q))
  for metric in ['full','Bi','CAP240']:
   x=np.array([[t['v'][n][metric] for n in arms] for t in q]);c=compare(m,x[:,1]-x[:,0],np.ones(len(m)));print(name,metric,'M2 L4 R diff CI',*[round(v,7) for v in list(x.mean(0))+[c['diff'],c['lower'],c['upper']]])
