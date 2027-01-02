from lib import *
import csv,fastvus
from sklearn.metrics import average_precision_score
assert sha(fastvus.__file__)=='73898e1ccace3e8c12109b8f59ff87dff1d6fc35d2a69f89ff201dd0c39eee4d'
r=P(sys.argv[2]);meta=load('private.json');s=load('sealed.json');assert s['pin']==sys.argv[1] and s['input']==sha('prepared.json') and sha('private.json')==load('prepared.json')['private'] and meta.keys()==s['records'].keys()==jobs.keys() and len(jobs)==350
assert sha(r/'scores_official.csv')=='a5dff71afbe9a494d66cd29cd40d2f495b3cc41682a4de93cd76d2cf27d366a8'
old={row['']+'.npz':row for row in csv.DictReader((r/'scores_official.csv').open())};arms=['T_raw','T_keep','T_clip','M_keep','M_clip']
def read(k):
 p=P('pred')/(k+'.npz');assert sha(p)==s['records'][k]['sha'];return np.load(p,allow_pickle=False)
def replay(k):
 m=meta[k];p=r/'curves'/m['file'];assert sha(p)==m['curve']
 with read(k) as a,np.load(p,allow_pickle=False) as z:
  for i,j in [('M_clip','AF'),('T_raw','TTA'),('weights','weights')]+[(t,t+'_x30') for t in a.files if t.startswith('W')]:assert np.array_equal(a[i],z[j]),(k,i)
 return True

def one(k):
 m=meta[k];f=m['file'];q=r/'out/y'/f;assert sha(q)==m['label']
 with np.load(q,allow_pickle=False) as a:y=a['y'].astype(int);w=int(a['w']);assert 0<y.sum()<len(y) and w>0 and np.isin(y,[0,1]).all()
 vals=[]
 with read(k) as pred:
  for name in arms:
   x=pred[name];assert x.shape==y.shape and np.isfinite(x).all();z=(x-x.min())/np.ptp(x) if np.ptp(x) else x*0
   vals.append([float(fastvus.vus_pr(z,y,w)),float(average_precision_score(y,z))])
 assert np.isfinite(vals).all();error=max(abs(vals[i][0]-float(old[f][name])) for i,name in [(0,'TTA'),(4,'AF')]);assert error<=1e-9
 return k,(vals,error)
keys=sorted(jobs)
with get_context('fork').Pool(3) as pool:
 assert all(pool.imap_unordered(replay,keys));write('opened.json',dict(seal=sha('sealed.json'),time=time.time()));print('EXACT',len(keys));results=dict(pool.imap_unordered(one,keys))
write('private_results.json',results);summary=dict(seal=sha('sealed.json'),pin=sys.argv[1],replay_error=max(r[1] for r in results.values()),time=time.time())
for panel,idx in [('U350',keys),('U279',[k for k in keys if not meta[k]['overlap']])]:
 assert len(idx)==int(panel[1:]);g,ids=np.unique([meta[k]['ds'] for k in idx],return_inverse=True);n=len(g);rng=np.random.default_rng(0);sample=rng.integers(0,n,(10000,n));cnt=np.bincount(ids);v=np.array([results[k][0] for k in idx]);a,b,c,d,e=v[:,:,0].T
 def paired(x):
  sums=np.bincount(ids,weights=x);dist=sums[sample].sum(1)/cnt[sample].sum(1);loo=(x.sum()-sums)/(len(x)-cnt)
  return [float(y*100) for y in (x.mean(),*np.quantile(dist,[.025,.975]),loo.min())]
 summary[panel]=dict(means=dict(zip(arms,v.mean(0).tolist())),pp={k:paired(x) for k,x in dict(original=e-a,both_clip=e-c,both_keep=d-b,T_clip_effect=c-b,M_clip_effect=e-d,interaction=(e-d)-(c-b),affine_check=b-a).items()},max_affine=float(abs(b-a).max()))
print(summary);write('summary.json',summary)
