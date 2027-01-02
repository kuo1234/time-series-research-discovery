from core import *
from cells import propose,p0,tests
from scipy.signal import detrend
from multiprocessing import get_context
sig=lock('pred_lock',['cells.py','predict.py','run.sh']);assert not (O/'pred.json').exists()
N=Path('../m2_n0_cpu_v1');s=N/'out/pred_seal.json';assert sha(s)=='447127dea5180f1942bb14d5b16a4e731c0d6d5169d9fe3a5a2355cabfa0955a';orig=load(s)['files']
s=F/'private/signals/jobs.json';assert sha(s)==load(F/'out/roster.json')['jobs'];signals=load(s)
def one(k):
 p,j=original(k);assert sha(p)==j['private_sha'];h=next(r['score_sha'] for r in j['rows'] if r['arm']=='M2' and r['rep']==0)
 with np.load(p) as f:d=f[h]
 assert ah(d,'<f8')==h and len(d)==meta.at[k,'T'] and np.isfinite(d).all();parents=p0(d);assert sum(b-a for a,b,_ in parents)==j['B'],k
 if k in orig:
  p=N/'private'/(k+'.npz');assert sha(p)==orig[k]
  with np.load(p) as f:assert np.array_equal(f['M2_NONE'],d) and f['M2_Bi_0.10'].tolist()==parents
  x=np.load(Path(os.environ['U_WORK'])/'private/inputs'/(k+'.npy'));assert ah(x,'<f8')==meta.at[k,'input_sha'];z=detrend(x.astype(float));z=(z-z.min())/np.ptp(z) if np.ptp(z) else np.zeros_like(z)
 else:
  p=F/'private/signals'/(k+'.npy');assert sha(p)==signals[k]['sha'];z=np.load(p)
 assert len(z)==len(d) and np.isfinite(z).all();obj=propose(d,z,parents);p=P/(k+'.json');assert not p.exists();save(p,obj);return k,sha(p)
if __name__=='__main__':
 test=tests();print('TESTED',test,stamp());files={}
 with get_context('fork').Pool(10) as pool:
  for k,h in pool.imap_unordered(one,keys[::-1]):
   files[k]=h
   if len(files)%50==0:print(len(files),stamp())
 assert len(files)==870;save(O/'pred.json',dict(lock=sig,time=stamp(),tests=test,files=files));print('DONE predict',stamp())
