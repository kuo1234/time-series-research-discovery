from common import *
import tarfile,io
from scipy.signal import detrend
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse import csr_matrix
v=P('../vec870/private');m=v/'list.csv';assert sha(m)=='438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe';meta=pd.read_csv(m,index_col='key');assert len(meta)==870
assert sha(old/'out/input_870.json')=='2de072d446e315850cd24e26eef2305cb1bfe6bbe248281e98a50fb8357c11e2'
assert sha(old/'out/input_129.json')=='e9f2a3a0cfdadc2a9e74467b43f949c2ad9eeb0c3cf1fd516d64e14bf0da3b08'
assert sha(old/'out/checks.json')=='5ffd53c03e6bd6b168f1020a79b9ccd628450fd600f1e0085cc3026220a21140'
assert sha(old/'f1_review1/paired_corrected.csv')=='edf4b48d314b72fbffbbfa64e8631c6eb160a4cc68d89d4dd4dc00246a87536d'
assert sha(v/'signals/jobs.json')=='5c1207726d9a3f67d224ce017b1bbd25ee8196d238104d65fb4b39bc0517a870';idx=load(v/'signals/jobs.json');pins=load(old/'out/input_870.json')['files'];old129=set(load(old/'out/input_129.json')['files']);m2=load(old/'out/checks.json');assert m2['status']=='PASS' and m2['f1rows']==1056 and m2['maxerr']<=1e-9
for n,x in [('M2_NONE',.6775200208320329),('N0_NONE',.5191277370895929),('M2_Bi',.6150702957291572),('N0_Bi',.520151057871694),('M2_Bi_author',.5826128577048082),('N0_Bi_author',.5128205930941943)]:assert abs(m2['panels']['U350'][n]-x)<1e-9
rng0=np.random.default_rng(7512501)
for _ in range(1000):
 w=sorted((int(x),int(x+rng0.integers(1,10))) for x in rng0.integers(0,60,size=10));e=bounds(rng0.random(60)>.55);g=csr_matrix([[int(l<b and a<r) for a,b in e] for l,r in w]);assert match(w,e)==(maximum_bipartite_matching(g,perm_type='column')>=0).sum()
groups={'OLD':sorted(old129),'REST':[],'OVER':[],'NEW':[],'EXTRA':[],'TUNE':[]}
for k,r in meta.iterrows():
 if k not in old129:groups[('OVER' if r.overlap else 'REST') if r.scope=='old' else ('EXTRA' if r.overlap else 'NEW') if r.scope=='extra' else 'TUNE'].append(k)
assert list(map(len,groups.values()))==[129,150,71,248,224,48] and len(set(sum(groups.values(),[])))==870
for stage,keys in groups.items():
 q=B/stage;q.mkdir();files={};(q/'x').mkdir()
 with tarfile.open(q/'x.tar','w') as archive:
  for k in keys:
   p=old/'private/inputs'/(k+'.json');assert sha(p)==pins[k] and sha(p.with_suffix('.npz'))==load(p)['sha']
   if int(k[1:])<=350:
    x=np.load(P(os.environ['U_WORK'])/'private/inputs'/(k+'.npy'));assert hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()==meta.at[k,'input_sha'];z=detrend(x.astype(float));z=(z-z.min())/np.ptp(z) if np.ptp(z) else np.zeros_like(z)
   else:
    src=v/'signals'/(k+'.npy');assert sha(src)==idx[k]['sha'];z=np.load(src)
   assert z.ndim==1 and len(z)==int(meta.at[k,'T']) and np.isfinite(z).all();p=q/'x'/(k+'.npy');np.save(p,z);files[k]=sha(p);archive.add(p,arcname=p.name)
 dump(q/'input.json',files);dump(O/(stage+'_input.json'),dict(input=sha(q/'input.json'),archive=sha(q/'x.tar'),files=len(files),time=stamp(),normalized=True));print(stage,len(files))
dump(O/'preflight.json',dict(status='PASS',baseline=m2,groups=groups,code=sha(__file__),time=stamp(),matching=1000));print('PASS')
