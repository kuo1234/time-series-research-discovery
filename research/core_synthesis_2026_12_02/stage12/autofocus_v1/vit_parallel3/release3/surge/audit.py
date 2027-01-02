"""Read-only independent replay of arm hashes and AP. Never feeds the frozen scorer."""
from verified import *
from sklearn.metrics import average_precision_score
from collections import Counter
root=P(sys.argv[1]);root.mkdir(mode=0o700);meta=load('surge/events2/inputs.json');begin=stamp();stages=['REAL','CHECK3','SHIFT3','STRESS3','DEV3'];work=[]
for s in stages:
 a,b=sealed(s);assert sha(O/(s+'_pred.json'))==meta[s]['seal'] and sha(O/(s+'_opened.json'))==meta[s]['opened'];(root/s).mkdir()
 for k,h in b['files'].items():work.append((s,k,h,a['truth'][k]))
assert len(work)==3590

def verify(job):
 s,k,seal,truthhash=job;start=time.monotonic();cool();p=B/s/'pred'/k;f=B/s/'labels'/(k+'.npz');assert sha(p/'seal.json')==seal and sha(f)==truthhash
 r=load(p/'seal.json');assert r['key']==k and all(sha(p/file)==h for file,h in r['files'].items());labels=readz(f);y=labels['y'].astype(int);T=r['T'];w=int(labels['w']);assert y.shape==(T,) and np.isin(y,[0,1]).all() and w>0;valid=0<y.sum()<T
 rows=[];cache={}
 with np.load(p/'scores.npz',allow_pickle=False) as z:
  assert set(z.files)==set(r['arms']) and len(z.files)==len(set(z.files))
  for arm in z.files:
   v=z[arm];assert v.shape==(T,) and np.isfinite(v).all()
   for sm in (['NONE'] if arm.startswith('PERM') else ['NONE','Bi','CAP240']):
    x=v if sm=='NONE' else hcurve(v,sm);assert np.isfinite(x).all();h=hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()
    if h not in cache:
     a=None
     if valid:
      u=(x-x.min())/np.ptp(x) if np.ptp(x) else np.zeros_like(x);a=float(average_precision_score(y,u));assert np.isfinite(a)
     cache[h]=a
    rows.append([arm,sm,h,cache[h]])
 f=root/s/(k+'.json');dump(f,dict(seal=seal,truth=truthhash,T=T,w=w,rows=rows,seconds=time.monotonic()-start));return s,k,sha(f),len(rows)

work.sort(key=lambda z:-(B/z[0]/'pred'/z[1]/'scores.npz').stat().st_size);result={s:{} for s in stages};count=0
with get_context('fork').Pool(6,maxtasksperchild=48) as pool:
 for i,(s,k,h,n) in enumerate(pool.imap_unordered(verify,work),1):
  result[s][k]=h;count+=n
  if i==1 or i%100==0 or i==len(work):print('INDEPENDENT',i,count,stamp())
dump(root/'ledger.json',dict(files=result,total=count,begin=begin,end=stamp(),code=sha(__file__)))
for s in stages:
 for j in [0,1]:
  p=B/s/'jobs'/str(j);path=p/'rank/receipt.json'
  if not path.exists():continue
  r=load(path);f=p/'manifest.json';m=load(f);assert sha(f)==r['manifest']==load(O/(s+'_send.json'))['shards'][j] and r['status']=='DONE' and r['code']==sha('post/native.py') and r['files'].keys()==m['files'].keys();c=Counter();worst=0.
  for k,h in r['files'].items():
   q=p/'rank'/k/'result.json.gz';assert sha(q)==h;v=json.loads(gzip.decompress(q.read_bytes()));assert v['code']==r['code'];b=load(root/s/(k+'.json'));d={(arm,sm):(key,ap) for arm,sm,key,ap in b['rows']}
   for row in v['tables']['files']:
    assert row['w']==b['w'] and row['T']==b['T'];key,ap=d.pop((row['arm'],row['smooth']));c['rows']+=1;c['hash_diff']+=int(key!=row['hash']);assert (ap==None)==(row['status']=='NO_CLASS')
    if ap!=None:
     err=abs(ap-row['AP']);c['ap_diff_gt_1e-9']+=int(err>1e-9);worst=max(worst,err)
   assert not d
  dump(root/(s+'_'+str(j)+'.json'),dict(counts=c,maxerr=worst,receipt=sha(path)));print('PRECHECK',s,j,c,worst,stamp())
print('DONE',stamp())
