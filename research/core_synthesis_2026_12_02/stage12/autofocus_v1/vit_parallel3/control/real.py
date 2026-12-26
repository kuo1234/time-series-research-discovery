from common import *
import secrets
prev=P('../vit_parallel2');reg={v.record:v.sha256 for v in pd.read_csv(prev/'export2/public/receipts/registry.csv').itertuples()};rows={k:v for i in (0,1) for k,v in load(B/f'replay{i}.json')['files'].items()};assert len(rows)==870
inputs=old/'out/input_870.json';assert sha(inputs)=='2de072d446e315850cd24e26eef2305cb1bfe6bbe248281e98a50fb8357c11e2';inp=load(inputs)['files'];jobs={}
for tag in ['OLD','OVER','NEW','EXTRA','REST','TUNE']:
 p=prev/'out'/(tag+'_maps.json');assert sha(p)==reg[p.name];record=load(p);assert record['code']==sha(prev/'code/maps3.py') and record['input']==reg[tag+'_input.json']
 for k,g in record['files'].items():jobs[k]=(tag,g)
assert jobs.keys()==rows.keys();root=B/'REAL';root.mkdir();(root/'features').mkdir();(root/'geom').mkdir();(root/'base').mkdir();(root/'index').mkdir();order=sorted(jobs);secrets.SystemRandom().shuffle(order);mapping={f'r{i:05d}':k for i,k in enumerate(order)}
def one(item):
 uid,k=item;tag,g=jobs[k];p=prev/'private/REAL/pred'/k;assert sha(p/'seal.json')==rows[k]['seal'];seal=load(p/'seal.json');cache=prev/'private'/tag/'maps'/(k+'.npz');assert sha(cache)==g['sha']==seal['cache'];q=old/'private/inputs'/(k+'.json');assert sha(q)==inp[k];b=q.with_suffix('.npz');assert sha(b)==load(q)['sha'];index=old/'private/handoff/M2'/(k+'.json.gz');assert sha(index)==seal['h0'] or sha(index)==h0[k]['M2']['sha'];z=readz(b);d=z['d'];f,c=features(z)
 with np.load(cache) as maps:
  assert all(n in maps for n in ['native','layer4','layer8','layer12','fixed4','patch4','dual','hz','qstable','s60']) and np.array_equal(z['s60'],maps['s60']);u,v=updates(d,rank(maps['layer4']),c)
 assert sha(p/'scores.npz')==seal['files']['scores.npz']
 with np.load(p/'scores.npz') as f:
  assert np.array_equal(d,f['M2']) and np.array_equal(d+u-v,f['W2_L4']) and np.array_equal(d+u,f['W2_UP4']) and len(d)==rows[k]['T']
  if 'n0' in z:assert np.array_equal(z['n0'],f['N0'])
 # Reflink-independent copies, no shared writable hard links to the frozen run.
 import shutil
 rec={}
 for n,path in [('features',cache),('base',b),('index',index)]:
  target=root/n/(uid+('.json.gz' if n=='index' else '.npz'));shutil.copyfile(path,target);rec[n]=sha(target);assert rec[n]==sha(path)
 return uid,rec
assert sha(old/'private/handoff/index.json')=='8669dddbfc600bdbfaeffce6c4e57858db0262468bb13083c4e18b65378d6253';h0=load(old/'private/handoff/index.json');dump(root/'mapping.json',mapping);out={}
with get_context('fork').Pool(3,maxtasksperchild=30) as pool:
 for k,v in pool.imap_unordered(one,mapping.items()):
  out[k]=v
  if len(out)%50==0:print('REAL',len(out),stamp())
dump(root/'blind.json',out);dump(O/'REAL_input.json',dict(input=sha(root/'blind.json'),mapping=sha(root/'mapping.json'),files=870,code=sha(__file__),time=stamp()));print('PASS',len(out))
