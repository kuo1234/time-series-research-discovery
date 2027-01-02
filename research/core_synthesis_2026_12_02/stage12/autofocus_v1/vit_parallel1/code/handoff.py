import core as base
from grid import *
from scipy.signal import detrend
root=P('private/handoff');pins=load('out/real_pred_seal.json')['files'];m=load('out/shards.json')['shards'];s=base.F/'private/signals/jobs.json';assert sha(s)==load(base.F/'out/roster.json')['jobs'];signals=load(s);rule=sha('plan/PROTOCOL.md');roster=sha('out/input_870.json')
def one(k):
 src=P('private/shard'+str(0 if k in m[0] else 1))/'pred'/k;assert sha(src/'seal.json')==pins[k];rec=load(src/'seal.json');assert rec['code']==codeid() and all(sha(src/n)==v for n,v in rec['files'].items())
 if k in signals:
  p=base.F/'private/signals'/(k+'.npy');assert sha(p)==signals[k]['sha'];z=np.load(p)
 else:
  x=np.load(P(os.environ['U_WORK'])/'private/inputs'/(k+'.npy'));assert base.ah(x,'<f8')==base.meta.at[k,'input_sha'];z=detrend(x.astype(float));z=(z-z.min())/np.ptp(z) if np.ptp(z) else np.zeros_like(z)
 with gzip.open(src/'views.pkl.gz','rb') as f:data=pickle.load(f)['boxes']
 reports={}
 with np.load(src/'scores.npz') as scores:
  for run,name,kind in [('M2','M2','P0'),('V6_FULL','V4_BOTH','FINAL_FULL')]:
   d=scores[name];H=hcurve(d,'Bi');rows=data[name,'Bi','0.1'][kind];assert len(d)==len(z) and np.isfinite(z).all();obj=build(d,z,rows);path=root/run/(k+'.json.gz');manifest=dict(version='parallel-20261224.1',run_id='vp1-'+run,key=k,T=len(d),input_sha256=base.meta.at[k,'input_sha'],producer_sha256=pins[k],contract_sha256=rule,baseline_id=run,smooth='Bi',alpha=.1,budget=64,roster_hash=roster);curves={}
   for tag,a in [('d',d),('H',H)]:
    p=path.parent/(k+'.'+tag+'.npy');np.save(p,a);curves[tag]=dict(ref=p.name,sha256=sha(p),array=base.ah(a,'<f8'))
   obj.update(manifest=manifest,curves=curves);path.write_bytes(gzip.compress(json.dumps(obj,allow_nan=False,default=lambda x:x.tolist()).encode(),mtime=0));j=json.loads(gzip.decompress(path.read_bytes()));assert [(r['interval'],r['peak']) for r in j['parents']]==[([a,b],p) for _,a,b,p,_,_ in rows] and len(j['selected'])<=64 and j['post_hash']==digest(j['selected']);reports[run]=dict(sha=sha(path),slots=len(j['slots']),parents=len(rows),ready=len(j['selected']),cells=len(j['cells']))
 return k,reports
if __name__=='__main__':
 assert sha('out/real_pred_seal.json')=='5e8225026b5c22b9f9ed19ed84def95ea28db68c69eb234ab90c6825d3bccfd4' and (P('out/received_pred.json')).exists();cases=test();root.mkdir();[(root/n).mkdir() for n in ('M2','V6_FULL')];files={};print('GEOMETRY',cases)
 with get_context('fork').Pool(4) as pool:
  for k,v in pool.imap_unordered(one,base.keys):
   files[k]=v
   if len(files)%50==0:print(len(files))
 assert len(files)==870;save(root/'index.json',files);save('out/handoff_checks.json',dict(time=time.time(),cases=cases,count=len(files),hash=sha(root/'index.json'),code=sha(__file__),grid=sha('code/grid.py'),contract=rule,join='NOT_RUN',totals={run:{key:sum(t[run][key] for t in files.values()) for key in ['slots','parents','ready','cells']} for run in ['M2','V6_FULL']}));print('DONE',len(files))
