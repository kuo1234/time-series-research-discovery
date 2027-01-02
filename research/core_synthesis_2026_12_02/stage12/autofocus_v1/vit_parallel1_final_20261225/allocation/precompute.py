"""Backfill the frozen evaluator's cache; the original driver alone writes final results."""
import os,time,json,sys,hashlib,gzip,shutil
from pathlib import Path as P
from multiprocessing import get_context
root=P.cwd();q=root/'assist1';rank=root/'rank';sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
for n,h in [('rank_eval.py','5ba37657d680be9450a38167eef35e797e9c3747e92330a6ff314aa2d65d7a47'),('score_io.py','526f91339ad95f722464e3852380713911d13addba3dcfda8fffb72b6b979f0c'),('fastvus.py','73898e1ccace3e8c12109b8f59ff87dff1d6fc35d2a69f89ff201dd0c39eee4d')]:assert sha(root/'code'/n)==h
sys.path.insert(0,str(root/'code'));import rank_eval as e
assert e.sig==sha(root/'code/rank_eval.py');assert not (root/'out/rank.json').exists();(q/'rank').mkdir()
for d in ['truth','pred']:(q/d).symlink_to(root/d,target_is_directory=True)
order=sorted(e.jobs['truth'],key=lambda k:-(root/'inputs'/(k+'.npz')).stat().st_size);plan=[k for k in reversed(order) if not (rank/k).exists()];os.chdir(q)
def run(k):
 if (rank/k).exists():return k,0,'main',0
 start=time.monotonic();assert e.run(k)==k;src=q/'rank'/k;dst=rank/k;res=json.loads(gzip.decompress((src/'result.json.gz').read_bytes()));assert res['code']==e.sig
 ids=sorted({r['hash'] for r in res['tables']['files']});assert ids
 for dig in ids:
  rec=e.load(src/(dig+'.json'));assert rec['code']==e.sig and rec['y']==e.jobs['truth'][k] and rec['metrics'].get('check',0)<=1e-9
 try:dst.mkdir()
 except FileExistsError:return k,0,'main-started',time.monotonic()-start
 count=0
 for dig in ids:
  name=dig+'.json'
  try:os.link(src/name,dst/name);count+=1
  except FileExistsError:pass
 return k,count,sha(src/'result.json.gz'),time.monotonic()-start
if __name__=='__main__':
 slots=int(sys.argv[1]);e.save('launch.json',dict(start=time.time(),plan=plan,n=slots,code=sha(__file__),eval=e.sig,seal=sha(root/'out/pred_seal.json')));print('READY',len(plan),slots)
 with get_context('fork').Pool(slots,maxtasksperchild=8) as pool:
  for j,rec in enumerate(pool.imap_unordered(run,plan),1):print(j,*rec)
 print('DONE',len(plan))
