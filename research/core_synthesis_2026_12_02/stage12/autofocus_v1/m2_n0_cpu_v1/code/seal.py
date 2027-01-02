from base import *
from multiprocessing import Pool
import evaluate,u_aggregate,scipy,platform
from TSB_AD.evaluation import basic_metrics
assert not (O/'freeze.json').exists()
start=stamp();print('start',start,flush=True)
assert subprocess.check_output(['git','-C',Tsrc,'rev-parse','HEAD']).decode().strip()==spec['rank']['upstream']
assert digest(M/'SEAL.sha256')==spec['input']['seal_sha256'] and digest(M/'curves.sha256')==spec['input']['curves_manifest_sha256']
for d,p in [(M,'SEAL.sha256'),(M/'curves','../curves.sha256')]:subprocess.run(['sha256sum','--quiet','-c',p],cwd=d,check=True)
deps={}
for line in (V/'RULES_SEALED.txt').read_text().splitlines()[1:]:
 h,p=line.split('  '); x=V/Path(p).expanduser();assert digest(x)==h,p;deps['T01/'+(x.name if p.startswith('~') else p)]=h
for x in [nf,u_aggregate,evaluate,evaluate.author(),basic_metrics]:
 p=Path(x.__file__);deps[p.name]=digest(p)
assert deps['evaluation_utils.py']==spec['event_f1']['author_evaluator_sha256']
jobs=inputs();vseal=E.parent/'public_dev1/b0_rescore_v1/SEAL_pred.json';old=read(vseal)['files'];assert len(old)==350
for _,k,_ in jobs:assert digest(V/'pred'/(k+'.npz'))==old[k],k
files=[M/'roster.csv',M/'scores_official.csv',M/'result.json',E/'windows.csv',vseal,V/'tables/vus_per_file.csv.gz',S/'tables/vus_per_file.csv',U/'private/roster_private.csv']
info=dict(start=start,plan='160ce69cc8974f44d693905e8699e7a142f9a519',protocol=digest('protocol.json'),dependencies=deps,code={x.name:digest(x) for x in Path('code').glob('*') if x.is_file()},inputs={x.name:digest(x) for x in files},seals=spec['input'],workers=8,freeze=stamp())
write(O/'freeze.json',info);print('frozen',info['freeze'],flush=True)
(O/'environment.txt').write_text(f'Python {platform.python_version()} numpy {np.__version__} pandas {pd.__version__} scipy {scipy.__version__} TSB-AD {spec["rank"]["upstream"]} CPU only OMP/MKL/OPENBLAS=1\n')
with Pool(8) as pool:res=pool.map(pred,jobs,chunksize=1)
pd.DataFrame([row for _,_,rows in res for row in rows],columns='key method smooth alpha merged threshold K constant raw_sha H_sha mask_sha bounds_sha peak_sha'.split()).to_csv(O/'receipts.csv',index=False)
write(O/'pred_seal.json',dict(files={k:h for k,h,_ in res},time=stamp(),receipts=digest(O/'receipts.csv'),freeze=digest(O/'freeze.json')));print('sealed',stamp())
