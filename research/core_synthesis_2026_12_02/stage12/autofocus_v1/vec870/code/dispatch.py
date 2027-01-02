from core import *
import subprocess as sp,sys,gzip,shutil,inspect
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
import fastvus
from TSB_AD.utils.slidingWindows import find_length_rank
from TSB_AD.evaluation.basic_metrics import generate_curve
assert sha(inspect.getfile(find_length_rank))=='0ba65735c6572cd80e586409d4f653253d847e08fbae8e1da6e474e142e74af6' and sha(inspect.getfile(generate_curve))=='1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707'
verify_old();sig=lock('dispatch',['dispatch.py','worker.py','worker.sh','fastvus.py']);r=roster();keys=list(r[r.scope!='old'].sort_values('T',ascending=False,kind='stable').index);assert len(keys)==520
hosts=os.environ['CPU_NODES'].split();assert len(hosts)==len(set(hosts))==2
parts=[[],[]];cost=[0,0];sent=set();Q=P/'curves';C=P/'cpu';ps=O/'pred_seal.json'
for k in keys:
 i=int(cost[1]<cost[0]);parts[i].append(k);cost[i]+=int(r.at[k,'T'])
def push(i,src,dst,files):
 sp.run(['rsync','-a','--timeout=180','--files-from=-',str(src)+'/',hosts[i]+':vec870/'+dst+'/'],input=''.join(f+'\n' for f in files),text=True,check=True,timeout=1200)
def stage(i):
 ks=[k for k in parts[i] if k not in sent and (Q/(k+'.json')).exists()]
 if not ks:return []
 for k in ks:
  t=load(Q/(k+'.json'));assert t['key']==k and t['private_sha']==sha(Q/(k+'.npz')) and len(t['rows'])==66
 try:push(i,Q,'inbox',[k+x for k in ks for x in ['.json','.npz']]);return ks
 except (OSError,sp.SubprocessError):print('RETRY stage',i,stamp());return []
def truth(k):
 d=pd.read_csv(U/r.at[k,'file']).dropna();x=d.iloc[:,0].to_numpy(dtype='<f8');assert ah(x,'<f8')==r.at[k,'input_sha'];y=d['Label'].to_numpy();assert np.isin(y,[0,1]).all() and 0<y.sum()<len(y)
 w=int(find_length_rank(x.reshape(-1,1),rank=1));path=P/'truth'/(k+'.npz');atomic(path,y=y.astype('i1'),w=w)
 return k,dict(receipt=pred['files'][k],label=ah(y,'i1'),w=w,cost=len(y)*(1+w))
def work(i):
 ks=parts[i];h=hosts[i];packet=dict(jobs={k:orders[k] for k in ks},worker=sha('code/worker.py'),access=sha(O/'access.json'));job=C/f'job{i}.json';save(job,packet)
 def local():
  root=C/f'fallback{i}';root.mkdir(exist_ok=True)
  for n,src in [('inbox',Q),('truth',P/'truth'),('job.json',job),('done',P/'done')]:
   if not (root/n).exists():(root/n).symlink_to(src.resolve())
  print('LOCAL FALLBACK',i,stamp());sp.run([sys.executable,'-u',str(Path('code/worker.py').resolve())],cwd=root,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NCPU='5'),check=True,timeout=43200)
 if all((P/'done'/(k+'.json.gz')).exists() for k in ks):return
 if not set(ks)<=sent:return local()
 try:
  push(i,P/'truth','truth',[k+'.npz' for k in ks]);sp.run(['rsync','-a',str(job),h+':vec870/job.json'],check=True,timeout=120)
  dig=''.join(sha('code/'+n)+'  code/'+n+'\n' for n in ['worker.py','worker.sh','fastvus.py'])+sha(job)+'  job.json\n'
  cmd='cd vec870 && sha256sum -c - && flock -n cpu.lock bash code/worker.sh >logs/score-'+str(os.getpid())+' 2>&1'
  sp.run(['ssh','-oBatchMode=yes','-oServerAliveInterval=20','-oConnectTimeout=15',h,cmd],input=dig,text=True,check=True,timeout=43200)
  sp.run(['rsync','-a','--timeout=180',h+':vec870/done/',str(P/'done')+'/'],check=True,timeout=900)
  if not all((P/'done'/(k+'.json.gz')).exists() for k in ks):return local()
 except (OSError,sp.SubprocessError):return local()
 print('SHARD DONE',i,len(ks),stamp())
print('START dispatch',stamp(),cost)
with ThreadPoolExecutor(2) as ex:
 while True:
  ready=ps.exists()
  for batch in ex.map(stage,range(2)):
   if batch:sent.update(batch);print('STAGED',len(sent),stamp())
  if ready:break
  time.sleep(45)
pred=load(ps);assert set(pred['files'])==set(keys) and pred['old']==sha(V/'out/pred_seal.json') and all(sha(O/(n+'.json'))==s for n,s in pred['locks'].items())
for k,digest in pred['files'].items():
 p=Q/(k+'.json');assert sha(p)==digest and load(p)['private_sha']==sha(p.with_suffix('.npz'))
access=dict(prediction=sha(ps),code=sig,parts=parts);f=O/'access.json'
if not f.exists():save(f,dict(time=stamp(),**access))
assert all(load(f)[n]==x for n,x in access.items()) and pred['time']<load(f)['time'];print('OPEN METRICS',stamp())
with get_context('fork').Pool(7) as pool:orders=dict(pool.map(truth,keys,chunksize=1))
with ThreadPoolExecutor(2) as ex:list(ex.map(work,range(2)))
files={}
for k in keys:
 p=P/'done'/(k+'.json.gz');t=json.loads(gzip.decompress(p.read_bytes()));assert t['script']==sha('code/worker.py') and t['key']==k and t['receipt']==pred['files'][k] and len(t['metrics'])==66 and len(t['handoff'])==6;files[k]=sha(p)
save(O/'done.json',dict(time=stamp(),access=sha(f),files=files));print('DONE dispatch',stamp())
