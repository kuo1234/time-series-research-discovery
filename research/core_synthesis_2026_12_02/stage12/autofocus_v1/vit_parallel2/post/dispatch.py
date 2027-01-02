from common import *
import subprocess as sp,shlex,concurrent.futures as cf,traceback
stage,mode,*hosts=sys.argv[1:];assert stage in ['DEV2','OLD','CHECK2','SHIFT2','REAL'] and len(hosts)==2
p=O/(stage+'_pred.json');opened=load(O/(stage+'_opened.json'));assert sha(p)==opened['seal'];seal=load(p);assert opened['opened']>=seal['time'] and opened['truth'].keys()==seal['files'].keys()
base=B/stage;out=base/'jobs';out.mkdir(exist_ok=True);keys=sorted(seal['files']);parts=[sorted(set(keys)&set(load(B/f'ledger{i}/ledger.json')['files'])) if stage in ('OLD','REAL') else keys[i::2] for i in range(2)];assert sorted(sum(parts,[]))==keys

def execute(i):
 host=hosts[i];folder=out/str(i);folder.mkdir(exist_ok=True);remote='vit_parallel2/private/batch/'+stage;kind=mode;tag='vp2'+kind+stage;dest=folder/kind
 def ssh(cmd):return sp.check_output(['ssh','-oBatchMode=yes','-oConnectTimeout=12',host,'cd vit_parallel2 && '+cmd],timeout=50,text=True).strip()
 def sync(*args):sp.run(['rsync','-ar','--timeout=180','--partial',*map(str,args)],check=True,timeout=7200)
 if kind=='send':
  fields=['code/'+f+'.py' for f in ['common','methods','legacy','fastvus']]+['post/native.py','post/worker.py','code/worker.sh'];code={a:sha(a) for a in fields}
  man=dict(stage=stage,opened=opened['opened'],sealed=seal['time'],code=code,truth={k:opened['truth'][k] for k in parts[i]},files={k:seal['files'][k] for k in parts[i]},gate=seal['gate'],parent=opened['seal']);m=folder/'manifest.json'
  if not m.exists():dump(m,man)
  assert load(m)==man
  paths=folder/'paths';paths.write_text(''.join('pred/'+k+'/\nlabels/'+k+'.npz\n' for k in parts[i]));ssh('mkdir -p private/batch/'+stage);sync('--files-from='+str(paths),str(base)+'/',host+':'+remote+'/');sync(m,host+':'+remote+'/');print('DELIVERED',stage,i,len(parts[i]));return sha(m)
 assert kind in ('rank','event');script='native' if kind=='rank' else 'events';n=([14,11] if stage=='REAL' else [7,6])[i];m=sha(folder/'manifest.json');pin=sha('post/'+script+'.py');cmd=f'bash code/worker.sh ../post/{script} {stage} {m} {n} >logs/{tag} 2>&1';rdir='private/batch/'+stage+'/'+kind;verify=f'test "$(sha256sum post/{script}.py|cut -d\  -f1)" = {pin}'
 ssh(f'{verify} && (test -f {rdir}/receipt.json || tmux has-session -t ={tag} 2>/dev/null || tmux new-session -d -s {tag} '+shlex.quote(cmd)+')');print('QUEUED',stage,i,kind,stamp());dest.mkdir(exist_ok=True)
 for _ in range(20160):
  time.sleep(30)
  try:s=ssh(f'if test -s {rdir}/receipt.json;then echo FIN;elif tmux has-session -t ={tag} 2>/dev/null;then echo RUN;else echo STOP;fi').splitlines()[-1]
  except (sp.SubprocessError,IndexError):continue
  if s=='FIN':break
  assert s=='RUN',(stage,i,kind,s)
 else:raise TimeoutError(stage)
 sync('--include=*/','--include=receipt.json','--include=result.json.gz','--exclude=*',host+':'+remote+'/'+kind+'/',str(dest)+'/');r=load(dest/'receipt.json');assert r['manifest']==m and r['code']==pin and sorted(list(r['files'])+list(r['errors']))==parts[i];assert all(sha(dest/k/'result.json.gz')==h for k,h in r['files'].items());print('COLLECT',stage,i,kind,len(r['files']),len(r['errors']));return sha(dest/'receipt.json')
with cf.ThreadPoolExecutor(2) as pool:receipts=list(pool.map(execute,[0,1]))
dump(O/(stage+'_'+mode+'.json'),dict(shards=receipts,time=stamp(),n=len(keys)))
