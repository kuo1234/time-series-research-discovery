from pipeline import *
import subprocess as sp
from concurrent.futures import ThreadPoolExecutor
hosts=os.environ['VP_HOSTS'].split();seal=load('out/real_pred_seal.json');assert sha('out/real_pred_seal.json')=='5e8225026b5c22b9f9ed19ed84def95ea28db68c69eb234ab90c6825d3bccfd4'
def pull(i,stage):
 host=hosts[i];dst=P('private')/('shard'+str(i));src=host+':vit_parallel1/';jobs=load(dst/'pred_seal.json')['files'];assert all(seal['files'][k]==h for k,h in jobs.items());t=time.time()
 def sync(s,d):sp.run(['rsync','-a','--timeout=240',src+s,str(d)+'/'],check=True,stdin=sp.DEVNULL)
 if stage!='pred':
  while True:
   rc=sp.run(['ssh','-oBatchMode=yes',host,f'cd vit_parallel1 && (test -s out/{stage}.json || (tmux has-session -t vp1{stage} && exit 3))'],stdin=sp.DEVNULL).returncode
   if not rc:break
   if rc!=3:raise RuntimeError((i,stage,rc))
   time.sleep(120)
  sync('out/'+stage+'.json',dst);rec=load(dst/(stage+'.json'));assert set(rec['files'])==set(jobs) and rec['code']==sha('code/'+('alarms' if stage=='alarm' else 'rank_eval')+'.py')
 sync(stage,dst)
 for k,h in jobs.items():
  q=dst/stage/k
  if stage=='pred':
   assert sha(q/'seal.json')==h;r=load(q/'seal.json');assert r['code']==codeid() and set(r['files'])=={'scores.npz','views.pkl.gz'} and all(sha(q/n)==x for n,x in r['files'].items())
  else:
   p=q/'result.json.gz';assert sha(p)==rec['files'][k] and json.loads(gzip.decompress(p.read_bytes()))['code']==rec['code']
 save(dst/(stage+'_ok.json'),dict(count=len(jobs),time=time.time(),start=t,seal=sha(dst/('pred_seal.json' if stage=='pred' else stage+'.json'))));print('VERIFIED',i,stage,len(jobs))
for stage in sys.argv[1:]:
 with ThreadPoolExecutor(2) as pool:list(pool.map(lambda i:pull(i,stage),[0,1]))
 save('out/received_'+stage+'.json',dict(time=time.time(),digests=[sha(f'private/shard{i}/{stage}_ok.json') for i in range(2)]))
