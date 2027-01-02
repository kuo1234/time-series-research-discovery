from core import *
import subprocess as sp,sys
from concurrent.futures import ThreadPoolExecutor
assert sha(O/'checks.json')=='5ffd53c03e6bd6b168f1020a79b9ccd628450fd600f1e0085cc3026220a21140'
manifest=load(O/'input_870.json')['files'];assert len(manifest)==870
shards=[{},{}];cost=[0,0]
for k in keys[::-1]:
 i=int(np.argmin(cost));q=P/'inputs'/(k+'.json');assert sha(q)==manifest[k];shards[i][k]=load(q)['sha'];cost[i]+=int(meta.at[k,'T'])
def run(i):
 host=os.environ['VP_HOSTS'].split()[i];call=lambda *args:sp.run(args,check=True,stdin=sp.DEVNULL);q=P/f'shard{i}';q.mkdir();save(q/'manifest.json',shards[i]);(q/'list').write_text(''.join(k+'.npz\n' for k in shards[i]));call('ssh','-oBatchMode=yes',host,'umask 077;mkdir vit_parallel1 && mkdir vit_parallel1/{code,inputs,logs,out,pred,truth}');call('rsync','-a',str(q/'manifest.json'),host+':vit_parallel1/');call('rsync','-a','--files-from='+str(q/'list'),'private/inputs/',host+':vit_parallel1/inputs/');print('READY',i,len(shards[i]),cost[i],stamp())
with ThreadPoolExecutor(2) as pool:list(pool.map(run,range(2)))
save(O/'shards.json',dict(shards=shards,cost=cost,time=stamp()))
