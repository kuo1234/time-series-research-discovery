from core import *
from concurrent.futures import ThreadPoolExecutor
import subprocess as sp
hosts=os.environ['VP_HOSTS'].split();shards=load(O/'shards.json')['shards'];pins=load(O/'real_lock.json');assert pins['v0']==sha(O/'checks.json');calls=lambda *a:sp.run(a,check=True,stdin=sp.DEVNULL)
def collect(i):
 q=P/f'shard{i}';calls('rsync','-a',hosts[i]+':vit_parallel1/out/pred_seal.json',str(q)+'/');seal=load(q/'pred_seal.json');assert seal['code']==pins['code'] and set(seal['files'])==set(shards[i]);return seal['files']
with ThreadPoolExecutor(2) as pool:receipts={k:v for a in pool.map(collect,range(2)) for k,v in a.items()}
assert set(receipts)==set(keys) and len(receipts)==870;save(O/'real_pred_seal.json',dict(files=receipts,time=stamp(),lock=sha(O/'real_lock.json')));print('SEALED',len(receipts),stamp())
from evalutil import truth
def push(i):
 q=P/f'shard{i}';dst=q/'truth';dst.mkdir();items={}
 for k in shards[i]:
  y,w=truth(k);path=dst/(k+'.npz');atomic(path,y=y.astype('i1'),w=w);items[k]=sha(path)
 save(q/'score_input.json',dict(seal=sha(q/'pred_seal.json'),all=sha(O/'real_pred_seal.json'),truth=items,time=stamp()));calls('rsync','-a',str(q/'score_input.json'),str(dst),hosts[i]+':vit_parallel1/');print('STAGED',i,len(items))
with ThreadPoolExecutor(2) as pool:list(pool.map(push,range(2)))
