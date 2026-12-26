"""Accept only frozen rows, before the primary driver visits the file."""
import sys,os,json,gzip,hashlib,time,re
from pathlib import Path as P
sys.path.insert(0,str(P('post').resolve()))
import native as n
folder=P('extra');stamp=n.stamp;s=sys.argv[1];m=n.jobs;pin=sys.argv[2];assert n.sig==m['code']['post/native.py'];root=n.root/'rank'
order=sorted(m['files'],key=lambda k:-n.load(n.root/'pred'/k/'seal.json')['T']);results={}
for entry in sys.argv[3:]:
 stage,k,digest=entry.split('_');assert stage==s and k in m['files'] and re.fullmatch('[a-f0-9]{64}.gz',digest)
 src=folder/'in'/entry;ack=folder/'acks'/entry[:-3];dest=root/k
 if ack.exists():results[k]=n.load(ack);continue
 assert n.sha(src)==digest[:-3];v=json.loads(gzip.decompress(src.read_bytes()));assert v['code']==n.sig and isinstance(v['seconds'],float);keys,expected=n.spec(k);rows=v['tables']['files'];assert len(expected)==len(rows);unique={};label=n.readz(n.root/'labels'/(k+'.npz'));hasclass=bool(n.np.ptp(label['y']))
 for x,a in zip(expected,rows):
  assert all(a[z]==value for z,value in x.items());assert a['status']==('NO_CLASS' if not hasclass else 'DIAGNOSTIC_ONLY' if a['diagnostic'] else 'OK') and a.get('check',0)<=1e-9
  assert all(n.np.isfinite(val) for val in a.values() if isinstance(val,(int,float)))
  row={z:t for z,t in a.items() if z not in x and z!='cache_hit'};h=x['hash'];assert (h,x['diagnostic']) in keys
  if s=='REAL':assert row['status']=='OK' and not a['diagnostic'];assert unique.setdefault(h,row)==row
 count=0;reason='late'
 if s=='REAL':
  # Primary file list is already fixed. Insert only curve caches, never a result.
  # Three unfinished predecessors fence off the active curve pool.
  i=order.index(k);guard=[root/u for u in order[max(0,i-3):i]]
  if len(guard)==3 and dest.is_dir() and not any(dest.iterdir()) and all(not (p/'result.json.gz').exists() for p in guard):
   for h,row in unique.items():
    if any((p/'result.json.gz').exists() for p in guard):break
    n.dump(dest/(h+'.json'),dict(code=n.sig,parent=pin,curve=h,row=row));count+=1
   reason='curves'
 else:
  # The native driver creates ALL key folders before beginning work. Atomic
  # mkdir wins only for still-unvisited keys, including future long inputs.
  f=folder/'pack'/entry;f.mkdir(exist_ok=True);q=f/'result.json.gz'
  if not q.exists():os.link(src,q)
  root.mkdir(exist_ok=True)
  if not dest.exists() and not (root/'receipt.json').exists() and not (P('logs')/('vp3rank'+s)).read_text().strip():
   os.rename(f,dest);count=len(keys);reason='file'
 info=dict(state=reason,count=count,code=n.sig,parent=pin,sha=digest[:-3],time=stamp());n.dump(ack,info);results[k]=info
print(json.dumps(results))
