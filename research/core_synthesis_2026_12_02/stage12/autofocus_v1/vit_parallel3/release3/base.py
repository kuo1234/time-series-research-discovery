from verified import *
import hmac,contextlib,collections,shutil,heapq
root=P('export3');pub=root/'public';salt=(root/'private.key').read_bytes();assert len(salt)==32
sizes=dict(REAL=870,DEV3=320,CHECK3=1280,SHIFT3=640,STRESS3=480);stages=tuple(sizes)
def anon(*fields):return hmac.digest(salt,':'.join(map(str,fields)).encode(),'sha256').hex()[:20]
def key(s,k):return anon(s,k)
class Writer:
 def __init__(self,folder):self.folder=folder;self.fs={};self.ws={};self.headers={};self.count=collections.Counter()
 def add(self,tab,cols,*row):
  if tab not in self.fs:
   p=self.folder/(tab+'.csv.gz');p.parent.mkdir(exist_ok=True,parents=True);self.fs[tab]=gzip.open(p,'xt',compresslevel=2);self.ws[tab]=csv.writer(self.fs[tab],lineterminator='\n');self.headers[tab]=['split','key']+cols.split()
  assert len(row)==len(self.headers[tab]),(tab,len(row),self.headers[tab]);self.ws[tab].writerow(row);self.count[tab]+=1
 def close(self):
  for f in self.fs.values():f.close()
  dump(self.folder/'index.json',dict(headers=self.headers,counts=self.count))
def merge(folders):
 heads={};cnt=collections.Counter();parts=collections.defaultdict(list)
 for d in folders:
  r=load(d/'index.json');cnt.update(r['counts']);
  for n,h in r['headers'].items():
   assert heads.setdefault(n,h)==h and len(set(h))==len(h);parts[n].append(d/(n+'.csv.gz'))
 for n,items in parts.items():
  f=pub/(n+'.csv.gz');f.parent.mkdir(exist_ok=True,parents=True)
  with f.open('xb') as g:
   g.write(gzip.compress((','.join(heads[n])+'\n').encode(),mtime=0))
   for p in items:
    with p.open('rb') as src:shutil.copyfileobj(src,g)
 return cnt
def read(s,kind):
 a,b=sealed(s);seen={};j=load(O/f'{s}_{kind}.json');audit=load(O/f'{s}_audit.json');assert sizes[s]==audit['files'] and audit['status']=='DONE' and audit['receipts'][kind]==sha(O/f'{s}_{kind}.json')
 for i,h in enumerate(j['shards']):
  p=B/s/'jobs'/str(i);r=p/kind/'receipt.json';assert sha(r)==h;q=load(r);assert not q['errors'] and q['manifest']==sha(p/'manifest.json') and load(p/'manifest.json')['parent']==a['seal'] and q['code']==sha('post/'+('events' if kind=='event' else 'native')+'.py')
  for k,d in q['files'].items():assert k not in seen;seen[k]=(p/kind/k/'result.json.gz',d,q['code'])
 assert seen.keys()==a['truth'].keys();return seen
def result(row):
 p,d,h=row;assert sha(p)==d;j=json.loads(gzip.decompress(p.read_bytes()));assert j['code']==h;return j['tables'],j['seconds']
assert sha(O/'freeze.json')=='bceeac44f0a452a270554e4637dd49b86c071eb5d4f101fe311f27eeb38fd1a2'
assert all(sha(p)==h for p,h in pin['files'].items())
