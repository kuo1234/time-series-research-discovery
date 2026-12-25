from common import *
import csv,resource
A=P('analysis');pin=load(O/'freeze.json');assert pin['status']=='FROZEN' and pin['required_before_freeze']['code_hashes']==signature()
def cool():
 for j in range(720):
  v={k:int(t.split()[0]) for k,t in [r.split(':',1) for r in P('/proc/meminfo').read_text().splitlines()]};pressure=float(P('/proc/pressure/memory').read_text().split()[1].split('=')[1]);
  if v['MemAvailable']>16*1024**2 and pressure<1.0:return
  if not j%30:print('BACKOFF',stamp())
  time.sleep(10)
 raise TimeoutError('memory headroom')
def sealed(s):
 p=O/(s+'_pred.json');a=load(O/(s+'_opened.json'));b=load(p);assert a['seal']==sha(p) and a['opened']>=b['time'] and a['truth'].keys()==b['files'].keys()
 if s not in ['OLD','DEV2']:assert b['freeze']==sha(O/'freeze.json')
 return a,b
def tables(s,kind='event'):
 root=B/s;seen=set();a,b=sealed(s);assert load(O/(s+'_'+kind+'_audit.json'))['failures']=={}
 for i,h in enumerate(load(O/(s+'_'+kind+'.json'))['shards']):
  parent=root/'jobs'/str(i);dest=parent/kind;f=dest/'receipt.json';assert sha(f)==h;q=load(f);assert not q['errors'] and q['manifest']==sha(parent/'manifest.json') and load(parent/'manifest.json')['parent']==a['seal'] and q['code']==sha('post/'+('events' if kind=='event' else 'native')+'.py')
  for k,d in q['files'].items():
   if not len(seen)%40:cool()
   assert k not in seen;seen.add(k);p=dest/k/'result.json.gz';assert sha(p)==d;j=json.loads(gzip.decompress(p.read_bytes()));assert j['code']==q['code'];yield k,j['tables']
 assert seen==set(a['truth'])
def truth(s,k,a):
 p=B/s/'labels'/(k+'.npz');assert sha(p)==a['truth'][k];v=readz(p);return v['y'].astype(int),int(v['w'])
def loadmeta():
 p=P('../vec870/private/list.csv');assert sha(p)=='438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe';return pd.read_csv(p,index_col='key',usecols=['key','scope','source','overlap'])
