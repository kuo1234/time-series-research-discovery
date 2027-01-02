from core import *
import torch,matcher2 as engine
class WarmPages:
 def __getattr__(self,key):return getattr(torch,key)
 def empty(self,*args,**kwargs):
  buf=torch.empty(*args,**kwargs)
  if buf.device.type=='cpu':buf.zero_()
  return buf
torch.set_num_threads(1);engine.torch=WarmPages();sig=lock('fine',['fine.py','matcher2.py']);r=roster();print('START fine',stamp())
for k in ['u0039','u0051']+list(r[r.scope!='old'].sort_values('T',kind='stable').index):
 raw=P/'raw'/(k+'.json');dst=P/'fine'/(k+'.json')
 while not raw.exists():
  if 'Traceback' in Path('logs/gpu').read_text():raise RuntimeError('encoder')
  time.sleep(3)
 if not dst.exists():engine.run(k)
 c=load(dst);assert c['code']==sha(engine.__file__) and c['base']==load(raw)['base'] and c['source']==load(raw)['sha'] and c['private_sha']==sha(P/'fine'/(k+'.fine.npz'))
 if k in ['u0039','u0051']:
  with np.load(P/'fine'/(k+'.fine.npz')) as z,np.load(V/'private/fine'/(k+'.fine.npz')) as t:assert set(t)==set(z) and all(np.array_equal(z[n],t[n]) for n in z)
  print('PARITY',k,stamp())
print('DONE fine',stamp())
