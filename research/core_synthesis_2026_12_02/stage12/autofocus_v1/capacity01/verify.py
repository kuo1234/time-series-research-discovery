"""Public arithmetic and bounds, not private edge replay."""
from pathlib import Path
import hashlib,json
b=Path(__file__).with_name('aggregate.json').read_bytes()
if hashlib.sha256(b).hexdigest()!='20a40400a87bf2757cfc08eb5b32a5460b831ab477959d82f653d3b36f5ca276':raise ValueError('aggregate mismatch')
r=json.loads(b)['panels']
for k,limits,expected in [('U350',[(415,440),(607,735),(471,647)],[11733,1195,102,145,16]),('U279',[(370,395),(557,680),(440,597)],[11731,1194,90,132,16])]:
 x=r[k]
 for name,(lo,hi) in zip(['U1','UK','Ulock'],limits):
  if not lo<=x[name]<=hi:raise ValueError(name)
 a=[x[j] for j in ['N','C','UK','Ulock','L4_keep','L4_actual']];d=[u-v for u,v in zip(a,a[1:])]
 if d!=expected or sum(d)!=a[0]-a[-1] or not x['P']<=x['U1']<a[-1]:raise ValueError('decomposition')
 for f in ('DONLY','L4'):
  if x[f+'_lostL'] or not x[f+'_raw']<=x[f+'_actual']<=x[f+'_keep']==x[f+'_move']<=x['Ulock']:raise ValueError(f)
 print(k,'PASS',d,'total',sum(d))
