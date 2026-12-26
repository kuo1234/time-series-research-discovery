import hashlib,json,tarfile,io,time
from pathlib import Path as P
import numpy as np
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest();load=lambda p:json.loads(P(p).read_bytes());p=P('out/real_pred_seal.json');seal=sha(p);assert seal=='5e8225026b5c22b9f9ed19ed84def95ea28db68c69eb234ab90c6825d3bccfd4';keys=load(p)['files'];q=P('private/priority1');m={};src={}
for i in range(2):
 d=P('private/shard'+str(i));j=load(d/'score_input.json');assert j['all']==seal and j['seal']==sha(d/'pred_seal.json');src.update({k:(d,h) for k,h in j['truth'].items()})
assert len(src)==870 and set(src)==set(keys)
for tag,ks in [('eva',sorted(keys)[:350]),('rest',sorted(keys)[350:])]:
 arc=q/(tag+'.tar');r={}
 with tarfile.open(arc,'x') as t:
  for k in ks:
   d,h=src[k];a=d/'pred'/k;b=d/'truth'/(k+'.npz');assert sha(a/'seal.json')==keys[k] and sha(b)==h and sha(a/'scores.npz')==load(a/'seal.json')['files']['scores.npz'];f=io.BytesIO()
   with np.load(b,allow_pickle=False) as y,np.load(a/'scores.npz',allow_pickle=False) as z:np.savez(f,y=y['y'],w=y['w'],M2=z['M2'],V4_BOTH=z['V4_BOTH'])
   buf=f.getvalue();r[k]=hashlib.sha256(buf).hexdigest();info=tarfile.TarInfo(k+'.npz');info.size=len(buf);f.seek(0);t.addfile(info,f)
 m[tag]=dict(sha=sha(arc),items=r);print(tag,len(r),arc.stat().st_size)
(q/'manifest.json').write_text(json.dumps(dict(source=seal,parts=m),sort_keys=True));print('MANIFEST',sha(q/'manifest.json'))
