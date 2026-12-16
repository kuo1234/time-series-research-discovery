"""CPU: audit the v2 inputs and export little-endian float64 window means."""
import csv, gzip, hashlib, json
from pathlib import Path
import numpy as np
import b_run as B
from b_run import L
from b_eval import add_fusions
from a_eval import calib
import evalx as E

index={}
expected={(r['id'],r['rep'],r['arm']):r for p in ('b_events.csv','fusion.csv') for r in csv.DictReader(open(p))}
for r in L.rows():
    sid=r['id'];cut=int(r['train_end']);stop=int(r['T'])//60*60
    reps=('W240','C15','W240-L6','C15-L6','W240-L12h')
    if not all((B.OUT/L.key(sid)/f'{rep}.npz').exists() for rep in reps) or not B.run(r):
        raise ValueError(f'incomplete v2: {sid}')
    for rep in reps:
        with np.load(B.OUT/L.key(sid)/f'{rep}.npz') as f:
            st=json.loads(str(f['stats']))
            meta=B.fingerprint(f['starts'],f['refs'],st['a_arm'],st['m0'])
            pts={k[4:]:f[k].astype(float) for k in f.files if k.startswith('pts_')}
        add_fusions(pts,cut)
        if rep=='W240': base=calib(pts['B0'],cut)
        else:
            for arm in ('OM-FIX','ORD-FIX'):
                z=calib(pts[arm],cut)
                pts[f'A0+{arm}/mean']=(base+z)/2
                pts[f'A0+{arm}/max']=np.maximum(base,z)
        block=[]
        for arm,z in pts.items():
            starts,m=E.candidates(z[cut:stop]);e=expected.pop((sid,rep,arm))
            sel=E.nms_order(starts,m,120)[:int(e['budget'])]
            assert ','.join(map(str,starts[sel]))==e['selected']
            block.append(m)
        raw=np.asarray(block,dtype='<f8').tobytes()
        name=sid.split('::')[1][:3]+'_'+rep
        index[name]=dict(**meta,id=sid,cut=cut,n=len(starts),arms=list(pts),sha256=hashlib.sha256(raw).hexdigest())
        Path('windows').mkdir(exist_ok=True)
        Path('windows',name+'.gz').write_bytes(gzip.compress(raw,mtime=0))
assert not expected
Path('windows/index.json').write_text(json.dumps(index,indent=1))
print('verified',len(index))
