"""CPU only, run in B on kuo. Reuse all existing v2 readouts."""
import csv,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'A'))
import xlib as L
from a_eval import calib
from evalx import all_metrics

rows=[]
for r in L.rows():
    sid=r['id']; cut=int(r['train_end']); x,y=L.load(sid)
    root=Path('out_v2')/L.key(sid)
    with np.load(root/'W240.npz') as data:
        base=calib(data['pts_B0'].astype(float),cut)
    for rep in ['C15','W240-L6','C15-L6','W240-L12h']:
        with np.load(root/f'{rep}.npz') as data:
            for arm in ('OM-FIX','ORD-FIX'):
                other=calib(data['pts_'+arm].astype(float),cut)
                for how,z in [('mean',(base+other)/2),('max',np.maximum(base,other))]:
                    rows.append(dict(id=sid,rep=rep,arm=f'A0+{arm}/{how}',**all_metrics(z,y,x,cut,None,None)))
with open('fusion.csv','w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print(len(rows))
