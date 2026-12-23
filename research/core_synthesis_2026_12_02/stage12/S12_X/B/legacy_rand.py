"""Re-score archived T-A1 exact flattened RAND on the common covered grid (CPU)."""
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'A'))
import xlib as L
from evalx import all_metrics

out=[]
for r in L.rows():
    if r['layer']=='診斷': continue
    sid=r['id']; x,y=L.load(sid)
    with np.load(L.X.parent/'S12_TAXONOMY/ta1/pilot'/f'{L.key(sid)}.npz') as f:
        assert np.array_equal(f['B0'],np.load(L.STORE/L.key(sid)/'B0.npy'))
        out.append(dict(id=sid,**all_metrics(f['RAND'].astype(float),y,x,int(r['train_end']),240,60)))
with open('legacy_rand.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
