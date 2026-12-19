import csv, json
import numpy as np
from pathlib import Path
from evaluate import measure, vus

results={}
for row in csv.DictReader(open('selected.csv')):
    name=row['id'].split('::')[1][:3]
    m=json.loads(Path(f'artifacts/{name}.json').read_text())
    data=np.load('../../S12_TAXONOMY/ta1/pilot/'+row['sha'][:24]+'.npz')
    y=np.load(f'scores/{name}.npz')['y']
    results[name]={}
    for arm in ('B0','PHASE'):
        for mode,lo,hi in [('full',m['cut'],len(y)),('common',m['lo'],m['hi'])]:
            s=data[arm][lo:hi].astype(float)
            starts=np.arange(m['cut'],hi-239,60)
            starts=starts[starts>=lo]-lo
            t=measure(s,y[lo:hi],starts,np.arange(len(s)),None)
            del t['delay']
            t['VUS']=vus(y[lo:hi],s,m['window'])
            t['max_window']=float(max(s[i:i+240].mean() for i in starts))
            t['alerts']=[i+lo for i in t['alerts']]
            t['nms_by']=[i+lo for i in t['nms_by']]
            if arm=='B0' and mode=='full':
                assert t['hit']==int(row['hit'])
            results[name][arm+'_'+mode]=t
Path('pilot.json').write_text(json.dumps(results,allow_nan=False,indent=1))
