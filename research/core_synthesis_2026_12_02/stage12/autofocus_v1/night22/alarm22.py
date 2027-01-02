"""Post-S2 alarm ledger: reuse the exact NIGHT21 mask, smoothing and event definitions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from open22 import OLD,load,digest,evaluate,parent
from stats22 import CELLS,check_boxes
import alarm21

def setup(b):
    h=b.audit['books']['alarm']
    book=load(OLD/'alarm/done.json',h)
    assert book['pin']==b.prev.pin and book['files'].keys()==set(b.keys)
    b.alarms=book['files']
    return dict(prior=h)

def inspect(b,k):
    rec=load(OLD/'alarm'/(k+'.json'),b.alarms[k])
    d=b.items[k]
    assert (rec['key'],rec['truth'],rec['pin'])==(k,d['truth'],b.prev.pin)
    y,_,old=parent.m.arrays(k,d)
    x={a:old[a] for a in ('M2','J14')}
    assert all(digest(v)==b.prev.host['files'][k]['pins'][a] for a,v in x.items())
    x.update(b.ranking(k))
    data=alarm21.analyze(y.astype(bool),d['centers'],x,rec['data']['alarm'])
    labels=[f'{mode}/{policy}/{a}' for mode,policy in CELLS for a in x]
    for name in labels:
        if name.split('/')[-1] in ('M2','J14'):
            assert rec['data']['trace'][name]==data['trace'][name]
        row=data['alarm'][name]
        check_boxes(y,row,data['trace'][name])
        assert row['events']==row['tp11']+row['fn11'] and row['boxes']==row['tp11']+row['fp11']
    return dict(alarm={k:data['alarm'][k] for k in labels},trace={k:data['trace'][k] for k in labels},
                delta={key:data['delta'][key] for name in labels for ref in ('M2','J14')
                       for key in [name+'/'+ref]},proof=data['proof'])

if __name__=='__main__':
    evaluate('alarm',inspect,*sys.argv[1:],setup=setup,dependencies=[Path(__file__).with_name('stats22.py')])
