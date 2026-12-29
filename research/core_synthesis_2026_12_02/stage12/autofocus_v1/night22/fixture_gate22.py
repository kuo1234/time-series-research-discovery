"""Seal deterministic controls and validate synthetic pair geometry independently."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fixture22 import *

LOCK='584b6aff57004a881283c84439625bb555c75318aa8bcf8c0b31fae9d1960757'

def run():
    env()
    lock=load(H/'fixture_lock.json',LOCK)
    base=H/'fixture_data'
    jobs=load(base/'index.json',lock['index'])
    truth=load(H/'fixture_truth.json',lock['truth'])
    assert lock['code']==sha(H/'fixture22.py') and lock['s0']==S0
    linked={(v['tag'],v['row']):v for v in truth}
    assert len(linked)==len(truth)==13140
    panel={}
    probes={}
    for tag,j in jobs.items():
        x=arrays(base/(tag+'.npz'),j['h'])['x']
        assert x.shape==(j['rows'],j['n'])
        for i,row in enumerate(x):
            t=linked[tag,i]
            kind,seed,bg,arm=t['key']
            assert t['hash']==digest(row)
            if seed in (22000,22300):
                panel.setdefault(tag,[]).append(i)
            if kind=='length':
                probes.setdefault((seed,bg),set()).add(digest(row[:1440]))
    assert len(probes)==60 and all(len(v)==1 for v in probes.values())
    assert sum(map(len,panel.values()))==96
    recipe=dict(lock=LOCK,gate=sha(__file__),index=lock['index'],panel=panel,seed=22063,
                code={f:sha(H/f) for f in ('synthetic22.py','context22.py','signed22.py','public22.py','background22.py')},
                device=sha(PREV/'smoke1/done.json'),time=time.time(),case_count=13140,
                primary=12600,stress=540,contexts=96,controls=['repost','replace','shuffle','seam'])
    print('APPROVED',write(H/'synthetic_plan.json',recipe),len(panel),len(probes))

if __name__=='__main__':run()
