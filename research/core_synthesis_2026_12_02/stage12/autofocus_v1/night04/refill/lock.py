"""Run in the original job wrapper; arguments: none. No outcomes or links."""
from pathlib import Path
from hashlib import sha256
import json, time, os, sys

HERE = Path(__file__).resolve().parent
FREEZE = '5c7f1ccd3ef5553a68efb1e3b270187451130fe2ad2da0f824ae5a3ab06826bd'
SEAL = '30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d'
SOURCES = ('PLAN.md','lock.py','predict.py','score.py')

def digest(p):
    with Path(p).open('rb') as f:
        h = sha256()
        for b in iter(lambda: f.read(262144),b''):
            h.update(b)
        return h.hexdigest()

def read(p, h):
    raw = Path(p).read_bytes()
    assert sha256(raw).hexdigest() == h
    return json.loads(raw)

def write(p, value):
    with (HERE/p).open('x') as f:
        json.dump(value, f, allow_nan=False, sort_keys=True, separators=(',',':'))
        f.write('\n')
    return digest(HERE/p)

def check():
    if not __debug__:
        raise RuntimeError('assertions required')
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'))
    cfg = read('freeze.json',FREEZE)
    parent = read('seal.json',SEAL)
    assert parent['config']==FREEZE and cfg['control']=='EDGE/ALL/2'
    files = read('manifest.json',cfg['manifest'])
    assert len(files)==52 and files.keys()==parent['files'].keys()
    return cfg, parent, files

def revision():
    return {s:digest(HERE/s) for s in SOURCES}

def verify(pin):
    stamp = read(HERE/'lock.json',pin)
    assert stamp['implementation']==revision() and stamp['freeze']==FREEZE and stamp['seal']==SEAL
    return check()

if __name__=='__main__':
    cfg, parent, files = check()
    for k, h in files.items():
        assert Path(k).name==k and digest(Path('in')/(k+'.npz'))==h
        assert digest(Path('pred')/(k+'.json'))==parent['files'][k]
    print('LOCK',write('lock.json',dict(freeze=FREEZE,seal=SEAL,n=len(files),implementation=revision(),at=time.time())))
