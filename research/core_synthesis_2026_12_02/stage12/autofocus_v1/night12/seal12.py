"""Sealed blind replay. Only immutable visual inputs and alarm geometry are read."""
from pathlib import Path as P
import time
import sys
import numpy as np
from shared import KEYS,predict

sys.path.insert(0,str(P(__file__).resolve().parents[1]/'night09'))
from base import get, put, file, array

N = P('../night11')
MANIFEST = '7c6400768f33ebe15a8c9c1abfb0ecdea1315bd2f0607657f55749bf98003ef5'


def signature():
    return {k:file(k) for k in ('PLAN.md','seal12.py','shared.py','run.sh','../night09/base.py')}


def main():
    m = get(N/'manifest.json',MANIFEST)['files']
    assert len(m) == 396
    sig = signature()
    freeze = put('freeze.json',dict(code=sig,manifest=MANIFEST,at=time.time()))
    out = {}
    for replay in (False,True):
        for i,k in enumerate(sorted(m,reverse=replay),1):
            z = array(N/'blind'/f'{k}.npz',m[k])
            for v in z.values():
                v.setflags(write=False)
            r = predict({a:z[a] for a in KEYS},z['boxes'])
            if replay:
                assert r == out[k]
            else:
                out[k] = r
            if i%50 == 0:
                print('REPLAY' if replay else 'PRED',i)
    assert signature() == sig
    print('SEALED',put('sealed.json',dict(files=out,replay=i,freeze=freeze,at=time.time())),freeze)


if __name__ == '__main__':
    main()
