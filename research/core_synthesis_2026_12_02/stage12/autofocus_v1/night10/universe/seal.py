"""Blind predictor. The U family shares the unmodified R0, R1 controls."""
import sys
import time
from pathlib import Path as P
import numpy as np

from local import extra, mask
from protected import predict
from locate import propose
from base import get, put, array, file

PILOT = '2803ff2a7ea0a762a44f7c5d102e1f5817b50a965b1b09b200ca0d6623c20905'
N = P('../night10')
ARMS = [f'R{i}' for i in range(8)] + [f'U{i}' for i in range(2, 8)]


def code():
    old = get(N/'sealed.json', PILOT)
    files = get(N/'freeze.json', old['freeze'])['code']
    assert all(file(N/k) == h for k, h in files.items())
    return {k: file(k) for k in ['stage.py','seal.py','local.py','measure.py','stats10.py','PLAN.md',
                                 'run.sh','../night10b/guard.py','../night09/routes.py']}


def validate(curves):
    d = curves['R0']
    assert set(curves) == set(ARMS) and d.ndim == 1
    assert all(a.shape == d.shape and a.dtype == np.float64 and np.isfinite(a).all()
               for a in curves.values())
    fixed = mask(d)
    assert all(np.array_equal(mask(curves[f'U{k}']), fixed) for k in range(3, 8))


def main(pin):
    files = get('manifest.json', pin)['files']
    assert len(files) == 350
    sig = code()
    freeze = put('freeze.json', dict(at=time.time(), code=sig, manifest=pin, pilot=PILOT))
    P('pred').mkdir()
    items = {}
    for replay in (False, True):
        for i, k in enumerate(sorted(files, reverse=replay), 1):
            x = array(P('blind')/f'{k}.npz', files[k])
            for a in x.values():
                a.setflags(write=False)
            boxes = x.pop('boxes')
            curves = predict(x)
            u, steps = extra(curves)
            curves.update({t: v for t, v in u.items() if t not in ('U0','U1')})
            validate(curves)
            loc = propose(x, boxes)
            dest = P('pred')/f'{k}.npz'
            if replay:
                saved = array(dest, items[k]['sha'])
                assert all(v.tobytes() == saved[t].tobytes() for t, v in curves.items())
                assert loc == items[k]['loc'] and steps == items[k]['steps']
            else:
                with dest.open('xb') as fd:
                    np.savez(fd, **curves)
                dest.chmod(0o400)
                items[k] = dict(sha=file(dest), steps=steps, loc=loc)
            if i % 50 == 0:
                print('REPLAY' if replay else 'PRED', i)
    assert code() == sig
    P('pred').chmod(0o500)
    print('SEALED', put('sealed.json', dict(at=time.time(), files=items, freeze=freeze, replay=350)))


if __name__ == '__main__':
    main(sys.argv[1])
