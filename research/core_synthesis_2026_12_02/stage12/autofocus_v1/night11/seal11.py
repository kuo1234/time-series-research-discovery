"""One blind file in, frozen scores, alarm decisions and reviews out."""
from pathlib import Path as P
import sys
import time
import numpy as np
import rank11 as rank
import pool11
import alarms11
from reserve11 import reserve
from base import get, put, file, array


def code():
    names = ['PLAN.md','stage11.py','seal11.py','rank11.py','alarms11.py','pool11.py',
             'reserve11.py','metrics11.py','run.sh','../night09/base.py',
             '../night10/evaluate.py','../night10/locate.py','../night10u/stats10.py']
    return {n:file(n) for n in names}


def predict(x):
    for v in x.values():
        v.setflags(write=False)
    boxes = x.pop('boxes')
    curves = dict(M2=x['d'],R1=x['w2'],R6=x.pop('R6'),R7=x.pop('R7'))
    curves['U2'] = curves['R6'] - rank._bi(curves['R6']-curves['M2'])
    curves.update(rank.new_curves(curves))
    masks, centers = rank.decisions(curves)
    assert np.array_equal(boxes, rank.ranges(masks['M2']))
    base = rank._bi(x['d'])
    for a,m in alarms11.propose(x,curves).items():
        masks[a] = m
        extra = m & ~masks['M2']
        centers[a] = np.asarray([(i+j-1)//2 if extra[i] else i+np.argmax(base[i:j])
                                 for i,j in rank.ranges(m)],dtype=np.int64)
    old = pool11.locate.propose(x,boxes)
    result = pool11.propose(x,boxes,old)
    bonus = reserve(x,old,result['pool'],centers['M2'])
    assert set(curves) == set(rank.ARMS) and len(masks) == 24
    assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in curves.values())
    return curves, dict(old=old,result=result,bonus=bonus,
                        alarms={a:[rank.ranges(m).tolist(),centers[a].tolist()] for a,m in masks.items()})


def main(pin):
    m = get('manifest.json',pin)
    assert len(m['files']) == 396 and m['script'] == file('stage11.py')
    sig = code()
    freeze = put('freeze.json',dict(code=sig,manifest=pin,at=time.time()))
    P('pred').mkdir()
    records = {}
    for replay in (False,True):
        for i,k in enumerate(sorted(m['files'],reverse=replay),1):
            z,meta = predict(array(P('blind')/f'{k}.npz',m['files'][k]))
            path = P('pred')/f'{k}.npz'
            if replay:
                saved = array(path,records[k]['sha'])
                assert all(v.tobytes() == saved[a].tobytes() for a,v in z.items())
                assert meta == records[k]['meta']
            else:
                with path.open('xb') as f:
                    np.savez(f,**z)
                path.chmod(0o400)
                records[k] = dict(sha=file(path),meta=meta)
            if i%50 == 0:
                print('REPLAY' if replay else 'PRED',i)
    assert code() == sig
    P('pred').chmod(0o500)
    print('SEALED',put('sealed.json',dict(files=records,freeze=freeze,replay=i,at=time.time())))


if __name__ == '__main__':
    main(sys.argv[1])
