"""Freeze and seal all arms without the rekeying table or any scoring inputs."""
from pathlib import Path as P
import sys
import time
import numpy as np

sys.path.insert(0, str(P('../night09').resolve()))
from base import get, put, file, array
from protected import ARMS, predict
from locate import propose


def signature():
    paths = [P(name) for name in ('prepare.py', 'protected.py', 'locate.py', 'predict.py',
                                 'evaluate.py', 'score.py', 'PLAN.md', 'run.sh')]
    for name in ('base', 'ranking', 'dynamic'):
        paths.append(P('../night09') / (name + '.py'))
    return {str(p): file(p) for p in paths}


def check(row, n):
    assert set(row) == set(ARMS)
    assert all(a.shape == (n,) and a.dtype == np.float64 and np.isfinite(a).all()
               for a in row.values())


def main(pin):
    manifest = get('manifest.json', pin)
    files = manifest['files']
    assert len(files) == 46
    code = signature()
    freeze = put('freeze.json', dict(manifest=pin, code=code, at=time.time()))
    P('pred').mkdir()
    output = {}
    for replay in (False, True):
        for k in sorted(files, reverse=replay):
            x = array(P('blind')/f'{k}.npz', files[k])
            for a in x.values():
                a.setflags(write=False)
            boxes = x.pop('boxes')
            scores = predict(x)
            check(scores, len(x['d']))
            points = propose(x, boxes)
            assert set(points) == {'W2', 'L6', 'S6', 'L7', 'S7'}
            f = P('pred') / f'{k}.npz'
            g = f.with_suffix('.json')
            if replay:
                saved = array(f, output[k]['scores'])
                assert all(a.tobytes() == saved[t].tobytes() for t, a in scores.items())
                assert points == get(g, output[k]['points'])
            else:
                with f.open('xb') as fd:
                    np.savez(fd, **scores)
                output[k] = dict(scores=file(f), points=put(g, points))
                f.chmod(0o400)
                g.chmod(0o400)
    assert code == signature() and set(output) == set(files)
    P('pred').chmod(0o500)
    print('SEALED', put('sealed.json', dict(freeze=freeze, files=output,
                                           reverse=len(output), at=time.time())))


if __name__ == '__main__':
    main(sys.argv[1])
