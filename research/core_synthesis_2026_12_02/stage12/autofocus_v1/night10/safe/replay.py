"""Run in a private sibling directory of night10. Separate commands for sealing and opening."""
from pathlib import Path as P
from collections import Counter
import time
import sys
import numpy as np

root = P('../night10')
sys.path.insert(0, str(root.resolve()))
import score
from base import put, get, file, array
from guard import variants, mask

prior = '2803ff2a7ea0a762a44f7c5d102e1f5817b50a965b1b09b200ca0d6623c20905'


def signature():
    old = get(root/'sealed.json', prior)
    code = get(root/'freeze.json', old['freeze'])['code']
    assert all(file(root/k) == v for k, v in code.items())
    return {k: file(k) for k in ('guard.py', 'replay.py', 'PLAN.md', 'run.sh')}


def seal():
    code = signature()
    freeze = put('freeze.json', dict(code=code, prior=prior, at=time.time()))
    src = get(root/'sealed.json', prior)['files']
    P('pred').mkdir()
    items = {}
    for replay in (False, True):
        for k in sorted(src, reverse=replay):
            scores, w = variants(array(root/'pred'/f'{k}.npz', src[k]['scores']))
            path = P('pred')/f'{k}.npz'
            if replay:
                old = array(path, items[k]['sha'])
                assert items[k]['weights'] == w
                assert all(old[a].tobytes() == v.tobytes() for a, v in scores.items())
            else:
                with path.open('xb') as f:
                    np.savez(f, **scores)
                path.chmod(0o400)
                items[k] = dict(sha=file(path), weights=w)
    assert code == signature() and len(items) == 46
    P('pred').chmod(0o500)
    print(put('sealed.json', dict(files=items, freeze=freeze, at=time.time())))


def evaluate(pin):
    s = get('sealed.json', pin)
    assert get('freeze.json', s['freeze'])['code'] == signature()
    assert s['files'].keys() == get(root/'sealed.json', prior)['files'].keys()
    for k, info in s['files'].items():
        curves = array(P('pred')/f'{k}.npz', info['sha'])
        score.check({'R'+a[1]: v for a, v in curves.items()}, len(curves['S0']))
        assert all(np.array_equal(mask(curves[a]), mask(curves['S0'])) for a in info['weights'])
    opening = put('opened.json', dict(at=time.time(), seal=pin))
    m = get(root/'manifest.json', '95285104f063e7c92fa1cbfc1da13fd2d121acb7084ec4b19506ecd52515f9ea')
    links = get('../night09/match.json', '6aeb4ffd1edad57ff403a0319b857e6906868c82c84856aaf460e744d7b21597')
    reverse = get(root/'reverse.json', m['reverse'])
    pins = {'REAL': 'a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11',
            'NORMAL4': '7f405978467e340d276cf2a2e11fde5a6d29c0ef1a2a40fac4d57479bfb47269'}
    truth = {t: get(score.VP/'out'/f'{t}_opened.json', h)['truth'] for t, h in pins.items()}
    sys.path.insert(0, str(score.SC.resolve()))
    import cache
    assert file(cache.__file__) == 'f0c31b4201bb88f11f2fb66aa0b1d9eaf83ed770b7a0210aec60ba3a13338ca6'
    store = cache.Store('quick')
    rows, counts = {}, Counter()
    for k, info in s['files'].items():
        group, u = links[reverse[k]]
        stage = 'NORMAL4' if group == 'CLEAN' else 'REAL'
        lab = array(score.VP/'private'/stage/'labels'/f'{u}.npz', truth[stage][u])
        curves = array(P('pred')/f'{k}.npz', info['sha'])
        r = score.evaluate(lab['y'], {'R'+a[1]: v for a, v in curves.items()})
        r.update(rank={}, locations={})
        for a, x in curves.items():
            val, status, _ = store.score(x, lab['y'], int(lab['w']), opening)
            counts[status] += 1
            if val:
                r['rank']['R'+a[1]] = val
        rows[k] = r
    store.close()
    panels = {}
    for group in ('REAL30', 'CLEAN', 'SINGLE10-B', 'MIX10-C', 'LONG10'):
        keys = [k for k, old in reverse.items() if links[old][0] == group or
                (group == 'REAL30' and links[old][0] != 'CLEAN')]
        p = score.aggregate([rows[k] for k in keys])
        del p['locations']
        p['weights'] = {a: dict(Counter(str(s['files'][k]['weights'][a]) for k in keys))
                        for a in ('S3', 'S4', 'S5', 'S7')}
        for policy in ('alpha', 'pts', 'fp', 'rank'):
            p[policy] = {'S'+a[1]: {t.replace('_R', '_S'): v for t, v in r.items()}
                         for a, r in p[policy].items()}
        panels[group] = p
    print(put('receipt.json', dict(opening=opening, rows=put('rows.json', rows),
                                   summary=put('summary.json', dict(cache=counts, panels=panels)))))


if __name__ == '__main__':
    {'seal': seal, 'evaluate': evaluate}[sys.argv[1]](*sys.argv[2:])
