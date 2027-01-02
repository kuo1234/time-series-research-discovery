"""Trusted visual export, no labels. Stage once, attach the verified GPU payload separately."""
import io
import json
import secrets
import sys
import tarfile
from pathlib import Path as P

import numpy as np
from scipy.special import ndtri

sys.path[:0] = [str(P('../'+d).resolve()) for d in ('night10', 'night09', 'night08')]
from base import file, get, put, array, sha, read
from evaluate import _bi, _runs
from routes import backproject

GPU = P('../night10_gpu')
B = P('../bdt01/data')
O = P('../outside01')
N = P('../night10')
V = P('../vit_parallel4')
PLAN = '3d0ac4b6c69b285ddbea2c29a423e693700f743d7b322297109e23c0cae55330'


def ink_map(st, dual, n):
    t = np.arange(n)
    i = np.searchsorted(st+60, t, side='right')
    col = t - st[i]
    out = np.zeros(n)
    assert np.all((col >= 0) & (col < 60))
    for c in range(60):
        ix = np.flatnonzero(col == c)
        dist = abs(np.arange(60)-c)
        flank = np.flatnonzero((dist >= 3) & (dist <= 8))
        out[ix] = dual[i[ix], c] - np.median(dual[i[ix, None], flank], axis=1)
    return out


def mapping(root, pin):
    r = get(root/'out/REAL_input.json', pin)
    return get(root/'private/REAL/mapping.json', r['mapping'])


def prepare():
    vp4 = mapping(V, 'ba66788e2be5a9b40c0c43b60abf764065791d93771d58d8dc5cd114719bf87f')
    vp3 = mapping(P('../vit_parallel3'), '391f9371c8cfcfd38c5b2401d558d93451256ceaecc730328a6ccfacb915c2ed')
    by2 = {vp3[m]: k for k, m in vp4.items()}
    assert len(by2) == len(vp4) == 870
    vp = get(V/'out/REAL_pred.json', '46b8cb1692bfb3ee303fdccb640c0ca85e42718ba8a524b9e414011476108334')['files']
    slots = get(B/'map.json', '4d4c9b2a564d2fd3b0ec00d4f43d3aa6d3caf2fb4869dd5233194253cd9b0c24')
    sig = get(B/'inputs.json', '0232147019414aaf0cf4d2c72304598e13ff50e78cb063ce911afd0ec26498e3')
    maps = get(O/'inputs.json', '642f50b77647b36c26c23d9b3b9cd94b7d07c67503826008f7a10f43e2e959da')
    outside = {u: k for k, (s, u) in get(O/'mapping.json', maps['mapping']).items() if s == 'REAL'}
    m = get(N/'manifest.json', '95285104f063e7c92fa1cbfc1da13fd2d121acb7084ec4b19506ecd52515f9ea')
    groups = get('../night09/match.json', '6aeb4ffd1edad57ff403a0319b857e6906868c82c84856aaf460e744d7b21597')
    first = {groups[j][1]: k for k, j in get(N/'reverse.json', m['reverse']).items()
             if groups[j][0] != 'CLEAN'}
    tasks = get(GPU/'request.json', 'cda97ac35dafed6a5dd0da4c1f66e7a4ac1842ace0cd91ee75c7eb47bc7bf028')
    missing = {u: k for k, u in tasks.items()}
    assert len(first) == 30 and len(missing) == 320
    assert {by2[k] for k in set(slots.values()) - set(missing)} == set(first)
    links, files = {}, {}
    points = boxes = centers = 0
    P('visual').mkdir()
    for j, key in slots.items():
        u = by2[key]
        v = outside[u]
        maps0 = array(O/'blind'/f'{v}.npz', maps['files'][v])
        g = array(B/'blind'/f'{j}.npz', sig[j])
        d = maps0['d'].astype(float)
        b = _bi(d)
        rect = np.array(_runs(b > b.mean()+ndtri(.9)*b.std())).T
        D = g['slots'][:, 3]
        assert all(any(a <= p < e for a, e in rect) for p in D)
        q = V/'private/REAL/pred'/u
        seal = get(q/'seal.json', vp[u])
        with np.load(io.BytesIO(read(q/'scores.npz', seal['files']['scores.npz'])), allow_pickle=False) as a:
            assert np.array_equal(d, a['M2'])
            x = dict(d=d, w2=a['W2_L4'], boxes=rect, ink=ink_map(g['s60'], g['dual'], len(d)))
        for src, dest in [('c','c'), ('c2','c2'), ('f','fine'), ('l4','local')]:
            x[dest] = maps0[src].astype(float)
        if u in first:
            k = first[u]
            old = array(N/'blind'/f'{k}.npz', m['files'][k])
            assert all(np.array_equal(a, old[t]) for t, a in x.items())
            x['deep'] = old['deep']
        token = secrets.token_hex(16)
        path = P('visual')/f'{token}.npz'
        with path.open('xb') as f:
            np.savez(f, **x)
        path.chmod(0o400)
        links[token] = dict(key=key, u=u, D=D.tolist(), pilot=first.get(u), gpu=missing.get(key))
        files[token] = file(path)
        points += len(d)
        boxes += len(rect)
        centers += len(D)
    assert (len(files), points, boxes, centers) == (350, 18160361, 1902, 5551)
    P('visual').chmod(0o500)
    print('STAGED', put('stage.json', dict(files=files, links=put('links.json', links), code=file(__file__))))


def attach(staged, gpu_seal):
    stage = get('stage.json', staged)
    assert file(__file__) == stage['code']
    links = get('links.json', stage['links'])
    assert file('../night08/routes.py') == '2a818e82458279403d3839c87629fd8f79dac5c7fcc2152b967541f53c19e5c5'
    P('blind').mkdir()
    files, totals = {}, dict(w240=0, w480=0)
    with tarfile.open(GPU/'transfer.tar', 'r:') as tf:
        raw = tf.extractfile('seal.json').read()
        assert sha(raw) == gpu_seal
        seal = json.loads(raw)
        names = {row['gpu'] for row in links.values() if row['gpu']}
        assert seal['plan'] == PLAN and seal['files'].keys() == names
        assert len(tf.getmembers()) == len(names)+1 == 321 and all(t.isfile() for t in tf)
        for k, row in links.items():
            x = array(P('visual')/f'{k}.npz', stage['files'][k])
            n = len(x['d'])
            code = row['gpu']
            if code:
                payload = tf.extractfile('maps/'+code+'.npz').read()
                assert sha(payload) == seal['files'][code]
                with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                    assert set(data.files) == ({'w240','w480'} if n >= 2640 else {'w240'})
                    projected = []
                    for t in data.files:
                        a = data[t]
                        assert a.dtype == np.float32 and np.all((a >= 0) & (a <= 2))
                        totals[t] += len(a)
                        projected.append(backproject(n, int(t[1:]), a))
                    x['deep'] = np.minimum.reduce(projected)
            assert x['deep'].shape == (n,)
            path = P('blind')/f'{k}.npz'
            with path.open('xb') as f:
                np.savez(f, **x)
            path.chmod(0o400)
            files[k] = file(path)
    assert totals == seal['counts'] == dict(w240=284723, w480=141461)
    P('blind').chmod(0o500)
    print('READY', put('manifest.json', dict(files=files, gpu=gpu_seal, stage=staged)))


if __name__ == '__main__':
    {'prepare': prepare, 'attach': attach}[sys.argv[1]](*sys.argv[2:])
