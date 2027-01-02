"""Score side. Verify all decisions and blind inputs before accessing any labels."""
from pathlib import Path as P
import sys
import time
import numpy as np
from seal11 import code, file, get, put, array

U = P('../night10u')
VP = P('../vit_parallel2')
sys.path[:0] = [str(U.resolve()),str(P('../scorecache02').resolve())]


def start(pin):
    seal = get('sealed.json',pin)
    cfg = get('freeze.json',seal['freeze'])
    m = get('manifest.json',cfg['manifest'])
    assert code() == cfg['code'] and cfg['at'] <= seal['at'] <= time.time()
    assert seal['files'].keys() == m['files'].keys() and seal['replay'] == len(m['files']) == 396
    for k,h in m['files'].items():
        assert file(P('blind')/f'{k}.npz') == h
        assert file(P('pred')/f'{k}.npz') == seal['files'][k]['sha']
    print('OPEN',put('opened.json',dict(seal=pin,script=file(__file__),at=time.time())))


def opened(pin):
    op = get('opened.json',pin)
    assert op['script'] == file(__file__)
    seal = get('sealed.json',op['seal'])
    cfg = get('freeze.json',seal['freeze'])
    assert code() == cfg['code'] and seal['at'] <= op['at']
    m = get('manifest.json',cfg['manifest'])
    keys = get('links.json',m['links'])
    prior = get(U/'links.json','d5301981b60f7d21f09b96cd5ff5e373b2595a9b94d2915009e06e8d37855f81')
    real = {u:k for k,(folder,u) in keys.items() if folder == 'night10u'}
    pilot = {u:k for k,(folder,u) in keys.items() if folder == 'night10'}
    assert len(keys) == 396 and len(pilot) == 46 and len(real) == 350 and real.keys() == prior.keys()
    dup = {v['pilot'] for v in prior.values() if v['pilot']}
    assert len(dup) == 30 and dup <= pilot.keys()
    items = seal['files']
    for u,v in prior.items():
        if v['pilot']:
            assert items[real[u]] == items[pilot[v['pilot']]]
    truth = get(VP/'out/REAL_opened.json','15cdf548382ecf008968ac162689c44120fff9e3d5fb89be1ab0debad59b0887')['truth']
    rows = {}
    for u,k in real.items():
        v = prior[u]
        key = v['key']
        rows[k] = (items[k],VP/'private/REAL/labels'/f'{key}.npz',truth[key],v['D'],u)
    return rows,{u:k for u,k in pilot.items() if u not in dup},items


def read_one(k, row):
    item,path,h,d,u = row
    lab = array(path,h)
    y,w = lab['y'].astype(int),int(lab['w'])
    assert np.array_equal(lab['y'],y) and lab['w'] == w and w > 0
    z = array(P('pred')/f'{k}.npz',item['sha'])
    assert len(y) == len(z['M2']) and (0 < y.sum() < len(y) if u else not y.any())
    return y,w,z


if __name__ == '__main__':
    start(sys.argv[1])
