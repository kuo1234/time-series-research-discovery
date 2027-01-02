"""Private score process. Read the prepublished prediction digest before any link or label."""
import sys
import time
from pathlib import Path as P
import numpy as np
from events import first,counts,evaluate
from seal12 import N,MANIFEST,signature,get,file,put,array

RECEIPT = '3cfd35ec620f05c8e697d177736d99ea198a144cb15417d073af3a7c4a6f4edd'
LINKS = '595afcedf47e733aa2629e98f4a9ae72a25b664996508cd45a13938c265ed3b1'
ARMS = ('single','m2','w2','group','ink','fine','context','shift','random')


def open_rows(pin):
    seal = get('sealed.json',pin)
    cfg = get('freeze.json',seal['freeze'])
    assert cfg['manifest'] == MANIFEST and cfg['code'] == signature()
    assert cfg['at'] <= seal['at'] <= time.time()
    m = get(N/'manifest.json',MANIFEST)
    assert m['links'] == LINKS and seal['files'].keys() == m['files'].keys()
    assert len(seal['files']) == seal['replay'] == 396
    for k,h in m['files'].items():
        assert file(N/'blind'/f'{k}.npz') == h
    return seal['files'],m['files']


def labels(items):
    links = get(N/'links.json',LINKS)
    rec = get(N/'receipt.json',RECEIPT)
    old = get(N/'rows.json',rec['rows'])
    origin = get('../night10u/links.json','d5301981b60f7d21f09b96cd5ff5e373b2595a9b94d2915009e06e8d37855f81')
    pilot = {j:k for k,(folder,j) in links.items() if folder == 'night10'}
    vp = P('../vit_parallel2')
    truth = get(vp/'out/REAL_opened.json','15cdf548382ecf008968ac162689c44120fff9e3d5fb89be1ab0debad59b0887')['truth']
    reverse = get('../night10/reverse.json','2cc4e8d71d5493b14869cfe1806a09e218ad0bdda1d3b9a2857942dce0eb51cc')
    groups = get('../night09/match.json','6aeb4ffd1edad57ff403a0319b857e6906868c82c84856aaf460e744d7b21597')
    vp4 = P('../vit_parallel4')
    clean = get(vp4/'out/NORMAL4_opened.json','7f405978467e340d276cf2a2e11fde5a6d29c0ef1a2a40fac4d57479bfb47269')['truth']
    dup = 0
    for k,r in old.items():
        folder,j = links[k]
        if r['clean']:
            panel,key = groups[reverse[j]]
            assert folder == 'night10' and panel == 'CLEAN'
            y = array(vp4/'private/NORMAL4/labels'/f'{key}.npz',clean[key])['y']
            assert not y.any()
        else:
            assert folder == 'night10u'
            key = origin[j]['key']
            if origin[j]['pilot']:
                assert items[k] == items[pilot[origin[j]['pilot']]]
                dup += 1
            y = array(vp/'private/REAL/labels'/f'{key}.npz',truth[key])['y']
            assert 0 < y.sum() < len(y)
        yield k,r,y
    assert dup == 30


def measure(y,boxes,pred,prior):
    c = first(y,boxes,pred['first']['peak'])
    whole = set(range(1,len(c['size'])))
    remaining = whole-c['seen']
    assert len(c['old']) == prior['short']+prior['long']
    row = dict(base=dict(files=1,boxes=len(boxes),empty=prior['empty'],points=len(y),
                         missed=prior['missed'],**counts(c,remaining,'left_'),
                         **counts(c,c['seen']-c['old'],'first_extra_')),first={},arms={})
    for a,(l,p) in pred['first'].items():
        assert 0 <= l <= p < l+61 <= len(y)
        events = set(c['ids'][l:l+61])-{0}
        row['first'][a] = dict(hit=int(bool(events)),anchor=int(y[p]),
                               normal=61-int(y[l:l+61].sum()),**counts(c,events,''))
    arms = pred['arms']
    assert set(arms)==set(ARMS) and all(len(v)==pred['limit'] for v in arms.values())
    budgets = {f'k{k}':min(k,pred['limit']) for k in (1,2,5,10)}
    budgets.update(scaled=pred['scaled'],gate=min(5,pred['gate']))
    for t,k in budgets.items():
        assert 0 <= k <= pred['limit']
        ref = arms['single'][:k]
        block = {a:evaluate(c,v[:k],ref) for a,v in arms.items()}
        for a,r in block.items():
            for g in ('single','short','long','total'):
                assert r['new_'+g] <= row['base']['left_'+g]
                assert r['new_'+g] == block['single']['new_'+g]+r['gain_'+g]-r['lost_'+g]
        row['arms'][t] = block
    return row


def main(pin):
    items,m = open_rows(pin)
    sig = {p:file(p) for p in ('events.py','score12.py')}
    op = put('opened.json',dict(seal=pin,at=time.time(),code=sig))
    rows = {}
    for k,prior,y in labels(items):
        x = array(N/'blind'/f'{k}.npz',m[k])
        assert len(y) == len(x['d'])
        row = measure(y,x['boxes'],items[k],prior['alarms']['M2'])
        row.update({a:prior.get(a) for a in ('clean','source','outside','pilot')})
        rows[k] = row
    assert len(rows) == 366 and all(file(k)==v for k,v in sig.items())
    print('RECEIPT',put('receipt.json',dict(opening=op,rows=put('rows.json',rows))),op)


if __name__ == '__main__':
    main(sys.argv[1])
