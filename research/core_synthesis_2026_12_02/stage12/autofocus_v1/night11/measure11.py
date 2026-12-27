"""Isolated NIGHT11 score process; only aggregate summaries may leave the score host."""
from collections import Counter
from pathlib import Path as P
import sys
import numpy as np
from open11 import opened, read_one, U, file, put, get
from rank11 import _bi, peaks
from metrics11 import evaluate
from reviews11 import score
from stats10 import edges
import cache


def clean_rows(pilot,items):
    n = P('../night09')
    vp = P('../vit_parallel4')
    reverse = get('../night10/reverse.json','2cc4e8d71d5493b14869cfe1806a09e218ad0bdda1d3b9a2857942dce0eb51cc')
    links = get(n/'match.json','6aeb4ffd1edad57ff403a0319b857e6906868c82c84856aaf460e744d7b21597')
    ctl = get(n/'control.json','dffb7384b36128fc1e815455ce2a6f7a46ffe1a7afba359b0b95aee256f79e85')
    truth = get(vp/'out/NORMAL4_opened.json','7f405978467e340d276cf2a2e11fde5a6d29c0ef1a2a40fac4d57479bfb47269')['truth']
    rows = {}
    for j,k in pilot.items():
        p,u = links[reverse[j]]
        assert p == 'CLEAN'
        rows[k] = items[k],vp/'private/NORMAL4/labels'/f'{u}.npz',truth[u],ctl[reverse[j]]['D'],None
    return rows


def alarms(y,z,meta):
    masks, centers = {},{}
    for a,(boxes,p) in meta['alarms'].items():
        mask = np.zeros(len(y),bool)
        for i,j in boxes:
            assert 0 <= i < j <= len(y)
            mask[i:j] = True
        masks[a] = mask
        centers[a] = np.asarray(p,dtype=int)
    # Separate oracle diagnostic. Never fed to the predictor.
    budget = np.count_nonzero(masks['M2'] & (y == 0))
    for a,x in z.items():
        b = _bi(x)
        order = np.argsort(-b,kind='stable')
        m = np.zeros(len(y),bool)
        m[order] = (y[order] == 0).cumsum() <= budget
        masks['F_'+a] = m
        centers['F_'+a] = peaks(b,m)
    result = evaluate(y,masks,centers)
    ref = result['M2']
    for a,r in result.items():
        assert edges(y,masks[a]) == [r[k] for k in ('edges','empty','missed','tp11','fp11','fn11')]
        r['changed'] = int(not np.array_equal(masks['M2'],masks[a]))
        r['active'] = int(r['boxes'] > 0)
        r['added_boxes'] = len(set(map(tuple,meta['alarms'][a][0])) -
                               set(map(tuple,meta['alarms']['M2'][0]))) if a.startswith('X') else 0
        if a.startswith('F_'):
            assert r['normal'] == budget
        if a.startswith(('P_','Y_')) or a in ('Xpoints','Xstrict','Xlong','Xw2'):
            assert r['points'] == ref['points']
        if a.startswith('Y_') or a.startswith('X') and a != 'Xdrop':
            assert r['boxes'] == ref['boxes']
        if a.startswith('X'):
            assert r['added_boxes'] <= 1 and r['points'] <= ref['points']
            new = masks[a] & ~masks['M2']
            lost = masks['M2'] & ~masks[a]
            r['added_hit'] = int(bool(np.any(new & (y > 0))))
            r['removed_hit'] = int(bool(np.any(lost & (y > 0))))
    return result


def compare(row,prev):
    for a in ('M2','R1','R6','R7','U2'):
        old = 'R0' if a == 'M2' else a
        for name,v in row['rank'][a].items():
            assert abs(v-prev['rank'][old][name]) < 1e-12
        for tag,p in [('alpha',''),('pts','P_'),('fp','F_')]:
            cur = row['alarms'][p+a if p != 'P_' or a != 'M2' else 'M2']
            for key,v in prev[tag][old].items():
                if key.endswith('_R1') or key in ('fragmented_long','extra_long'):
                    continue
                field = dict(alarms='boxes',lost_any_long_R0='lost_files_long').get(key,key.removesuffix('_R0'))
                assert cur[field] == v, (a,tag,key)
    for key,v in prev['locations']['L6'].items():
        assert row['reviews']['L6'][('w2_' if key.startswith(('gain_','lost_')) else '')+key] == v,key


def main(pin):
    rows,pilot,items = opened(pin)
    rows.update(clean_rows(pilot,items))
    assert len(rows) == 366 and file(cache.__file__) == 'f0c31b4201bb88f11f2fb66aa0b1d9eaf83ed770b7a0210aec60ba3a13338ca6'
    prior = get(U/'rows.json','23ca0c9606d0d3698e318dc7842d5a96ba31593d35b5e791c8bc1065ebf113b0')
    store = cache.Store('quick')
    results,counts = {},Counter()
    for k,item in rows.items():
        meta,d,u = item[0]['meta'],item[3],item[4]
        y,w,z = read_one(k,item)
        pool = meta['result']
        pool['arms'].update(meta['bonus'])
        reviews = score(y,meta['alarms']['M2'][0],d,meta['old'],pool)
        row = dict(alarms=alarms(y,z,meta),reviews=reviews,rank={},clean=u is None)
        for a,x in z.items():
            val,state,_ = store.score(x,y,w,pin)
            counts[state] += 1
            assert (state == 'NO_CLASS') == (u is None)
            if u:
                row['rank'][a] = val
        if u:
            row.update({f:prior[u][f] for f in ('source','outside','pilot')})
            compare(row,prior[u])
        results[k] = row
        if len(results)%50 == 0:
            print('CHECKED',len(results),dict(counts))
    store.close()
    print('SCORED',put('receipt.json',dict(opening=pin,rows=put('rows.json',results),cache=counts,
                                           code=file(__file__),reviews=file('reviews11.py'))),counts)


if __name__ == '__main__':
    main(sys.argv[1])
