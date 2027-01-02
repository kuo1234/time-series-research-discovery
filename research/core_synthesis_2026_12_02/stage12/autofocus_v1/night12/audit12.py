"""Score-only audit using interval intersections instead of indexed ID lists."""
import sys
import numpy as np
from scipy.ndimage import label,find_objects
from score12 import open_rows,labels,first,N,get,put,file,array,ARMS
from events import oracle
from tables12 import totals


def audit(y,boxes,pred,row):
    intervals = find_objects(label(y)[0])
    left = np.array([s[0].start for s in intervals],int)
    right = np.array([s[0].stop for s in intervals],int)
    lengths = right-left
    def intersects(i,j):
        return set(range(right.searchsorted(i,side='right'),left.searchsorted(j)))
    seen = set().union(*(intersects(i,j) for i,j in boxes))
    l = pred['first']['peak'][0]
    seen |= intersects(l,l+61)
    assert len(intervals)-len(seen) == row['base']['left_total']
    c = first(y,boxes,pred['first']['peak'])
    info = dict(files=1,eligible=int(row['base']['left_single']>0),
                single_left=row['base']['left_single'])
    for k in (1,2,5,10):
        limit = min(k,pred['limit'])
        info['one'+str(k)] = min(limit,row['base']['left_single'])
        info['shared'+str(k)] = oracle(c,limit)
    for a in ARMS:
        points = pred['arms'][a]
        sets = [intersects(i,i+61) for i,p in points]
        for t,block in row['arms'].items():
            r = block[a]
            k = r['sent']
            groups = sets[:k]
            new = set().union(*groups)-seen
            short = sum(lengths[i]<=60 for i in new)
            single = sum(lengths[i]==1 for i in new)
            assert (short,single,len(new)-short)==(r['new_short'],r['new_single'],r['new_long'])
            assert r['hit'] == sum(map(bool,groups))
            assert r['normal'] == sum(61-y[i:i+61].sum() for i,p in points[:k])
            assert r['anchor_hits'] == sum(int(y[p]) for i,p in points[:k])
            if t == 'k5':
                assert single <= info['shared5']
                info[a+'_single'] = int(single)
                info[a+'_shared_single'] = sum(int(v) for v in
                    [sum(lengths[i]==1 for i in g-seen) for g in groups] if v>=2)
                info[a+'_single_files'] = int(single>0)
                info[a+'_short'] = int(short)
                info[a+'_long'] = int(len(new)-short)
                info[a+'_new'] = len(new)
                info[a+'_normal'] = r['normal']
                info[a+'_sent'] = r['sent']
    return info


def main(pin):
    rec = get('receipt.json',pin)
    op = get('opened.json',rec['opening'])
    assert all(file(k)==v for k,v in op['code'].items())
    items,m = open_rows(op['seal'])
    data = get('rows.json',rec['rows'])
    groups = dict(all=[],no_miss=[],empty_miss=[],no_empty_miss=[],dense=[],other=[])
    for k,prev,y in labels(items):
        x = array(N/'blind'/f'{k}.npz',m[k])
        r = data[k]
        result = audit(y,x['boxes'],items[k],r)
        if r['clean']:
            continue
        b = r['base']
        groups['all'].append(result)
        groups['no_miss' if not b['missed'] else 'empty_miss' if b['empty'] else 'no_empty_miss'].append(result)
        groups['dense' if b['missed']>=100 else 'other'].append(result)
    print('AUDIT',put('audit.json',dict(receipt=pin,code=file(__file__),
                                       groups={g:totals(v) for g,v in groups.items()})))


if __name__ == '__main__':
    main(sys.argv[1])
