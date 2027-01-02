"""Score-only exploratory comparisons. The same number of reviews is charged per file."""
import sys
import numpy as np
from events import first,counts,evaluate
from score12 import open_rows,labels,N,get,put,file,array
from tables12 import totals
from more import SEAL,SUMMARY


def pinpoint(c,windows,marks,k,method):
    found = set()
    hits = multi = 0
    for (l,_),v in zip(windows,marks,strict=True):
        offsets = np.array(v[:k])
        if method == 'uniform':
            offsets = (2*np.arange(k)+1)*61//(2*k)
        elif method == 'shift':
            offsets = (offsets+30)%61
        assert len(set(offsets)) == k and 0 <= offsets.min() <= offsets.max() < 61
        ids = c['ids'][l+offsets]
        hits += int(np.count_nonzero(ids))
        new = set(ids)-c['seen']-{0}
        multi += int(sum(c['size'][j]==1 for j in new)>=2)
        found.update(new)
    return dict(marks=k*len(windows),hits=hits,normal=k*len(windows)-hits,
                multi_single=multi,**counts(c,found,''))


def measure(c,arms,second):
    out = {}
    m = arms['m2']
    keep = m[:5]
    out['base'] = evaluate(c,keep,keep)
    for a,v in second['arms'].items():
        assert v[:5]==keep and len(v)<=min(10,len(m))
        ref = m[:len(v)]
        out[a] = evaluate(c,v,ref)
        out[a+'_ref'] = evaluate(c,ref,keep)
        out[a+'_extra'] = evaluate(c,v,keep)
        assert not out[a+'_extra']['lost_total']
        assert set(map(tuple,v[5:])) <= set(map(tuple,arms['context' if a=='context' else 'group']))
    for a,marks in second['marks'].items():
        for k in (1,3,5,10):
            for method in ('ink','uniform','shift'):
                out[f'{a}_{method}{k}'] = pinpoint(c,arms[a][:5],marks,k,method)
    return out


def main(pin):
    s = get('more_seal.json',pin)
    assert s['parent']==SEAL and s['prior']==SUMMARY
    assert all(file(k)==v for k,v in s['code'].items())
    items,m = open_rows(SEAL)
    assert items.keys()==s['files'].keys()
    joined = {k:(items[k],v) for k,v in s['files'].items()}
    panels = dict(U350=[],U279=[],OMIT30=[],CLEAN=[])
    for k,r,y in labels(joined):
        x = array(N/'blind'/f'{k}.npz',m[k])
        c = first(y,x['boxes'],items[k]['first']['peak'])
        row = measure(c,items[k]['arms'],s['files'][k])
        if r['clean']:
            panels['CLEAN'].append(row)
            continue
        panels['U350'].append(row)
        if r['outside']:
            panels['U279'].append(row)
        if not r['pilot']:
            panels['OMIT30'].append(row)
    assert [len(rs) for rs in panels.values()]==[350,279,320,16]
    result = {p:{a:totals(r[a] for r in rs) for a in rs[0]} for p,rs in panels.items()}
    print('EXTRA',put('extra.json',dict(seal=pin,code=file(__file__),panels=result)))


if __name__ == '__main__':
    main(sys.argv[1])
