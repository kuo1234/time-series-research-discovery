"""Independent component counts and exploratory concentration checks after opening."""
import sys
import numpy as np
from scipy.ndimage import label
from open11 import get, put, opened, read_one, file
from tables11 import totals


def audit(y,meta,row):
    ids,n = label(y)
    sizes = np.bincount(ids,minlength=n+1)
    base = None
    for a in ['M2']+sorted(set(meta['alarms'])-{'M2'}):
        boxes,pts = meta['alarms'][a]
        parts = [set(np.unique(ids[i:j]))-{0} for i,j in boxes]
        got = set().union(*parts)
        if base is None:
            base = got
        r = row['alarms'][a]
        assert sum(map(bool,parts)) == r['hit_boxes'] and sum(map(len,parts)) == r['edges']
        assert sum(int(y[i]) for i in pts) == r['peak_hits']
        for name,group in [('short',sizes <= 60),('single',sizes == 1),('long',sizes > 60)]:
            for prefix,events in [('',got),('gain_',got-base),('lost_',base-got)]:
                assert sum(group[i] for i in events) == r[prefix+name]
        assert sum(sizes[i] for i in base-got if sizes[i] > 60) == r['lost_long_points']
    return ids,sizes


def follow(y,ids,sizes,meta,d,row):
    # Fixed S6, at most one long center. Only a score-side upper bound.
    excluded = set(ids[d]) | {0}
    for i,j in meta['alarms']['M2'][0]:
        excluded.update(np.unique(ids[i:j]))
    def new(pts):
        return set(ids[pts])-excluded
    s = new(meta['old']['S6'])
    pool = meta['result']['pool']
    out = {}
    for k in (1,3,5):
        candidates = new([p['center'] for p in pool[:k]])
        out['accessible'+str(k)] = len(candidates | s)
        out['oracle'+str(k)] = len(s)+int(bool(candidates-s))
        out['equal'+str(k)] = len(s)+int(bool(candidates-s) and bool(meta['old']['L6']))
    assert out['accessible5'] == row['reviews']['funnel']['pool_total']
    assert out['oracle5'] >= row['reviews']['area']['total']
    for a,pts in {**meta['result']['arms'],**meta['bonus']}.items():
        gain = new(pts)
        r = row['reviews'][a]
        assert len(gain) == r['total'] and sum(sizes[i] > 60 for i in gain) == r['long']
        assert sum(int(not y[i-2:i+3].any()) for i in pts) == r['empty']
    return out


def main(pin):
    rec = get('receipt.json',pin)
    results = get('rows.json',rec['rows'])
    rows,_,_ = opened(rec['opening'])
    records = []
    for k,item in rows.items():
        y,_,_ = read_one(k,item)
        meta = item[0]['meta']
        r = results[k]
        ids,sizes = audit(y,meta,r)
        records.append((r,follow(y,ids,sizes,meta,item[3],r)))
    out = {}
    for name,mask in [('all',lambda r:True),('both_zero',lambda r:r['reviews']['funnel']['both_zero_active']),
                      ('idle',lambda r:not r['reviews']['funnel']['active'])]:
        out[name] = totals([v for r,v in records if mask(r)])
    out['concentration'] = {}
    for a in records[0][0]['alarms']:
        if a.startswith('F_'):
            continue
        by_source = {}
        for r,_ in records:
            x = r['alarms'][a]
            g = by_source.setdefault(r['source'],np.zeros(3,int))
            g += [x['gain_short']-x['lost_short'],x['gain_single']-x['lost_single'],x['lost_long']]
        values = np.stack(list(by_source.values()))
        out['concentration'][a] = dict(short_wins=int((values[:,0]>0).sum()),
                                      short_losses=int((values[:,0]<0).sum()),
                                      single_wins=int((values[:,1]>0).sum()),
                                      long_losses=int((values[:,2]>0).sum()),
                                      omit_best=int(values[:,0].sum()-values[:,0].max()))
    print('AUDIT',put('audit.json',dict(code=file(__file__),receipt=pin,**out)))


if __name__ == '__main__':
    main(sys.argv[1])
