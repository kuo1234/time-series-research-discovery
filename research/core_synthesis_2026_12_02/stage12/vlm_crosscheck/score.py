"""After both decision seals. Inputs: pinned roster and original truth directory."""
import csv
import json
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np
from decide import checked
from allocate import SEAL

PIN = 'b20b1ffdf46209abf0c86f95863f12ff906617bb0b8c2afc9b11005cee17d68d'
ROSTER = '079af8f9d3cc85c5c96bbc619d41dc083a1f84cea5392f69a20a0e5fea13cd58'


def union(items):
    return set().union(*items)


def main(index,truth):
    rows = json.loads(checked('private/batch.json',PIN))
    before = [{k:v for k,v in r.items() if k!='batch'} for r in rows]
    assert before==json.loads(checked('private/sealed.json',SEAL))
    meta = {v['key']:v for v in csv.DictReader(checked(index,ROSTER).decode().splitlines())}
    keys = sorted({r['key'] for r in rows})
    sources = sorted({meta[k]['source'] for k in keys})
    assert len(keys)==350 and len(sources)==23
    tables = defaultdict(list)
    for r in rows:
        k = r['key']
        tag = dict(panel=r['panel'],file=f'F{keys.index(k):03}',source=f'S{sources.index(meta[k]["source"]):02}')
        y = np.load(truth/(k+'.npy'),allow_pickle=False)
        assert y.ndim==1 and np.isin(y,[0,1]).all()
        y = y.astype(np.int8)
        assert sha256(y.tobytes()).hexdigest()==meta[k]['label_sha256']
        ids = y*np.cumsum(np.diff(np.r_[0,y])==1)
        lengths = np.bincount(ids)
        starts,ends = np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2).T
        assert np.array_equal(ends-starts,lengths[1:])
        def code(e):
            w = lengths[e]
            return ('S' if w==1 else 'M' if w<=60 else 'L')+str(e)
        def pack(events):
            return ';'.join(code(e) for e in sorted(events)) or '-'
        def info(v):
            a,b,p = v['l'],v['r'],v['x']
            assert 0<=a<=p<b<=len(y)
            hit = set(ids[a:b])-{0}
            # Independent interval join, including events extending across a boundary.
            assert hit==set(range(1+ends.searchsorted(a,'right'),1+starts.searchsorted(b)))
            return hit,{ids[p]}-{0},b-a-int(y[a:b].sum())
        old = [info(v) for v in r['old']]
        pool = [info(v) for v in r['out']]
        orig = union(h for h,_,_ in old)
        all_out = union(h for h,_,_ in pool)
        assert all(v['r']-v['l']==60 for v in r['out'])
        assert len({v['l'] for v in r['out']})==len(pool)
        tables['supply'].append(dict(**tag,original=len(old),empty=sum(not h for h,_,_ in old),
            out=len(pool),out_empty=sum(not h for h,_,_ in pool),reviewed=sum(v['seen'] for v in r['out']),
            new_visible=len(all_out-orig),new_peak=len(union(p for _,p,_ in pool)-orig),
            possible_visible=int(bool(all_out-orig)),possible_peak=int(bool(union(p for _,p,_ in pool)-orig))))
        for name,arms in r['pick'].items():
            opts = arms | r['batch'].get(name,{})
            for policy,chosen in opts.items():
                assert len(chosen)<=1
                hit,peak,normal = pool[chosen[0]] if chosen else (set(),set(),0)
                tables['review'].append(dict(**tag,arm=name,policy=policy,k=len(chosen),
                    empty=int(bool(chosen) and not hit),normal=normal,normal_peak=int(bool(chosen) and not peak),
                    repeated=int(bool(peak&orig)),visible=pack(hit-orig),exact=pack(peak-orig),
                    changed=int(chosen!=arms['selected'])))
        for group,boxes in [('old',old),('out',pool)]:
            full = orig if group=='old' else orig|all_out
            for name,arms in r[group+'_drop'].items():
                for policy,removed in arms.items():
                    dr = set(removed)
                    assert len(dr)==len(removed)==len(arms['selected']) and dr<=set(range(len(boxes)))
                    keep = set(range(len(boxes)))-dr
                    covered = union(boxes[i][0] for i in keep)
                    if group=='out':
                        covered |= orig
                    lost = full-covered
                    # A dropped nonempty box can carry multiple events or share one.
                    all_marks = union(v[1] for v in boxes)
                    marks = union(boxes[i][1] for i in keep)
                    if group=='out':
                        marks |= orig
                    tables['filter'].append(dict(**tag,group=group,arm=name,policy=policy,
                        k=len(dr),correct=sum(not boxes[i][0] for i in dr),
                        saved=sum(boxes[i][2] for i in dr),lost=pack(lost),lost_peak=pack(all_marks-marks),
                        lost_file=int(bool(full) and not covered)))
    for name,table in tables.items():
        with open('public/'+name+'.csv','x',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        print(name,len(table))


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
