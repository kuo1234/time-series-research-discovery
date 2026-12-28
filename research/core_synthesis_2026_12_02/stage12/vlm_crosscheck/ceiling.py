"""Post-score coverage limits. This program reads truth. No output is a proposal."""
from hashlib import sha256
import csv
from pathlib import Path
import json
import sys
import numpy as np
from decide import checked
from score import ROSTER

TRANSFER = 'de7beee3c4b74accaffc08d137730ae617bfcbcf69ba168622ed1ace0f7c0576'


def run(roster,truth):
    data = json.loads(checked('private/transfer.json',TRANSFER))
    meta = {r['key']:r for r in csv.DictReader(checked(roster,ROSTER).decode().splitlines())}
    sources = sorted({meta[k]['source'] for k in data})
    quota = {g:sum(len(r['pools'][g]) for r in data.values())//3 for g in next(iter(data.values()))['pools']}
    out = []
    for j,k in enumerate(sorted(data)):
        y = np.load(truth/(k+'.npy')).astype(np.int8)
        assert sha256(y.tobytes()).hexdigest()==meta[k]['label_sha256']
        ids = y*np.cumsum(np.diff(np.r_[0,y])==1)
        base = {0}.union(*(set(ids[l:r]) for l,r,p in data[k]['old']))
        tag = dict(file=f'F{j:03}',source=f'S{sources.index(meta[k]["source"]):02}')
        for g,pool in data[k]['pools'].items():
            n = quota[g]
            hit = [set(ids[t['l']:t['r']])-{0} for t in pool]
            seen = sorted((i for i,t in enumerate(pool) if t['seen']),key=lambda i:(pool[i]['raw'],pool[i]['l']))
            drop = {i for i,t in enumerate(pool) if t['negative']}
            assert drop<=set(seen)
            low = set(seen[:len(drop)])
            grids = {a for t in pool for a in range(t['l']//60,(t['r']-1)//60+1)}
            spans = [t['r']-t['l'] for t in pool]
            info = dict(**tag,group=g,seen=len(seen),seen_true=sum(bool(hit[i]) for i in seen),
                        low=len(low),low_true=sum(bool(hit[i]) for i in low),swaps=len(low-drop),
                        grids=len(grids),short_boxes=sum(w<=60 for w in spans))
            for policy in ('RAW','GUARD','APPEAL','SAME'):
                hold = {i for i,t in enumerate(pool) if t['queue'][policy]<n}
                keep = set(range(len(pool)))-hold
                found = base.union(*(hit[i] for i in keep))
                for field in ('seen','ASKED'):
                    free = {i for i,t in enumerate(pool) if t[field]}
                    fixed = hold-free
                    # If all available frames are classified perfectly and the rest
                    # stay frozen, replace reviewed true frames only by reviewed empties.
                    err = sum(bool(hit[i]) for i in fixed)
                    open_true = sum(bool(hit[i]) for i in hold&free)
                    spare = sum(not hit[i] for i in keep&free)
                    other = set().union(*(hit[i] for i in free))
                    unavoidable = set().union(*(hit[i] for i in fixed))-found-other
                    out.append(dict(**info,arm=policy,access=field,k=len(hold),frozen_true=err,
                                    reviewed_true=open_true,spare_empty=spare,
                                    unavoidable_events=len(unavoidable)))
    with open('public/ceiling.csv','x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__=='__main__':
    assert __debug__
    run(*map(Path,sys.argv[1:]))
