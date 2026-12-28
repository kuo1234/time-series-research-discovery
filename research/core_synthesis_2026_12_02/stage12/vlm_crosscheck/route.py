"""Post-hoc scheduling reach, without a model. Each H file remains independent of labels at selection."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from ceiling import TRANSFER
from decide import checked
from score import ROSTER, union


def plan():
    data = json.loads(checked('private/transfer.json',TRANSFER))
    paths = []
    for group in ['B20','B15','B30']:
        n = sum(len(v['pools'][group]) for v in data.values())//3
        items = []
        for k,v in data.items():
            for i,t in enumerate(v['pools'][group]):
                if t['queue']['RAW']>=n:
                    continue
                a,b = t['l'],t['r']
                # Time coverage is charged in distinct aligned 60-sample cells.
                items.append(dict(key=k,id=i,duration=b-a,peak=t['raw'],cross=t['cross'],
                                  stable=sha256(k.encode()).hexdigest(),cells=list(range(a//60,(b-1)//60+1))))
        assert len(items)==n
        for method in ('LONG','PEAK','CROSS','SPREAD','SHORT'):
            def order(t):
                return (dict(LONG=-t['duration'],PEAK=-t['peak'],CROSS=-t['cross'],
                             SPREAD=-t['duration'],SHORT=t['duration'])[method],
                        -t['peak'],t['stable'],t['id'])
            ranked = sorted(items,key=order)
            if method=='SPREAD':
                byfile = defaultdict(int)
                order_idx = {}
                for t in ranked:
                    order_idx[t['key'],t['id']] = byfile[t['key']]
                    byfile[t['key']] += 1
                ranked.sort(key=lambda t:order_idx[t['key'],t['id']])
            for kind in ('boxes','cells'):
                for budget in ((16,32,64) if kind=='boxes' else (32,64,128)):
                    charged = set()
                    choices = []
                    for t in ranked:
                        new = {(t['key'],i) for i in t['cells']}
                        if kind=='cells' and len(charged|new)>budget:
                            continue
                        if kind=='boxes' and len(choices)==budget:
                            break
                        charged.update(new)
                        choices.append((t['key'],t['id']))
                    paths.append(dict(group=group,method=method,kind=kind,budget=budget,picks=choices))
    return paths


def measure(paths,index,truth):
    data = json.loads(checked('private/transfer.json',TRANSFER))
    meta = {r['key']:r for r in csv.DictReader(checked(index,ROSTER).decode().splitlines())}
    sources = sorted({meta[k]['source'] for k in data})
    totals = {g:sum(len(v['pools'][g]) for v in data.values())//3 for g in ('B15','B20','B30')}
    rows = []
    for j,(k,r) in enumerate(sorted(data.items())):
        y = np.load(truth/(k+'.npy')).astype(np.int8)
        assert sha256(y.tobytes()).hexdigest()==meta[k]['label_sha256']
        ids = y*np.cumsum(np.diff(np.r_[0,y])==1)
        base = {0}.union(*(set(ids[l:z]) for l,z,_ in r['old']))
        for g,n in totals.items():
            pool = r['pools'][g]
            hold = {i for i,t in enumerate(pool) if t['queue']['RAW']<n}
            hits = [set(ids[t['l']:t['r']])-{0} for t in pool]
            keep = base|union(h for i,h in enumerate(hits) if i not in hold)
            all_lost = union(hits)-keep
            for path in paths:
                if path['group']!=g:
                    continue
                chosen = {i for key,i in path['picks'] if key==k}
                assert chosen<=hold
                recovered = union(hits[i] for i in chosen)-keep
                cells = {a for i in chosen for a in range(pool[i]['l']//60,(pool[i]['r']-1)//60+1)}
                rows.append(dict(file=f'F{j:03}',source=f'S{sources.index(meta[k]["source"]):02}',
                    **{a:b for a,b in path.items() if a!='picks'},pool=len(hold),
                    boxes=len(chosen),cells=len(cells),wrong=sum(bool(hits[i]) for i in hold),
                    reachable=sum(bool(hits[i]) for i in chosen),lost=len(all_lost),recoverable=len(recovered)))
    with open('public/routing.csv','x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    assert __debug__
    f = Path('private/paths.json')
    if len(sys.argv)==1:
        blob = json.dumps(plan(),sort_keys=True).encode()
        with f.open('xb') as h:
            h.write(blob)
        print(sha256(blob).hexdigest())
    else:
        measure(json.loads(checked(f,sys.argv[1])),*map(Path,sys.argv[2:]))
