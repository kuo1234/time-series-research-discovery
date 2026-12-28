"""Incremental ViT intervals: accounting for all candidates, independent of request availability."""
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import NormalDist
import sys
import numpy as np
import pandas as pd
from decide import BASE, LOCAL, checked, decode_all, augment, classify, external
from allocate import SEAL

POLICIES = ('RAW','GUARD','APPEAL','ASKED','SHIFT','SAME')


def components(h,d,alpha):
    m = h>h.mean()+NormalDist().inv_cdf(1-alpha)*h.std()
    edges = np.flatnonzero(np.diff(np.r_[0,m,0])).reshape(-1,2)
    return [(int(a),int(b),int(a+np.argmax(d[a:b]))) for a,b in edges]


def priority(t,policy):
    protected = policy!='RAW' and t['cross']
    if policy in ('APPEAL','ASKED','SHIFT'):
        protected |= t[policy]
    return protected, -(policy=='SAME' and t['same']), t['raw']


def build(base,local,root,freeze):
    cases = json.loads(checked('private/sealed.json',SEAL))
    cap = {r['key']:r for r in cases if r['panel']=='CAP240'}
    tables,_ = decode_all(root,freeze)
    bp = json.loads(checked(base/'out/pred_seal.json',BASE))['files']
    lp = json.loads(checked(local/'public/pred_seal.json',LOCAL))['files']
    data = {}
    for r in cases:
        if r['panel']!='Bi':
            continue
        k = r['key']
        path = base/'private'/(k+'.npz')
        checked(path,bp[k])
        with np.load(path) as z:
            d = z['M2_NONE']
        ev = json.loads(gzip.decompress(checked(local/'private'/(k+'.json.gz'),lp[k])))['evidence']
        cells = [augment(t,tables[k,t['W'],t['j']]) for t in ev]
        asked = sorted(t['l'] for t in cells if t['w']==60 and t['asked'])
        pos = {t['l'] for t in cells if t['w']==60 and t['pos']}
        shift = {asked[(i+len(asked)//2)%len(asked)] for i,l in enumerate(asked) if l in pos}
        assert len(pos)==len(shift)
        old = [(t['l'],t['r'],t['x']) for t in r['old']]
        cp = [(t['l'],t['r'],t['x']) for t in cap[k]['old']]
        def ew(x):
            return pd.Series(x).ewm(span=max(1,len(d)//100)).mean().to_numpy()
        h = (ew(d)+ew(d[::-1])[::-1])/2
        assert components(h,d,.1)==old
        pools = {name:components(h,d,a) for name,a in [('B15',.15),('B20',.20),('B30',.30)]}
        pools['CAP'] = cp
        pools['W60'] = [(t['l'],t['r'],t['x']) for t in r['out']]
        data[k] = dict(old=old,pools={})
        for group,items in pools.items():
            nxt = []
            for l,z,p in items:
                if not external(l,z,old):
                    continue
                seen,tags = classify(d,l,z,p,cells)
                w = p//60*60
                nxt.append(dict(l=l,r=z,x=p,raw=float(d[p]),seen=seen,negative='NEG' in tags,
                                same='SAME' in tags,cross=group!='CAP' and not external(l,z,cp),
                                ASKED=w in asked,APPEAL=w in pos,SHIFT=w in shift,queue={}))
            nxt.sort(key=lambda t:t['l'])
            assert all(a['r']<=b['l'] for a,b in zip(nxt,nxt[1:]))
            data[k]['pools'][group] = nxt
    for group in pools:
        candidates = [(sha256(k.encode()).hexdigest(),t) for k,row in data.items() for t in row['pools'][group]]
        for policy in POLICIES:
            def rule(a):
                code,t = a
                return priority(t,policy),code,t['l']
            order = sorted(candidates,key=rule)
            assert order==sorted(candidates[::-1],key=rule)
            for i,(_,t) in enumerate(order):
                t['queue'][policy]=i
    return data


def measure(data,roster,truth):
    from score import ROSTER,union
    meta = {v['key']:v for v in csv.DictReader(checked(roster,ROSTER).decode().splitlines())}
    sources = sorted({meta[k]['source'] for k in data})
    sizes = {g:sum(len(r['pools'][g]) for r in data.values()) for g in next(iter(data.values()))['pools']}
    assert [sizes[g] for g in ('B15','B20','B30','W60')]==[436,790,1435,1297]
    tables = defaultdict(list)
    for j,(k,row) in enumerate(sorted(data.items())):
        y = np.load(truth/(k+'.npy')).astype(np.int8)
        assert sha256(y.tobytes()).hexdigest()==meta[k]['label_sha256']
        ids = y*np.cumsum(np.diff(np.r_[0,y])==1)
        lens = np.bincount(ids)
        left,right = np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2).T
        base = union(set(ids[a:b]) for a,b,_ in row['old'])|{0}
        def pack(es):
            return ';'.join(('S' if lens[e]==1 else 'M' if lens[e]<=60 else 'L')+str(e) for e in sorted(es)) or '-'
        for g,items in row['pools'].items():
            tag = dict(file=f'F{j:03}',source=f'S{sources.index(meta[k]["source"]):02}',group=g)
            hits = [set(ids[t['l']:t['r']])-{0} for t in items]
            peaks = [{ids[t['x']]}-{0} for t in items]
            for t,u in zip(items,hits):
                assert u==set(range(1+right.searchsorted(t['l'],'right'),1+left.searchsorted(t['r'])))
            full = set(range(len(items)))
            visible = union(hits)-base
            exact = union(peaks)-base
            tables['expanded'].append(dict(**tag,k=len(full),empty=hits.count(set()),
                points=sum(t['r']-t['l'] for t in items),visible=pack(visible),exact=pack(exact),
                **{a:sum(t[a] for t in items) for a in ['seen','negative','same','cross','ASKED','APPEAL']}))
            def record(policy,quota,dr,ref):
                keep = full-dr
                loss = visible-union(hits[i] for i in keep)
                missed = exact-union(peaks[i] for i in keep)
                tables['queue'].append(dict(**tag,arm=policy,quota=quota,k=len(dr),
                    wrong=sum(bool(hits[i]) for i in dr),points=sum(items[i]['r']-items[i]['l'] for i in dr),
                    normal=sum(int((y[items[i]['l']:items[i]['r']]==0).sum()) for i in dr),
                    lost=pack(loss),lost_peak=pack(missed),changed=len(dr-ref)))
            for name in ['negative','same']:
                record(name,0,{i for i,t in enumerate(items) if t[name]},set())
            for den in (2,3,4):
                drop = {a:{i for i,t in enumerate(items) if t['queue'][a]<sizes[g]//den} for a in POLICIES}
                for a,ix in drop.items():
                    record(a,den,ix,drop['GUARD'])
    for table,rows in tables.items():
        with open('public/'+table+'.csv','x',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(table,len(rows))


if __name__=='__main__':
    assert __debug__
    dest = Path('private/transfer.json')
    if sys.argv[1]=='predict':
        blob = json.dumps(build(*map(Path,sys.argv[2:])),sort_keys=True).encode()
        with dest.open('xb') as f:
            f.write(blob)
        print(sha256(blob).hexdigest())
    else:
        measure(json.loads(checked(dest,sys.argv[1])),*map(Path,sys.argv[2:]))
