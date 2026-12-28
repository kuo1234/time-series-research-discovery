"""Post-hoc dual-mask diagnostics, always measured against original Bi."""
import csv
import json
import sys
from hashlib import sha256
from pathlib import Path
from collections import defaultdict
from decide import checked,external
from allocate import SEAL


def design():
    data = json.loads(checked('private/sealed.json',SEAL))
    cap = {v['key']:v for v in data if v['panel']=='CAP240'}
    out = {}
    batch = defaultdict(list)
    for v in data:
        if v['panel']!='Bi':
            continue
        k = v['key']
        orig = cap[k]['old']
        boxes = [(t['l'],t['r'],t['x']) for t in orig]
        joint = boxes+[(t['l'],t['r'],t['x']) for t in v['old']]
        pool = v['out']
        universe = set(range(len(pool)))
        support = {i for i,t in enumerate(pool) if not external(t['l'],t['r'],boxes)}
        assert {t['l'] for i,t in enumerate(pool) if i not in support}=={t['l'] for t in cap[k]['out']}
        far = {i for i,t in enumerate(pool) if external(t['l']-60,t['r']+60,joint)}
        assert not far&support
        picks = {}
        raw = sorted(universe,key=lambda i:(-pool[i]['raw'],pool[i]['l']))
        assert raw[:1]==v['pick']['RAW']['selected']
        joint_order = sorted(raw,key=lambda i:i not in support)
        agree = [i for i in raw if 'AGREE' in pool[i]['tags']]
        picks['RAW'] = raw[:1]
        picks['CAP'] = joint_order[:1]
        picks['DUAL'] = raw[:1] if support or not agree else agree[:1]
        extra = [i for i in agree if i not in raw[:1]][:1]
        picks['ADD'] = raw[:1]+extra
        picks['SECOND'] = raw[:1]+raw[1:1+len(extra)]
        assert len(picks['ADD'])==len(picks['SECOND'])
        regions = dict(cross=support,free=universe-support,far=far,all=universe)
        out[k] = dict(original=v['old'],pool=pool,pick=picks,
                      regions={g:sorted(ix) for g,ix in regions.items()},drops={})
        for g,ix in regions.items():
            if g=='cross':
                continue
            seen = sorted((i for i in ix if pool[i]['seen']),key=lambda i:(pool[i]['raw'],pool[i]['l']))
            batch[g].extend((pool[i]['raw'],sha256(k.encode()).hexdigest(),i,k) for i in seen)
            for name in ('NEG','SAME','ONE','BOTH','LOW','NEG_LOW','SAME_LOW'):
                rule = name.split('_')[0]
                chosen = [i for i in seen if (rule=='LOW' or rule in pool[i]['tags'])
                          and (not name.endswith('LOW') or pool[i]['raw']<.5)]
                out[k]['drops'][g+'_'+name] = dict(selected=chosen,low=seen[:len(chosen)],batch=[])
        for name in ('NEG','SAME','ONE','BOTH'):
            assert set(out[k]['drops']['all_'+name]['selected'])==set(v['out_drop'][name]['selected'])
    for label in next(iter(out.values()))['drops']:
        g = label.split('_')[0]
        n = sum(len(t['drops'][label]['selected']) for t in out.values())
        for _,_,i,k in sorted(batch[g])[:n]:
            out[k]['drops'][label]['batch'].append(i)
    return out


def score(rows,index,truth):
    import numpy as np
    from score import ROSTER,union
    meta = {v['key']:v for v in csv.DictReader(checked(index,ROSTER).decode().splitlines())}
    sources = sorted({meta[k]['source'] for k in rows})
    tables = defaultdict(list)
    for j,(k,v) in enumerate(sorted(rows.items())):
        tag = dict(file=f'F{j:03}',source=f'S{sources.index(meta[k]["source"]):02}')
        y = np.load(truth/(k+'.npy')).astype(np.int8)
        assert sha256(y.tobytes()).hexdigest()==meta[k]['label_sha256']
        starts,ends = np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2).T
        def ids(a,b):
            return set(range(ends.searchsorted(a,'right'),starts.searchsorted(b)))
        def pack(es):
            def name(e):
                n = ends[e]-starts[e]
                return ('S' if n==1 else 'M' if n<=60 else 'L')+str(e+1)
            return ';'.join(name(e) for e in sorted(es)) or '-'
        base = union(ids(t['l'],t['r']) for t in v['original'])
        pool = v['pool']
        hits = [ids(t['l'],t['r']) for t in pool]
        peaks = [ids(t['x'],t['x']+1) for t in pool]
        full = set(range(len(pool)))
        def seen(ix,events):
            return union(events[i] for i in ix)-base
        def count(ix):
            return dict(k=len(ix),empty=sum(not hits[i] for i in ix),
                        normal_peak=sum(not peaks[i] for i in ix),seen=sum(pool[i]['seen'] for i in ix),
                        normal=sum(60-int(y[pool[i]['l']:pool[i]['r']].sum()) for i in ix),
                        visible=pack(seen(ix,hits)),exact=pack(seen(ix,peaks)))
        for a,ix in v['pick'].items():
            tables['slots'].append(dict(**tag,arm=a,**count(ix)))
        for g,ix in v['regions'].items():
            tables['scope'].append(dict(**tag,region=g,**count(ix)))
        for name,grp in v['drops'].items():
            for policy,ix in grp.items():
                keep = full-set(ix)
                diff = set(ix)-set(grp['low'])
                tables['protected'].append(dict(**tag,arm=name,policy=policy,k=len(ix),
                    correct=sum(not hits[i] for i in ix),unique=len(diff),unique_true=sum(bool(hits[i]) for i in diff),
                    lost=pack(seen(full,hits)-seen(keep,hits)),lost_peak=pack(seen(full,peaks)-seen(keep,peaks))))
    for name,t in tables.items():
        with open('public/'+name+'.csv','x',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(t[0]))
            w.writeheader()
            w.writerows(t)
        print(name,len(t))


if __name__=='__main__':
    assert __debug__
    path = Path('private/post.json')
    if len(sys.argv)==1:
        data = json.dumps(design(),sort_keys=True).encode()
        with path.open('xb') as f:
            f.write(data)
        print(sha256(data).hexdigest())
    else:
        pin,index,truth = sys.argv[1:]
        score(json.loads(checked(path,pin)),Path(index),Path(truth))
