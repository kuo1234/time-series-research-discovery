"""Interface fault checks on real windows. No model or waveform generation."""
from collections import Counter
from copy import deepcopy
from itertools import pairwise
from open4 import W,setup,read,order,q,np
from test_blind import reject


def compare_views(rows,rng,pin,expected):
    assert order(rows,rng,pin)==expected


def main():
    _,items=setup()
    rng=np.random.default_rng(4218432)
    stats=Counter()
    previous=None
    for k,d in sorted(items.items()):
        v=read(W/'slates'/(k+'.json'),d['slate'])
        rows=v['rows']
        if previous and not stats['wrong_receipt']:
            reject(compare_views,rows,deepcopy(rng),d['slate'],previous)
            shifted=deepcopy(rows)
            shifted[0]['start']+=1
            reject(compare_views,shifted,deepcopy(rng),d['slate'],d['views'])
            stats['wrong_receipt']+=1
        compare_views(rows,rng,d['slate'],d['views'])
        order(v['locked'],rng,d['slate']+'lock')
        previous=d['views']
        stats['maps']+=1
        for row in rows:
            choices=row['choices']
            assert len(choices)==len(set(map(tuple,choices)))
            stats['same_VL']+=int(row['vit']==row['local'])
            stats['end']+=int(row['start']+61==v['n'])
            if not stats['empty']:
                # Check the empty subset interface on a real 61-point span.
                with np.load(W/'sample0.npz') as z:
                    a=int(z['starts'][0])
                    assert q.choose(z['ink'],a,(),z['marks'])==()
                stats['empty']+=1
        if stats['seam']:
            continue
        for i,(left,right) in enumerate(pairwise(rows)):
            if right['start']-left['start']!=61:
                continue
            a,b=left['start'],right['start']
            ps=left['choices'][0]
            ts=right['choices'][0]
            if not ps or not ts or ps[-1]>b-3 or ts[0]<b+3:
                continue
            changed=deepcopy(rows)
            changed[i]['choices'].extend([ps[:-1]+[b-2],ps[:-1]+[b-3]])
            changed[i+1]['choices'].append([b]+ts[1:])
            chosen=[0]*5
            chosen[i]=len(left['choices'])
            chosen[i+1]=len(right['choices'])
            reject(q.combine,changed,chosen)
            fallback,points=q.project(changed,chosen)
            assert sum(x!=y for x,y in zip(fallback,chosen))==1 and q.valid(points)
            chosen[i]+=1
            assert q.valid(q.combine(changed,chosen))
            stats['seam']+=1
            break
    print(dict(stats))
    assert stats['maps']==870 and all(stats[a] for a in ('wrong_receipt','end','empty','same_VL','seam'))


if __name__=='__main__':
    main()
