"""Test private real envelopes without opening labels."""
from itertools import combinations
import numpy as np
from blind4 import W, inputs, one, q, digest


def reject(fn,*args):
    try:
        fn(*args)
    except (ValueError,AssertionError):
        return
    raise AssertionError('invalid receipt accepted')


def exhaustive(row,marks,values,lock):
    a=row['start']
    original=set(row['choices'][0])
    others=set(marks)-original
    def scores():
        for ps in combinations(range(a,a+61),len(original)):
            if len(set(ps)-original)>2 or not q.valid(sorted(others|set(ps))):
                continue
            if lock and original and not {min(original),max(original)}<=set(ps):
                continue
            yield -sum(values[i] for i in ps),len(set(ps)-original),ps
    return min(scores())[2]


def main():
    files=inputs()
    verified=0
    for i,k in enumerate(sorted(files)[:10]):
        slate,choices,arr=one(k,files[k])
        if i<2:
            np.savez(W/f'sample{i}.npz',**arr)
        assert slate['ctx']['marks']==arr['marks']
        assert len(choices['O']['points'])==25
        reject(q.build,arr['starts'],arr['marks'],arr['ink'][:-1],arr['fine'],arr['local'])
        reject(q.project,slate['rows'],[0]*4)
        a,b,c=[(q.rankdata(arr[t])-.5)/len(arr[t]) for t in ('ink','fine','local')]
        for lock,rows in enumerate((slate['rows'],slate['locked'])):
            for row in rows:
                if not 1<=len(row['choices'][0])<=3:
                    continue
                for key,score in [('vit',.5*a+.5*np.minimum(b,c)),('local',.25*a+.75*c)]:
                    x=exhaustive(row,arr['marks'],np.rint(1e6*score).astype(int),lock)
                    assert row['choices'][row[key]]==x
                    verified+=1
        if i>=1 and verified>=12:
            break
    assert verified>=4
    views=[(v,[0,1],'stop','{"pick":"A"}') for v in ('F0','F1','R0','R1')]
    reject(q.consensus,views[:-1],2)
    for reason,text,expected in [('length','{"pick":"A"}','technical'),
                                 ('stop','{"pick":"A","pick":"B"}','invalid'),
                                 ('stop','{"pick":"B"}','abstain')]:
        assert q.consensus([*views[:3],('R1',[0,1],reason,text)],2)==(0,expected)
    print('exhaustive real window optima',verified,'and parser/malformed checks OK')


if __name__=='__main__':
    main()
