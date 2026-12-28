"""Independent real-window control checks."""
from itertools import combinations
from blind_next import *

def test():
    files=parents()
    rng=np.random.default_rng(SEED)
    n=0
    for k in sorted(files)[::89]:
        b,p0=load_old(k,files[k])
        r=predict(b,p0,rng)
        for i,w in enumerate(b['windows']):
            o=set(b['original']['O'])&set(w['positions'])
            v=set(b['original']['V'])&set(w['positions'])
            expected=any(x-d in v-o and x+3-d in v-o for x in o-v for d in (1,2))
            assert expected==(i in r['flags']['A3'])
            p,y=r['offers']['separated'][i]
            scores=dict(zip(w['positions'],w['values']['V']))
            assert max(scores.values())==scores[p]
            assert y==min((z for z in scores if abs(p-z)>=3),key=lambda z:(-scores[z],z))
            n+=1
        assert len(r['random'])==len(list(combinations(r['flags']['A2'],len(r['flags']['A3']))))
    print('real controls passed',n)

if __name__=='__main__':
    test()
