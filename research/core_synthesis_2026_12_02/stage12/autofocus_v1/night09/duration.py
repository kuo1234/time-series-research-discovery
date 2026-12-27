"""Sensitivity check, visual-score simulation only; no CLIP or actual signal."""
from base import *
from allocation import allocate
from collections import Counter
out={};n=3000
for fraction in (.1,.25,.45,.5,.55,.75):
    total=Counter();lo=(n-round(n*fraction))//2;hi=lo+round(n*fraction)
    for seed in range(100):
        rng=np.random.default_rng([20261227,seed]);x={k:rng.normal(size=n) for k in ('c','c2','d','deep','fine','local','ink')}
        x['deep'][lo:hi]+=9
        for k in ('fine','local','d'):x[k][n//2]+=10
        z=allocate(x);assert z['A2'][0]==z['A3'][0]==z['A4'][0]
        for a in ['A2','A3','A4']:
            ll,ss=z[a];total[a+'_long']+=int(any(lo<=p<hi for p in ll));total[a+'_spike']+=int(n//2 in ss)
    out[str(fraction)]=total
print(out);print(put('simulation.json',out))
